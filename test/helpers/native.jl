module Native

using ..GPUCompiler
import GPUToolbox
using LLVM, LLVM.IR, LLVM.Build, LLVM.ORC
import ..TestRuntime

# local method table for device functions
Base.Experimental.@MethodTable(test_method_table)

struct CompilerParams <: AbstractCompilerParams
    entry_safepoint::Bool
    method_table
    relocations::Symbol
    # whether functions may get pointers to spilled arguments in global memory (see
    # `param_spill_generic_casts`), to test the other case like on SPIR-V
    spill_casts::Bool
    softfloat::Bool

    CompilerParams(entry_safepoint::Bool=false, method_table=test_method_table,
                   relocations::Symbol=:bake, spill_casts::Bool=true,
                   softfloat::Bool=false) =
        new(entry_safepoint, method_table, relocations, spill_casts, softfloat)
end

module Runtime end

NativeCompilerJob = CompilerJob{NativeCompilerTarget,CompilerParams}
GPUCompiler.runtime_module(::NativeCompilerJob) = Runtime

NativeCompilerConfig = CompilerConfig{NativeCompilerTarget,CompilerParams}
# `method_table` can also be a tuple of tables, ordered from most to least specific
GPUCompiler.method_tables(@nospecialize(config::NativeCompilerConfig)) =
    let mt = config.params.method_table
        mt isa Tuple ? mt : (mt,)
    end
GPUCompiler.method_tables(@nospecialize(job::NativeCompilerJob)) =
    GPUCompiler.method_tables(job.config)
GPUCompiler.can_safepoint(@nospecialize(job::NativeCompilerJob)) = job.config.params.entry_safepoint
GPUCompiler.param_spill_generic_casts(@nospecialize(job::NativeCompilerJob), as::Int) =
    job.config.params.spill_casts

# Every mode ends up in an ORC JIT: `patch` emits definitions for `load` to write after adding
# the object, while `table` delivers the words as run-time data, reached through the single
# patchable global below. The latter is a stand-in for a platform that offers no access to
# loaded code at all (Metal), letting that strategy be tested off-device.
GPUCompiler.relocation_lowering(@nospecialize(job::NativeCompilerJob)) =
    job.config.params.relocations

# The `:table` back-end contract: hand out a pointer to the table base. A real back-end reads
# it out of per-dispatch state; here one patchable global holds it for the whole object, which
# `load` fills in after adding the object to the JIT.
const RELOC_TABLE_BASE = "__reloc_table_base"

function GPUCompiler.relocation_table_pointer(@nospecialize(job::NativeCompilerJob),
                                              builder::LLVM.IRBuilder, fun::LLVM.Function)
    mod = fun.parent
    T_word = GPUCompiler.relocation_word_type()
    gv = get!(mod.globals, RELOC_TABLE_BASE) do
        gv = GlobalVariable(mod, T_word, RELOC_TABLE_BASE)
        gv.initializer = LLVM.ConstantInt(T_word, 0)
        gv.externally_initialized = true
        gv.linkage = LLVM.Linkage.External
        push!(mod.used, gv)
        gv
    end
    return inttoptr!(builder, load!(builder, T_word, gv), LLVM.PointerType(T_word))
end

function GPUCompiler.mcgen(@nospecialize(job::NativeCompilerJob), mod::LLVM.Module,
                           format=LLVM.CodeGenFileType.Assembly)
    # objects only exist to be loaded into `load`'s ORC JIT, so always emit them with the
    # JIT's target machine: the default one uses the small code model with static
    # relocations, whose 32-bit absolute references to e.g. constant pools cannot reach
    # the addresses the JIT loads code at (and, on Windows, it emits COFF where ORC wants ELF)
    if job.config.params.relocations !== :bake || format == LLVM.CodeGenFileType.Object
        target = job.config.target
        @dispose tm=LLVM.JITTargetMachine(; triple=GPUCompiler.llvm_triple(target),
                                          cpu=target.cpu, features=target.features) begin
            return String(LLVM.emit(tm, mod, format))
        end
    else
        return invoke(GPUCompiler.mcgen, Tuple{CompilerJob,LLVM.Module,Any},
                      job, mod, format)
    end
end

function create_job(@nospecialize(func), @nospecialize(types);
                    entry_safepoint::Bool=false, method_table=test_method_table,
                    relocations::Symbol=:bake, jlruntime::Bool=true,
                    spill_casts::Bool=true, softfloat::Bool=false, kwargs...)
    config_kwargs, kwargs = GPUToolbox.partition_kwargs(kwargs, GPUCompiler.CONFIG_KWARGS)
    target = NativeCompilerTarget(;jlruntime)
    params = CompilerParams(entry_safepoint, method_table, relocations, spill_casts, softfloat)
    config = CompilerConfig(target, params; kernel=false, config_kwargs...)
    # look the function up like inference looks up what it calls, so that an overlay of the
    # function itself is compiled
    world = Base.get_world_counter()
    source = methodinstance(typeof(func), Base.to_tuple_type(types),
                            GPUCompiler.method_table_view(config, world))
    CompilerJob(source, config, world), kwargs
end

# Add an object to a fresh ORC JIT and supply its relocation words, the loader in miniature.
# Under `:patch` each word is written into the loaded image by name and offset (CUDA does the
# same with `cuModuleGetGlobal` + `cuMemcpyHtoD`); under `:table` one word table is allocated
# and its address written into the module's single table-base global (Metal passes the same
# address in the kernel state). Pass empty `relocs` for objects that need neither.
#
# The returned table must stay rooted for as long as the code is callable.
function load(obj::Vector{UInt8}, entry::String, relocs::GPUCompiler.Relocations;
              table::Bool=false)
    lljit = LLJIT(; tm=LLVM.JITTargetMachine())
    try
        jd = lljit.main_dylib
        add!(jd, DynamicLibrarySearchGenerator(lljit))

        # Before JuliaLang/julia#64648, code using the Julia runtime fetches the TLS through
        # `jl_get_pgcstack_resolved` (JuliaLang/julia#61527), which is not a symbol in the
        # process but one Julia's own JIT defines as an absolute address; do the same here.
        getter = Ref{Ptr{Cvoid}}(C_NULL)
        key = Ref{UInt64}(0)    # `jl_pgcstack_key_t` is at most a word wide
        ccall(:jl_pgcstack_getkey, Cvoid, (Ptr{Ptr{Cvoid}}, Ptr{UInt64}), getter, key)
        flags = SymbolFlags(; exported=true, callable=true)
        define!(jd, absolute_symbols(mangle(lljit, "jl_get_pgcstack_resolved") =>
                                     (getter[], flags)))

        add!(lljit, jd, MemoryBuffer(obj))
        words = UInt[]
        if table
            words = GPUCompiler.resolved_relocation_table(relocs)
            if !isempty(words)
                base = lookup(lljit, RELOC_TABLE_BASE)
                unsafe_store!(Ptr{UInt}(pointer(base)), UInt(pointer(words)))
            end
        else
            for (rec, value) in GPUCompiler.resolved_relocations(relocs)
                addr = lookup(lljit, rec.name)
                unsafe_store!(Ptr{UInt}(pointer(addr) + rec.offset), value)
            end
        end
        addr = lookup(lljit, entry)
        return pointer(addr), lljit, words
    catch
        dispose(lljit)
        rethrow()
    end
end

function code_typed(@nospecialize(func), @nospecialize(types); kwargs...)
    job, kwargs = create_job(func, types; kwargs...)
    GPUCompiler.code_typed(job; kwargs...)
end

function code_warntype(io::IO, @nospecialize(func), @nospecialize(types); kwargs...)
    job, kwargs = create_job(func, types; kwargs...)
    GPUCompiler.code_warntype(io, job; kwargs...)
end

function code_llvm(io::IO, @nospecialize(func), @nospecialize(types); kwargs...)
    job, kwargs = create_job(func, types; kwargs...)
    GPUCompiler.code_llvm(io, job; kwargs...)
end

function code_native(io::IO, @nospecialize(func), @nospecialize(types); kwargs...)
    job, kwargs = create_job(func, types; kwargs...)
    GPUCompiler.code_native(io, job; kwargs...)
end

# aliases without ::IO argument
for method in (:code_warntype, :code_llvm, :code_native)
    method = Symbol("$(method)")
    @eval begin
        $method(@nospecialize(func), @nospecialize(types); kwargs...) =
            $method(stdout, func, types; kwargs...)
    end
end

# simulates codegen for a kernel function: validates by default. Returns the assembly and
# the metadata without the IR (and its entry function), which only lives as long as the
# context, and is disposed of here.
function code_execution(@nospecialize(func), @nospecialize(types); kwargs...)
    job, kwargs = create_job(func, types; kernel=true, kwargs...)
    JuliaContext() do ctx
        asm, meta = GPUCompiler.compile(:asm, job; kwargs...)
        LLVM.dispose(meta.ir)
        asm, Base.structdiff(meta, NamedTuple{(:ir, :entry)})
    end
end

end
