# Device libraries

"""
DeviceLibrary

Supertype of the libraries that [`device_libraries`](@ref) returns: a [`JuliaLibrary`](@ref) or
a [`BitcodeLibrary`](@ref).
"""
abstract type DeviceLibrary end

"""
    JuliaLibrary(name, methods)

Export a collection of [`DeviceLibraryMethod`](@ref) specializations under distinct LLVM
names. GPUCompiler compiles each one on demand in the job's world and method table.
Library functions may call other device functions, but can't use `external_call` or
deferred code generation.
"""
struct JuliaLibrary <: DeviceLibrary
    name::Symbol
    methods::Vector{DeviceLibraryMethod}

    function JuliaLibrary(name::Symbol, methods)
        methods = collect(DeviceLibraryMethod, methods)
        allunique(method.llvm_name for method in methods) ||
            throw(ArgumentError("Device library $name defines a function more than once"))
        new(name, methods)
    end
end

"""
    BitcodeLibrary(name, bitcode; always_inline=false)

Provide LLVM bitcode as a file path or a `Vector{UInt8}`. GPUCompiler reads each path once
per session. Treat the bytes as immutable. Set `always_inline=true` to mark all definitions
`alwaysinline` except those marked `noinline`.
"""
struct BitcodeLibrary <: DeviceLibrary
    name::Symbol
    bitcode::Union{String,Vector{UInt8}}
    always_inline::Bool
    # Byte buffers cache exports here. Files share them by path.
    exports::Base.RefValue{Union{Nothing,Set{String}}}

    BitcodeLibrary(name::Symbol, bitcode::Union{AbstractString,Vector{UInt8}};
                   always_inline::Bool=false) =
        new(name, bitcode isa AbstractString ? String(bitcode) : bitcode, always_inline,
            Ref{Union{Nothing,Set{String}}}(nothing))
end

"""
    runtime_library(mod::Module)

Return a [`JuliaLibrary`](@ref) with the runtime functions defined in `mod`, such as
`signal_exception` and `malloc`, using GPUCompiler's signatures.
"""
runtime_library(mod::Module) =
    JuliaLibrary(nameof(mod),
                 [DeviceLibraryMethod(method, getfield(mod, method.def))
                  for method in runtime_methods()
                  if method.def isa Symbol && isdefined(mod, method.def)])

"""
    device_libraries(job) -> Tuple

Return the device libraries to search for unresolved references, in order. Targets using
Julia's runtime default to `()`. For other targets, GPUCompiler supplies its own runtime
functions first and this hook defaults to `(runtime_library(runtime_module(job)),)`.
Include the back-end's runtime when overriding the hook, as in this example.

    GPUCompiler.device_libraries(job::MyJob) =
        (GPUCompiler.runtime_library(MyRuntime),
         GPUCompiler.BitcodeLibrary(:libdevice, "/path/to/libdevice.bc"))

GPUCompiler imports each unresolved symbol from the first library that provides it, then
restarts the search for new references. LLVM can resolve a dependency within the same
[`BitcodeLibrary`](@ref) before GPUCompiler sees it.

Choose libraries using only `job.config`. Redefining a Julia method affects subsequent
compilations, but doesn't invalidate kernels that already include it.
"""
device_libraries(@nospecialize(job::CompilerJob)) =
    Dynamic.uses_julia_runtime(job) ? () : (runtime_library(Dynamic.runtime_module(job)),)

@public DeviceLibrary, JuliaLibrary, BitcodeLibrary, DeviceLibraryMethod
@public device_libraries, runtime_library

function all_device_libraries(@nospecialize(job::CompilerJob))
    libraries = DeviceLibrary[Dynamic.device_libraries(job)...]
    Dynamic.uses_julia_runtime(job) || pushfirst!(libraries, core_runtime_library())
    return libraries
end


## Julia libraries

provided_functions(lib::JuliaLibrary, names) =
    [method.llvm_name for method in lib.methods if method.llvm_name in names]

# The CodeInstance tracks invalidation and can carry relocatable bitcode into a package
# image. One specialization can have several export names and both raw and legalized IR.
struct LibraryFunctionKey
    name::String
    opaque_pointers::Bool
    legalized::Bool
    # `nothing` skips optimization, whereas level 0 still runs passes.
    opt_level::Union{Nothing,Int}
end
# the key for IR in the active context
LibraryFunctionKey(name::String, legalized::Bool, opt_level) =
    LibraryFunctionKey(name, !supports_typed_pointers(context()), legalized, opt_level)
mutable struct LibraryFunctionResults
    artifacts::Dict{LibraryFunctionKey,Tuple{Vector{UInt8},Relocations}}
    LibraryFunctionResults() =
        new(Dict{LibraryFunctionKey,Tuple{Vector{UInt8},Relocations}}())
end
const library_function_lock = ReentrantLock()

# Early imports share the caller's optimization pipeline. Late imports need their own
# optimized and legalized copy. Both results share the cache, so callers must leave
# the returned bytes and relocation records untouched.
function library_function(@nospecialize(job::CompilerJob), method::DeviceLibraryMethod;
                          legalized::Bool)
    source = library_method_instance(job, method)
    lib_job = CompilerJob(source, runtime_config(job), job.world)

    # Late imports can happen in libLLVMGPU, but Julia only generates code with its own LLVM.
    bitcode, relocs = LLVM.library!(julia_library) do
        cached_library_function(lib_job,
                                LibraryFunctionKey(method.llvm_name, false, nothing)) do
            compile_library_function(lib_job, method)
        end
    end
    legalized || return bitcode, relocs

    opt_level = job.config.optimize ? job.config.opt_level : nothing
    key = LibraryFunctionKey(method.llvm_name, true, opt_level)
    cached_library_function(lib_job, key) do
        mod = parse(LLVM.Module, MemoryBuffer(bitcode))
        legalize_library_function(lib_job, method, mod, copy(relocs), opt_level)
    end
end

function cached_library_function(build, @nospecialize(job::CompilerJob),
                                 key::LibraryFunctionKey)
    res = library_function_results(job)
    if res !== nothing
        cached = Base.@lock library_function_lock get(res.artifacts, key, nothing)
        cached === nothing || return cached
    end

    mod, relocs = build()
    io = IOBuffer()
    write(io, mod)
    dispose(mod)
    artifact = (take!(io), relocs)

    # A cache miss can precede inference, which creates the CodeInstance.
    res === nothing && (res = library_function_results(job)::LibraryFunctionResults)
    Base.@lock library_function_lock res.artifacts[key] = artifact
    return artifact
end

function library_method_instance(@nospecialize(job::CompilerJob), method::DeviceLibraryMethod)
    # The caller and the compiler can run in different worlds. Use the caller's world
    # and overlays, including runtime methods defined only on the device so that host
    # AOT compilation never sees them (JuliaGPU/GPUCompiler.jl#611).
    source = generic_methodinstance(
        typeof(method.def), Base.to_tuple_type(runtime_types(job, method)), job.world;
        method_table_view=Dynamic.method_table_view(job))
    source === nothing && error("No method matches device-library function '$(method.name)'")
    return source
end

function library_function_results(@nospecialize(job::CompilerJob))
    ci = Dynamic.job_code_instance(job)
    ci === nothing && return nothing
    @static if HAS_INTEGRATED_CACHE
        supports_relocatable_ir() &&
            return persistent_results(LibraryFunctionResults, ci, job.config)
    end
    return session_results(LibraryFunctionResults, ci, job.config)
end

function compile_library_function(@nospecialize(job::CompilerJob), method::DeviceLibraryMethod)
    # Only the importing module may resolve relocations. Baking addresses here would
    # make cached bitcode specific to this process.
    ir, meta = compile_unhooked(:llvm, job; resolve_relocations=false)
    mod = ir::LLVM.Module
    entry = meta.entry::LLVM.Function
    relocs = meta.relocations::Relocations
    ft = entry.function_type
    expected_ft = runtime_function_type(job, method)
    if ft != expected_ft
        dispose(mod)
        error("Invalid ABI for device-library function '$(method.name)': expected $expected_ft, got $ft")
    end

    # Julia can emit unused runtime declarations that would trigger extra imports.
    collect_cglobal_relocations!(job, mod, relocs)
    with_llvm_machine(job.config.target) do tm
        run!(StripDeadPrototypesPass(), mod, tm)
    end
    prune_dead_relocations!(mod, relocs)

    # Deferred request IDs are process-local. The cache also lacks the mapping from
    # `external_call` names to the libraries that supply them.
    if haskey(mod.functions, "deferred_codegen") || !isempty(external_functions(meta.compiled))
        error("Device-library function '$(method.name)' uses deferred code generation or calls an external library, which is not supported")
    end

    # A recursive call may already have declared the export name.
    decl = get(mod.functions, method.llvm_name, nothing)
    if decl !== nothing && decl != entry
        @assert decl.value_type == entry.value_type
        replace_uses!(decl, entry)
        erase!(decl)
    end
    entry.name = method.llvm_name
    return mod, relocs
end

function legalize_library_function(@nospecialize(job::CompilerJob),
                                   method::DeviceLibraryMethod, mod::LLVM.Module,
                                   relocs::Relocations, opt_level::Union{Nothing,Int})
    Dynamic.prepare_device_ir!(job, mod)
    opt_level === nothing || optimize_julia_ir!(job, mod, relocs; opt_level)
    Dynamic.legalize_device_ir!(job, mod)
    f = get(mod.functions, method.llvm_name, nothing)
    (f === nothing || isdeclaration(f)) &&
        error("Legalizing device-library function '$(method.name)' removed its definition")
    prune_dead_relocations!(mod, relocs)
    return mod, relocs
end

function import_functions!(@nospecialize(job::CompilerJob), mod::LLVM.Module,
                           relocs::Relocations, lib::JuliaLibrary, names; legalized::Bool)
    for method in lib.methods
        method.llvm_name in names || continue
        bitcode, library_relocs = library_function(job, method; legalized)
        library = parse(LLVM.Module, MemoryBuffer(bitcode))
        check_library_abi(lib, mod, library, method.llvm_name)
        if method.always_inline
            attrs = library.functions[method.llvm_name].function_attributes
            delete!(attrs, :noinline)
            push!(attrs, EnumAttribute("alwaysinline"))
        end
        link_relocatable!(mod, relocs, library, library_relocs; only_needed=true)
    end
    return
end


## bitcode libraries

# Libraries that refer to the same file share its bytes and export table.
const bitcode_files =
    Dict{String,Tuple{Vector{UInt8},Base.RefValue{Union{Nothing,Set{String}}}}}()
const bitcode_lock = ReentrantLock()

# The lock also protects lazy discovery of exports for in-memory bitcode.
function library_contents(lib::BitcodeLibrary)
    path = lib.bitcode
    path isa String || return path, lib.exports
    Base.@lock bitcode_lock get!(bitcode_files, path) do
        read(path), Ref{Union{Nothing,Set{String}}}(nothing)
    end
end

function provided_functions(lib::BitcodeLibrary, names)
    bitcode, exports = library_contents(lib)
    provided = Base.@lock bitcode_lock begin
        exports[] === nothing && (exports[] = bitcode_exports(bitcode))
        exports[]::Set{String}
    end
    return collect(intersect(names, provided))
end

function bitcode_exports(bitcode::Vector{UInt8})
    exports = Set{String}()
    @dispose mod=parse(LLVM.Module, MemoryBuffer(bitcode); lazy=true) begin
        for value in Iterators.flatten((mod.functions, mod.globals, mod.aliases))
            value isa LLVM.GlobalAlias || !isdeclaration(value) || continue
            value.linkage in (LLVM.Linkage.Private, LLVM.Linkage.Internal,
                              LLVM.Linkage.AvailableExternally) && continue
            push!(exports, LLVM.name(value))
        end
    end
    return exports
end

function import_functions!(@nospecialize(job::CompilerJob), mod::LLVM.Module,
                           relocs::Relocations, lib::BitcodeLibrary, names; legalized::Bool)
    library = parse(LLVM.Module, MemoryBuffer(first(library_contents(lib))); lazy=true)
    foreach(name -> check_library_abi(lib, mod, library, name), names)
    if lib.always_inline
        for f in library.functions
            isdeclaration(f) || haskey(f.function_attributes, :noinline) ||
                push!(f.function_attributes, EnumAttribute("alwaysinline"))
        end
    end

    # Vendor bitcode can use a different spelling of the target triple or data layout.
    library.triple = mod.triple
    library.datalayout = mod.datalayout
    link!(mod, library; only_needed=true)
    return
end


## importing functions

# LLVM can link incompatible declarations, especially with opaque pointers.
function check_library_abi(lib::DeviceLibrary, mod::LLVM.Module, library::LLVM.Module, name)
    find(mod) = something(get(mod.functions, name, nothing), get(mod.globals, name, nothing),
                          get(mod.aliases, name, nothing))
    declaration, definition = find(mod), find(library)
    mismatch(expected, actual) =
        error("Device library $(lib.name) defines $name as $actual, which is incompatible with its use as $expected")

    expected, actual = LLVM.global_value_type(declaration), LLVM.global_value_type(definition)
    abi_compatible(expected, actual) || mismatch(expected, actual)
    expected_as, actual_as = declaration.value_type.addrspace, definition.value_type.addrspace
    expected_as == actual_as ||
        mismatch("a value in address space $expected_as", "one in address space $actual_as")

    if declaration isa LLVM.Function
        definition = strip_pointer_casts_and_aliases(definition)
        definition isa LLVM.Function && definition.callconv != declaration.callconv &&
            mismatch("a function with calling convention $(declaration.callconv)",
                     "one with $(definition.callconv)")
    end
    return
end

# Struct names and pointer element types don't affect the calling convention.
abi_compatible(a::LLVMType, b::LLVMType) = a == b
abi_compatible(a::LLVM.PointerType, b::LLVM.PointerType) = a.addrspace == b.addrspace
abi_compatible(a::LLVM.FunctionType, b::LLVM.FunctionType) =
    LLVM.isvararg(a) == LLVM.isvararg(b) &&
    abi_compatible(a.return_type, b.return_type) &&
    abi_compatible(a.parameters, b.parameters)
abi_compatible(a::LLVM.StructType, b::LLVM.StructType) =
    a == b || (!isopaque(a) && !isopaque(b) && ispacked(a) == ispacked(b) &&
               abi_compatible(a.elements, b.elements))
abi_compatible(a::T, b::T) where {T<:Union{LLVM.ArrayType,LLVM.VectorType}} =
    length(a) == length(b) && abi_compatible(a.element_type, b.element_type)
abi_compatible(as, bs) =
    length(as) == length(bs) && all(abi_compatible(a, b) for (a, b) in zip(as, bs))

function undefined_symbols!(@nospecialize(job::CompilerJob), mod::LLVM.Module)
    # Include the runtime symbols the compiler will need by name after optimization.
    declare_late_runtime_functions!(job, mod)
    late = Set(rt.llvm_name for rt in late_runtime_functions(job, mod))
    return Set{String}(LLVM.name(value)
                       for value in Iterators.flatten((mod.functions, mod.globals))
                       if isdeclaration(value) &&
                          (!isempty(value.uses) || LLVM.name(value) in late))
end

# Resolve declarations only. A local definition with the same name may be unrelated or
# specialized for its existing callers. Let LLVM rename it and import a fresh definition.
function link_device_libraries!(@nospecialize(job::CompilerJob), mod::LLVM.Module,
                                relocs::Relocations; legalized::Bool)
    libraries = all_device_libraries(job)
    imported = Set{String}()
    while true
        undefined = setdiff!(undefined_symbols!(job, mod), imported)
        progress = false
        for lib in libraries
            names = provided_functions(lib, undefined)
            isempty(names) && continue
            import_functions!(job, mod, relocs, lib, names; legalized)
            union!(imported, names)
            # A new dependency may come from an earlier library.
            progress = true
            break
        end
        progress || return
    end
end

# Return whether legalization pulled in definitions that need further optimization.
function legalize_and_link!(@nospecialize(job::CompilerJob), mod::LLVM.Module,
                            relocs::Relocations)
    Dynamic.legalize_device_ir!(job, mod)

    definitions() = Iterators.flatten((Iterators.filter(!isdeclaration, mod.functions),
                                       Iterators.filter(!isdeclaration, mod.globals),
                                       mod.aliases))
    # Linking can rename local definitions, so compare by identity.
    existing = Set(value.ref for value in definitions())
    link_device_libraries!(job, mod, relocs; legalized=true)
    imported = false
    # Keep these visible until GC lowering finishes.
    late = [rt.llvm_name for rt in late_runtime_functions(job, mod)]
    for value in definitions()
        value.ref in existing && continue
        imported = true
        LLVM.name(value) in late && continue
        # Preserve exported globals just as in the early internalization pass.
        value isa LLVM.GlobalVariable && value.linkage == LLVM.Linkage.External && continue
        value.linkage == LLVM.Linkage.Private || (value.linkage = LLVM.Linkage.Internal)
    end

    if imported
        # Late imports missed the caller's target preparation and CPU feature folding.
        Dynamic.prepare_device_ir!(job, mod)
        CPUFeatures(job)(mod)
        lower_syncscopes!(job, mod)
    end
    return imported
end
