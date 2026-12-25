# implementation of the GPUCompiler interfaces for generating SPIR-V code

# https://github.com/llvm/llvm-project/blob/master/clang/lib/Basic/Targets/SPIR.h
# https://github.com/KhronosGroup/LLVM-SPIRV-Backend/blob/master/llvm/docs/SPIR-V-Backend.rst
# https://github.com/KhronosGroup/SPIRV-LLVM-Translator/blob/master/docs/SPIRVRepresentationInLLVM.rst

const SPIRV_LLVM_Backend_jll =
    LazyModule("SPIRV_LLVM_Backend_jll",
               UUID("4376b9bf-cff8-51b6-bb48-39421dff0d0c"))
const SPIRV_LLVM_Translator_jll =
    LazyModule("SPIRV_LLVM_Translator_jll",
               UUID("4a5d46fc-d8cf-5151-a261-86b458210efb"))
const SPIRV_Tools_jll =
    LazyModule("SPIRV_Tools_jll",
               UUID("6ac6d60f-d740-5983-97d7-a4482c0689f4"))


## target

export SPIRVCompilerTarget, SPIRVAtomics

# The atomic operations that the device, its driver and the SPIR-V toolchain run correctly
# (not: that are native in hardware), for which `lower_atomics!` selects SPIR-V instructions.
# Floating-point operations without such an instruction become compare-exchange loops, which
# need integer atomics of the same width.
#
# There is nothing to enable native floating-point min/max
# (SPV_EXT_shader_atomic_float_min_max): those may return either zero when comparing -0.0 and
# +0.0, while LLVM's `atomicrmw fmin` and `fmax` order -0.0 before +0.0, and `atomicrmw` has
# no fast-math flags to relax that. So these are compare-exchange loops too (on the containing
# 32-bit word for half-precision numbers), which need `int64` for double-precision ones.
#
# Which synchronization scopes and memory orderings the device supports is not conveyed
# either: front-ends must only use those their device supports (e.g., OpenCL 3.0 makes the
# device scope optional, and the system scope needs fine-grained SVM atomics).
Base.@kwdef struct SPIRVAtomics
    # 64-bit integer atomics (cl_khr_int64_base_atomics and cl_khr_int64_extended_atomics).
    # enabled by default, as GPUCompiler emitted them without checking before.
    int64::Bool = true

    # atomic addition and subtraction of half-, single- and double-precision floating-point
    # numbers in global and local memory (SPV_EXT_shader_atomic_float_add and
    # SPV_EXT_shader_atomic_float16_add, e.g. from cl_ext_float_atomics)
    fadd_f16_global::Bool = false
    fadd_f32_global::Bool = false
    fadd_f64_global::Bool = false
    fadd_f16_local::Bool = false
    fadd_f32_local::Bool = false
    fadd_f64_local::Bool = false
end

Base.@kwdef struct SPIRVCompilerTarget <: AbstractCompilerTarget
    version::Union{Nothing,VersionNumber} = nothing
    # SPIR-V extensions, as the comma-separated specifier string passed verbatim to the
    # translator/back-end via `--spirv-ext`, e.g. "+SPV_EXT_shader_atomic_float_add,+SPV_KHR_expect_assume"
    # (LLVM feature-string style, cf. `GCNCompilerTarget.features`). Kept as a plain
    # `String` -- not a `Vector` -- so `jl_egal`-based owner/config lookups can match
    # structurally equivalent targets after package-image deserialization.
    extensions::String = ""
    # the atomics the device supports; the extensions they need are added to `extensions`
    atomics::SPIRVAtomics = SPIRVAtomics()
    supports_fp16::Bool = true
    supports_fp64::Bool = true
    # `bfloat` values, for storage and conversions (SPV_KHR_bfloat16, which the front-end
    # enables in `extensions`)
    supports_bfloat16::Bool = false
    # arithmetic, comparisons and math functions on `bfloat` values (needs
    # `supports_bfloat16`, and SPV_INTEL_bfloat16_arithmetic in `extensions`). otherwise,
    # these are performed on `float` (see `widen_bfloat16!`).
    supports_bfloat16_arithmetic::Bool = false
    # whether the consumer accepts pointers to generic memory (the GenericPointer capability
    # and the Generic storage class), as OpenCL 2.x devices and OpenCL 3.0 devices with
    # `CL_DEVICE_GENERIC_ADDRESS_SPACE_SUPPORT` do, and Level Zero requires. Julia's
    # references, which can point to any memory, then become generic pointers instead of
    # pointers to private memory. Ignored with typed pointers (Julia 1.11 and earlier), and
    # without optimization.
    supports_generic_pointers::Bool = false

    # the code generator: LLVM's SPIR-V back-end (`:llvm`; SPIRV_LLVM_Backend_jll or libLLVMGPU
    # depending on the toolchain) or the Khronos translator (`:khronos`)
    backend::Symbol = TOOLCHAIN === :llvmgpu || isavailable(SPIRV_LLVM_Backend_jll) ?
                      :llvm : :khronos

    # the driver that will consume the SPIR-V, used to work around its bugs. `:generic` if
    # unknown, `:intel` for Intel's GPU driver (NEO, with IGC), `:pocl`, `:nvidia`, ...
    driver::Symbol = :generic

    # whether the device has a fused multiply-add instruction (OpenCL's `CL_FP_FMA`), so that
    # multiplications and additions that may be contracted are fused into OpenCL's `fma`, see
    # `contract_muladd!`
    fma::Bool = false

    # XXX: these don't really belong in the _target_ struct
    validate::Bool = false
    optimize::Bool = false
end

function llvm_triple(target::SPIRVCompilerTarget)
    if target.backend == :llvm
        architecture = Int===Int64 ? "spirv64" : "spirv32"  # could also be "spirv" for logical addressing
        subarchitecture = target.version === nothing ? "" : "v$(target.version.major).$(target.version.minor)"
        vendor = "unknown"  # could also be AMD
        os = "unknown"
        environment = "unknown"
        return "$architecture$subarchitecture-$vendor-$os-$environment"
    elseif target.backend == :khronos
        return Int===Int64 ? "spir64-unknown-unknown" : "spirv-unknown-unknown"
    end
end

llvm_library(::SPIRVCompilerTarget) = toolchain_library()

# only libLLVMGPU has the SPIR-V target, and the `spir` triples that the Khronos translator
# takes don't have a target machine at all.
function llvm_machine(target::SPIRVCompilerTarget)
    (is_llvmgpu() && target.backend === :llvm) || return nothing
    if target.version !== nothing && !(v"1.0" <= target.version <= v"1.6")
        error("Unsupported SPIR-V version $(target.version) for the SPIR-V back-end")
    end
    triple = llvm_triple(target)
    t = LLVM.Target(; triple)
    # target machines take the enabled extensions from a command-line option
    extensions = spirv_extensions(target)
    option = spirv_extensions_option(extensions)
    with_llvmgpu_lock() do
        try
            LLVM.clopts(option)
        catch err
            err isa LLVM.LLVMException || rethrow()
            error("Invalid SPIR-V extensions $(repr(extensions)): $(err.info)")
        end
        LLVM.TargetMachine(t, triple)
    end
end

function backend_llvm_version(target::SPIRVCompilerTarget)
    target.backend === :khronos && return nothing
    # (without the back-end, `mcgen` reports a clearer error)
    if TOOLCHAIN === :julia &&
       isavailable(SPIRV_LLVM_Backend_jll) && Base.invokelatest(SPIRV_LLVM_Backend_jll.is_available)
        return llvm_version(ExternalBackend(SPIRV_LLVM_Backend_jll.libspirv, "SPIRV"))
    end
    return @invoke backend_llvm_version(target::AbstractCompilerTarget)
end

function runtime_cstring_type(job::CompilerJob{SPIRVCompilerTarget})
    LLVM.DataLayout(llvm_datalayout(job.config.target)) do dl
        Core.LLVMPtr{Cchar, dl.globals_addrspace}
    end
end

# atomics and fences can be restricted to the memory their synchronization scope names, which
# `lower_atomics!` passes to SPIR-V in their MemorySemantics
syncscope_memory(@nospecialize(target::SPIRVCompilerTarget)) = true

# OpenCL requires `fma` to be supported, and correctly rounded, so `fma` should use it rather
# than Julia's Float64-based `fma_emulated` fallback (which fails without Float64 support).
have_fma(@nospecialize(target::SPIRVCompilerTarget), T::Type) = true

# the SPIR-V extensions that the atomic instructions the target supports need
function spirv_atomic_extensions(atomics::SPIRVAtomics)
    extensions = String[]
    f16 = atomics.fadd_f16_global || atomics.fadd_f16_local
    if f16 || atomics.fadd_f32_global || atomics.fadd_f32_local ||
       atomics.fadd_f64_global || atomics.fadd_f64_local
        push!(extensions, "SPV_EXT_shader_atomic_float_add")
    end
    # (the half-precision extension extends the first one)
    f16 && push!(extensions, "SPV_EXT_shader_atomic_float16_add")
    return extensions
end

# Whether the `--spirv-ext` specifier `spec` enables (`true`) or disables (`false`) the
# extension `ext`, or `nothing` if it doesn't mention it. The last entry that does decides.
function spirv_extension_enabled(spec::AbstractString, ext::AbstractString)
    enabled = nothing
    for entry in filter(!isempty, strip.(split(spec, ',')))
        if entry[1] in ('+', '-') && (entry[2:end] == ext || entry[2:end] == "all")
            enabled = entry[1] == '+'
        end
    end
    return enabled
end

# The `--spirv-ext` specifier to compile with: the target's, with the extensions its atomics
# need enabled. The back-ends only declare the extensions that the module uses.
function spirv_extensions(target::SPIRVCompilerTarget)
    spec = target.extensions
    for ext in spirv_atomic_extensions(target.atomics)
        enabled = spirv_extension_enabled(spec, ext)
        if enabled === false
            error("The SPIR-V extension $ext, which the atomics of the target need, is disabled by its extensions $(repr(spec))")
        end
        enabled === true && continue
        spec = isempty(spec) ? "+$ext" : "$spec,+$ext"
    end
    return spec
end

# the `--spirv-ext` option that enables exactly `extensions`. it wants a sign before every
# name but `all`, which SPIRV_LLVM_Backend_jll doesn't require. extensions that the option
# disables stay disabled for the rest of the process, so reject those.
function spirv_extensions_option(extensions::String)
    names = map(filter!(!isempty, strip.(split(extensions, ',')))) do extension
        startswith(extension, '-') &&
            error("Cannot disable SPIR-V extensions ($extension) with the llvmgpu toolchain")
        name = lstrip(extension, '+')
        name == "all" ? name : "+" * name
    end
    return "--spirv-ext=" * join(names, ',')
end

# without an `i128` entry, LLVM aligns i128 like i64, while Julia aligns `Int128` to 16 bytes
# since 1.12. spell out the host's alignment, so that offsets the middle end computes (array
# strides, fields after an `Int128`) match the host's layout of the data.
llvm_datalayout(::SPIRVCompilerTarget) =
    "e-" * (Int===Int64 ? "" : "p:32:32-") *
    "i64:64-i128:$(8 * Base.datatype_alignment(Int128))-" *
    "v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"


## job

# the `__spirv_*` builtins of SPIR-V instructions, e.g. the ones `lower_atomics!` selects,
# which the back-ends translate (plain or Itanium-mangled)
isintrinsic(@nospecialize(job::CompilerJob{SPIRVCompilerTarget}), fn::String) =
    occursin(r"^(_Z\d+)?__spirv_", fn)

# lookup bitmaps are integers of the table's bit size (e.g. i24), which the Khronos
# translator does not support
optimization_options(@nospecialize(target::SPIRVCompilerTarget)) = (; switch_to_lookup=false)

# CrossWorkgroup.
param_spill_address_space(@nospecialize(job::CompilerJob{SPIRVCompilerTarget})) = 1

# with generic references, a spilled argument can be passed by reference to a function that
# isn't inlined, rather than copied to the stack first. a `Ptr` (address space 0) is a
# Function (private) pointer, which a global pointer can't be cast to, and without generic
# references so are Julia's references.
param_spill_generic_casts(@nospecialize(job::CompilerJob{SPIRVCompilerTarget}), as::Int) =
    generic_references(job) && as in julia_reference_addrspaces


## generic pointers
#
# Address space 0 is the Function storage class, i.e., private memory. Julia passes aggregates
# by reference to functions that aren't inlined, and such a reference can point to the stack,
# a kernel argument, or global memory. With
# `supports_generic_pointers`, Julia's references are therefore lowered to the Generic storage
# class (address space 4), as Clang does for OpenCL C 2.0 and SYCL, while allocas, `sret`
# slots and `byval` arguments stay in private memory, and are cast to Generic where they are
# used as a reference. `InferAddressSpaces` then resolves accesses through pointers whose
# origin is known within a function, so that mostly pointers that cross a call, or memory,
# remain generic. A `Ptr` stays a private pointer, as before.

# whether Julia's references are generic pointers
generic_references(@nospecialize(job::CompilerJob{SPIRVCompilerTarget})) =
    job.config.target.supports_generic_pointers && job.config.optimize &&
    !supports_typed_pointers(context())

julia_reference_addrspace(@nospecialize(job::CompilerJob{SPIRVCompilerTarget})) =
    generic_references(job) ? 4 : 0

# Where the generic pointer `val` can point: a set of `:stack` (the thread's own stack, see
# `is_thread_private`), `:private` (other memory in the Function storage class, e.g. through a
# `Ptr`), `:other` (another storage class) and `:unknown`. Pointers are followed through
# casts, GEPs, phis and selects, and an argument of a function that is only called directly
# through the operands its callers pass.
function pointer_origins(val::LLVM.Value)
    origins = Set{Symbol}()
    seen = Set{LLVM.Value}()
    worklist = LLVM.Value[val]
    while !isempty(worklist)
        val = pop!(worklist)
        val in seen && continue
        push!(seen, val)
        as = LLVM.addrspace(LLVM.value_type(val))
        if as == 0
            push!(origins, is_thread_private(val) ? :stack : :private)
        elseif as != 4
            push!(origins, :other)
        elseif val isa Union{LLVM.GetElementPtrInst,LLVM.BitCastInst,LLVM.AddrSpaceCastInst} ||
               (val isa LLVM.ConstantExpr &&
                LLVM.opcode(val) in (LLVM.API.LLVMGetElementPtr, LLVM.API.LLVMBitCast,
                                     LLVM.API.LLVMAddrSpaceCast))
            push!(worklist, LLVM.operands(val)[1])
        elseif val isa LLVM.PHIInst
            append!(worklist, first.(LLVM.incoming(val)))
        elseif val isa LLVM.SelectInst
            append!(worklist, LLVM.operands(val)[2:3])
        elseif val isa Union{LLVM.PointerNull,LLVM.UndefValue,LLVM.PoisonValue}
            continue
        elseif val isa LLVM.Argument
            f = LLVM.parent(val)
            i = findfirst(==(val), collect(f.parameters))
            callers = LLVM.Instruction[]
            known = LLVM.linkage(f) in (LLVM.API.LLVMInternalLinkage,
                                        LLVM.API.LLVMPrivateLinkage)
            for use in LLVM.uses(f)
                call = use.user
                if call isa LLVM.CallBase && LLVM.called_operand(call) == f
                    push!(callers, call)
                else
                    known = false
                end
            end
            if known
                append!(worklist, LLVM.Value[LLVM.arguments(call)[i] for call in callers])
            else
                push!(origins, :unknown)
            end
        else
            push!(origins, :unknown)
        end
    end
    return origins
end

# the conversions of pointers to private memory (e.g. of a reference to a `Ptr`) in `mod` of
# pointers that may not point there, which would be undefined
function check_generic_to_private_casts(@nospecialize(job::CompilerJob), mod::LLVM.Module)
    errors = IRError[]
    seen = Set{LLVM.Value}()
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        check_generic_to_private_casts!(errors, seen, inst, inst)
        for op in LLVM.operands(inst)
            check_generic_to_private_casts!(errors, seen, inst, op)
        end
    end
    for gv in mod.globals
        init = LLVM.initializer(gv)
        init === nothing || check_generic_to_private_casts!(errors, seen, gv, init)
    end
    return errors
end

# check `val`, an instruction or constant used by `user`, and the constants it contains
function check_generic_to_private_casts!(errors::Vector, seen::Set{LLVM.Value},
                                         user::LLVM.Value, val::LLVM.Value)
    val isa Union{LLVM.ConstantExpr,LLVM.ConstantAggregate,LLVM.AddrSpaceCastInst} || return
    val in seen && return
    push!(seen, val)
    if val isa Union{LLVM.ConstantExpr,LLVM.ConstantAggregate}
        for op in LLVM.operands(val)
            check_generic_to_private_casts!(errors, seen, user, op)
        end
    end
    val isa LLVM.ConstantAggregate && return
    LLVM.opcode(val) == LLVM.API.LLVMAddrSpaceCast || return
    # (LLVM folds a chain of constant casts, e.g. from global memory, to one cast)
    LLVM.addrspace(LLVM.value_type(val)) == 0 || return
    pointer_origins(LLVM.operands(val)[1]) ⊆ (:stack, :private) && return
    bt = user isa LLVM.Instruction ? backtrace(user) : StackTraces.StackTrace()
    push!(errors, ("conversion of a reference that may not point to private memory to a pointer to private memory (e.g. a `Ptr`)",
                   bt, string(user)))
    return
end

function finish_module!(job::CompilerJob{SPIRVCompilerTarget}, mod::LLVM.Module,
                        entry::LLVM.Function)
    # update calling convention
    for f in mod.functions
        # JuliaGPU/GPUCompiler.jl#97
        #f.callconv = LLVM.CallConv.SPIRFUNC
    end
    if job.config.kernel
        entry.callconv = LLVM.CallConv.SPIRKERNEL
    end

    # (fail early when the extensions conflict with the atomics)
    spirv_extensions(job.config.target)

    return entry
end

# whether the type `typ` is, or contains, a 128-bit integer
has_i128(@nospecialize(typ::LLVMType)) =
    typ == LLVM.IntType(128) ||
    (typ isa Union{LLVM.VectorType,LLVM.ArrayType} && has_i128(typ.element_type)) ||
    (typ isa LLVM.StructType && any(has_i128, LLVM.elements(typ)))

function validate_ir(job::CompilerJob{SPIRVCompilerTarget}, mod::LLVM.Module,
                     callers=IRCallers())
    errors = IRError[]

    # support for half and double depends on the target
    if !job.config.target.supports_fp16
        append!(errors, check_ir_values(mod, LLVM.HalfType(); callers))
    end
    if !job.config.target.supports_fp64
        append!(errors, check_ir_values(mod, LLVM.DoubleType(); callers))
    end
    bfloat16 = job.config.target.supports_bfloat16
    if !bfloat16
        append!(errors, check_ir_values(mod, LLVM.BFloatType(); callers))
    end

    # SPIR-V has no 128-bit integers without an arbitrary-precision integer extension, and
    # the Khronos translator crashes on them, even in an unused kernel argument
    # (the LLVM back-end only knows the ALTERA spelling, the Khronos translator both)
    if !any(ext -> spirv_extension_enabled(job.config.target.extensions, ext) === true,
            ("SPV_ALTERA_arbitrary_precision_integers",
             "SPV_INTEL_arbitrary_precision_integers"))
        append!(errors, check_ir_values(mod, val -> has_i128(val.value_type),
                                        "use of i128 value"; callers))
        for f in mod.functions
            ft = f.function_type
            byval = (get(f.parameter_attributes[i], :byval, nothing)
                     for i in 1:length(LLVM.parameters(ft)))
            if has_i128(LLVM.return_type(ft)) || any(has_i128, LLVM.parameters(ft)) ||
               any(attr -> attr !== nothing && has_i128(attr.value), byval)
                push!(errors, ("i128 argument or return value of $(LLVM.name(f))",
                               StackTraces.StackTrace(), nothing))
            end
        end
    end

    if generic_references(job)
        append!(errors, check_generic_to_private_casts(job, mod))
    end

    # atomics that `lower_atomics!` cannot lower, and `bfloat` operations that
    # `widen_bfloat16!` cannot widen
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        reason = if is_atomic_memop(inst)
            action = spirv_atomic_action(job, inst)
            action isa String ? action : nothing
        elseif inst isa LLVM.FenceInst && spirv_syncscope(inst.syncscope.name) === nothing
            "fence with synchronization scope $(repr(inst.syncscope.name))"
        elseif bfloat16
            action = spirv_bfloat16_action(job, inst)
            action isa String ? action : nothing
        else
            nothing
        end
        reason === nothing && continue
        push!(errors, (reason, backtrace(inst), string(inst)))
        record_callers!(callers, errors[end], inst)
    end

    return errors
end

function finish_ir!(job::CompilerJob{SPIRVCompilerTarget}, mod::LLVM.Module,
                    entry::LLVM.Function)
    # SPIR-V has no `trap` and no mechanism to abort a compute kernel (OpKill is fragment-only),
    # so strip the device-side `trap` and lower `unreachable` to a clean `ret`. running this here
    # (post-`optimize!`) is the correct spot: the trap has finished serving as the optimizer
    # guard (see `emit_exception!`), and turning `unreachable` into `ret` also avoids emitting
    # OpUnreachable (UB if reached), which PoCL and friends handle poorly.
    lower_unreachable_control_flow!(job, mod)

    # a module-scope SPIR-V variable cannot live in the address space of the pointers that
    # refer to Julia's boxed constants (the Function storage class)
    if LLVM.version() >= v"17"
        demote_boxed_constants!(job, mod)
    else
        fold_dead_box_references!(job, mod)
    end

    # resolve the generic pointers that optimization (e.g. inlining) made resolvable,
    # before selecting instructions for the memory they access
    if generic_references(job)
        infer_address_spaces!(mod, 4)

        # `validate_ir` rejects invalid conversions to private memory, but validation can be
        # disabled, while they would be miscompiled
        if !job.config.validate
            errors = check_generic_to_private_casts(job, mod)
            isempty(errors) || throw(InvalidIRError(job, errors))
        end
    end

    # SPIR-V cannot express atomic loads and stores of pointers, which is what Julia's
    # `unordered` heap-reference accesses are (see `demote_unordered_atomics!`)
    demote_unordered_atomics!(mod)

    # the SPIR-V back-ends mishandle atomics, so select the instructions for them here
    lower_atomics!(job, mod)

    # the SPIR-V back-ends lower the floating-point `minnum` and `minimumnum` intrinsics to
    # OpenCL's `fmin`/`fmax`, which don't order signed zeros
    lower_minimum_maximum!(mod)

    # SPIR-V can't carry the `contract` flag, so fuse what it allows on devices with an FMA
    if job.config.target.fma
        contract_muladd!(mod)
    end

    # IGC drops fields when legalizing aggregates built by nested `insertvalue`s
    if job.config.target.driver === :intel
        flatten_nested_insertvalue!(mod)
    end

    # convert the kernel state argument to a byval reference
    if job.config.kernel
        state = kernel_state_type(job)
        if state !== Nothing
            new_entry = kernel_state_to_reference!(job, mod, entry)

            # only if there was a kernel state parameter to convert, which optimization adds
            # (so not when emitting unoptimized IR)
            if new_entry != entry
                entry = new_entry
                T_state = convert(LLVMType, state)
                push!(entry.parameter_attributes[1], TypeAttribute(:byval, T_state))
            end
        end
    end

    # HACK: Intel's compute runtime doesn't properly support SPIR-V's byval attribute.
    #       they do support struct byval, for OpenCL, so wrap byval parameters in a struct.
    if job.config.kernel
        entry = wrap_byval(job, mod, entry)
    end

    # SPIR-V does not support i128, convert alloca arrays to vector types
    convert_i128_allocas!(mod)

    # add module metadata
    ## OpenCL 2.0
    push!(get!(mod.metadata, "opencl.ocl.version").operands,
          MDNode([ConstantInt(Int32(2)),
                  ConstantInt(Int32(0))]))
    ## SPIR-V 1.5
    push!(get!(mod.metadata, "opencl.spirv.version").operands,
          MDNode([ConstantInt(Int32(1)),
                  ConstantInt(Int32(5))]))

    return entry
end

# mirrors `SPIRVCompileOptions` from libspirv.h
struct SPIRVCompileOptions
    is_64bit::Cint
    version_major::Cuint
    version_minor::Cuint
    extensions::Cstring
    opt_level::Cint
end

# mirrors `LLVMSPIRVTranslateOptions` from libllvm_spirv.h
struct LLVMSPIRVTranslateOptions
    max_version_major::Cuint
    max_version_minor::Cuint
    extensions::Cstring
    debug_info_version::Cint    # LLVMSPIRVDebugInfoVersion
end
const LLVMSPIRVDebugInfoOpenCL100 = Cint(1)

# translate bitcode to SPIR-V through libllvm_spirv. unlike the back-ends' `Compile`, the
# translator's entry point takes no diagnostic handler, so this doesn't use
# `external_compile`.
function translate(input::Vector{UInt8}, options::Ref{LLVMSPIRVTranslateOptions})
    backend = ExternalBackend(SPIRV_LLVM_Translator_jll.libllvm_spirv, "LLVMSPIRV")
    buffer = Ref{Ptr{Cvoid}}(C_NULL)
    message = Ref{Cstring}(C_NULL)
    translate = api(backend, "Translate")
    status = @gcsafe_ccall $translate(input::Ptr{UInt8}, length(input)::Csize_t,
                                      options::Ptr{Cvoid}, buffer::Ptr{Ptr{Cvoid}},
                                      message::Ptr{Cstring})::Cint
    external_result(backend, status, "Failed to translate LLVM code to SPIR-V",
                    message[], String[], input)
    return take_buffer(backend, buffer[])
end

@unlocked function mcgen(job::CompilerJob{SPIRVCompilerTarget}, mod::LLVM.Module,
                         format=LLVM.CodeGenFileType.Assembly)
    target = job.config.target

    # (after the last InstCombine, which would narrow the widened operations)
    widen_bfloat16!(job, mod)

    # (after the last InstCombine too, which can form overflow intrinsics)
    lower_mul_with_overflow!(mod)

    # The SPIRV Tools don't handle Julia's debug info, rejecting DW_LANG_Julia...
    strip_debuginfo!(mod)

    # scrub the process-global codegen counters of Julia 1.13 and earlier from symbol names,
    # so that they do not differ between sessions (e.g., for PoCL's on-disk kernel cache)
    normalize_julia_symbol_names!(mod)

    # translate to SPIR-V
    input = bitcode(mod)
    spirv = if is_llvmgpu(mod.library) && target.backend === :llvm
        llvmgpu_emit(job, mod, LLVM.CodeGenFileType.Object)
    elseif target.backend === :llvm
        # compile in-process through libspirv. the back-end derives the triple from the
        # options; unlike `llc`, it rejects unknown extensions instead of ignoring them.
        backend = ExternalBackend(SPIRV_LLVM_Backend_jll.libspirv, "SPIRV")
        version = something(target.version, v"0.0")
        extensions = spirv_extensions(target)
        GC.@preserve extensions begin
            options = Ref(SPIRVCompileOptions(Int === Int64, version.major, version.minor,
                                              Base.unsafe_convert(Cstring, extensions),
                                              #=opt_level=# 2))
            external_compile(backend, input, options,
                             "Failed to compile to SPIR-V with the SPIR-V back-end")
        end
    elseif target.backend === :khronos
        # translate in-process through libllvm_spirv. like `llvm-spirv`, the translator
        # takes the triple from the module and rejects unknown extensions.
        version = something(target.version, v"0.0")
        extensions = spirv_extensions(target)
        GC.@preserve extensions begin
            options = Ref(LLVMSPIRVTranslateOptions(version.major, version.minor,
                                                    Base.unsafe_convert(Cstring, extensions),
                                                    LLVMSPIRVDebugInfoOpenCL100))
            translate(input, options)
        end
    else
        error("Unsupported SPIR-V back-end $(repr(target.backend)); expected :llvm or :khronos.")
    end

    dump_files(output) = join(dump_failure(".bc" => input, ".spv" => output), " and ")

    if target.validate
        message = spirv_validate(spirv)
        if message !== nothing
            error("""Failed to validate generated SPIR-V: $message
                     If you think this is a bug, please file an issue and attach $(dump_files(spirv)).""")
        end
    end

    if target.optimize
        optimized = spirv_optimize(spirv)
        if optimized === nothing
            error("""Failed to optimize generated SPIR-V.
                     If you think this is a bug, please file an issue and attach $(dump_files(spirv)).""")
        end
        spirv = optimized
    end

    return format == LLVM.CodeGenFileType.Object ? spirv : spirv_disassemble(spirv)
end

source_code(target::SPIRVCompilerTarget) = "spirv"


## SPIR-V tools

# validation, optimization and disassembly call into libSPIRV-Tools, configured like the
# `spirv-val`, `spirv-opt -O --skip-validation` and `spirv-dis` tools. spawning those for
# every compilation is slow, and on Julia 1.10 on macOS can hang (libuv/libuv#3893).

# mirrors the C API in libspirv.h
struct spv_binary_t
    code::Ptr{UInt32}
    wordCount::Csize_t
end
struct spv_text_t
    str::Ptr{UInt8}
    length::Csize_t
end
struct spv_position_t
    line::Csize_t
    column::Csize_t
    index::Csize_t
end
struct spv_diagnostic_t
    position::spv_position_t
    error::Cstring
    isTextSource::Bool
end
const SPV_SUCCESS = Cint(0)
const SPV_ENV_UNIVERSAL_1_6 = Cint(24)    # the default target environment of the tools
const SPV_BINARY_TO_TEXT_OPTION_INDENT = UInt32(1) << 3
const SPV_BINARY_TO_TEXT_OPTION_FRIENDLY_NAMES = UInt32(1) << 6

spirv_words(spirv::Vector{UInt8}) = reinterpret(UInt32, spirv)

# `dlopen` returns the handle of an already-loaded library, so these are only lookups
spirv_tools(name::Symbol) = Libdl.dlsym(Libdl.dlopen(SPIRV_Tools_jll.libSPIRV_Tools), name)
spirv_tools_opt(name::Symbol) = Libdl.dlsym(Libdl.dlopen(SPIRV_Tools_jll.libSPIRV_Tools_opt), name)

function diagnostic_message(diagnostic::Ptr{spv_diagnostic_t}, status::Cint)
    diagnostic == C_NULL && return "error $status"
    message = unsafe_load(diagnostic).error
    return message == C_NULL ? "error $status" : unsafe_string(message)
end

# returns `nothing` if the module is valid, or else the validator's message
function spirv_validate(spirv::Vector{UInt8})
    words = spirv_words(spirv)
    context = @ccall $(spirv_tools(:spvContextCreate))(SPV_ENV_UNIVERSAL_1_6::Cint)::Ptr{Cvoid}
    options = @ccall $(spirv_tools(:spvValidatorOptionsCreate))()::Ptr{Cvoid}
    diagnostic = Ref{Ptr{spv_diagnostic_t}}(C_NULL)
    try
        binary = Ref(spv_binary_t(pointer(words), length(words)))
        status = GC.@preserve spirv @ccall $(spirv_tools(:spvValidateWithOptions))(
            context::Ptr{Cvoid}, options::Ptr{Cvoid}, binary::Ptr{spv_binary_t},
            diagnostic::Ptr{Ptr{spv_diagnostic_t}})::Cint
        return status == SPV_SUCCESS ? nothing : diagnostic_message(diagnostic[], status)
    finally
        @ccall $(spirv_tools(:spvDiagnosticDestroy))(diagnostic[]::Ptr{spv_diagnostic_t})::Cvoid
        @ccall $(spirv_tools(:spvValidatorOptionsDestroy))(options::Ptr{Cvoid})::Cvoid
        @ccall $(spirv_tools(:spvContextDestroy))(context::Ptr{Cvoid})::Cvoid
    end
end

# returns the optimized module, or `nothing` if the optimizer failed
function spirv_optimize(spirv::Vector{UInt8})
    words = spirv_words(spirv)
    optimizer = @ccall $(spirv_tools_opt(:spvOptimizerCreate))(SPV_ENV_UNIVERSAL_1_6::Cint)::Ptr{Cvoid}
    @ccall $(spirv_tools_opt(:spvOptimizerRegisterPerformancePasses))(optimizer::Ptr{Cvoid})::Cvoid
    options = @ccall $(spirv_tools(:spvOptimizerOptionsCreate))()::Ptr{Cvoid}
    @ccall $(spirv_tools(:spvOptimizerOptionsSetRunValidator))(options::Ptr{Cvoid}, false::Bool)::Cvoid
    binary = Ref{Ptr{spv_binary_t}}(C_NULL)
    try
        status = GC.@preserve spirv @ccall $(spirv_tools_opt(:spvOptimizerRun))(
            optimizer::Ptr{Cvoid}, words::Ptr{UInt32}, length(words)::Csize_t,
            binary::Ptr{Ptr{spv_binary_t}}, options::Ptr{Cvoid})::Cint
        status == SPV_SUCCESS || return nothing
        result = unsafe_load(binary[])
        return copy(reinterpret(UInt8, unsafe_wrap(Array, result.code, result.wordCount)))
    finally
        @ccall $(spirv_tools(:spvBinaryDestroy))(binary[]::Ptr{spv_binary_t})::Cvoid
        @ccall $(spirv_tools(:spvOptimizerOptionsDestroy))(options::Ptr{Cvoid})::Cvoid
        @ccall $(spirv_tools_opt(:spvOptimizerDestroy))(optimizer::Ptr{Cvoid})::Cvoid
    end
end

function spirv_disassemble(spirv::Vector{UInt8})
    words = spirv_words(spirv)
    context = @ccall $(spirv_tools(:spvContextCreate))(SPV_ENV_UNIVERSAL_1_6::Cint)::Ptr{Cvoid}
    text = Ref{Ptr{spv_text_t}}(C_NULL)
    diagnostic = Ref{Ptr{spv_diagnostic_t}}(C_NULL)
    try
        options = SPV_BINARY_TO_TEXT_OPTION_INDENT | SPV_BINARY_TO_TEXT_OPTION_FRIENDLY_NAMES
        status = GC.@preserve spirv @ccall $(spirv_tools(:spvBinaryToText))(
            context::Ptr{Cvoid}, words::Ptr{UInt32}, length(words)::Csize_t, options::UInt32,
            text::Ptr{Ptr{spv_text_t}}, diagnostic::Ptr{Ptr{spv_diagnostic_t}})::Cint
        if status != SPV_SUCCESS
            error("Failed to disassemble SPIR-V: $(diagnostic_message(diagnostic[], status))")
        end
        result = unsafe_load(text[])
        return unsafe_string(result.str, result.length)
    finally
        @ccall $(spirv_tools(:spvTextDestroy))(text[]::Ptr{spv_text_t})::Cvoid
        @ccall $(spirv_tools(:spvDiagnosticDestroy))(diagnostic[]::Ptr{spv_diagnostic_t})::Cvoid
        @ccall $(spirv_tools(:spvContextDestroy))(context::Ptr{Cvoid})::Cvoid
    end
end


## contraction

# SPIR-V can only carry LLVM's `contract` fast-math flag with SPV_KHR_float_controls2, which
# few drivers support. Without it, the back-ends drop the flag, and mark every kernel
# `ContractionOff`, so a multiplication and addition that may be contracted (e.g., Julia's
# `muladd`, and the multiplications in a `@simd` reduction) are never fused into an FMA by the
# driver. Other targets fuse them when selecting instructions; on a device with an FMA, fuse
# them here instead, by rewriting them into `llvm.fmuladd`, which the back-ends translate to
# OpenCL's `fma`. (OpenCL's `fma` is correctly rounded, which a device without an FMA has to
# emulate, so this is only worth it on a device with one.)
#
# Like LLVM's instruction selection, this fuses an `fadd` or `fsub` with an `fmul` that both
# allow contraction, if that `fmul` has no other use, unless the `fadd` or `fsub` may be
# reassociated:
#
# - `fadd (fmul a, b), c` and `fadd c, (fmul a, b)` become `fmuladd(a, b, c)`;
# - `fsub (fmul a, b), c` becomes `fmuladd(a, b, -c)`;
# - `fsub c, (fmul a, b)` becomes `fmuladd(-a, b, c)`.
#
# The `llvm.fmuladd` call takes the fast-math flags that both instructions have.
function contract_muladd!(mod::LLVM.Module)
    changed = false
    @tracepoint "contract muladd" begin

    is_contractable(val) = val isa LLVM.Instruction && val.fast_math.contract
    is_fusable_fmul(val) = val isa LLVM.Instruction &&
        LLVM.opcode(val) == LLVM.API.LLVMFMul && is_contractable(val) && length(collect(val.uses)) == 1
    function is_float(typ)
        eltyp = typ isa LLVM.VectorType ? typ.element_type : typ
        return eltyp isa Union{LLVM.HalfType, LLVM.FloatType, LLVM.DoubleType}
    end

    for f in mod.functions, bb in f.blocks
        for inst in collect(bb.instructions)
            op = LLVM.opcode(inst)
            op == LLVM.API.LLVMFAdd || op == LLVM.API.LLVMFSub || continue
            is_contractable(inst) && is_float(inst.value_type) || continue
            # an addition that may be reassociated is left to the driver: the back-ends
            # translate `reassoc` to `FPFastMathMode Fast`, which also allows the driver to
            # contract it, and in a reduction (e.g. a `@simd` loop) the driver can only
            # vectorize it unfused, as the `fma` can't carry the flag
            inst.fast_math.reassoc && continue
            lhs, rhs = inst.operands
            # which operand is the multiplication, and whether the result negates its
            # addend (`mul - c`) or the product (`c - mul`)
            mul, addend, negate = if is_fusable_fmul(lhs)
                lhs, rhs, op == LLVM.API.LLVMFSub ? :addend : :none
            elseif is_fusable_fmul(rhs)
                rhs, lhs, op == LLVM.API.LLVMFSub ? :product : :none
            else
                continue
            end

            typ = inst.value_type
            fmuladd = LLVM.Function(mod, LLVM.Intrinsic("llvm.fmuladd"), LLVMType[typ])
            flags = NamedTuple(inst.fast_math)
            mul_flags = NamedTuple(mul.fast_math)
            common = NamedTuple{keys(flags)}(map(&, values(flags), values(mul_flags)))
            @dispose builder=IRBuilder() begin
                position!(builder, LLVM.before(inst))
                builder.debug_location = inst.debug_location
                a, b = mul.operands
                if negate === :addend
                    addend = fneg!(builder, addend)
                elseif negate === :product
                    a = fneg!(builder, a)
                end
                call = call!(builder, fmuladd.function_type, fmuladd, LLVM.Value[a, b, addend])
                call.fast_math = common
                replace_uses!(inst, call)
            end
            erase!(inst)
            erase!(mul)
            changed = true
        end
    end

    end
    return changed
end


## atomics

# lowering of LLVM atomics
#
# Both SPIR-V back-ends mishandle plain LLVM atomics and fences: the LLVM back-end caches the
# IDs of synchronization scopes across contexts, so later compilations get wrong scopes; both
# emit fences that order no memory, and ordered atomics that only order the memory their
# pointer points to; and the Khronos translator exits the process on operations it doesn't
# support. So `lower_atomics!` does what `AtomicExpand` and instruction selection do on other
# targets, and turns every atomic operation and fence into a call to the `__spirv_*` builtin
# for its SPIR-V instruction, with constant Scope and MemorySemantics operands, which both
# back-ends translate as they are:
#
# - atomics on the thread's own memory become plain accesses (`demote_private_atomic!`);
# - operations SPIR-V cannot express are rewritten in terms of ones it can (see
#   `spirv_atomic_action`): floating-point and pointer loads, stores and exchanges, and pointer
#   compare-exchanges, are cast to integers, 8- and 16-bit operations become masked operations
#   on the containing 32-bit word, and read-modify-write operations without an instruction
#   the target supports become compare-exchange loops (using LLVM.jl's copies of
#   `AtomicExpand`'s expansions);
# - the remaining operations and fences are selected to `__spirv_*` calls (`select_atomic!`).
#
# `validate_ir` rejects the atomics that cannot be lowered, which `lower_atomics!` leaves
# alone.

# SPIR-V Scope operands
const SPIRV_SCOPE_CROSS_DEVICE = 0
const SPIRV_SCOPE_DEVICE = 1
const SPIRV_SCOPE_WORKGROUP = 2
const SPIRV_SCOPE_SUBGROUP = 3
const SPIRV_SCOPE_INVOCATION = 4

# MemorySemantics bits naming the memory an operation orders
const SPIRV_SUBGROUP_MEMORY = 0x80
const SPIRV_WORKGROUP_MEMORY = 0x100
const SPIRV_CROSS_WORKGROUP_MEMORY = 0x200
const SPIRV_IMAGE_MEMORY = 0x800

# The SPIR-V Scope of a synchronization scope, spelled like for `llvm_syncscope`, and the
# MemorySemantics bits for the memory it names (see `split_syncscope`; `nothing` for all
# memory). The system scope, LLVM's default, is the cross-device one. Returns `nothing` for
# other scopes, and for imageblock memory, which SPIR-V doesn't have, which `validate_ir`
# rejects rather than guessing what they mean.
function spirv_syncscope(name::String)
    parts = split_syncscope(name)
    parts === nothing && return nothing
    base, memory = parts
    scope = if base == "singlethread"
        SPIRV_SCOPE_INVOCATION
    elseif base == "subgroup"
        SPIRV_SCOPE_SUBGROUP
    elseif base == "workgroup"
        SPIRV_SCOPE_WORKGROUP
    elseif base == "device"
        SPIRV_SCOPE_DEVICE
    elseif base == "system" || base == ""
        SPIRV_SCOPE_CROSS_DEVICE
    else
        return nothing
    end
    if memory !== nothing
        memory & 0b1000 == 0 || return nothing
        memory = (memory & 0b001 == 0 ? 0 : SPIRV_CROSS_WORKGROUP_MEMORY) |
                 (memory & 0b010 == 0 ? 0 : SPIRV_WORKGROUP_MEMORY) |
                 (memory & 0b100 == 0 ? 0 : SPIRV_IMAGE_MEMORY)
    end
    return (; scope, memory)
end

# read-modify-write operations SPIR-V has instructions for, and the names of their builtins.
# floating-point addition needs an extension the device may not support (see `SPIRVAtomics`),
# and subtraction is the addition of the negated value.
const SPIRV_ATOMICRMW_OPS = let Op = LLVM.AtomicRMWBinOp
    Dict(Op.Xchg => "Exchange", Op.Add => "IAdd", Op.Sub => "ISub", Op.And => "And",
         Op.Or => "Or", Op.Xor => "Xor", Op.Max => "SMax", Op.Min => "SMin",
         Op.UMax => "UMax", Op.UMin => "UMin", Op.FAdd => "FAddEXT", Op.FSub => "FAddEXT")
end

# read-modify-write operations we expand to compare-exchange loops, which `expand_to_cmpxchg!`
# computes like LLVM does (operations the LLVM in use doesn't support can't occur in the IR).
# that includes floating-point min/max, see `SPIRVAtomics`.
const SPIRV_EXPANDABLE_ATOMICRMW_OPS = let Op = LLVM.AtomicRMWBinOp
    (Op.Nand, Op.FMax, Op.FMin, Op.UIncWrap, Op.UDecWrap, Op.USubCond, Op.USubSat,
     Op.FMaximum, Op.FMinimum, Op.FMaximumNum, Op.FMinimumNum)
end

# can the target atomically add floating-point numbers of type `T` in address space `as`?
# (generic pointers can point to global and local memory)
function spirv_fadd_supported(atomics::SPIRVAtomics, T::LLVMType, as::Integer)
    global_, local_ = if T isa LLVM.HalfType
        atomics.fadd_f16_global, atomics.fadd_f16_local
    elseif T isa LLVM.FloatType
        atomics.fadd_f32_global, atomics.fadd_f32_local
    elseif T isa LLVM.DoubleType
        atomics.fadd_f64_global, atomics.fadd_f64_local
    else
        false, false
    end
    return as == 1 ? global_ : as == 3 ? local_ : global_ && local_
end

# How to lower `inst`, an atomic memory operation, for the job's target. Like the rule tables
# of LLVM's legalizers, the rules are tried in order and the first that applies decides. Returns
# the action, or the reason why the operation cannot be lowered (which `validate_ir` reports):
#
# - `:demote`: an atomic on the thread's own memory, which becomes plain accesses;
# - `:cast`: a floating-point or pointer load, store or exchange, or a pointer
#   compare-exchange, which becomes an integer one (like `AtomicExpand` does for most
#   targets), so that only the integer forms of these instructions are used;
# - `:cmpxchg_loop`: a read-modify-write operation without a SPIR-V instruction the target
#   supports, which becomes a compare-exchange loop (`AtomicExpand`'s `insertRMWCmpXchgLoop`);
# - `:partword`: an 8- or 16-bit operation (other than a native half-precision addition),
#   which becomes a masked operation on the containing 32-bit word (`AtomicExpand`'s
#   `expandPartwordAtomicRMW` and `expandPartwordCmpXchg`, see `spirv_partword_storage`);
# - `:select`: an operation SPIR-V can express, which becomes a `__spirv_Atomic*` call.
#
# Casts and loops need integer atomics of the same size, so 64-bit integer atomics for 64-bit
# values.
function spirv_atomic_action(@nospecialize(job::CompilerJob{SPIRVCompilerTarget}),
                             inst::LLVM.Instruction)
    atomics = job.config.target.atomics
    op = inst isa LLVM.AtomicRMWInst ? inst.binop : nothing
    if op !== nothing && !haskey(SPIRV_ATOMICRMW_OPS, op) &&
       !(op in SPIRV_EXPANDABLE_ATOMICRMW_OPS)
        return "atomicrmw $(LLVM.irname(op)) operation"
    end

    is_thread_private(inst.pointer_operand) && return :demote
    # a generic atomic operation on private memory is undefined, so demote one known to point
    # to the thread's stack, and reject one that may point to private memory
    generic = generic_references(job) && inst.pointer_operand.value_type.addrspace == 4
    origins = generic ? pointer_origins(inst.pointer_operand) : nothing
    generic && origins ⊆ (:stack,) && return :demote

    # (SPIR-V only has volatile atomics with the Vulkan memory model)
    inst.volatile && return "volatile atomic operation"

    as = inst.pointer_operand.value_type.addrspace
    if !(as in (1, 3, 4))
        return "atomic operation in address space $as (SPIR-V only supports atomics on global, local and generic memory)"
    end
    if generic && !isdisjoint(origins, (:stack, :private))
        return "atomic operation on a reference that may point to private memory"
    end

    if spirv_syncscope(inst.syncscope.name) === nothing
        return "atomic operation with synchronization scope $(repr(inst.syncscope.name))"
    end

    T = atomic_value_type(inst)
    bits = atomic_bits(inst)
    if bits === nothing || !(bits in (8, 16, 32, 64))
        return "atomic operation on a $(string(T)) value"
    end

    if inst.alignment < bits ÷ 8
        return "misaligned atomic operation"
    end

    Op = LLVM.AtomicRMWBinOp
    action = if inst isa LLVM.AtomicCmpXchgInst
        T isa LLVM.PointerType ? :cast : :select
    elseif op === nothing || op == Op.Xchg
        T isa LLVM.IntegerType ? :select : :cast
    elseif op == Op.FAdd || op == Op.FSub
        spirv_fadd_supported(atomics, T, as) ? :select : :cmpxchg_loop
    elseif haskey(SPIRV_ATOMICRMW_OPS, op)
        :select
    else
        :cmpxchg_loop
    end

    native = action === :select && T isa LLVM.FloatingPointType
    if bits < 32 && !native
        storage = spirv_partword_storage(inst.pointer_operand)
        storage isa String && return storage
        # (floating-point loads, stores and exchanges are cast to integers first)
        return action === :cast ? :cast : :partword
    end
    if bits == 64 && !native && !atomics.int64
        return "64-bit atomic operation (the target does not support 64-bit integer atomics)"
    end

    return action
end

# An 8- or 16-bit atomic operation is performed on the aligned 32-bit word containing the
# value, which must be accessible. Returns the variables the operation may access, which need
# padding for that (see `pad_variable!`), or why the word may not be accessible.
#
# For global memory passed to the kernel, GPUCompiler requires the word to be accessible: the
# back-ends' allocators guarantee that by rounding buffer sizes up to 4 bytes, while buffers
# from elsewhere (e.g., imported or host memory) and raw pointers are the caller's
# responsibility. LLVM's partword lowering for AMDGPU and NVPTX makes the same assumption.
# Variables in the module are only known to be accessible when they are internal, and can be
# padded, so operations on other global or local memory variables (e.g., dynamically-sized
# local memory), or on local memory of unknown origin (e.g., a pointer argument), also through
# generic pointers, are rejected.
function spirv_partword_storage(ptr::LLVM.Value)
    variables = LLVM.GlobalVariable[]
    seen = Set{LLVM.Value}()
    worklist = LLVM.Value[ptr]
    while !isempty(worklist)
        val = pop!(worklist)
        val in seen && continue
        push!(seen, val)
        as = val.value_type.addrspace
        if val isa LLVM.GlobalVariable
            if val.linkage in (LLVM.Linkage.Internal, LLVM.Linkage.Private) &&
               val.initializer !== nothing
                push!(variables, val)
            else
                memory = as == 3 ? "local memory" : "a global variable"
                return "8- or 16-bit atomic operation on $memory of unknown size (SPIR-V performs it on the containing 32-bit word)"
            end
        elseif val isa Union{LLVM.GetElementPtrInst,LLVM.BitCastInst,LLVM.AddrSpaceCastInst} ||
               (val isa LLVM.ConstantExpr &&
                val.opcode in (LLVM.Opcode.GetElementPtr, LLVM.Opcode.BitCast,
                               LLVM.Opcode.AddrSpaceCast))
            push!(worklist, val.operands[1])
        elseif val isa LLVM.PHIInst
            append!(worklist, first.(val.incoming))
        elseif val isa LLVM.SelectInst
            push!(worklist, val.operands[2], val.operands[3])
        elseif as == 1
            # (global memory passed to the kernel is accessible by contract)
            continue
        else
            return "8- or 16-bit atomic operation on local or generic memory of unknown origin (SPIR-V performs it on the containing 32-bit word, which must be accessible)"
        end
    end
    return variables
end

# The SPIR-V Scope of an atomic operation or fence (see `spirv_syncscope`). Invocation is not
# a valid scope for atomic operations in the OpenCL environment, so those that are not on the
# thread's own memory (which are demoted) use the narrowest one that always is.
function spirv_scope(inst::LLVM.Instruction)
    scope = spirv_syncscope(inst.syncscope.name).scope
    if scope == SPIRV_SCOPE_INVOCATION && !(inst isa LLVM.FenceInst)
        return SPIRV_SCOPE_WORKGROUP
    end
    return scope
end

# The SPIR-V MemorySemantics of an atomic operation or fence with the given ordering. LLVM's
# orderings order all memory, so unless the synchronization scope names the memory (see
# `spirv_syncscope`), they order subgroup, workgroup and cross-workgroup memory, whatever
# the pointer's address space, like DPC++ does for every atomic, also relaxed ones. Fences
# also order image memory, like the Khronos translator's do.
function spirv_semantics(inst::LLVM.Instruction, order::LLVM.AtomicOrdering.T)
    memory = something(spirv_syncscope(inst.syncscope.name).memory,
                       SPIRV_SUBGROUP_MEMORY | SPIRV_WORKGROUP_MEMORY |
                       SPIRV_CROSS_WORKGROUP_MEMORY |
                       (inst isa LLVM.FenceInst ? SPIRV_IMAGE_MEMORY : 0))
    ordering = order == LLVM.AtomicOrdering.Acquire ? 0x2 :
               order == LLVM.AtomicOrdering.Release ? 0x4 :
               order == LLVM.AtomicOrdering.AcquireRelease ? 0x8 :
               order == LLVM.AtomicOrdering.SequentiallyConsistent ? 0x10 : 0x0
    return ordering | memory
end

# Itanium-mangled names of the types of `__spirv_*` builtin parameters, like Clang mangles
# OpenCL C's (pointers to volatile values in an address space, scopes and semantics unsigned)
function spirv_mangle(T::LLVMType, elty::Union{Nothing,LLVMType}=nothing)
    if T isa LLVM.PointerType
        return "PU3AS$(T.addrspace)V" * spirv_mangle(elty)
    elseif T isa LLVM.IntegerType
        return T.width == 32 ? "i" : "l"
    elseif T isa LLVM.HalfType
        return "Dh"
    elseif T isa LLVM.FloatType
        return "f"
    else
        return "d"
    end
end

# Call the `__spirv_*` builtin `name`, which takes the operands `args`
function call_spirv_builtin!(builder::IRBuilder, mod::LLVM.Module, name::String,
                             T_ret::LLVMType, args::Vector{<:LLVM.Value}, mangled::String)
    fn = "_Z$(length(name))$(name)$(mangled)"
    ft = LLVM.FunctionType(T_ret, LLVMType[arg.value_type for arg in args])
    f = declare!(mod, fn, ft) do
        local f = LLVM.Function(mod, fn, ft)
        # (not `argmemonly` or `readonly`: they order other memory)
        for attr in (:mustprogress, :nounwind, :willreturn)
            push!(f.function_attributes, EnumAttribute(attr))
        end
        f
    end
    return call!(builder, ft, f, args)
end

# Replace an atomic operation or fence by the equivalent `__spirv_*` call.
function select_atomic!(mod::LLVM.Module, inst::LLVM.Instruction)
    T_i32 = LLVM.Int32Type()
    scope = ConstantInt(T_i32, spirv_scope(inst))
    semantics(order) = ConstantInt(T_i32, spirv_semantics(inst, order))

    @dispose builder=IRBuilder() begin
        position!(builder, LLVM.before(inst))
        builder.debug_location = inst.debug_location
        if inst isa LLVM.FenceInst
            call_spirv_builtin!(builder, mod, "__spirv_MemoryBarrier", LLVM.VoidType(),
                                [scope, semantics(inst.ordering)], "jj")
            erase!(inst)
            return
        end

        ptr = inst.pointer_operand
        T = atomic_value_type(inst)
        mangled = spirv_mangle(ptr.value_type, T) * "jj"
        new = if inst isa LLVM.LoadInst
            call_spirv_builtin!(builder, mod, "__spirv_AtomicLoad", T,
                                [ptr, scope, semantics(inst.ordering)], mangled)
        elseif inst isa LLVM.StoreInst
            call_spirv_builtin!(builder, mod, "__spirv_AtomicStore", LLVM.VoidType(),
                                [ptr, scope, semantics(inst.ordering), inst.value_operand],
                                mangled * spirv_mangle(T))
        elseif inst isa LLVM.AtomicRMWInst
            val = inst.value_operand
            if inst.binop == LLVM.AtomicRMWBinOp.FSub
                val = fneg!(builder, val)
            end
            name = "__spirv_Atomic$(SPIRV_ATOMICRMW_OPS[inst.binop])"
            call_spirv_builtin!(builder, mod, name, T,
                                [ptr, scope, semantics(inst.ordering), val],
                                mangled * spirv_mangle(T))
        else
            # SPIR-V requires the failure ordering to be no stronger than the success one,
            # which LLVM doesn't, so strengthen the latter (like `AtomicExpand` does for
            # targets with a single ordering). a weak compare-exchange may fail spuriously,
            # so a strong one is fine too. derive the success flag from the old value.
            cmp, desired = inst.compare_operand, inst.new_value_operand
            old = call_spirv_builtin!(builder, mod, "__spirv_AtomicCompareExchange", T,
                                      [ptr, scope, semantics(merged_ordering(inst)),
                                       semantics(inst.failure_ordering), desired, cmp],
                                      mangled * "j" * spirv_mangle(T)^2)
            success = icmp!(builder, LLVM.IntPredicate.EQ, old, cmp)
            res = insert_value!(builder, UndefValue(inst.value_type), old, 0)
            insert_value!(builder, res, success, 1)
        end
        isempty(inst.uses) || replace_uses!(inst, new)
    end
    erase!(inst)
    return
end

function lower_atomics!(@nospecialize(job::CompilerJob{SPIRVCompilerTarget}),
                        mod::LLVM.Module)
    changed = false
    @tracepoint "lower atomics" begin

    # (the expansions split blocks, so collect the atomics first)
    atomics = LLVM.Instruction[inst for f in mod.functions for bb in f.blocks
                               for inst in bb.instructions if is_atomic_memop(inst)]

    # pad the local memory that 8- and 16-bit atomics may access
    variables = Set{LLVM.GlobalVariable}()
    for inst in atomics
        action = spirv_atomic_action(job, inst)
        action === :partword || (action === :cast && atomic_bits(inst) < 32) || continue
        union!(variables, spirv_partword_storage(inst.pointer_operand))
    end
    foreach(pad_variable!, variables)
    changed |= !isempty(variables)
    for inst in atomics
        action = spirv_atomic_action(job, inst)
        if action === :demote
            demote_private_atomic!(inst)
        elseif action === :cast && inst isa LLVM.AtomicCmpXchgInst
            cast_cmpxchg_to_integer!(inst)
        elseif action === :cast
            inst = cast_atomic_to_integer!(inst)
            if spirv_atomic_action(job, inst) === :partword
                expand_partword_atomic!(inst, 4)
            end
        elseif action === :partword
            expand_partword_atomic!(inst, 4)
        elseif action === :cmpxchg_loop
            expand_to_cmpxchg!(inst)
        else
            continue
        end
        changed = true
    end

    # select what is left, including the operations the expansions introduced
    unsupported = IRError[]
    for f in mod.functions, bb in f.blocks, inst in collect(bb.instructions)
        if is_atomic_memop(inst)
            action = spirv_atomic_action(job, inst)
        elseif inst isa LLVM.FenceInst
            action = spirv_syncscope(inst.syncscope.name) === nothing ?
                     "fence with synchronization scope $(repr(inst.syncscope.name))" : :select
        else
            continue
        end
        if action === :select
            select_atomic!(mod, inst)
            changed = true
        elseif action isa String
            push!(unsupported, (action, backtrace(inst), string(inst)))
        else
            error("Atomic operation was not legalized ($action): $inst")
        end
    end

    # `validate_ir` rejects the unsupported atomics left in the module, but validation can be
    # disabled (e.g., for reflection). Rather than having the back-ends miscompile them, or
    # the Khronos translator exit, fail here.
    if !isempty(unsupported) && !job.config.validate
        throw(InvalidIRError(job, unsupported))
    end

    end
    return changed
end


## LLVM passes

# flatten `insertvalue`s with multiple indices into single-index ones, extracting and
# re-inserting the intermediate aggregates: `insertvalue %agg, %val, 1, 0` becomes
#   %sub = extractvalue %agg, 1
#   %new = insertvalue %sub, %val, 0
#          insertvalue %agg, %new, 1
#
# this works around a bug in Intel's graphics compiler, whose `TypesLegalizationPass` splits
# aggregate stores (and phis, which it lowers to stores) into per-field stores by looking up
# each field in the `insertvalue` chain. that lookup gives up on an `insertvalue` with more
# indices than the field it is looking for, silently dropping the store of that field.
# e.g., storing `(flag::Bool, (a, b))` built by inserting `flag`, `a` and `b`, loses `flag`
# (intel/intel-graphics-compiler#378, JuliaGPU/OpenCL.jl#502, JuliaGPU/oneAPI.jl#259).
# this runs after optimization, where SROA introduces these `insertvalue`s when splitting
# aggregate loads. nothing combines instructions after finalization, which could
# reconstruct them from the flattened form.
function flatten_nested_insertvalue!(mod::LLVM.Module)
    changed = false
    @tracepoint "flatten nested insertvalue" begin

    for f in mod.functions, bb in f.blocks
        worklist = filter(collect(bb.instructions)) do inst
            inst isa LLVM.InsertValueInst && length(inst.indices) > 1
        end
        isempty(worklist) && continue

        @dispose builder=IRBuilder() begin
            for inst in worklist
                agg, val = inst.operands
                indices = collect(inst.indices)

                position!(builder, LLVM.before(inst))
                new = flatten_insertvalue!(builder, agg, val, indices)
                replace_uses!(inst, new)
                erase!(inst)
                changed = true
            end
        end
    end

    end
    return changed
end

function flatten_insertvalue!(builder::IRBuilder, agg::LLVM.Value, val::LLVM.Value,
                              indices::AbstractVector)
    idx = first(indices)
    if length(indices) > 1
        sub = extract_value!(builder, agg, idx)
        val = flatten_insertvalue!(builder, sub, val, @view indices[2:end])
    end
    return insert_value!(builder, agg, val, idx)
end

# expand the floating-point minimum and maximum intrinsics that both SPIR-V back-ends
# translate to OpenCL's `fmin` and `fmax`. those return the other operand when one is a
# (quiet) NaN, like `llvm.minnum` and `llvm.maxnum`, but may return either zero when comparing
# -0.0 and +0.0, so lower these families to `llvm.minnum` and `llvm.maxnum` and fix up what
# differs, unless the call's fast-math flags say it doesn't occur:
#
# - `llvm.minnum`/`llvm.maxnum` order -0.0 before +0.0 (as LLVM specifies them since 22);
# - `llvm.minimumnum`/`llvm.maximumnum` return the other operand for any NaN, including a
#   signaling one (for which `fmin` may return NaN), and order -0.0 before +0.0.
#
# the `llvm.minnum`/`llvm.maxnum` calls this introduces are marked `nsz` when the signs of
# zeros are fixed up separately, so running this again doesn't change them.
#
# `llvm.minimum`/`llvm.maximum` (Julia's `min` and `max` of floating-point numbers) are left
# alone: both back-ends expand them to propagate NaNs and order signed zeros themselves.
function lower_minimum_maximum!(mod::LLVM.Module)
    changed = false
    @tracepoint "lower minimum/maximum" begin

    calls = Tuple{LLVM.CallInst,Bool,Bool}[]
    for f in mod.functions
        isdeclaration(f) || continue
        m = match(r"^llvm\.(min|max)(num|imumnum)\.", f.name)
        m === nothing && continue
        is_min = m[1] == "min"
        quiet = m[2] == "num"
        for use in f.uses
            call = use.user
            call isa LLVM.CallInst && push!(calls, (call, is_min, quiet))
        end
    end

    for (call, is_min, quiet) in calls
        typ = call.value_type
        eltyp = typ isa LLVM.VectorType ? typ.element_type : typ
        bits = if eltyp isa LLVM.HalfType || eltyp isa LLVM.BFloatType
            16
        elseif eltyp isa LLVM.FloatType
            32
        elseif eltyp isa LLVM.DoubleType
            64
        else
            continue
        end
        ityp = LLVM.IntType(bits)
        if typ isa LLVM.VectorType
            ityp = LLVM.VectorType(ityp, typ.length)
        end

        x, y = call.arguments
        flags = NamedTuple(call.fast_math)
        fix_zeros = !flags.nsz
        fix_nans = !quiet && !flags.nnan
        quiet && !fix_zeros && continue

        num = LLVM.Function(mod, LLVM.Intrinsic(is_min ? "llvm.minnum" : "llvm.maxnum"),
                            LLVMType[typ])
        @dispose builder=IRBuilder() begin
            position!(builder, LLVM.before(call))
            builder.debug_location = call.debug_location

            res = call!(builder, num.function_type, num, LLVM.Value[x, y])
            res.fast_math = flags
            fix_zeros && (res.fast_math.nsz = true)

            # if both operands are zero, combine their sign bits
            if fix_zeros
                zero = LLVM.null(typ)
                both_zero = and!(builder, fcmp!(builder, LLVM.RealPredicate.OEQ, x, zero),
                                          fcmp!(builder, LLVM.RealPredicate.OEQ, y, zero))
                xi = bitcast!(builder, x, ityp)
                yi = bitcast!(builder, y, ityp)
                zi = is_min ? or!(builder, xi, yi) : and!(builder, xi, yi)
                res = select!(builder, both_zero, bitcast!(builder, zi, typ), res)
            end

            if fix_nans
                # if one operand is NaN, return the other one
                res = select!(builder, fcmp!(builder, LLVM.RealPredicate.UNO, y, y), x, res)
                res = select!(builder, fcmp!(builder, LLVM.RealPredicate.UNO, x, x), y, res)
            end

            replace_uses!(call, res)
            erase!(call)
        end
        changed = true
    end

    for f in collect(mod.functions)
        isdeclaration(f) && isempty(f.uses) || continue
        occursin(r"^llvm\.(min|max)imumnum\.", f.name) && erase!(f)
    end

    end
    return changed
end

# The SPIR-V back-ends translate `llvm.smul.with.overflow` and `llvm.umul.with.overflow` to
# OpSMulExtended and OpUMulExtended (or reject them), which upstream PoCL and Intel's CPU
# runtime don't implement. So compute the high half of the product with OpenCL's `s_mul_hi`
# or `u_mul_hi`, which every consumer supports: the multiplication overflows if that isn't
# the sign (or zero) extension of the low half.
#
# Not only Julia's checked multiplication uses these intrinsics: LLVM also forms them, e.g.
# from division-based overflow checks or for the runtime checks of loop transformations. So
# this runs right before code generation.
function lower_mul_with_overflow!(mod::LLVM.Module)
    changed = false
    @tracepoint "lower mul.with.overflow" begin

    calls = Tuple{LLVM.CallInst,Bool}[]
    for f in mod.functions
        isdeclaration(f) || continue
        m = match(r"^llvm\.([su])mul\.with\.overflow\.", f.name)
        m === nothing && continue
        for use in f.uses
            call = use.user
            call isa LLVM.CallInst && push!(calls, (call, m[1] == "s"))
        end
    end

    for (call, signed) in calls
        x, y = call.arguments
        typ = x.value_type
        eltyp = typ isa LLVM.VectorType ? typ.element_type : typ
        haskey(MUL_HI_TYPES, eltyp.width) || continue
        T = MUL_HI_TYPES[eltyp.width][signed ? 1 : 2]
        # (the second parameter's type is a substitution of the first one's)
        mangled = typ isa LLVM.VectorType ? "Dv$(typ.length)_$(T)S_" : T^2

        @dispose builder=IRBuilder() begin
            position!(builder, LLVM.before(call))
            builder.debug_location = call.debug_location

            lo = mul!(builder, x, y)
            hi = call_spirv_builtin!(builder, mod,
                                     signed ? "__spirv_ocl_s_mul_hi" : "__spirv_ocl_u_mul_hi",
                                     typ, LLVM.Value[x, y], mangled)
            ext = if signed
                shift = LLVM.ConstantInt(eltyp, eltyp.width - 1)
                if typ isa LLVM.VectorType
                    shift = LLVM.ConstantVector(fill(shift, typ.length))
                end
                ashr!(builder, lo, shift)
            else
                LLVM.null(typ)
            end
            overflow = icmp!(builder, LLVM.API.LLVMIntNE, hi, ext)

            res = LLVM.UndefValue(call.value_type)
            res = insert_value!(builder, res, lo, 0)
            res = insert_value!(builder, res, overflow, 1)
            replace_uses!(call, res)
            erase!(call)
        end
        changed = true
    end

    for f in collect(mod.functions)
        isdeclaration(f) && isempty(f.uses) || continue
        occursin(r"^llvm\.[su]mul\.with\.overflow\.", f.name) && erase!(f)
    end

    end
    return changed
end

# Itanium manglings of the signed and unsigned integer types `mul_hi` takes, by bit width
const MUL_HI_TYPES = Dict(8 => ("c", "h"), 16 => ("s", "t"), 32 => ("i", "j"),
                          64 => ("l", "m"))

# Unless the target supports arithmetic on `bfloat` values, perform it on `float`, rounding
# the result back to `bfloat`: SPV_KHR_bfloat16 only covers storage and conversions, and the
# back-ends translate arithmetic, comparisons and math functions on `bfloat` to instructions
# that need SPV_INTEL_bfloat16_arithmetic, which isn't a registered extension. As `float` has
# more than twice the precision of `bfloat`, rounding the correctly-rounded `float` result of
# an addition, subtraction, multiplication, division or square root of `bfloat` values gives
# the correctly-rounded `bfloat` one (though OpenCL only requires the first three to be
# correctly rounded by default). `fma` is computed in `double` with round-to-odd, like Julia
# does, so it is not supported without double-precision support. `fneg`, `fabs` and
# `copysign` operate on the bits, as conversions may change NaNs.
#
# This also corrects the conversions to `bfloat` that would round twice: SPV_KHR_bfloat16
# defines them as converting to `float` first, which is inexact for doubles and for integers
# wider than its significand. Those are rounded to `float` with round-to-odd instead, after
# which rounding to `bfloat` is correct.
#
# Julia's `DemoteFloat16` pass widens arithmetic on CPUs, but leaves fast-math instructions,
# intrinsics and conversions alone. This has to run after the last InstCombine, which
# narrows `fptrunc(op(fpext x, fpext y))` back to a `bfloat` operation.
function widen_bfloat16!(@nospecialize(job::CompilerJob{SPIRVCompilerTarget}),
                         mod::LLVM.Module)
    changed = false
    job.config.target.supports_bfloat16 || return changed
    @tracepoint "widen bfloat16" begin

    worklist = Tuple{LLVM.Instruction,Symbol}[]
    unsupported = IRError[]
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        action = spirv_bfloat16_action(job, inst)
        if action isa Symbol
            push!(worklist, (inst, action))
        elseif action isa String
            push!(unsupported, (action, backtrace(inst), string(inst)))
        end
    end
    # `validate_ir` rejects these too, but optimization after it can introduce them, and
    # validation can be disabled. fail here rather than in the back-ends.
    isempty(unsupported) || throw(InvalidIRError(job, unsupported))

    @dispose builder=IRBuilder() begin
        for (inst, action) in worklist
            position!(builder, LLVM.before(inst))
            builder.debug_location = inst.debug_location
            new = if action === :convert
                convert_to_bfloat16!(builder, inst)
            else
                widen_bfloat16_operation!(builder, inst)
            end
            name = inst.name
            replace_uses!(inst, new)
            erase!(inst)
            new.name = name
            changed = true
        end
    end

    end
    return changed
end

is_bfloat16(@nospecialize(typ::LLVMType)) =
    (typ isa LLVM.VectorType ? typ.element_type : typ) isa LLVM.BFloatType

# `typ`, with `float` elements instead of `bfloat` ones
function widened_type(@nospecialize(typ::LLVMType))
    is_bfloat16(typ) || return typ
    typ isa LLVM.VectorType ? LLVM.VectorType(LLVM.FloatType(), Int(typ.length)) :
                              LLVM.FloatType()
end

# the intrinsics on `bfloat` values for which performing them on `float` and rounding the
# result to `bfloat` gives the same result, or one as accurate (for the approximate ones)
const SPIRV_BFLOAT16_WIDENED_INTRINSICS = Set([
    # exact
    "llvm.minnum", "llvm.maxnum", "llvm.minimum", "llvm.maximum", "llvm.minimumnum",
    "llvm.maximumnum", "llvm.floor", "llvm.ceil", "llvm.trunc", "llvm.rint", "llvm.nearbyint",
    "llvm.round", "llvm.roundeven", "llvm.ldexp", "llvm.fptosi.sat", "llvm.fptoui.sat",
    "llvm.lround", "llvm.llround", "llvm.lrint", "llvm.llrint",
    # correctly rounded
    "llvm.sqrt",
    # approximate
    "llvm.sin", "llvm.cos", "llvm.tan", "llvm.asin", "llvm.acos", "llvm.atan", "llvm.atan2",
    "llvm.sinh", "llvm.cosh", "llvm.tanh", "llvm.exp", "llvm.exp2", "llvm.exp10", "llvm.log",
    "llvm.log2", "llvm.log10", "llvm.pow", "llvm.powi",
    # with their own expansion (see `widen_bfloat16_operation!`)
    "llvm.fabs", "llvm.copysign", "llvm.fma", "llvm.fmuladd", "llvm.is.fpclass",
])

# How `widen_bfloat16!` handles `inst`: `:widen` to perform it on `float`, `:convert` to
# round its operand to `float` first, `nothing` to leave it alone, or the reason why it is
# not supported (which `validate_ir` reports).
function spirv_bfloat16_action(@nospecialize(job::CompilerJob{SPIRVCompilerTarget}),
                               inst::LLVM.Instruction)
    if inst isa LLVM.FPTruncInst || inst isa LLVM.SIToFPInst || inst isa LLVM.UIToFPInst
        is_bfloat16(inst.value_type) || return nothing
        typ = first(inst.operands).value_type
        typ isa LLVM.VectorType && (typ = typ.element_type)
        exact = if typ isa LLVM.IntegerType
            typ.width <= 24 + (inst isa LLVM.SIToFPInst)
        else
            typ isa LLVM.FloatType
        end
        return exact ? nothing : :convert
    end

    job.config.target.supports_bfloat16_arithmetic && return nothing
    if inst isa Union{LLVM.FNegInst, LLVM.FAddInst, LLVM.FSubInst, LLVM.FMulInst,
                      LLVM.FDivInst, LLVM.FRemInst, LLVM.FCmpInst}
        return is_bfloat16(first(inst.operands).value_type) ? :widen : nothing
    elseif inst isa LLVM.CallInst
        is_bfloat16(inst.value_type) ||
            any(arg -> is_bfloat16(arg.value_type), inst.arguments) || return nothing
        callee = inst.called_operand
        # (other functions take `bfloat` values like any others)
        callee isa LLVM.Function && LLVM.isintrinsic(callee) || return nothing
        name = LLVM.name(LLVM.Intrinsic(callee))
        if name == "llvm.fma" && !job.config.target.supports_fp64
            return "call to $(callee.name) (the target supports neither bfloat arithmetic " *
                   "nor double precision, which correctly rounding it needs)"
        end
        name in SPIRV_BFLOAT16_WIDENED_INTRINSICS && return :widen
        return "call to $(callee.name) on bfloat values " *
               "(the target does not support bfloat arithmetic)"
    end
    return nothing
end

# perform `inst`, an operation on `bfloat` values, on `float` values
function widen_bfloat16_operation!(builder::IRBuilder, inst::LLVM.Instruction)
    widen(val) = is_bfloat16(val.value_type) ?
                 fpext!(builder, val, widened_type(val.value_type)) : val
    typ = inst.value_type
    flags = supports_fast_math(inst) ? NamedTuple(inst.fast_math) : nothing
    function keep_flags(new)
        if flags !== nothing && new isa LLVM.Instruction && supports_fast_math(new)
            new.fast_math = flags
        end
        return new
    end

    new = if inst isa LLVM.FCmpInst
        lhs, rhs = inst.operands
        fcmp!(builder, inst.predicate, widen(lhs), widen(rhs))
    elseif inst isa LLVM.FNegInst
        return set_bfloat16_sign!(builder, only(inst.operands), :flip)
    elseif !(inst isa LLVM.CallInst)
        lhs, rhs = inst.operands
        binop!(builder, inst.opcode, widen(lhs), widen(rhs))
    else
        callee = inst.called_operand::LLVM.Function
        intr = LLVM.Intrinsic(callee)
        args = collect(LLVM.Value, inst.arguments)
        if intr.name == "llvm.fma"
            return fma_bfloat16!(builder, args...)
        elseif intr.name == "llvm.fabs"
            return set_bfloat16_sign!(builder, only(args), :clear)
        elseif intr.name == "llvm.copysign"
            return set_bfloat16_sign!(builder, args...)
        elseif intr.name == "llvm.fmuladd"
            # unfused, like the bfloat `fmul` and `fadd` it may be
            x, y, z = args
            prod = fptrunc!(builder, keep_flags(fmul!(builder, widen(x), widen(y))), typ)
            return fptrunc!(builder, keep_flags(fadd!(builder, widen(prod), widen(z))), typ)
        else
            # (`fpext` may quiet a signaling NaN, which `llvm.is.fpclass` distinguishes)
            exact = intr.name == "llvm.is.fpclass"
            args = LLVM.Value[exact ? extend_bfloat16_bits!(builder, arg) : widen(arg)
                              for arg in args]
            ft = LLVM.FunctionType(widened_type(typ), LLVMType[arg.value_type for arg in args])
            mod = builder.insert_block.parent.parent
            call!(builder, ft, LLVM.Function(mod, intr, ft), args)
        end
    end
    keep_flags(new)
    return is_bfloat16(typ) ? fptrunc!(builder, new, typ) : new
end

# `val`, `bfloat` values, with the sign bit flipped (`:flip`), cleared (`:clear`), or taken
# from `sign`, leaving the other bits alone
function set_bfloat16_sign!(builder::IRBuilder, val::LLVM.Value, sign)
    typ = val.value_type
    T_int = typ isa LLVM.VectorType ? LLVM.VectorType(LLVM.Int16Type(), Int(typ.length)) :
                                      LLVM.Int16Type()
    bits = bitcast!(builder, val, T_int)
    sign_mask = int_constant(T_int, 0x8000)
    bits = if sign === :flip
        xor!(builder, bits, sign_mask)
    else
        bits = and!(builder, bits, int_constant(T_int, 0x7fff))
        sign === :clear ? bits :
            or!(builder, bits, and!(builder, bitcast!(builder, sign, T_int), sign_mask))
    end
    return bitcast!(builder, bits, typ)
end

# `float` values with the bits of the `bfloat` values `val`, keeping signaling NaNs
function extend_bfloat16_bits!(builder::IRBuilder, val::LLVM.Value)
    typ = val.value_type
    is_bfloat16(typ) || return val
    vec(T) = typ isa LLVM.VectorType ? LLVM.VectorType(T, Int(typ.length)) : T
    bits = zext!(builder, bitcast!(builder, val, vec(LLVM.Int16Type())), vec(LLVM.Int32Type()))
    bits = shl!(builder, bits, int_constant(vec(LLVM.Int32Type()), 16))
    return bitcast!(builder, bits, widened_type(typ))
end

# the integer `val`, as a constant of the integer or integer vector type `typ`
int_constant(typ::LLVM.IntegerType, val::Integer) = LLVM.ConstantInt(typ, val)
int_constant(typ::LLVM.VectorType, val::Integer) =
    LLVM.ConstantVector(fill(LLVM.ConstantInt(typ.element_type, val), Int(typ.length)))

# `fma` on `bfloat` values, computed in `double` (where the product is exact) and rounded
# to odd using an exact TwoSum, so that rounding to `bfloat` afterwards is correct. this is
# what Julia's codegen emits for `fma_float` since 1.13 (`emit_bfloat_fma`).
function fma_bfloat16!(builder::IRBuilder, x::LLVM.Value, y::LLVM.Value, z::LLVM.Value)
    typ = x.value_type
    vec(T) = typ isa LLVM.VectorType ? LLVM.VectorType(T, Int(typ.length)) : T
    T_double = vec(LLVM.DoubleType())
    T_int = vec(LLVM.Int64Type())

    a, b, c = (fpext!(builder, v, T_double) for v in (x, y, z))
    ab = fmul!(builder, a, b)
    res = fadd!(builder, ab, c)
    # the exact error of `ab + c`
    bb = fsub!(builder, res, ab)
    err = fadd!(builder, fsub!(builder, ab, fsub!(builder, res, bb)), fsub!(builder, c, bb))
    # round to odd: if inexact with an even last bit, step towards the exact result
    u = bitcast!(builder, res, T_int)
    zero = LLVM.null(T_int)
    inexact = fcmp!(builder, LLVM.RealPredicate.ONE, err, LLVM.null(T_double))
    even = icmp!(builder, LLVM.IntPredicate.EQ, and!(builder, u, int_constant(T_int, 1)), zero)
    away = icmp!(builder, LLVM.IntPredicate.EQ,
                 icmp!(builder, LLVM.IntPredicate.SLT, bitcast!(builder, err, T_int), zero),
                 icmp!(builder, LLVM.IntPredicate.SLT, u, zero))
    step = select!(builder, away, int_constant(T_int, 1), int_constant(T_int, -1))
    u = select!(builder, and!(builder, inexact, even), add!(builder, u, step), u)
    return convert_to_bfloat16!(builder, bitcast!(builder, u, T_double), typ)
end

# the conversion `inst` to `bfloat`, rounding its operand to `float` with round-to-odd first
function convert_to_bfloat16!(builder::IRBuilder, inst::LLVM.Instruction)
    val = only(inst.operands)
    signed = inst isa LLVM.SIToFPInst
    return convert_to_bfloat16!(builder, val, inst.value_type, signed)
end
function convert_to_bfloat16!(builder::IRBuilder, val::LLVM.Value, typ::LLVMType,
                              signed::Bool=false)
    # (vectors one element at a time, as the expansions need scalar constants)
    if typ isa LLVM.VectorType
        res = LLVM.UndefValue(typ)
        for i in 0:Int(typ.length)-1
            idx = LLVM.ConstantInt(LLVM.Int32Type(), i)
            elem = convert_to_bfloat16!(builder, extract_element!(builder, val, idx),
                                        typ.element_type, signed)
            res = insert_element!(builder, res, elem, idx)
        end
        return res
    end

    f = if val.value_type isa LLVM.IntegerType
        round_to_odd_float!(builder, val, signed)
    else
        round_to_odd_float!(builder, val)
    end
    return fptrunc!(builder, f, typ)
end

# round the `double` value `x` to a `float` with round-to-odd: towards zero, setting the
# last bit if that was inexact. this keeps enough information for rounding the result to
# `bfloat` (which has less than half the precision) to be correct.
function round_to_odd_float!(builder::IRBuilder, x::LLVM.Value)
    T_float = LLVM.FloatType()
    T_int = LLVM.Int32Type()
    f = fptrunc!(builder, x, T_float)
    back = fpext!(builder, f, x.value_type)
    mod = builder.insert_block.parent.parent
    fabs = LLVM.Function(mod, LLVM.Intrinsic("llvm.fabs"), LLVMType[x.value_type])
    abs(val) = call!(builder, fabs.function_type, fabs, LLVM.Value[val])
    away = fcmp!(builder, LLVM.RealPredicate.OGT, abs(back), abs(x))
    inexact = fcmp!(builder, LLVM.RealPredicate.ONE, back, x)     # (false for NaN)
    bits = bitcast!(builder, f, T_int)
    bits = select!(builder, away, sub!(builder, bits, LLVM.ConstantInt(T_int, 1)), bits)
    bits = select!(builder, inexact, or!(builder, bits, LLVM.ConstantInt(T_int, 1)), bits)
    return bitcast!(builder, bits, T_float)
end

# convert the integer `x` to a `float`, rounding to odd: the bits below the 24 most
# significant ones are replaced by a sticky bit, so the conversion to `float` is exact. this
# is what Julia's codegen emits for conversions to `BFloat16` since 1.13 (`emit_inttobfloat`).
function round_to_odd_float!(builder::IRBuilder, x::LLVM.Value, signed::Bool)
    typ = x.value_type::LLVM.IntegerType
    zero = LLVM.ConstantInt(typ, 0)
    one = LLVM.ConstantInt(typ, 1)
    neg = signed ? icmp!(builder, LLVM.IntPredicate.SLT, x, zero) : nothing
    # the magnitude, as an unsigned integer
    m = signed ? select!(builder, neg, sub!(builder, zero, x), x) : x
    mod = builder.insert_block.parent.parent
    ctlz = LLVM.Function(mod, LLVM.Intrinsic("llvm.ctlz"), LLVMType[typ])
    lz = call!(builder, ctlz.function_type, ctlz, LLVM.Value[m, LLVM.ConstantInt(false)])
    shift = sub!(builder, LLVM.ConstantInt(typ, typ.width - 24), lz)
    shift = select!(builder, icmp!(builder, LLVM.IntPredicate.SGT, shift, zero), shift, zero)
    sticky = shl!(builder, one, shift)
    lowmask = sub!(builder, sticky, one)
    inexact = icmp!(builder, LLVM.IntPredicate.NE, and!(builder, m, lowmask), zero)
    m = or!(builder, and!(builder, m, not!(builder, lowmask)),
            select!(builder, inexact, sticky, zero))
    f = uitofp!(builder, m, LLVM.FloatType())   # exact
    return signed ? select!(builder, neg, fneg!(builder, f), f) : f
end

# Align a global or local memory variable to 4 bytes, and pad it to a multiple of 4 bytes, so
# that the 32-bit word containing any of its 8- or 16-bit values is part of it. Only internal
# definitions can be padded: the size of others is up to the host or the runtime. Returns the
# padded variable.
function pad_variable!(gv::LLVM.GlobalVariable)
    gv.alignment = max(gv.alignment, 4)
    T = gv.global_value_type
    padding = -Int(LLVM.abi_size(LLVM.parent(gv).datalayout, T)) & 3
    padding == 0 && return gv

    mod = LLVM.parent(gv)
    T_pad = LLVM.ArrayType(LLVM.Int8Type(), padding)
    T_padded = LLVM.StructType([T, T_pad])
    new = GlobalVariable(mod, T_padded, "", gv.value_type.addrspace)
    new.initializer = ConstantStruct(T_padded, [gv.initializer, null(T_pad)])
    new.linkage = gv.linkage
    new.alignment = gv.alignment
    new.constant = gv.constant
    new.unnamed_addr = gv.unnamed_addr
    name = gv.name
    replace_uses!(gv, const_bitcast(new, gv.value_type))
    erase!(gv)
    new.name = name
    return new
end

# convert alloca [N x i128] to alloca [N x <2 x i64>]
# SPIR-V doesn't support i128 types, but we can represent them as vectors
function convert_i128_allocas!(mod::LLVM.Module)
    changed = false
    @tracepoint "convert i128 allocas" begin

    for f in mod.functions, bb in f.blocks
        for inst in bb.instructions
            if inst isa LLVM.AllocaInst
                alloca_type = inst.allocated_type

                # Check if this is an i128 or an array of i128
                if alloca_type isa LLVM.ArrayType
                    T = alloca_type.element_type
                else
                    T = alloca_type
                end
                if T isa LLVM.IntegerType && T.width == 128
                    # replace i128 with <2 x i64>
                    vec_type = LLVM.VectorType(LLVM.Int64Type(), 2)

                    if alloca_type isa LLVM.ArrayType
                        array_size = alloca_type.length
                        new_alloca_type = LLVM.ArrayType(vec_type, array_size)
                    else
                        new_alloca_type = vec_type
                    end
                    align_val = inst.alignment

                    # Create new alloca with vector type
                    @dispose builder=IRBuilder() begin
                        position!(builder, LLVM.before(inst))
                        new_alloca = alloca!(builder, new_alloca_type; align=align_val)

                        # Bitcast the new alloca back to the original pointer type
                        # XXX: The issue only seems to manifest itself on LLVM >= 18
                        #      where we use opaque pointers anyways, so not sure this
                        #      is needed
                        old_ptr_type = inst.value_type
                        bitcast_ptr = bitcast!(builder, new_alloca, old_ptr_type)

                        replace_uses!(inst, bitcast_ptr)
                        erase!(inst)
                        changed = true
                    end
                end
            end
        end
    end

    end
    return changed
end

# wrap byval pointers in a single-value struct
function wrap_byval(@nospecialize(job::CompilerJob), mod::LLVM.Module, f::LLVM.Function)
    ft = f.function_type::LLVM.FunctionType

    # find the byval parameters
    byval = BitVector(undef, length(ft.parameters))
    types = Vector{LLVMType}(undef, length(ft.parameters))
    for i in 1:length(byval)
        attr = get(f.parameter_attributes[i], :byval, nothing)
        byval[i] = attr !== nothing
        byval[i] && (types[i] = attr.value)
    end

    # generate the wrapper function type & definition: byval params become pointers to a struct
    # wrapping the value, and the body GEPs into that struct to recover the original pointer.
    wrapper(i) = LLVM.StructType([convert(LLVMType, types[i])])
    new_types = Union{Nothing,LLVM.LLVMType}[
        byval[i] ? LLVM.PointerType(wrapper(i), ft.parameters[i].addrspace) : nothing
        for i in 1:length(ft.parameters)]
    new_f = clone_with_converted_args!(mod, f, new_types,
        (builder, param, i) -> struct_gep!(builder, wrapper(i), param, 0))

    # apply byval attributes again (`clone_into!` didn't due to the type mismatch)
    for i in 1:length(byval)
        byval[i] && push!(new_f.parameter_attributes[i], TypeAttribute(:byval, wrapper(i)))
    end

    # remove the old function
    # NOTE: if we ever have legitimate uses of the old function, create a shim instead
    replace_function!(f, new_f)

    # XXX: work around KhronosGroup/SPIRV-LLVM-Translator#3389
    if job.config.target.backend === :khronos
        @dispose pb=PassBuilder() begin
            add!(pb, SimplifyCFGPass())
            with_llvm_machine(job.config.target) do tm
                run!(pb, new_f, tm)
            end
        end
    end
    return new_f
end
