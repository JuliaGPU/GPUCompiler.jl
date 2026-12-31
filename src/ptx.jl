# implementation of the GPUCompiler interfaces for generating PTX code

const NVPTX_LLVM_Backend_jll =
    LazyModule("NVPTX_LLVM_Backend_jll",
               UUID("ef6e0fe3-e6ef-59c0-bde6-4989574699e0"))
const NVVM =
    LazyModule("NVVM",
               UUID("423072a2-8eda-41a8-b560-ab106c23935b"))


## target

export PTXCompilerTarget

Base.@kwdef struct PTXCompilerTarget <: AbstractCompilerTarget
    cap::VersionNumber
    ptx::VersionNumber = v"6.0" # for compatibility with older versions of CUDA.jl

    # subtarget feature set, selecting the suffix on the LLVM CPU name (and `.target`):
    #   :baseline (no suffix)   - forward-compatible (sm_X for any sm_Y >= X)
    #   :family   ('f' suffix)  - same-major-family-portable; gates 'f'-tier intrinsics
    #   :arch     ('a' suffix)  - locked to one exact CC; unlocks all arch-accel intrinsics
    feature_set::Symbol = :baseline

    # the LLVM toolchain that optimizes the code and generates machine code, `:julia` or
    # `:llvmgpu` (see src/toolchain.jl). the user's `toolchain` preference overrides this.
    toolchain::Symbol = :julia

    # the back-end generating PTX from the optimized LLVM IR:
    #   :nvptx  - LLVM's NVPTX back-end
    #   :nvvm   - NVIDIA's libNVVM from CUDA 13.5 or later, through NVVM.jl, which has to
    #             be loaded (before freezing a `compiler_world`). libNVVM emits its newest PTX ISA, so `ptx` only gates the
    #             features the IR uses. It also generates LTO-IR as object code
    #             (`compile(:obj, job)`). nvJitLink links it as a whole program, so
    #             kernels are kept in `llvm.used`. LTO-IR for architectures before
    #             Blackwell (sm_100) uses libNVVM's `-nvvm-latest` reader, which
    #             nvJitLink then has to be passed as well.
    backend::Symbol = :nvptx

    # codegen quirks
    ## can we emit debug info in the PTX assembly?
    debuginfo::Bool = false

    # optional properties
    minthreads::Union{Nothing,Int,NTuple{<:Any,Int}} = nothing
    maxthreads::Union{Nothing,Int,NTuple{<:Any,Int}} = nothing
    blocks_per_sm::Union{Nothing,Int} = nothing
    maxregs::Union{Nothing,Int} = nothing

    fastmath::Bool = Base.JLOptions().fast_math == 1

    # may the back-end contract any multiply-add pair into a fused multiply-add, as nvcc
    # does? if not, only operations the IR marks contractable (`muladd`, `@fastmath`) are
    # fused, as on the CPU, so results can match the CPU's bit for bit.
    fma_contraction::Bool = true

    # can system-scope atomics be used? the ISA supports them from sm_60 on (which
    # `validate_ir` checks separately), but some platforms reject them, e.g. Pascal GPUs
    # under Windows, or Tegra GPUs before sm_72.
    system_atomics::Bool = true

    # may floating-point atomic read-modify-writes ignore the denormal mode? PTX's
    # `atom.add.f32` flushes subnormals on global memory but not on shared memory, so with
    # either mode the NVPTX back-end (from LLVM 24 on) has to emit a compare-and-swap loop
    # for some single-precision additions and subtractions unless it may ignore the mode.
    # this applies to the whole module, so to all kernels compiled into it if any of them
    # enables it. disabling it only withholds the permission: older back-ends ignore the
    # mode regardless, and IR can grant the permission itself.
    unsafe_fp_atomics::Bool = true

    # deprecated; remove with next major version
    exitable::Union{Nothing,Bool} = nothing
    unreachable::Union{Nothing,Bool} = nothing
end

function Base.hash(target::PTXCompilerTarget, h::UInt)
    h = hash(target.cap, h)
    h = hash(target.ptx, h)
    h = hash(target.feature_set, h)
    h = hash(target.toolchain, h)
    h = hash(target.backend, h)

    h = hash(target.debuginfo, h)

    h = hash(target.minthreads, h)
    h = hash(target.maxthreads, h)
    h = hash(target.blocks_per_sm, h)
    h = hash(target.maxregs, h)
    h = hash(target.fastmath, h)
    h = hash(target.fma_contraction, h)
    h = hash(target.system_atomics, h)
    h = hash(target.unsafe_fp_atomics, h)

    h
end

# format the LLVM CPU / PTX `.target` name for this target
function cpu_name(target::PTXCompilerTarget)
    suffix = target.feature_set === :arch    ? "a" :
             target.feature_set === :family  ? "f" :
             target.feature_set === :baseline ? "" :
             error("PTXCompilerTarget.feature_set must be one of :baseline, :family, :arch; got $(repr(target.feature_set))")
    return "sm_$(target.cap.major)$(target.cap.minor)$suffix"
end

source_code(target::PTXCompilerTarget) = "ptx"

llvm_triple(target::PTXCompilerTarget) = Int===Int64 ? "nvptx64-nvidia-cuda" : "nvptx-nvidia-cuda"


llvm_library(target::PTXCompilerTarget) = toolchain_library(target.toolchain)

function llvm_machine(target::PTXCompilerTarget)
    if is_llvmgpu()
        # libNVVM generates code itself, and may support targets that libLLVMGPU doesn't
        target.backend === :nvvm || return llvmgpu_machine(target)
    elseif :NVPTX ∉ LLVM.backends()
        return nothing
    end
    triple = llvm_triple(target)
    t = LLVM.Target(triple=triple)

    # this machine only drives the middle end; machine code is generated by an external,
    # up-to-date back-end that sees the true target. the cost model still needs to know
    # which operations the device supports, e.g., to vectorize `half` arithmetic into
    # `<2 x half>` (sm_53+), so use the newest CPU that both the in-process LLVM and the
    # device know (LLVM would degrade an unknown one to sm_20). this makes the optimized
    # IR depend on the device. without a suffix, the CPU leaves out the family and
    # architecture-specific features, which barely affect the cost model.
    known = LLVM.SubtargetInfo(LLVM.processor_features, t, triple)
    function newest(prefix, limit)
        limit = VersionNumber(limit.major, limit.minor)
        best, best_name = v"0", ""
        for name in known
            startswith(name, prefix) || continue
            # names like `sm_90a` select architecture-specific features
            n = tryparse(Int, chopprefix(name, prefix))
            n === nothing && continue
            v = VersionNumber(n ÷ 10, n % 10)
            if best < v <= limit
                best, best_name = v, name
            end
        end
        return best_name
    end
    cpu = newest("sm_", target.cap)

    # some operations also depend on the PTX ISA (e.g. `bf16` arithmetic on sm_90 needs
    # PTX 7.8). from LLVM 22 on, the subtarget defaults to the oldest ISA that supports
    # the CPU, and aborts on an older one, which `target.ptx` can be (libNVVM, for one,
    # picks its own ISA). before, it defaulted to PTX 6.0, and accepted any.
    features = ""
    if LLVM.version() < v"22"
        ptx = newest("ptx", target.ptx)
        isempty(ptx) || (features = "+$ptx")
    end

    return LLVM.TargetMachine(t, triple; cpu, features)
end

function backend_llvm_version(target::PTXCompilerTarget)
    target.backend === :nvvm && return nothing
    # (without the back-end, `mcgen` reports a clearer error)
    if select_toolchain(target.toolchain) === :julia &&
       isavailable(NVPTX_LLVM_Backend_jll) && Base.invokelatest(NVPTX_LLVM_Backend_jll.is_available)
        return llvm_version(ExternalBackend(NVPTX_LLVM_Backend_jll.libnvptx, "NVPTX"))
    end
    return @invoke backend_llvm_version(target::AbstractCompilerTarget)
end

# the oldest PTX ISA that libLLVMGPU supports `cpu` with. LLVM doesn't expose this, but
# defaults to it, so generate code for an empty module.
const ptx_minimum_versions = Dict{String,VersionNumber}()
function ptx_minimum_version(t::LLVM.Target, triple::String, cpu::String)
    with_llvmgpu_lock() do
        get!(ptx_minimum_versions, cpu) do
            @dispose ctx=Context() tm=LLVM.TargetMachine(t, triple; cpu) mod=LLVM.Module("") begin
                mod.triple = triple
                asm = String(LLVM.emit(tm, mod, LLVM.CodeGenFileType.Assembly))
                m = match(r"^\.version (\d+)\.(\d+)$"m, asm)
                VersionNumber(parse(Int, m[1]), parse(Int, m[2]))
            end
        end
    end
end

# a target machine of libLLVMGPU, which also generates the code, so for the actual target.
# LLVM only warns about unknown processors and ISA versions, and aborts the process on an ISA
# that is too old for the processor, so reject those.
function llvmgpu_machine(target::PTXCompilerTarget)
    triple = llvm_triple(target)
    t = LLVM.Target(; triple)
    cpu = cpu_name(target)
    ptx = "ptx$(target.ptx.major)$(target.ptx.minor)"
    @dispose sti=LLVM.SubtargetInfo(t, triple) begin
        LLVM.isprocessor(sti, cpu) ||
            error("Unsupported processor $cpu for the NVPTX back-end")
        # every PTX ISA version is a feature
        ptx in LLVM.processor_features(sti) ||
            error("Unsupported PTX ISA version $(target.ptx) for the NVPTX back-end")
    end
    required = ptx_minimum_version(t, triple, cpu)
    target.ptx < required &&
        error("Processor $cpu needs at least PTX ISA version $required, not $(target.ptx)")
    tm = LLVM.TargetMachine(t, triple; cpu, features="+$ptx")
    LLVM.asm_verbosity!(tm, true)
    return tm
end

# match the layout computed by the NVPTX back-end (computeNVPTXDataLayout); components
# that match LLVM's defaults (small integers, floats, common vectors) are left implicit.
# note that the external back-end ignores the module datalayout and recomputes it from
# the target, so the middle end needs to match it exactly, or offsets folded early would
# disagree with the final layout. this notably affects i128, which Julia did not even
# align to 16 bytes before 1.12 (users may have to reject affected types, as kernel
# argument layouts will differ between such hosts and the device).
function llvm_datalayout(target::PTXCompilerTarget)
    if target.backend === :nvptx
        nvptx_datalayout()
    elseif target.backend === :nvvm
        Int === Int64 || error("The NVVM back-end only supports 64-bit hosts")
        nvvm_datalayout()
    else
        error("PTXCompilerTarget.backend must be one of :nvptx, :nvvm; got $(repr(target.backend))")
    end
end

nvptx_datalayout() =
    # little endian
    "e-" *
    # on 32-bit systems, use 32-bit pointers, including for distributed shared
    # memory (addrspace 7). on 64-bit systems, use 64-bit pointers (the default).
    (Int === Int64 ? "" :  "p:32:32-p7:32:32-") *
    # tensor memory (addrspace 6) always uses 32-bit pointers
    "p6:32:32-" *
    # alignment of integer types
    "i64:64-i128:128-i256:256-" *
    # alignment of vector types
    "v16:16-v32:32-" *
    # native integer widths
    "n16:32:64"

# libNVVM rejects modules whose layout differs from its own in any way, including in
# spelling out the defaults. it differs from NVPTX's in not aligning i256 to 32 bytes.
nvvm_datalayout() =
    "e-p:64:64:64-p6:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-" *
    "f32:32:32-f64:64:64-f128:128:128-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64-a:8:8"

have_fma(@nospecialize(target::PTXCompilerTarget), T::Type) = true

dwarf_version(target::PTXCompilerTarget) = Int32(2) # Cuda only supports dwarfv2

can_vectorize(job::CompilerJob{PTXCompilerTarget}) = true

param_spill_address_space(@nospecialize(job::CompilerJob{PTXCompilerTarget})) = 1
param_spill_generic_casts(@nospecialize(job::CompilerJob{PTXCompilerTarget}), as::Int) = true

# NVPTX knows `block`, `cluster` and `device`. PTX has no scope for a warp, so use the block
# one for subgroups, like Clang does.
llvm_syncscope(::PTXCompilerTarget, name::String) =
    name in ("subgroup", "workgroup") ? "block" : name

## job

function Base.show(io::IO, @nospecialize(job::CompilerJob{PTXCompilerTarget}))
    print(io, "PTX CompilerJob of ", job.source)
    print(io, " for ", cpu_name(job.config.target))
    job.config.target.backend === :nvptx || print(io, " using ", job.config.target.backend)

    job.config.target.minthreads !== nothing && print(io, ", minthreads=$(job.config.target.minthreads)")
    job.config.target.maxthreads !== nothing && print(io, ", maxthreads=$(job.config.target.maxthreads)")
    job.config.target.blocks_per_sm !== nothing && print(io, ", blocks_per_sm=$(job.config.target.blocks_per_sm)")
    job.config.target.maxregs !== nothing && print(io, ", maxregs=$(job.config.target.maxregs)")
    job.config.target.fastmath && print(io, ", fast math enabled")
    job.config.target.fma_contraction || print(io, ", FMA contraction disabled")
    job.config.target.unsafe_fp_atomics || print(io, ", unsafe FP atomics disabled")
end

const ptx_intrinsics = ("vprintf", "__assertfail", "malloc", "free")
isintrinsic(@nospecialize(job::CompilerJob{PTXCompilerTarget}), fn::String) =
    in(fn, ptx_intrinsics) ||
    # NVVM intrinsics that the in-process LLVM does not know about, e.g. selected by
    # libdevice's __CUDA_ARCH dispatch, are still supported by the external back-end.
    startswith(fn, "llvm.nvvm.")

function finish_module!(@nospecialize(job::CompilerJob{PTXCompilerTarget}),
                        mod::LLVM.Module, entry::LLVM.Function)
    # tell NVVMReflect whether to flush denormals; this mirrors what Clang does
    # for `-fcuda-flush-denormals-to-zero` and is the only `__nvvm_reflect` key
    # LLVM's NVVMReflectPass honors besides `__CUDA_ARCH`. only emit it on the
    # toplevel module that runs through `optimize!`, as sub-modules (the cached
    # runtime, deferred jobs) don't need it and should not get module-level
    # flags that can collide when linked into the toplevel module.
    if job.config.toplevel
        mod.flags["nvvm-reflect-ftz", LLVM.ModuleFlagBehavior.Override] =
            Metadata(ConstantInt(Int32(job.config.target.fastmath ? 1 : 0)))
    end

    # update calling convention
    for f in mod.functions
        # JuliaGPU/GPUCompiler.jl#97
        #f.callconv = LLVM.CallConv.PTXDevice
    end
    if job.config.kernel
        entry.callconv = LLVM.CallConv.PTXKernel
    end

    if job.config.kernel
        # work around bad byval codegen (JuliaGPU/GPUCompiler.jl#92)
        entry = lower_byval(job, mod, entry)

        # emit kernel property annotations into the module. these have to be in
        # place before optimization runs: LLVM's NVPTX target machine registers a
        # PipelineStart EP callback that schedules NVVMIntrRangePass, which calls
        # `getMaxNTID` on every function. That populates a module-keyed
        # `AnnotationCache` entry (empty, because `nvvm.annotations` isn't there
        # yet), and subsequent lookups by the asm printer hit the stale empty
        # entry instead of re-reading the metadata.
        annotations = Metadata[entry]

        # note that the entry is only marked as a kernel through its ptx_kernel calling
        # convention; the "kernel" nvvm.annotation is redundant (the back-end upgrades
        # it to the calling convention), and on LLVM >= 20 even causes miscompilations.

        # launch bounds are emitted in two forms: as nvvm.annotations metadata, consumed
        # by the in-process LLVM's passes (and auto-upgraded by the back-end), and as
        # function attributes, the form modern LLVM consumes directly.

        # expected CTA sizes
        if job.config.target.minthreads !== nothing
            bounds = ntuple(i -> i <= length(job.config.target.minthreads) ?
                                 job.config.target.minthreads[i] : 1, 3)
            for (bound, name) in zip(bounds, (:x, :y, :z))
                append!(annotations, [MDString("reqntid$name"),
                                      ConstantInt(Int32(bound))])
            end
            push!(entry.function_attributes,
                  StringAttribute("nvvm.reqntid", join(bounds, ",")))
        end
        if job.config.target.maxthreads !== nothing
            bounds = ntuple(i -> i <= length(job.config.target.maxthreads) ?
                                 job.config.target.maxthreads[i] : 1, 3)
            for (bound, name) in zip(bounds, (:x, :y, :z))
                append!(annotations, [MDString("maxntid$name"),
                                      ConstantInt(Int32(bound))])
            end
            push!(entry.function_attributes,
                  StringAttribute("nvvm.maxntid", join(bounds, ",")))
        end

        if job.config.target.blocks_per_sm !== nothing
            append!(annotations, [MDString("minctasm"),
                                  ConstantInt(Int32(job.config.target.blocks_per_sm))])
            push!(entry.function_attributes,
                  StringAttribute("nvvm.minctasm", string(job.config.target.blocks_per_sm)))
        end

        if job.config.target.maxregs !== nothing
            append!(annotations, [MDString("maxnreg"),
                                  ConstantInt(Int32(job.config.target.maxregs))])
            push!(entry.function_attributes,
                  StringAttribute("nvvm.maxnreg", string(job.config.target.maxregs)))
        end

        if length(annotations) > 1
            push!(get!(mod.metadata, "nvvm.annotations").operands, MDNode(annotations))
        end
    end

    return entry
end

function prepare_device_ir!(@nospecialize(job::CompilerJob{PTXCompilerTarget}),
                            mod::LLVM.Module)
    # fold `__nvvm_reflect` calls, now that libdevice has been linked. we do this
    # ourselves, and not from the in-process LLVM's NVVMReflectPass (scheduled by the
    # NVPTX TargetMachine's pipeline start callbacks since LLVM 17), because that pass
    # derives `__CUDA_ARCH` from the middle-end subtarget, which cannot represent
    # devices newer than the in-process LLVM. by folding before optimization, at the
    # true target, the built-in pass is left with nothing to do.
    nvvm_reflect!(job, mod)

    # propagate `target.fastmath` as `@fastmath`-everywhere semantics
    # (mirrors nvcc's `--use_fast_math`). post-link so that bodies pulled in
    # from libdevice and the runtime also get the flags.
    if job.config.target.fastmath
        apply_fastmath!(mod)
        # additionally request FTZ on f32: NVPTX' `useF32FTZ` reads
        # `denormal-fp-math-f32` to pick the FTZ variants for
        # fdiv/fsqrt/etc.
        for f in mod.functions
            isdeclaration(f) && continue
            push!(f.function_attributes,
                  StringAttribute("denormal-fp-math-f32",
                                  "preserve-sign,preserve-sign"))
        end
    end
    return
end

function optimize_module!(@nospecialize(job::CompilerJob{PTXCompilerTarget}),
                          mod::LLVM.Module)
    with_llvm_machine(job.config.target) do tm
        # TODO: Use the registered target passes (JuliaGPU/GPUCompiler.jl#450)
        @dispose pb=PassBuilder() begin
            register!(pb, PTXRSqrtFastPass())
            register!(pb, PTXFDivFastPass())
            register!(pb, PTXFSqrtFastPass())
            if optimization_option(job, :fastmath, true)
                add!(pb, PTXRSqrtFastPass())
                add!(pb, PTXFDivFastPass())
                add!(pb, PTXFSqrtFastPass())
            end

            add!(pb, FunctionPassManager()) do fpm
                # needed by GemmKernels.jl-like code
                add!(fpm, SpeculativeExecutionPass())

                # NVPTX's target machine info enables runtime unrolling,
                # but Julia's pass sequence only invokes the simple unroller.
                add!(fpm, LoopUnrollPass(; job.config.opt_level))
                add!(fpm, instcombine_pass(job))        # clean-up redundancy

                # Julia guards the load of a stack object that flows into a phi with a null
                # check, which keeps the object in memory. InstCombine only folds that check
                # once `RemoveJuliaAddrspacesPass` has run, after the last SROA of the main
                # pipeline, so promote the objects it frees here.
                add!(fpm, SROAPass())
                add!(fpm, LoopPassManager(; use_memory_ssa=true)) do lpm
                    add!(lpm, LICMPass())           # the inner runtime check might be
                                                    # outer loop invariant
                end

                # the above loop unroll pass might have unrolled regular, non-runtime nested loops.
                # that code still needs to be optimized (arguably, multiple unroll passes should be
                # scheduled by the Julia optimizer). do so here, instead of re-optimizing entirely.
                if job.config.opt_level == 2
                    add!(fpm, GVNPass())
                elseif job.config.opt_level == 1
                    add!(fpm, EarlyCSEPass())
                end
                add!(fpm, DSEPass())

                add!(fpm, SimplifyCFGPass())
            end

            # get rid of the internalized functions; now possible unused
            add!(pb, GlobalDCEPass())

            run!(pb, mod, tm)
        end
    end
end

function finish_ir!(@nospecialize(job::CompilerJob{PTXCompilerTarget}), mod::LLVM.Module,
                    entry::LLVM.Function)
    # PTX has no atomics on the stack, and NVPTX doesn't legalize them
    lower_local_atomics!(mod)

    target = job.config.target
    if target.unsafe_fp_atomics && target.backend === :nvptx
        annotate_fp_atomics!(mod)
    end

    if job.config.kernel
        # functions that aren't inlined get a generic pointer to a parameter (`cvta.param`),
        # which NVPTX supports from sm_70 with PTX ISA 7.7
        calls = target.backend === :nvvm || (target.cap >= v"7.0" && target.ptx >= v"7.7")
        entry = read_byval_in_place!(job, mod, entry; calls)
    end

    return entry
end

# mirrors `NVPTXCompileOptions` from libnvptx.h
struct NVPTXCompileOptions
    cpu::Cstring
    ptx_major::Cuint
    ptx_minor::Cuint
    is_64bit::Cint
    opt_level::Cint
    fma_contraction::Cint
    verbose::Cint
end

@unlocked function mcgen(@nospecialize(job::CompilerJob{PTXCompilerTarget}),
                         mod::LLVM.Module, format=LLVM.CodeGenFileType.Assembly)
    target = job.config.target
    if target.backend === :nvvm
        if format == LLVM.CodeGenFileType.Object
            return nvvm_codegen(job, mod; lto=true)
        end
        return String(nvvm_codegen(job, mod; lto=false))
    end
    if format != LLVM.CodeGenFileType.Assembly
        error("""The NVPTX back-end only emits PTX assembly;
                 object code (LTO-IR) requires the NVVM back-end (`backend=:nvvm`).""")
    end

    if is_llvmgpu(mod.library)
        return with_llvmgpu_lock() do
            # level 1 leaves eligible multiply-add pairs contractible for ptxas, like nvcc
            LLVM.clopts("-nvptx-fma-level=$(Int(target.fma_contraction))")
            String(llvmgpu_emit(job, mod, format))
        end
    end
    if !isavailable(NVPTX_LLVM_Backend_jll) || !Base.invokelatest(NVPTX_LLVM_Backend_jll.is_available)
        error("NVPTX LLVM back-end not loaded; cannot compile to PTX.")
    end
    backend = ExternalBackend(NVPTX_LLVM_Backend_jll.libnvptx, "NVPTX")

    # the back-end derives the triple and datalayout from these options; unlike `llc`,
    # it rejects unknown processors and PTX versions instead of silently falling back.
    # FMA contraction is requested as `-nvptx-fma-level=1` was: match nvcc by leaving
    # eligible multiply-add pairs contractible for ptxas, unless the target disables it.
    cpu = cpu_name(target)
    ptx = GC.@preserve cpu begin
        options = Ref(NVPTXCompileOptions(Base.unsafe_convert(Cstring, cpu),
                                          target.ptx.major, target.ptx.minor,
                                          Int === Int64, #=opt_level=# 2,
                                          target.fma_contraction, #=verbose=# true))
        external_compile(backend, bitcode(mod), options,
                         "Failed to compile to PTX with the NVPTX back-end")
    end
    return String(ptx)
end


## NVVM back-end

# the newest LLVM whose bitcode libNVVM reads (with `-nvvm-latest`)
const nvvm_max_llvm = 22

# the options for a job whose bitcode is of LLVM `version`, and the architecture they target
function nvvm_options(@nospecialize(job::CompilerJob{PTXCompilerTarget}), version::Integer)
    target = job.config.target
    arch = replace(cpu_name(target), "sm_" => "compute_")

    # earlier versions ignore the synchronization scope and ordering of `atomicrmw`
    if NVVM.toolkit_version() < v"13.5"
        error("""The NVVM back-end requires libNVVM from CUDA 13.5 or later.
                 Earlier versions miscompile atomic operations.""")
    end

    # libNVVM reads bitcode from LLVM 7 for older architectures, unless `-nvvm-latest`
    # selects its current LLVM, which Blackwell and later use by default
    options = ["-arch=$arch"]
    reader = NVVM.llvm_version(arch)
    if reader === nothing
        error("libNVVM does not support $arch.")
    elseif reader < version
        push!(options, "-nvvm-latest")
    end

    # options that tune libNVVM's passes (`-Xopt`, `-Xllc`, `-aggressive-inline`, ...) must
    # never be passed here: libNVVM keeps them for the rest of the process, so they would
    # leak into the compilation of every later job.

    # libNVVM only flushes f32 denormals, as fast math does, when asked to for the whole
    # module (approximate division and square roots are selected by `lower_approx_math!`)
    if target.fastmath
        append!(options, ["-ftz=1", "-prec-div=0", "-prec-sqrt=0"])
    end
    target.fma_contraction || push!(options, "-fma=0")

    # the debug info itself comes from the module's metadata (see `llvm_debug_info`), so
    # these flags only mirror what `nvcc -lineinfo` and `nvcc -G` pass to libNVVM's `cicc`.
    # unlike `-G`, we don't add `-opt=0`: NVPTX also emits debug info for optimized code.
    if job.config.debug_level == 1
        push!(options, "-generate-line-info")
    elseif job.config.debug_level >= 2
        push!(options, "-g")
    end
    return options, arch
end

function nvvm_codegen(@nospecialize(job::CompilerJob{PTXCompilerTarget}), mod::LLVM.Module;
                      lto::Bool)
    if job.config.optimize && job.config.opt_level >= 1
        optimize_nvvm!(mod)
    end
    legalize_nvvm!(mod; lto)

    input = bitcode(mod)
    version = LLVM.version(mod).major
    if version > nvvm_max_llvm
        if !isavailable(LLVMDowngrader_jll)
            error("The NVVM back-end requires the LLVMDowngrader_jll package to compile bitcode of LLVM $version, which should be installed and loaded first.")
        end
        target = downgrade_target(nvvm_max_llvm)
        input = downgrade(input, target)
        version = target.major
    end
    options, arch = nvvm_options(job, version)
    lto && push!(options, "-gen-lto")
    prog = NVVM.Program()
    output = try
        NVVM.add!(prog, input)
        NVVM.compile(prog, options)
    catch err
        err isa NVVM.NVVMError || rethrow()
        path, = dump_failure(".bc" => input)
        error(sprint(showerror, err) *
              "\nIf you think this is a bug, please file an issue and attach $(path).")
    finally
        finalize(prog)
    end

    if !lto
        # libNVVM silently turns calls to intrinsics it doesn't know into calls to external
        # functions, which then fail to link
        unknown = unique(m.captures[1] for m in eachmatch(r"\.extern \.func[^\n]*?\b(llvm\.[\w.]+)",
                                                         String(copy(output))))
        if !isempty(unknown)
            path, = dump_failure(".bc" => input)
            error("libNVVM does not support the intrinsics $(join(unknown, ", ")).\n" *
                  "If you think this is a bug, please file an issue and attach $(path).")
        end
    end

    return output
end

# Julia's loops typically have bounds checks, which add an exit to `noreturn` error
# reporting code. In loops with such an extra exit, libNVVM can keep computing the address
# from the induction variable (`base + i * stride`, a 64-bit multiply) in every iteration,
# where NVPTX's code generator strength-reduces it into an incremented pointer. Running
# LLVM's loop strength reduction before libNVVM recovers that. Without NVPTX's target
# machine it uses LLVM's default cost model, which measured as a net win.
#
# IR sinking would gain a few percent more on some kernels, but is deliberately not run: it
# can move many instructions into the join after a branch (e.g. an inlined `sin` with a slow
# path), keeping their operands live across both paths, and raise register use enough that
# launches of large blocks that work with NVPTX fail.
function optimize_nvvm!(mod::LLVM.Module)
    @dispose pb=PassBuilder() begin
        add!(pb, FunctionPassManager()) do fpm
            add!(fpm, LoopPassManager()) do lpm
                add!(lpm, LoopStrengthReducePass())
            end
        end
        run!(pb, mod)
    end
    return mod
end

# make a module acceptable to libNVVM, which otherwise accepts the same IR as NVPTX
function legalize_nvvm!(mod::LLVM.Module; lto::Bool=false)
    lower_approx_math!(mod)
    drop_branch_weights!(mod)

    # libNVVM requires a version, which libraries like libdevice carry, possibly repeatedly.
    # a module with debug info also needs the version of the debug metadata, or libNVVM
    # rejects it as soon as it's asked to emit debug info (`-g`, `-generate-line-info`).
    versions = get!(mod.metadata, "nvvmir.version")
    if haskey(mod.metadata, "llvm.dbg.cu") && !isempty(mod.metadata["llvm.dbg.cu"].operands)
        (; ir, dbg) = NVVM.ir_version()
        empty!(versions.operands)
        push!(versions.operands,
              MDNode(Metadata[ConstantInt(Int32(ir.major)), ConstantInt(Int32(ir.minor)),
                              ConstantInt(Int32(dbg.major)), ConstantInt(Int32(dbg.minor))]))
    elseif isempty(versions.operands)
        push!(versions.operands,
              MDNode(Metadata[ConstantInt(Int32(2)), ConstantInt(Int32(0))]))
    end

    # NVIDIA's compilers declare the debug metadata version with the `Error` behavior, and
    # nvJitLink refuses to link modules whose flags have different behaviors, so LTO-IR
    # with Julia's `Warning` couldn't be linked with code from NVRTC or nvcc
    if haskey(mod.metadata, "llvm.module.flags")
        flags = mod.metadata["llvm.module.flags"].operands
        updated = map(collect(flags)) do flag
            _, key, val = flag.operands
            String(key) == "Debug Info Version" || return flag
            MDNode(Metadata[ConstantInt(Int32(1)), key, val]) # 1 = Error
        end
        empty!(flags)
        foreach(flag -> push!(flags, flag), updated)
    end

    # nvJitLink links LTO-IR as a whole program, dropping everything that isn't used,
    # including kernels that aren't referenced
    if lto
        kernels = filter(f -> f.callconv == LLVM.CallConv.PTXKernel, collect(mod.functions))
        union!(mod.used, kernels)
    end
    return mod
end

# WORKAROUND: libNVVM from CUDA 13.4 and 13.5 segfaults on loops with a 64-bit induction
# variable whose lower bounds check exits to `unreachable` code, if branch weights say that
# exit is very unlikely. Julia and `annotate_throw_branches!` add such weights.
function drop_branch_weights!(mod::LLVM.Module)
    for f in mod.functions, bb in f.blocks
        md = LLVM.metadata(LLVM.terminator(bb))
        haskey(md, LLVM.MD_prof) && delete!(md, LLVM.MD_prof)
    end
    return mod
end

function llvm_debug_info(@nospecialize(job::CompilerJob{PTXCompilerTarget}))
    # allow overriding the debug info from CUDA.jl
    job.config.target.debuginfo || return LLVM.DebugEmissionKind.NoDebug

    # `ptxas` builds the line table from `.loc` directives, and only reads DWARF sections when
    # generating full debug info. with line tables, LLVM would emit those sections too (which
    # can be most of the PTX), and mark the module as `.target debug`, for which `ptxas`
    # disables optimizations.
    job.config.debug_level == 1 && return LLVM.DebugEmissionKind.DebugDirectivesOnly

    return invoke(llvm_debug_info, Tuple{CompilerJob}, job)
end


## validation

# Atomic operations and fences come from many front-ends (CUDA.jl's atomic functions,
# UnsafeAtomics and Atomix, Enzyme, Julia's atomic intrinsics), so they are validated here,
# on the IR, rather than in any of them. The NVPTX back-end does not reject everything the
# target cannot run: it silently drops a system scope before sm_60, emits PTX that `ptxas`
# or the driver reject, or aborts the process. Validation runs after `lower_syncscopes!`, so
# the scopes are the ones NVPTX knows.
function validate_ir(job::CompilerJob{PTXCompilerTarget}, mod::LLVM.Module,
                     callers=IRCallers())
    errors = IRError[]
    dl = mod.datalayout
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        reason = if is_atomic_memop(inst)
            ptx_atomic_error(job, dl, inst)
        elseif inst isa LLVM.FenceInst
            ptx_syncscope_error(inst, "fence")
        else
            nothing
        end
        reason === nothing && continue
        push!(errors, (reason, backtrace(inst), string(inst)))
        record_callers!(callers, errors[end], inst)
    end
    return errors
end

# the synchronization scopes of NVPTX, as `lower_syncscopes!` leaves them. a cluster is a
# single block on targets without clusters, where NVPTX uses the block scope instead.
const PTX_SYNCSCOPES = ("singlethread", "block", "cluster", "device", "system")

ptx_syncscope_error(@nospecialize(inst::LLVM.Instruction), what="atomic operation") =
    inst.syncscope.name in PTX_SYNCSCOPES ? nothing :
    "$what with synchronization scope $(repr(inst.syncscope.name))"

# Why the target cannot run the atomic memory operation `inst`, or `nothing` if it can.
# Operations PTX has no instruction for (e.g. 8- and 16-bit read-modify-writes, most
# floating-point ones, or `fadd` on older devices) are fine: NVPTX expands them to
# compare-exchange loops.
function ptx_atomic_error(@nospecialize(job::CompilerJob{PTXCompilerTarget}),
                          dl::LLVM.DataLayout, @nospecialize(inst::LLVM.Instruction))
    target = job.config.target
    reason = ptx_syncscope_error(inst)
    reason === nothing || return reason
    system = inst.syncscope.name == "system"

    as = inst.pointer_operand.value_type.addrspace
    if !(as in (0, 1, 3, 7))
        return "atomic operation in address space $as (PTX only supports atomics on generic, global and shared memory)"
    end
    if as == 7 && (target.cap < v"9.0" || target.ptx < v"7.8")
        return "atomic operation on shared::cluster memory (requires compute capability 9.0 and PTX ISA 7.8)"
    end

    # (vectors aren't supported either: integer vectors crash NVPTX 23.1, and PTX only has
    # vector atomics for a few floating-point reductions)
    T = atomic_value_type(inst)
    bits = if T isa LLVM.IntegerType || T isa LLVM.FloatingPointType || T isa LLVM.PointerType
        Int(LLVM.bit_size(dl, T))
    end
    if !(bits in (8, 16, 32, 64) || (bits == 128 && T isa LLVM.IntegerType))
        return "atomic operation on a $(string(T)) value"
    end
    if bits == 128
        if target.cap < v"9.0" || target.ptx < v"8.3"
            return "128-bit atomic operation (requires compute capability 9.0 and PTX ISA 8.3)"
        end
        # (NVPTX emits `.sys` 128-bit atomics with PTX ISA 8.3, which `ptxas` rejects)
        if system && target.ptx < v"8.4"
            return "system-scope 128-bit atomic operation (requires PTX ISA 8.4)"
        end
    end
    if inst.alignment < bits ÷ 8
        return "atomic operation with alignment $(inst.alignment) (requires at least $(bits ÷ 8)-byte alignment)"
    end

    # loads and stores only take a scope from sm_70 on (before, they are volatile accesses,
    # bracketed by `membar`s that support every scope), and shared memory is only visible
    # within a block or cluster, so this only concerns read-modify-writes on other memory
    if system && (inst isa LLVM.AtomicRMWInst || inst isa LLVM.AtomicCmpXchgInst) &&
       !(as in (3, 7))
        if target.cap < v"6.0"
            return "system-scope atomic operation (requires compute capability 6.0; use device scope if system-wide atomicity is not required)"
        elseif !target.system_atomics
            return "system-scope atomic operation (not supported on this platform; use device scope if system-wide atomicity is not required)"
        end
    end

    return nvptx_atomic_error(inst)
end

# Why the NVPTX back-end cannot compile the atomic memory operation `inst`, although the
# target supports it, or `nothing` if it can. These work around bugs in the back-end, and
# should be revisited when updating it.
function nvptx_atomic_error(@nospecialize(inst::LLVM.Instruction))
    # NVPTX's instruction printer aborts on the ordering of the `atom.cas.b128` and
    # `atom.exch.b128` that it legalizes these to (LLVM 23.1, and main as of October 2026)
    T = atomic_value_type(inst)
    if (inst isa LLVM.LoadInst || inst isa LLVM.StoreInst) &&
       inst.ordering == LLVM.AtomicOrdering.SequentiallyConsistent &&
       T isa LLVM.IntegerType && T.width == 128
        return "sequentially-consistent 128-bit atomic load or store (not supported by the NVPTX back-end)"
    end
    return nothing
end


## atomics on local memory

# PTX only has atomic instructions, and atomic (relaxed, acquire or release) loads and
# stores, for global and shared memory, and for generic addresses of those. On the stack
# (local memory) they are undefined: Pascal GPUs fail with CUDA_ERROR_INVALID_ADDRESS_SPACE,
# which leaves the context unusable, and ptxas rejects the `atom.local` that NVPTX selects
# for a `cmpxchg` on an `alloca`. NVPTX only demotes `atomicrmw` on pointers it knows to be
# local, and only when optimizing.
#
# Atomics on the stack are common nonetheless, e.g., on objects that Julia's `AllocOpt`
# moved there, or in code from Enzyme, which accumulates into the shadow of an argument with
# an atomic when it cannot see where the argument points, e.g., to a stack slot of the
# caller (Enzyme.jl#428). Since no other thread can access a thread's stack, plain accesses
# behave the same, so `lower_local_atomics!`, like NVIDIA's libcu++:
# - replaces atomics on the thread's own memory by plain accesses;
# - checks at run time whether an atomic on a generic pointer that may point to the stack
#   does, and then performs the plain accesses instead (see `guard_local_atomic!`).
#
# `unordered` loads and stores aren't checked: Julia uses them for every access to a heap
# reference, and NVPTX only lowers them to instructions that local memory doesn't support
# (`ld.relaxed` and `st.relaxed`) from sm_70 on, which hasn't been seen to fail.

# Is `ptr` known to point to the thread's own memory?
ptx_thread_private(@nospecialize(ptr::LLVM.Value)) =
    ptr.value_type.addrspace == #=local=# 5 || is_thread_private(ptr)

# Can `ptr` point to local memory? Generic pointers can, unless every object they can be
# derived from is in another address space.
function ptx_may_be_local(@nospecialize(ptr::LLVM.Value))
    seen = Set{LLVM.Value}()
    worklist = LLVM.Value[ptr]
    while !isempty(worklist)
        val = pop!(worklist)
        val in seen && continue
        push!(seen, val)
        as = val.value_type.addrspace
        if as == #=local=# 5
            return true
        elseif as != #=generic=# 0 || val isa LLVM.GlobalVariable
            continue
        elseif val isa LLVM.GetElementPtrInst || val isa LLVM.BitCastInst ||
               val isa LLVM.AddrSpaceCastInst
            push!(worklist, val.operands[1])
        elseif val isa LLVM.ConstantExpr &&
               val.opcode in (LLVM.Opcode.GetElementPtr, LLVM.Opcode.BitCast,
                              LLVM.Opcode.AddrSpaceCast)
            push!(worklist, val.operands[1])
        elseif val isa LLVM.PHIInst
            append!(worklist, first.(val.incoming))
        elseif val isa LLVM.SelectInst
            push!(worklist, val.operands[2], val.operands[3])
        else
            return true
        end
    end
    return false
end

# Does the `!noalias.addrspace` metadata of `inst` rule out that it accesses local memory?
# `guard_local_atomic!` adds it to the atomic it keeps for other memory.
function excludes_local(@nospecialize(inst::LLVM.Instruction))
    haskey(inst.metadata, "noalias.addrspace") || return false
    md = inst.metadata["noalias.addrspace"]
    bounds = [convert(Int, Value(op)) % UInt32 for op in md.operands]
    # (pairs of half-open ranges, which can wrap around)
    return any(1:2:length(bounds)) do i
        lo, hi = bounds[i], bounds[i+1]
        lo <= hi ? lo <= 5 < hi : (5 >= lo || 5 < hi)
    end
end

# Replace the atomic memory operation `inst` by a call to a function that checks whether
# its pointer points to local memory, and then performs it with plain accesses, or atomically
# otherwise. The function is meant to be inlined (it is `alwaysinline`).
function guard_local_atomic!(@nospecialize(inst::LLVM.Instruction))
    mod = LLVM.parent(LLVM.parent(LLVM.parent(inst)))
    args = collect(inst.operands)
    T = inst.value_type
    ft = LLVM.FunctionType(T, LLVMType[arg.value_type for arg in args])
    f = LLVM.Function(mod, "gpucompiler.local_atomic", ft)
    f.linkage = LLVM.Linkage.Internal
    push!(f.function_attributes, EnumAttribute(:alwaysinline))

    # the operation, on the arguments of the function. the clones would refer to the debug
    # info of the caller, so they get the location of the call when inlined instead.
    local_atomic, other_atomic = copy(inst), copy(inst)
    for clone in (local_atomic, other_atomic)
        clone.debug_location = nothing
        for (i, param) in enumerate(f.parameters)
            clone.operands[i] = param
        end
    end
    other_atomic.metadata["noalias.addrspace"] =
        MDNode(Metadata[ConstantInt(Int32(5)), ConstantInt(Int32(6))])

    isspacep = LLVM.Function(mod, LLVM.Intrinsic("llvm.nvvm.isspacep.local"))
    isspacep_ft = isspacep.function_type
    @dispose builder=IRBuilder() begin
        entry = BasicBlock(f, "entry")
        local_block = BasicBlock(f, "local")
        other_block = BasicBlock(f, "other")
        exit = BasicBlock(f, "exit")

        position!(builder, LLVM.at_end(entry))
        # (the intrinsic takes an `i8*` with typed pointers)
        ptr = f.parameters[inst isa LLVM.StoreInst ? 2 : 1]
        T_ptr = only(isspacep_ft.parameters)
        ptr = ptr.value_type == T_ptr ? ptr : bitcast!(builder, ptr, T_ptr)
        is_local = call!(builder, isspacep_ft, isspacep, [ptr])
        br!(builder, is_local, local_block, other_block)

        for (block, atomic) in ((local_block, local_atomic), (other_block, other_atomic))
            move!(atomic, LLVM.at_end(block))
            position!(builder, LLVM.at_end(block))
            br!(builder, exit)
        end

        position!(builder, LLVM.at_end(exit))
        if T isa LLVM.VoidType
            ret!(builder)
        else
            result = phi!(builder, T)
            append!(result.incoming, Tuple{LLVM.Value,BasicBlock}[(local_atomic, local_block),
                                                                  (other_atomic, other_block)])
            ret!(builder, result)
        end
    end
    # (after building the users of its result, which lowering replaces)
    demote_private_atomic!(local_atomic)

    @dispose builder=IRBuilder() begin
        position!(builder, LLVM.before(inst))
        call = call!(builder, ft, f, args)
        call.debug_location = inst.debug_location
        T isa LLVM.VoidType || replace_uses!(inst, call)
    end
    erase!(inst)
    return
end

function lower_local_atomics!(mod::LLVM.Module)
    changed = false
    @tracepoint "lower local atomics" begin

    atomics = LLVM.Instruction[inst for f in mod.functions for bb in f.blocks
                               for inst in bb.instructions if is_atomic_memop(inst)]
    guarded = false
    for inst in atomics
        if ptx_thread_private(inst.pointer_operand)
            demote_private_atomic!(inst)
            changed = true
        elseif (inst isa LLVM.LoadInst || inst isa LLVM.StoreInst) &&
               inst.ordering == LLVM.AtomicOrdering.Unordered
            continue
        elseif ptx_may_be_local(inst.pointer_operand) && !excludes_local(inst)
            guard_local_atomic!(inst)
            changed = guarded = true
        end
    end

    # inline the checks (the pass removes the functions)
    if guarded
        @dispose pb=PassBuilder() begin
            add!(pb, AlwaysInlinerPass())
            run!(pb, mod)
        end
    end

    end
    return changed
end


## floating-point atomics

# PTX's `atom.add.f32` flushes subnormals to zero on global memory, but not on shared
# memory, while its other floating-point formats never flush. Since LLVM 24
# (llvm/llvm-project#231429), NVPTX only selects the instruction when that matches the
# function's denormal mode, and otherwise expands the operation into a compare-and-swap
# loop, unless the operation carries `!atomic.ignore.denormal.mode`. Clang attaches it for
# CUDA C's `atomicAdd`; `annotate_fp_atomics!` attaches it to every such operation, whichever
# front-end emitted it, which keeps the native instruction older versions of LLVM selected.
# (Earlier versions of LLVM don't know the metadata, and ignore it.)
function annotate_fp_atomics!(mod::LLVM.Module)
    changed = false
    @tracepoint "annotate floating-point atomics" begin

    md = MDNode(Metadata[])
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        inst isa LLVM.AtomicRMWInst || continue
        inst.binop in (LLVM.AtomicRMWBinOp.FAdd, LLVM.AtomicRMWBinOp.FSub) || continue
        # (NVPTX implements `fsub` as the `fadd` of the negated value)
        inst.value_type isa LLVM.FloatType || continue
        haskey(inst.metadata, "atomic.ignore.denormal.mode") && continue
        inst.metadata["atomic.ignore.denormal.mode"] = md
        changed = true
    end

    end
    return changed
end


## LLVM passes

# Replace occurrences of __nvvm_reflect("foo") and llvm.nvvm.reflect with an integer.
#
# This matches LLVM's NVVMReflectPass: `__CUDA_ARCH` is derived from the target
# capability, `__CUDA_FTZ` is read from the `nvvm-reflect-ftz` module flag, and every
# other key folds to 0. Knobs like denormal flushing or FMAD contraction must be
# configured through module flags or LLVM fast-math flags, not here. The exceptions are
# `__CUDA_PREC_SQRT` and `__CUDA_PREC_DIV`, which select precise libdevice implementations
# unless fast math is enabled, like nvcc does (LLVM defaults these to approximations).
const NVVM_REFLECT_FUNCTION = "__nvvm_reflect"
function nvvm_reflect!(@nospecialize(job::CompilerJob), mod::LLVM.Module)
    changed = false
    @tracepoint "nvvmreflect" begin

    # Only the top-level module carries `nvvm-reflect-ftz`. When preparing a library
    # function on its own, use the same value `finish_module!` sets there.
    ftz_val = Int(job.config.target.fastmath)
    if haskey(mod.flags, "nvvm-reflect-ftz")
        flag = mod.flags["nvvm-reflect-ftz"]
        if flag isa LLVM.ConstantAsMetadata
            c = LLVM.Value(flag)
            if c isa ConstantInt
                ftz_val = Int(convert(Int64, c))
            end
        end
    end

    # the intrinsic is what clang's `__nvvm_reflect` builtin lowers to; it was overloaded
    # on the pointer type before LLVM 17 (e.g. `llvm.nvvm.reflect.p0i8`)
    reflect_functions = filter(collect(mod.functions)) do f
        fn = LLVM.name(f)
        fn == NVVM_REFLECT_FUNCTION || fn == "llvm.nvvm.reflect" ||
            startswith(fn, "llvm.nvvm.reflect.")
    end
    for reflect_function in reflect_functions
        isdeclaration(reflect_function) || error("_reflect function should not have a body")
        reflect_typ = reflect_function.function_type.return_type
        isa(reflect_typ, LLVM.IntegerType) || error("_reflect's return type should be integer")

        to_remove = []
        for use in reflect_function.uses
            call = use.user
            isa(call, LLVM.CallInst) || continue
            if length(call.operands) != 2
                @error """Unrecognized format of __nvvm_reflect call:
                          $(string(call))
                          Wrong number of operands: expected 2, got $(length(call.operands))."""
                continue
            end

            # decode the string argument, which can be wrapped in casts (e.g. clang puts the
            # string in the constant address space) and, with typed pointers, zero-index GEPs
            sym = strip_pointer_casts(call.operands[1])
            if !isa(sym, LLVM.GlobalVariable)
                @safe_error """Unrecognized format of __nvvm_reflect call:
                               $(string(call))
                               Operand should be a global variable, got a $(nameof(typeof(sym))). Please file an issue."""
                continue
            end
            sym_op = sym.initializer
            if sym_op === nothing || !isstring(sym_op)
                @safe_error """Unrecognized format of __nvvm_reflect call:
                               $(string(call))
                               Operand should be a constant string, got a $(nameof(typeof(sym_op))). Please file an issue."""
                continue
            end
            reflect_arg = chop(String(sym_op))  # without the terminating NUL

            # match LLVM's NVVMReflectPass: unknown keys fold to 0.
            reflect_val = if reflect_arg == "__CUDA_ARCH"
                ConstantInt(reflect_typ,
                            job.config.target.cap.major*100 + job.config.target.cap.minor*10)
            elseif reflect_arg == "__CUDA_FTZ"
                ConstantInt(reflect_typ, ftz_val)
            elseif reflect_arg == "__CUDA_PREC_SQRT" || reflect_arg == "__CUDA_PREC_DIV"
                ConstantInt(reflect_typ, !job.config.target.fastmath)
            else
                ConstantInt(reflect_typ, 0)
            end

            replace_uses!(call, reflect_val)
            push!(to_remove, call)
            changed = true
        end

        # remove the calls to the function
        for val in to_remove
            @assert isempty(val.uses)
            erase!(val)
        end

        # maybe also delete the function
        if isempty(reflect_function.uses)
            erase!(reflect_function)
        end
    end

    end
    return changed
end

# The passes below rewrite `afn`-flagged f64 operations to NVPTX' fast lowerings.
# `apply_fastmath!` propagates job-wide `target.fastmath=true` as per-instruction
# `afn`, so a single flag check covers both per-call `@fastmath` and the job toggle.
# We emit NVPTX intrinsics by name (rather than libdevice `__nv_*`) so this doesn't
# depend on which libdevice symbols got linked in.
#
# Only f64 needs this: the back-end natively honors `afn` for f32 fdiv/sqrt/rsqrt
# (selecting the FTZ variants based on the `denormal-fp-math-f32` attribute), but
# lacks fast f64 lowerings. There is no hardware fast f64 div/sqrt, and the f64
# `rsqrt.approx.d` instruction is not selected for `1/sqrt(x)` upstream (NVPTX'
# `getSqrtEstimate` does not consult per-instruction `afn`, only the
# "reciprocal-estimates" function attribute).
#
# `PTXRSqrtFastPass` must run first: the rsqrt pattern (`fdiv afn 1.0, sqrt afn x`)
# spans an fdiv and a sqrt, so it has to claim both operands before the per-op
# passes below eat them.

# Rewrite `fdiv afn 1.0, sqrt afn(x)` on f64 to `nvvm.rsqrt.approx.d(x)`.
function ptx_rsqrt_fast!(mod::LLVM.Module)
    changed = false
    @tracepoint "ptx-rsqrt-fast" begin

    f64 = LLVM.DoubleType()

    # collect first to avoid mutation-during-iteration
    to_replace = Tuple{LLVM.FDivInst, LLVM.CallInst}[]
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        inst isa LLVM.FDivInst || continue
        inst.value_type == f64 || continue
        inst.fast_math.afn || continue

        # numerator must be the constant 1.0
        lhs = inst.operands[1]
        lhs isa LLVM.ConstantFP || continue
        convert(Float64, lhs) == 1.0 || continue

        # denominator must be an `afn`-flagged `llvm.sqrt.f64` call
        rhs = inst.operands[2]
        rhs isa LLVM.CallInst || continue
        callee = rhs.called_operand
        callee isa LLVM.Function || continue
        callee.name == "llvm.sqrt.f64" || continue
        rhs.fast_math.afn || continue

        push!(to_replace, (inst, rhs))
    end
    isempty(to_replace) && return false

    # declare intrinsics by name so LLVM keeps the exact non-overloaded names;
    # LLVM.Intrinsic + type params would mangle to *.f64, unrecognized by NVPTX.
    fns = mod.functions
    declare(name, ft) = get!(() -> LLVM.Function(mod, name, ft), fns, name)
    f64_ft = LLVM.FunctionType(f64, [f64])
    rsqrt_f64 = declare("llvm.nvvm.rsqrt.approx.d", f64_ft)

    @dispose builder=IRBuilder() begin
        for (fdiv, sqrt_call) in to_replace
            x = sqrt_call.operands[1]
            position!(builder, LLVM.before(fdiv))

            replacement = call!(builder, f64_ft, rsqrt_f64, [x])

            replace_uses!(fdiv, replacement)
            erase!(fdiv)
            # sqrt may still be used elsewhere; only clean it up if dead now.
            if isempty(sqrt_call.uses)
                erase!(sqrt_call)
            end
            changed = true
        end
    end

    end # @tracepoint
    return changed
end
PTXRSqrtFastPass() = ModulePass("ptx-rsqrt-fast", ptx_rsqrt_fast!)

# Rewrite `afn`-flagged f64 `fdiv` to `rcp.approx.ftz.d` + one Newton step
# (there is no native fast f64 fdiv).
function ptx_fdiv_fast!(mod::LLVM.Module)
    changed = false
    @tracepoint "ptx-fdiv-fast" begin

    f64 = LLVM.DoubleType()

    # collect first to avoid mutation-during-iteration
    to_replace = LLVM.FDivInst[]
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        inst isa LLVM.FDivInst || continue
        inst.value_type == f64 || continue
        inst.fast_math.afn || continue
        push!(to_replace, inst)
    end
    isempty(to_replace) && return false

    fns = mod.functions
    declare(name, ft) = get!(() -> LLVM.Function(mod, name, ft), fns, name)
    f64_ft1 = LLVM.FunctionType(f64, [f64])
    rcp_f64 = declare("llvm.nvvm.rcp.approx.ftz.d", f64_ft1)
    fma_ft  = LLVM.FunctionType(f64, [f64, f64, f64])
    fma_f64 = declare("llvm.fma.f64", fma_ft)
    one_f64 = ConstantFP(f64, 1.0)

    @dispose builder=IRBuilder() begin
        for inst in to_replace
            lhs, rhs = inst.operands[1], inst.operands[2]
            position!(builder, LLVM.before(inst))

            inv_y   = call!(builder, f64_ft1, rcp_f64, [rhs])
            neg_rhs = fneg!(builder, rhs)
            # Newton refinement, matching CUDA.jl's `FastMath.inv_fast(::Float64)`
            e       = call!(builder, fma_ft, fma_f64, [inv_y, neg_rhs, one_f64])
            e       = call!(builder, fma_ft, fma_f64, [e, e, e])
            inv_ref = call!(builder, fma_ft, fma_f64, [e, inv_y, inv_y])
            replacement = fmul!(builder, lhs, inv_ref)

            replace_uses!(inst, replacement)
            erase!(inst)
            changed = true
        end
    end

    end # @tracepoint
    return changed
end
PTXFDivFastPass() = ModulePass("ptx-fdiv-fast", ptx_fdiv_fast!)

# Rewrite `afn`-flagged `llvm.sqrt.f64` to `rcp.approx.ftz.d(rsqrt.approx.d(x))`
# (there is no native fast f64 sqrt; this matches NVPTX' `getSqrtEstimate`).
function ptx_fsqrt_fast!(mod::LLVM.Module)
    changed = false
    @tracepoint "ptx-fsqrt-fast" begin

    f64 = LLVM.DoubleType()

    to_replace = LLVM.CallInst[]
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        inst isa LLVM.CallInst || continue
        callee = inst.called_operand
        callee isa LLVM.Function || continue
        callee.name == "llvm.sqrt.f64" || continue
        inst.fast_math.afn || continue
        push!(to_replace, inst)
    end
    isempty(to_replace) && return false

    fns = mod.functions
    declare(name, ft) = get!(() -> LLVM.Function(mod, name, ft), fns, name)
    f64_ft = LLVM.FunctionType(f64, [f64])
    rcp_f64   = declare("llvm.nvvm.rcp.approx.ftz.d", f64_ft)
    rsqrt_f64 = declare("llvm.nvvm.rsqrt.approx.d",   f64_ft)

    @dispose builder=IRBuilder() begin
        for inst in to_replace
            x = inst.operands[1]
            position!(builder, LLVM.before(inst))

            rsqrt = call!(builder, f64_ft, rsqrt_f64, [x])
            replacement = call!(builder, f64_ft, rcp_f64, [rsqrt])

            replace_uses!(inst, replacement)
            erase!(inst)
            changed = true
        end
    end

    end # @tracepoint
    return changed
end
PTXFSqrtFastPass() = ModulePass("ptx-fsqrt-fast", ptx_fsqrt_fast!)

# libNVVM ignores the `afn` flag, only approximating f32 division and square roots when
# asked to for the entire module (`-prec-div=0`, `-prec-sqrt=0`, and then with the slower
# `div.full`), so select the approximate instructions as NVPTX does
function lower_approx_math!(mod::LLVM.Module)
    f32 = LLVM.FloatType()
    is_f32(T) = T == f32 || (T isa LLVM.VectorType && T.element_type == f32)
    function is_approx_sqrt(inst)
        inst isa LLVM.CallInst || return false
        callee = inst.called_operand
        callee isa LLVM.Function && startswith(callee.name, "llvm.sqrt.") &&
            is_f32(inst.value_type) && inst.fast_math.afn
    end
    divisions = LLVM.Instruction[]
    square_roots = LLVM.Instruction[]
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        if inst isa LLVM.FDivInst
            is_f32(inst.value_type) && inst.fast_math.afn && push!(divisions, inst)
        elseif is_approx_sqrt(inst)
            push!(square_roots, inst)
        end
    end
    isempty(divisions) && isempty(square_roots) && return false

    fns = mod.functions
    declare(name, ft) = get!(() -> LLVM.Function(mod, name, ft), fns, name)
    unary = LLVM.FunctionType(f32, [f32])
    binary = LLVM.FunctionType(f32, [f32, f32])
    @dispose builder=IRBuilder() begin
        # replace `inst` by applying the scalar intrinsics to each of its lanes, where
        # `lane(v)` gives the current lane of a value of the same type
        function replace_lanes!(f, inst)
            suffix = flushes_f32_denormals(LLVM.parent(LLVM.parent(inst))) ? ".ftz.f" : ".f"
            intrinsic(name, ft) = declare("llvm.nvvm.$name.approx$suffix", ft)
            position!(builder, LLVM.before(inst))
            T = inst.value_type
            replacement = if T isa LLVM.VectorType
                vec = LLVM.UndefValue(T)
                for i in 0:T.length-1
                    idx = ConstantInt(Int32(i))
                    lane = f(intrinsic, v -> extract_element!(builder, v, idx))
                    vec = insert_element!(builder, vec, lane, idx)
                end
                vec
            else
                f(intrinsic, identity)
            end
            replace_uses!(inst, replacement)
            erase!(inst)
        end

        # divisions first, so that a reciprocal can use the operand of the square root it
        # divides by, as NVPTX selects a single `rsqrt` for that
        for inst in divisions
            lhs, rhs = inst.operands
            replace_lanes!(inst) do intrinsic, lane
                numerator = lane(lhs)
                if numerator isa LLVM.ConstantFP && convert(Float32, numerator) == 1f0
                    if is_approx_sqrt(rhs)
                        call!(builder, unary, intrinsic("rsqrt", unary),
                              [lane(rhs.operands[1])])
                    else
                        call!(builder, unary, intrinsic("rcp", unary), [lane(rhs)])
                    end
                else
                    call!(builder, binary, intrinsic("div", binary), [numerator, lane(rhs)])
                end
            end
        end

        for inst in square_roots
            # only used by reciprocals, which became an `rsqrt`
            if isempty(inst.uses)
                erase!(inst)
                continue
            end
            x = inst.operands[1]
            replace_lanes!(inst) do intrinsic, lane
                call!(builder, unary, intrinsic("sqrt", unary), [lane(x)])
            end
        end
    end
    return true
end

# does a function flush f32 denormals, per its denormal mode attributes?
function flushes_f32_denormals(f::LLVM.Function)
    attrs = f.function_attributes
    # LLVM 23 replaced the string attributes by `denormal_fpenv`, which packs the output
    # and input modes of all types and of f32 in four 2-bit fields
    attr = get(attrs, :denormal_fpenv, nothing)
    if attr !== nothing
        output = (LLVM.value(attr) >> 4) & 0x3
        return output in (1, 2)     # preserve-sign, positive-zero
    end
    for kind in ("denormal-fp-math-f32", "denormal-fp-math")
        attr = get(attrs, kind, nothing)
        attr === nothing && continue
        output = first(split(LLVM.value(attr), ','))
        return output in ("preserve-sign", "positive-zero")
    end
    return false
end
