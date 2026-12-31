module PTX

using ..GPUCompiler
import GPUToolbox
import LLVM
import NVVM
import ..TestRuntime

struct CompilerParams <: AbstractCompilerParams
    patch::Bool
    exception_sites::Bool
    opaque_strings::Bool
    CompilerParams(patch::Bool=false, exception_sites::Bool=false,
                   opaque_strings::Bool=false) = new(patch, exception_sites, opaque_strings)
end

PTXCompilerJob = CompilerJob{PTXCompilerTarget,CompilerParams}

# the NVVM back-end needs libNVVM from CUDA 13.5+. jobs target Blackwell (sm_100) by
# default, for which libNVVM reads current bitcode without `-nvvm-latest`.
nvvm_available() = NVVM.is_available() && NVVM.toolkit_version() >= v"13.5"
default_cap(backend) = backend === :nvvm ? v"10.0" : v"7.0"

GPUCompiler.uses_exception_sites(@nospecialize(job::PTXCompilerJob)) =
    job.config.params.exception_sites

# `patch=true` keeps relocations symbolic (as CUDA.jl does); plain jobs resolve them in IR.
GPUCompiler.relocation_lowering(@nospecialize(job::PTXCompilerJob)) =
    job.config.params.patch ? :patch : :bake

# `opaque_strings=true` lets code pass String constants along (as a back-end that hands them
# back to the host would)
GPUCompiler.is_opaque_constant(@nospecialize(job::PTXCompilerJob), @nospecialize(value)) =
    job.config.params.opaque_strings && value isa String

struct PTXKernelState
    data::Int64
end
GPUCompiler.kernel_state_type(@nospecialize(job::PTXCompilerJob)) = PTXKernelState
@inline @generated kernel_state() = GPUCompiler.kernel_state_value(PTXKernelState)

# a version of the test runtime that has some side effects, loading the kernel state
# (so that we can test if kernel state arguments are appropriately optimized away)
module PTXTestRuntime
    using ..GPUCompiler
    import ..PTXKernelState

    function signal_exception()
        kernel_state()
        return
    end

    # loads the kernel state too, and stores the id where tests can find it in the IR
    import ..kernel_state as get_kernel_state
    function exception_site(id)
        unsafe_store!(reinterpret(Ptr{Int32}, get_kernel_state().data), id)
        return
    end

    # dummy methods
    # HACK: if malloc returns 0 or traps, all calling functions (like jl_box_*)
    #       get reduced to a trap, which really messes with our test suite.
    malloc(sz) = Ptr{Cvoid}(Int(0xDEADBEEF))
    report_oom(sz) = return
    report_exception(ex) = return
    report_exception_name(ex) = return
    report_exception_frame(idx, func, file, line) = return
end
GPUCompiler.runtime_module(::PTXCompilerJob) = PTXTestRuntime

function create_job(@nospecialize(func), @nospecialize(types);
                    backend=:nvptx, cap=default_cap(backend), ptx=v"6.0",
                    feature_set=:baseline, toolchain=:julia,
                    minthreads=nothing, maxthreads=nothing,
                    blocks_per_sm=nothing, maxregs=nothing,
                    fastmath=false, fma_contraction=true, system_atomics=true,
                    unsafe_fp_atomics=true,
                    target_debuginfo::Bool=false,
                    patch::Bool=false,
                    exception_sites::Bool=false, opaque_strings::Bool=false, kwargs...)
    config_kwargs, kwargs = GPUToolbox.partition_kwargs(kwargs, GPUCompiler.CONFIG_KWARGS)
    source = methodinstance(typeof(func), Base.to_tuple_type(types), Base.get_world_counter())
    target = PTXCompilerTarget(; cap, ptx, feature_set, toolchain, backend,
                                 minthreads, maxthreads, blocks_per_sm, maxregs,
                                 fastmath, fma_contraction, system_atomics, unsafe_fp_atomics,
                                 # `debuginfo` is the reflection keyword (`code_llvm`)
                                 debuginfo=target_debuginfo)
    params = CompilerParams(patch, exception_sites, opaque_strings)
    config = CompilerConfig(target, params; kernel=false, config_kwargs...)
    CompilerJob(source, config), kwargs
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
