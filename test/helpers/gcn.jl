module GCN

using ..GPUCompiler
import GPUToolbox
import LLVM
import ..TestRuntime

struct CompilerParams <: AbstractCompilerParams
    patch::Bool
    exception_sites::Bool
    CompilerParams(patch::Bool=false, exception_sites::Bool=false) = new(patch, exception_sites)
end
GPUCompiler.runtime_module(::CompilerJob{<:Any,CompilerParams}) = TestRuntime
GPUCompiler.uses_exception_sites(@nospecialize(job::CompilerJob{GCNCompilerTarget,CompilerParams})) =
    job.config.params.exception_sites

# `patch=true` keeps relocations symbolic (as AMDGPU.jl does); plain jobs resolve them in IR.
GPUCompiler.relocation_lowering(@nospecialize(job::CompilerJob{<:Any,CompilerParams})) =
    job.config.params.patch ? :patch : :bake

function create_job(@nospecialize(func), @nospecialize(types); dev_isa="gfx900",
                    backend::Symbol=:external,
                    minthreads=nothing, maxthreads=nothing,
                    patch::Bool=false, exception_sites::Bool=false, kwargs...)
    config_kwargs, kwargs = GPUToolbox.partition_kwargs(kwargs, GPUCompiler.CONFIG_KWARGS)
    source = methodinstance(typeof(func), Base.to_tuple_type(types), Base.get_world_counter())
    target = GCNCompilerTarget(; dev_isa, backend, minthreads, maxthreads)
    params = CompilerParams(patch, exception_sites)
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
