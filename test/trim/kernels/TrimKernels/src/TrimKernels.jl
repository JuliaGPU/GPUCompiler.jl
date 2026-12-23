# two back-ends that return the code of a kernel instead of launching it, and some kernels
module TrimKernels

using GPUCompiler
import NVPTX_LLVM_Backend_jll

module Runtime
    signal_exception() = return
    malloc(sz) = C_NULL
    report_oom(sz) = return
    report_exception(ex) = return
    report_exception_name(ex) = return
    report_exception_frame(idx, func, file, line) = return
end

struct Params <: AbstractCompilerParams end
GPUCompiler.runtime_module(::CompilerJob{<:Any,Params}) = Runtime

struct PTXOptions{sm} end
struct NativeOptions end
struct UnknownOptions end

target(::Type{PTXOptions{sm}}) where {sm} =
    PTXCompilerTarget(; cap=VersionNumber(sm ÷ 10, sm % 10), ptx=v"7.0")
target(::Type{NativeOptions}) = NativeCompilerTarget()

@noinline function compile_kernel(::Type{O}, ::Type{F}, @nospecialize(tt::Type)) where {O,F}
    config = CompilerConfig(target(O), Params(); debug_level=0)
    world = GPUCompiler.tls_world_age()
    source = methodinstance(F, tt, GPUCompiler.method_table_view(config, world))
    return GPUCompiler.invoke_compiler(CompilerJob(source, config, world)) do job
        GPUCompiler.compile(:asm, job) do asm, meta
            asm
        end
    end::String
end

GPUCompiler.prebuilt_image(::Type{O}, ft, tt) where {O<:Union{PTXOptions,NativeOptions}} =
    compile_kernel(O, ft, tt)

kernel_convert(x) = x
kernel_convert(x::Vector) = pointer(x)

@inline launch(::Type{O}, f, args...) where {O} =
    kernel(O, f, Tuple{map(x -> Core.Typeof(kernel_convert(x)), args)...})

@inline function kernel(::Type{O}, f::F, tt::Type) where {O,F}
    image = GPUCompiler.prebuilt_kernel(F, tt, O)
    image === nothing && return compile_kernel(O, F, tt)
    # like a back-end that needs to initialize the module of a prebuilt kernel
    O === NativeOptions && F !== typeof(setup_kernel) && launch(O, setup_kernel)
    return image
end

setup_kernel() = return
fill_kernel(p, x) = (unsafe_store!(p, x); return)
invalid_kernel(p) = unsafe_load(p)

ptx_image() = launch(PTXOptions{70}, fill_kernel, Int[0], 1)
ptx80_image() = launch(PTXOptions{80}, fill_kernel, Float32[0], 1f0)
native_image() = launch(NativeOptions, fill_kernel, Int[0], 1)
closure_image(a) = launch(PTXOptions{70}, p -> (unsafe_store!(p, a); return), Int[0])

# launches that can't be compiled ahead of time
const signatures = (Tuple{Ptr{Int},Int}, Tuple{Ptr{Float64},Float64})
uninferrable(i) = kernel(PTXOptions{70}, fill_kernel, signatures[i])
unknown_options() = launch(UnknownOptions, fill_kernel, Int[0], 1)
invalid() = launch(PTXOptions{70}, invalid_kernel, Int[0])

end
