# a back-end that returns the code of a kernel instead of launching it, and some launches
module PrebuiltKernels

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

function compile(ft::Type, tt::Type)
    target = PTXCompilerTarget(; cap=v"7.0", ptx=v"7.0")
    config = CompilerConfig(target, Params(); debug_level=0)
    world = GPUCompiler.tls_world_age()
    source = methodinstance(ft, tt, GPUCompiler.method_table_view(config, world))
    return GPUCompiler.invoke_compiler(CompilerJob(source, config, world)) do job
        GPUCompiler.compile(:asm, job) do asm, meta
            asm
        end
    end::String
end

struct Linker
    ft::Type
    tt::Type
end
(l::Linker)() = "compiled: " * compile(l.ft, l.tt)

mutable struct PrebuiltKernel
    const asm::String
end
GPUCompiler.prebuilt_type(::Type{Linker}) = PrebuiltKernel
GPUCompiler.prebuild(::Type{Linker}, ft::Type, tt::Type, ::Type{Int}) =
    PrebuiltKernel(compile(ft, tt))

const loads = Threads.Atomic{Int}(0)
function GPUCompiler.load_prebuilt(kernel::PrebuiltKernel, key::Int)
    Threads.atomic_add!(loads, 1)
    return "prebuilt for $key: " * kernel.asm
end

kernel(f::F, tt::Type, key) where {F} =
    GPUCompiler.cached_lookup(Linker(F, tt), String, F, tt, key)

fill_kernel(p, x) = (unsafe_store!(p, x); return)
invalid_kernel(p) = unsafe_load(p)

launch_int(key) = kernel(fill_kernel, Tuple{Ptr{Int},Int}, key)
launch_float(key) = kernel(fill_kernel, Tuple{Ptr{Float32},Float32}, key)
launch_invalid(key) = kernel(invalid_kernel, Tuple{Ptr{Int}}, key)

struct OtherLinker end
(::OtherLinker)() = ""
launch_unsupported(key) =
    GPUCompiler.cached_lookup(OtherLinker(), String, typeof(fill_kernel), Tuple{}, key)

# a back-end that says it supports prebuilt kernels, but returns something else
struct WrongLinker end
(::WrongLinker)() = ""
GPUCompiler.prebuilt_type(::Type{WrongLinker}) = PrebuiltKernel
GPUCompiler.prebuild(::Type{WrongLinker}, ft::Type, tt::Type, ::Type{Int}) = "not a kernel"
launch_wrong(key) =
    GPUCompiler.cached_lookup(WrongLinker(), String, typeof(fill_kernel), Tuple{}, key)

# what JuliaC passes to the hooks for a function
function collected(f, types...)
    precompile(f, types) || error("could not compile $f")
    mi = GPUCompiler.methodinstance(typeof(f), Tuple{types...})
    return (mi.cache, only(code_typed(f, types; debuginfo=:source)).first)
end

end
