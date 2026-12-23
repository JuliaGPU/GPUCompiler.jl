# Two tiny back-ends, for testing kernels that are compiled while `juliac --trim` builds a
# program. Instead of launching a kernel, they return its image: the code and the name of
# its entry point. Compiling to PTX or native code only needs LLVM, not a GPU.
module TestBackends

using GPUCompiler
import NVPTX_LLVM_Backend_jll  # for PTX code generation

const Image = @NamedTuple{code::String, entry::String}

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

# The options of a launch, as a type: which back-end, and what changes the code.
struct PTXOptions{sm} end       # the PTX back-end, for compute capability `sm`
struct NativeOptions end        # the native back-end

## compiling (without debug info, which refers to where the program was built)

config(::Type{PTXOptions{sm}}) where {sm} =
    CompilerConfig(PTXCompilerTarget(; cap=VersionNumber(sm ÷ 10, sm % 10), ptx=v"7.0"),
                   Params(); debug_level=0)
config(::Type{NativeOptions}) = CompilerConfig(NativeCompilerTarget(), Params(); debug_level=0)

# like `cufunction`'s compiler: create the job in the caller's world, and compile it
@noinline function compile_kernel(::Type{O}, ::Type{F}, @nospecialize(tt::Type)) where {O,F}
    world = GPUCompiler.tls_world_age()
    source = methodinstance(F, tt, GPUCompiler.method_table_view(config(O), world))
    return GPUCompiler.invoke_compiler(CompilerJob(source, config(O), world)) do job
        GPUCompiler.compile(:asm, job) do asm, meta
            (; code=asm, entry=GPUCompiler.LLVM.name(meta.entry))
        end
    end::Image
end

# the interface for prebuilt kernels: compile them like a launch does
GPUCompiler.prebuilt_image(::Type{O}, ft, tt) where {O<:Union{PTXOptions,NativeOptions}} =
    compile_kernel(O, ft, tt)

## launching

kernel_convert(x) = x
kernel_convert(x::Vector) = pointer(x)

# like `@cuda`: convert the arguments, and look up the kernel for their types
@inline function launch(::Type{O}, f::F, args...) where {O,F}
    kernel(O, f, Tuple{map(x -> Core.Typeof(kernel_convert(x)), args)...})
end

# like `cufunction`: look up the kernel, and compile it if it wasn't prebuilt. Inlined, so
# that argument types that aren't known when compiling the program reach the lookup (which
# GPUCompiler then reports) rather than make this call dynamic (which only Julia reports).
@inline function kernel(::Type{O}, f::F, tt::Type) where {O,F}
    image = GPUCompiler.prebuilt_kernel(F, tt, O)
    image === nothing || return loaded(O, F, image)
    return compile_kernel(O, F, tt)
end

# Like a back-end that runs a kernel to set up the module of a prebuilt kernel, the native
# back-end launches one here, which can only be found once there are images.
setup_kernel() = return
const last_setup = Ref("")
loaded(::Type, ::Type, image::Image) = image
function loaded(::Type{NativeOptions}, ::Type{F}, image::Image) where {F}
    if F !== typeof(setup_kernel)
        last_setup[] = launch(NativeOptions, setup_kernel).entry
    end
    return image
end

end
