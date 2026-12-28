# an application that depends on GPUCompiler, compiled into a trimmed executable (`juliac
# --trim`). it does not include Julia's code generator, but GPUCompiler's initialization still
# runs. on Julia 1.14, it also launches a kernel, which is compiled while building it.
module TrimTest

using GPUCompiler, PrebuiltKernels

value() = 1
kernel(p) = (unsafe_store!(p, value()); return)
launch(key) = PrebuiltKernels.kernel(kernel, Tuple{Ptr{Int}}, key)

# only known to be launched once JuliaC replaces `invokelatest`
@noinline launch_hidden(key) = PrebuiltKernels.launch_float(key)

# changes the code of the kernel during the build, which has to be rejected: it was compiled
# by another process, without this change
function __juliac_prepare__(usermod)
    haskey(ENV, "TRIMTEST_CHANGE_KERNEL") && @eval value() = 2
    return
end

function @main(args::Vector{String})
    Base.libllvm_path() === nothing || return 1
    GPUCompiler.llvm_initialized() && return 2
    @static if VERSION >= v"1.14-"
        # (the mock back-end returns the code of the kernel)
        code = launch(42)
        startswith(code, "prebuilt for 42: ") && contains(code, ".entry") || return 3
        code = Base.invokelatest(launch_hidden, 43)::String
        startswith(code, "prebuilt for 43: ") && contains(code, ".entry") || return 4
    end
    println(Core.stdout, "Hello from a trimmed executable!")
    return 0
end

end
