# an application that depends on GPUCompiler, compiled into a trimmed executable (`juliac
# --trim`), like one that ships kernels compiled ahead of time. it does not include Julia's
# code generator, but GPUCompiler's initialization still runs.
module TrimTest

using GPUCompiler

function @main(args::Vector{String})
    Base.libllvm_path() === nothing || return 1
    GPUCompiler.llvm_initialized() && return 2
    println(Core.stdout, "Hello from a trimmed executable!")
    return 0
end

end
