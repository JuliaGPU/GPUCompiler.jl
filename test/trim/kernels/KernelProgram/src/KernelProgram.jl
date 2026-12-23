# The library that `run.jl` builds: the `@ccallable` functions of KernelLib, in a program that
# also loads Extra, which changes what two of their kernels compute. Neither the kernels nor
# their arguments or back-end depend on Extra.
module KernelProgram
import KernelLib, Extra
end
