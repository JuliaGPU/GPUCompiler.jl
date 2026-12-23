# A program whose script overrides, for device code, a method that a package's kernel calls.
# The kernel is compiled in a process without the script, so the build must fail.
using Values, GPUCompiler

Base.Experimental.@overlay GPUCompiler.SHARED_METHOD_TABLE Values.value(x::Int) = 999999

function (@main)(args)
    println(Core.stdout, sizeof(Values.values_image().code))
    return 0
end
