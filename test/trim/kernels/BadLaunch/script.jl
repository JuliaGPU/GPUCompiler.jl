# A program whose script changes what kernels of a package call: it adds a method, overrides
# a method for device code, and adds a method that is only called by the device override of
# a kernel that is launched from the device. The kernels are compiled in a process without
# the script, so the build must fail for each of them.
using Values, GPUCompiler

Values.value(::Int) = 999999
Base.Experimental.@overlay GPUCompiler.SHARED_METHOD_TABLE Values.ext_value(x::Int) = 999999
Values.helper(::Int) = 999999

function (@main)(args)
    println(Core.stdout, sizeof(Values.values_image().code))
    println(Core.stdout, sizeof(Values.ext_image().code))
    println(Core.stdout, sizeof(Values.launcher_image().code))
    return 0
end
