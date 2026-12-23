# A program whose script changes a method that a package's kernel launches from the device
# calls: the package's device override of the launched function calls it. The build must
# fail, so the kernel launched from the device must be looked up like the compiler did.
using Values

Values.helper(::Int) = 999999

function (@main)(args)
    println(Core.stdout, sizeof(Values.launcher_image().code))
    return 0
end
