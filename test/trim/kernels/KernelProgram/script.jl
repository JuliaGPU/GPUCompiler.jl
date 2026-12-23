# A program whose script launches a kernel with an argument, of a kernel function and type
# that are visible in `Main` by name, and a kernel that launches one from the device that
# its package overrides for device code. Its build must succeed.
using Values
using TestBackends: PTXOptions, launch

function (@main)(args)
    println(Core.stdout, launch(PTXOptions{70}, box_kernel, Int[0], Box(1)).entry)
    println(Core.stdout, Values.launcher_image().entry)
    return 0
end
