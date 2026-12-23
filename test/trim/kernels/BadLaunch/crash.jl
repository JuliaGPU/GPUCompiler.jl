# A program with a kernel whose compiler dies. The build must fail, naming the kernel.
using BadLaunch

function (@main)(args)
    println(Core.stdout, sizeof(BadLaunch.dying_image().code))
    return 0
end
