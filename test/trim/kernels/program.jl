using TrimKernels

function (@main)(args)
    print(Core.stdout, TrimKernels.ptx_image())
    print(Core.stdout, TrimKernels.ptx80_image())
    print(Core.stdout, TrimKernels.native_image())
    print(Core.stdout, TrimKernels.closure_image(2))
    return 0
end
