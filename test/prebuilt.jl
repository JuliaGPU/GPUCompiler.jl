# kernels that are compiled while building a trimmed program, without building one

# locations in optimized code require Julia 1.12
@static if VERSION >= v"1.12" && Sys.islinux()

import CompilerCaching

# (a directory of packages, for the process that compiles the kernels to load it from too)
push!(LOAD_PATH, joinpath(@__DIR__, "prebuilt"))
using PrebuiltKernels
using PrebuiltKernels: launch_int, launch_float, launch_invalid, launch_wrong, launch_unsupported

# do what JuliaC does: set the flag, and call the hook for a program that uses these functions
set_trimming(enabled) = @eval CompilerCaching __juliac_trim__() = $enabled
function finalize(fs...; mod=PrebuiltKernels)
    code = map(collect(fs)) do f
        precompile(f, (Int,)) || error("could not compile $f")
        mi = GPUCompiler.methodinstance(typeof(f), Tuple{Int})
        (mi.cache, only(code_typed(f, (Int,); debuginfo=:source)).first)
    end
    julia = addenv(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project())`,
                   "JULIA_LOAD_PATH" => join(LOAD_PATH, ':'),
                   "JULIA_DEPOT_PATH" => join(DEPOT_PATH, ':'))
    CompilerCaching.__juliac_finalize__(code, (; mod, source=pkgdir(PrebuiltKernels), julia,
                                             modified=false))
end

@testset "prebuilt kernels" begin
    compiled = launch_int(1)
    @test startswith(compiled, "compiled: ")
    asm = chopprefix(compiled, "compiled: ")

    set_trimming(true)
    try
        # another launch of the same kernel
        launch_again(key) = "again: " * launch_int(key)

        @test_throws "only available in programs built by `juliac --trim`" launch_int(1)
        finalize(launch_int, launch_float, launch_again)

        # results are cached by key
        loads = PrebuiltKernels.loads[]
        @test launch_int(2) == "prebuilt for 2: $asm"
        @test launch_int(3) == "prebuilt for 3: $asm"
        @test launch_int(2) == "prebuilt for 2: $asm"
        @test PrebuiltKernels.loads[] == loads + 2
        @test launch_again(2) == "again: prebuilt for 2: $asm"
        @test startswith(launch_float(2), "prebuilt for 2: ")
        @test launch_float(2) != launch_int(2)

        # problems are reported with the location of the launch
        for (launch, message) in ((launch_invalid, "returns a value of type `Int64`"),
                                  (launch_wrong, "returned a `String`, not a `"),
                                  (launch_unsupported, "back-end doesn't support compiling kernels"))
            @test_throws message finalize(launch)
            @test_throws "$launch(::$Int)" finalize(launch)
            @test_throws r"at .*PrebuiltKernels\.jl:\d+" finalize(launch)
        end
    finally
        set_trimming(false)
    end
    @test launch_int(1) == compiled
end

pop!(LOAD_PATH)

end
