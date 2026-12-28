@static if VERSION >= v"1.12" && Sys.islinux()

# (a directory of packages, for the process that compiles the kernels to load it from too)
push!(LOAD_PATH, joinpath(@__DIR__, "prebuilt"))
using PrebuiltKernels
using PrebuiltKernels: Linker, PrebuiltKernel, collected, fill_kernel

# create a launch like the ones in a trimmed program. every call returns another slot.
function create_launch(tt=Tuple{Ptr{Int},Int}; lookup=Linker, image_type=PrebuiltKernel)
    slot = GPUCompiler.PrebuiltSlot{Int,String,image_type}(lookup, typeof(fill_kernel), tt)
    return slot, @eval key -> GPUCompiler.prebuilt_lookup($slot, key)
end

@testset "prebuilt kernels" begin
    asm = PrebuiltKernels.compile(typeof(fill_kernel), Tuple{Ptr{Int},Int})

    slot = GPUCompiler.prebuilt_slot(Linker, typeof(fill_kernel), Tuple{Ptr{Int},Int}, Int,
                                     String, PrebuiltKernel)
    launch1 = @eval key -> GPUCompiler.prebuilt_lookup($slot, key)
    slot2, launch2 = create_launch()
    slot3, launch3 = create_launch(Tuple{Ptr{Float32},Float32})
    @test_throws "not compiled when building the program" launch1(1)

    # find the launches in a program, also if a slot is just returned
    code = [collected(f, Int) for f in (launch1, @eval(_ -> $(QuoteNode(slot2))), launch3, identity)]
    launches, unsupported = GPUCompiler.find_launches(code)
    @test Set(keys(launches)) == Set([slot, slot2, slot3])
    @test contains(launches[slot], r"at .*prebuilt\.jl:\d+")
    @test isempty(unsupported)

    # and those that still need a compiler, with or without their caller
    _, unsupported = GPUCompiler.find_launches([collected(PrebuiltKernels.launch_int, Int)])
    @test contains(only(unsupported), "launch_int(::$Int)")
    slow = collected(GPUCompiler.cached_lookup_slow, GPUCompiler.LookupCache{Int,String}, Linker, Int)
    _, unsupported = GPUCompiler.find_launches([slow])
    @test contains(only(unsupported), "cached_lookup_slow")

    GPUCompiler.build_environment[] = GPUCompiler.capture_environment()
    fill_slots!(slots...) =
        GPUCompiler.fill_slots!(IdDict{Any,String}(slot => "here" for slot in slots), PrebuiltKernels)
    fill_slots!(slot, slot2, slot3)

    # launches of the same kernel share it, but cache their results separately
    @test slot.image === slot2.image
    loads = PrebuiltKernels.loads[]
    @test launch1(2) == "prebuilt for 2: $asm"
    @test launch1(3) == "prebuilt for 3: $asm"
    @test launch1(2) == "prebuilt for 2: $asm"
    @test PrebuiltKernels.loads[] == loads + 2
    @test launch2(2) == "prebuilt for 2: $asm"
    @test PrebuiltKernels.loads[] == loads + 3
    @test startswith(launch3(2), "prebuilt for 2: ") && launch3(2) != launch1(2)

    # problems with back-ends
    @test_throws "should be a concrete type, not `Nothing`" fill_slots!(create_launch(; image_type=Nothing)[1])
    @test_throws "should be a concrete type, not `Any`" fill_slots!(create_launch(; image_type=Any)[1])
    @test_throws "returned a `String`, not a `$PrebuiltKernel`" fill_slots!(create_launch(; lookup=PrebuiltKernels.WrongLinker)[1])
    @test_throws "no method matching prebuild" fill_slots!(create_launch(; lookup=PrebuiltKernels.OtherLinker)[1])
    GPUCompiler.build_environment[] = nothing

    # the hooks replace `cached_lookup`, so call them in another process
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project())
           $(joinpath(@__DIR__, "prebuilt", "hooks.jl"))`
    @test success(pipeline(addenv(cmd, "JULIA_LOAD_PATH" => join(LOAD_PATH, ':')); stdout, stderr))
end

pop!(LOAD_PATH)

end
