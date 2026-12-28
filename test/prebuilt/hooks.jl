# call the hooks like JuliaC does, without building a program
using GPUCompiler, PrebuiltKernels, Test
using PrebuiltKernels: collected

finalize(fs...; usermod=PrebuiltKernels) =
    GPUCompiler.__juliac_finalize__([collected(f, Int) for f in fs], usermod)

@testset "hooks" begin
    compiled = PrebuiltKernels.launch_int(1)
    @test startswith(compiled, "compiled: ")

    # (relative paths should keep working when the current directory changes)
    cd(dirname(@__DIR__)) do
        load_path = copy(LOAD_PATH)
        replace!(LOAD_PATH, (@__DIR__) => "prebuilt")
        @assert "prebuilt" in LOAD_PATH
        GPUCompiler.__juliac_prepare__(PrebuiltKernels)
        copy!(LOAD_PATH, load_path)
    end
    @test_throws "not compiled when building the program" PrebuiltKernels.launch_int(1)

    @test_throws "launch_unsupported(::$Int)" finalize(PrebuiltKernels.launch_unsupported)
    # scripts can define methods that the process that compiles kernels doesn't have
    @test_throws "not for a script" finalize(PrebuiltKernels.launch_int; usermod=Main)
    @test_throws "launch_int(::$Int)" finalize(PrebuiltKernels.launch_int; usermod=Main)
    # compilation errors
    @test_throws "returns a value of type `Int64`" finalize(PrebuiltKernels.launch_invalid)
    @test_throws "launch_invalid(::$Int)" finalize(PrebuiltKernels.launch_invalid)

    # filling the slots doesn't change the program
    code = [collected(f, Int) for f in (PrebuiltKernels.launch_int, PrebuiltKernels.launch_float)]
    world = Base.get_world_counter()
    GPUCompiler.__juliac_finalize__(code, PrebuiltKernels)
    @test Base.get_world_counter() == world
    @test PrebuiltKernels.launch_int(2) == replace(compiled, "compiled: " => "prebuilt for 2: ")
    @test startswith(PrebuiltKernels.launch_float(2), "prebuilt for 2: ")

    # programs without kernels aren't affected, also if they are scripts
    finalize(identity)
    finalize(identity; usermod=Main)
end
