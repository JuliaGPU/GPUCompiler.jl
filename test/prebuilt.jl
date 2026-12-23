# this calls the hook that JuliaC uses, without building a program (see `trim/kernels/run.jl`)
@static if VERSION >= v"1.12" && Sys.islinux()

push!(LOAD_PATH, joinpath(@__DIR__, "trim", "kernels"))
using TrimKernels: TrimKernels, PTXOptions, NativeOptions, launch

# what JuliaC collects for a function
function collected(f, types...)
    @assert precompile(f, types)
    mi = GPUCompiler.methodinstance(typeof(f), Tuple{types...})
    return Any[mi.cache, only(code_typed(f, types; debuginfo=:source)).first]
end
collect_hook(fs...) =
    GPUCompiler.__collect_hook__((; codeinfos=reduce(vcat, [collected(f...) for f in fs];
                                                     init=Any[])))

script_kernel(p) = return
script_launch() = launch(PTXOptions{70}, script_kernel, Int[0])

@testset "prebuilt kernels" begin
    image(f, tt, opts) = GPUCompiler.prebuilt_kernel(typeof(f), tt, opts)

    @testset "compilation" begin
        ptx, native = TrimKernels.ptx_image(), TrimKernels.native_image()
        program = ((TrimKernels.ptx_image,), (TrimKernels.native_image,))
        @test !collect_hook()
        @test image(TrimKernels.fill_kernel, Tuple{Ptr{Int},Int}, PTXOptions{70}) === nothing

        @test collect_hook(program...)
        @test image(TrimKernels.fill_kernel, Tuple{Ptr{Int},Int}, PTXOptions{70}) == ptx
        @test image(TrimKernels.fill_kernel, Tuple{Ptr{Int},Int}, NativeOptions) == native

        # the native back-end launches another kernel when there is an image
        @test image(TrimKernels.setup_kernel, Tuple{}, NativeOptions) === nothing
        @test collect_hook(program...)
        @test image(TrimKernels.setup_kernel, Tuple{}, NativeOptions) !== nothing
        @test !collect_hook(program...)
    end

    @testset "errors" begin
        @test_throws "aren't inferrable" collect_hook((TrimKernels.uninferrable, Int))
        @test_throws "no back-end supports" collect_hook((TrimKernels.unknown_options,))
        @test_throws "returns a value of type `Int64`" collect_hook((TrimKernels.invalid,))
        @test_throws "defined in a package" collect_hook((script_launch,))
    end
end

pop!(LOAD_PATH)

end
