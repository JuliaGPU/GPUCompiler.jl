# Kernels compiled while building a trimmed program. This calls the hook that JuliaC calls,
# with the code of functions that launch kernels from the packages in test/trim/kernels
# (which `run.jl` there builds programs with), so the kernels are compiled in a real worker
# process. Linux only for now, like the builds.
@static if VERSION >= v"1.12" && Sys.islinux()

push!(LOAD_PATH, joinpath(@__DIR__, "trim", "kernels"))
using TestBackends: TestBackends, PTXOptions, NativeOptions, launch
using Values, BadLaunch

# Functions that launch kernels, like a program's. Only the kernels and their argument types
# have to come from packages, which the one that `script_launch` launches doesn't.
native_launch() = launch(NativeOptions, Values.const_kernel, Int[0])
script_kernel(p) = return
script_launch() = launch(PTXOptions{70}, script_kernel, Int[0])

# what JuliaC collects for a function: its code instance, followed by its optimized code
function collected(f, types...)
    @assert precompile(f, types)
    mi = GPUCompiler.methodinstance(typeof(f), Tuple{types...})
    return Any[mi.cache, only(code_typed(f, types; debuginfo=:source)).first]
end

# one round of a build of a program that consists of these functions
build(fs...) = GPUCompiler.__collect_hook__((; codeinfos=mapreduce(f -> collected(f...), vcat,
                                                                   fs; init=Any[])))
function build_error(fs...)
    try
        build(fs...)
    catch err
        return sprint(showerror, err)
    end
    error("the build should have failed")
end

function forget_build()
    for kernel in values(GPUCompiler.prebuilt_kernels)
        Base.delete_method(kernel.method)
    end
    empty!(GPUCompiler.prebuilt_kernels)
end

image(f, tt, opts) = GPUCompiler.prebuilt_kernel(typeof(f), tt, opts)

@testset "prebuilt kernels" begin
    # what a session compiles, which the build has to reproduce
    values_image = Values.values_image()
    launcher_image = Values.launcher_image()
    native_image = native_launch()
    @test image(Values.value_kernel, Tuple{Ptr{Int}}, PTXOptions{70}) === nothing
    @test TestBackends.last_setup[] == ""

    @testset "a program without launches" begin
        @test build() == false
    end

    @testset "kernels are compiled, then launches find them" begin
        program = ((Values.values_image,), (Values.ext_image,), (Values.launcher_image,),
                   (native_launch,))
        @test build(program...) == true
        @test image(Values.value_kernel, Tuple{Ptr{Int}}, PTXOptions{70}) == values_image
        @test image(Values.const_kernel, Tuple{Ptr{Int}}, NativeOptions) == native_image
        # a kernel that launches another one from the device, which has an overlay
        @test image(Values.launcher_kernel, Tuple{Ptr{Int}}, PTXOptions{70}) == launcher_image
        @test occursin("child_entry", launcher_image.code)

        # with its image, the native back-end launches another kernel
        @test image(TestBackends.setup_kernel, Tuple{}, NativeOptions) === nothing
        @test build(program...) == true
        @test image(TestBackends.setup_kernel, Tuple{}, NativeOptions) !== nothing
        @test build(program...) == false

        @test Values.values_image() == values_image
        @test native_launch() == native_image
        @test TestBackends.last_setup[] != ""
    end

    @testset "methods that change after kernels are compiled" begin
        # a method that is evaluated again at the same place
        m = only(methods(Values.value))
        Core.eval(Values, Expr(:(=), :(value(x)),
                               Expr(:block, LineNumberNode(Int(m.line), m.file), 2)))
        err = build_error()
        @test occursin("kernel `Values.value_kernel` for arguments `Tuple{Ptr{Int64}}` " *
                       "with options `$(PTXOptions{70})`", err)
        @test occursin("launched from `kernel` at", err)
        @test occursin("called from `values_image` at", err)
        @test occursin("was compiled without `value(x) @ Values", err)
        @test occursin("Kernels can only call methods from packages", err)
        @test !occursin("launcher_kernel", err)

        # a method that the overlay of a kernel launched from the device calls
        @eval Values.helper(::Int) = 2
        err = build_error()
        @test occursin("kernel `Values.launcher_kernel`", err)
        @test occursin("was compiled without `helper(::Int64) @", err)

        # a method that is gone
        Base.delete_method(only(methods(Values.ext_value)))
        err = build_error()
        @test occursin("kernel `Values.ext_kernel`", err)
        @test occursin("was compiled with methods for `Tuple{typeof(Values.ext_value), " *
                       "Int64}` that the program doesn't have", err)
    end
    forget_build()

    @testset "methods that the worker doesn't have" begin
        @eval Base.Experimental.@overlay GPUCompiler.SHARED_METHOD_TABLE Values.ext_value(x::Int) = 2
        err = build_error((Values.ext_image,), (Values.launcher_image,), (BadLaunch.failing,))
        @test occursin("kernel `Values.ext_kernel`", err)
        @test occursin("was compiled without `ext_value(x::Int64) @", err)
        # the method that the previous tests added
        @test occursin("kernel `Values.launcher_kernel`", err)
        @test occursin("was compiled without `helper(::Int64) @", err)
        # and a kernel that can't be compiled
        @test occursin("kernel `BadLaunch.returns_value`", err)
        @test occursin("compilation failed:", err)
        @test occursin("kernel returns a value of type `Int64`", err)
    end
    forget_build()

    @testset "launches that can't be compiled" begin
        err = build_error((BadLaunch.unresolved, Cint), (BadLaunch.launch_any, Cint),
                          (BadLaunch.unhandled,), (script_launch,))
        @test occursin("a kernel launch with types that are only known when the program runs",
                       err)
        # the launch isn't inlined into the function of the program, which is its caller
        @test occursin("called from `launch_any` at", err)
        @test occursin("called from `unresolved` at", err)
        @test occursin("kernel `BadLaunch.store` for arguments `Tuple{Ptr{Int64}, Int64}` " *
                       "with options `BadLaunch.UnknownOptions`", err)
        @test occursin("no back-end compiles kernels with these options", err)
        @test occursin("script_kernel` for arguments", err)
        @test occursin("is defined in the program's script, not in a package", err)
        @test isempty(GPUCompiler.prebuilt_kernels)
    end

    @testset "a compiler that crashes" begin
        # whichever kernel is compiled first, only the one that crashes is to blame
        err = redirect_stderr(devnull) do
            build_error((BadLaunch.dying_image,), (native_launch,))
        end
        @test occursin("kernel `BadLaunch.store` for arguments `Tuple{Ptr{Int64}, Int64}` " *
                       "with options `BadLaunch.DyingOptions`", err)
        @test occursin("the process that compiles kernels failed while it compiled this " *
                       "kernel", err)
        @test !occursin("const_kernel", err)

        # a process that fails without a kernel to blame: before the first one (it can't
        # read a kernel from the script), and after the last one
        compile(f, opts) = redirect_stderr(devnull) do
            GPUCompiler.compile_kernels(
                [GPUCompiler.KernelRequest(typeof(f), Tuple{Ptr{Int},Int}, opts)])
        end
        @test_throws "failed before it compiled any" compile(script_kernel, PTXOptions{70})
        @test_throws "failed after it compiled them" compile(BadLaunch.store,
                                                             BadLaunch.DyingLaterOptions)
    end
    forget_build()

    @testset "methods of `prebuilt_kernel` that aren't GPUCompiler's" begin
        @eval GPUCompiler.prebuilt_kernel(::Type{typeof(Values.box_kernel)}, ::Type{Tuple{}},
                                          ::Type{NativeOptions}) = 1
        foreign = which(GPUCompiler.prebuilt_kernel,
            Tuple{Type{typeof(Values.box_kernel)}, Type{Tuple{}}, Type{NativeOptions}})
        err = try
            build_error()
        finally
            Base.delete_method(foreign)
        end
        @test occursin("is a method of `prebuilt_kernel`, which only GPUCompiler adds", err)
        @test build() == false
    end
end

pop!(LOAD_PATH)

end
