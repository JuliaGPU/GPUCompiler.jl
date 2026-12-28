# check that builds fail if kernels can't be compiled, or only with other methods than the
# program has
using JuliaC, Test

function build_error(file, project...; trim_mode="safe", env...)
    cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) -e "using JuliaC; JuliaC.main(ARGS)" --
           --output-exe rejected --trim=$trim_mode --experimental $project $file`
    output = IOBuffer()
    cd(mktempdir()) do
        cmd = addenv(cmd, (String(k) => v for (k, v) in env)...)
        @test !success(pipeline(cmd; stdout=output, stderr=output))
        @test !isfile("rejected")
    end
    return String(take!(output))
end

# build hooks only run on Julia 1.14+
if VERSION >= v"1.14-"
    app = dirname(@__DIR__)

    @testset "back-end without support" begin
        pkg = mktempdir()
        mkdir(joinpath(pkg, "src"))
        write(joinpath(pkg, "Project.toml"), """
            name = "UnsupportedApp"
            uuid = "b7c4a1d2-9e5f-4c3a-8b1e-2d6f0a9c4e71"
            version = "0.1.0"
            [deps]
            PrebuiltKernels = "fe3cb9d3-5df0-45c1-8552-d67ec97c4b53"
            [sources]
            PrebuiltKernels = {path = $(repr(joinpath(dirname(app), "prebuilt", "PrebuiltKernels")))}
            """)
        write(joinpath(pkg, "src", "UnsupportedApp.jl"), """
            module UnsupportedApp
            using PrebuiltKernels
            @noinline launch_hidden(key) = PrebuiltKernels.launch_unsupported(key)
            function (@main)(args::Vector{String})
                println(Core.stdout, Base.invokelatest(launch_hidden, 42)::String)
                return 0
            end
            end
            """)
        for trim_mode in ("safe", "unsafe")
            output = build_error(pkg; trim_mode)
            @test contains(output, "back-end that doesn't support compiling them")
            @test contains(output, r"at .*UnsupportedApp\.jl:\d+")
        end
    end

    @testset "script" begin
        script = joinpath(mktempdir(), "script.jl")
        write(script, """
            import TrimTest
            struct ScriptType end
            TrimTest.value(::ScriptType...) = 2
            (@main)(args::Vector{String}) = TrimTest.main(args)
            """)
        output = build_error(script, "--project", app)
        @test contains(output, "not for a script")
        @test contains(output, r"at .*TrimTest\.jl:\d+") # where the kernel is launched
    end

    @testset "changed by another hook" begin
        output = build_error(app; TRIMTEST_CHANGE_KERNEL="1")
        @test contains(output, r"hooks from both \w+ and \w+ changed the program")
    end
end
