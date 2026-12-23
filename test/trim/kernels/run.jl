# Check that a trimmed program has the same kernels as a session. Usage:
#     julia run.jl <project with JuliaC>
# This needs Julia 1.14, and JuliaC with JuliaLang/JuliaC.jl#228 and #229.
juliac_project = abspath(only(ARGS))
project = joinpath(@__DIR__, "TrimKernels")
program = joinpath(@__DIR__, "program.jl")
julia = `$(Base.julia_cmd()) --startup-file=no`

run(`$julia --project=$project -e 'using Pkg; Pkg.instantiate()'`)
mktempdir() do dir
    run(`$julia --project=$juliac_project -e 'using JuliaC; JuliaC.main(ARGS)' --
         --output-exe kernels --bundle $dir --project $project --trim=safe --experimental
         --cpu-target native $program`)
    trimmed = read(`$(joinpath(dir, "bin", "kernels"))`, String)
    session = read(`$julia --project=$project $program`, String)
    trimmed == session || error("the trimmed program has different kernels:\n$trimmed")
end
