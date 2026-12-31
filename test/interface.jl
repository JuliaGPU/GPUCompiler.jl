# `undocumented_names` and `public` require Julia 1.11
@static if VERSION >= v"1.11"
@testset "public names are documented" begin
    names = filter(Base.Docs.undocumented_names(GPUCompiler)) do name
        !Base.isdeprecated(GPUCompiler, name)
    end
    @test isempty(names)
end
end
