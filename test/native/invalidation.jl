@testset "cache stores survive unrelated conversions" begin
    # Packages commonly add broad `convert(::Type{Vector{T}}, ::Foo) where T` methods (e.g.
    # ObjectiveC.jl for `NSArray`). Storing into GPUCompiler's caches shouldn't depend on
    # such conversions, or loading those packages invalidates the compiler pipeline.
    #
    # Package images on Julia 1.10 and 1.11 can attach the stores' dependencies to an
    # unrelated specialization, which would make this test depend on how the images were
    # built, so compile everything in the child process.
    script = """
        using GPUCompiler

        module TestBackend
            using GPUCompiler
            struct Params <: AbstractCompilerParams end
            module Runtime
                signal_exception() = return
                malloc(sz) = C_NULL
                report_oom(sz) = return
                report_exception(ex) = return
                report_exception_name(ex) = return
                report_exception_frame(idx, func, file, line) = return
            end
            GPUCompiler.runtime_module(::CompilerJob{NativeCompilerTarget,Params}) = Runtime
            mutable struct Results
                value::Any
                Results() = new(nothing)
            end
            kernel(x) = x + 1
        end

        config = CompilerConfig(NativeCompilerTarget(), TestBackend.Params();
                                kernel=false, libraries=false)
        job = CompilerJob(methodinstance(typeof(TestBackend.kernel), Tuple{Int}), config)
        JuliaContext() do ctx
            GPUCompiler.compile(:llvm, job)
        end
        GPUCompiler.cached_results(TestBackend.Results, job) === nothing && exit(2)

        struct Unrelated end
        invalidations = ccall(:jl_debug_method_invalidation, Any, (Cint,), 1)
        @eval Base.convert(::Type{Vector{T}}, ::Unrelated) where {T} = T[]
        ccall(:jl_debug_method_invalidation, Any, (Cint,), 0)

        function is_store(mi)
            mi isa Core.MethodInstance && mi.def isa Method || return false
            mi.def === only(methods(GPUCompiler.session_results)) && return true
            sig = Base.unwrap_unionall(mi.specTypes).parameters
            # the 1.10 code cache
            isdefined(GPUCompiler, :CodeCache) && mi.def.name === :setindex! &&
                length(sig) >= 2 && sig[2] === GPUCompiler.CodeCache
        end
        stores = unique(filter(is_store, invalidations))
        foreach(mi -> println(stderr, "invalidated: ", mi), stores)
        exit(isempty(stores) ? 0 : 1)
        """
    cmd = `$(Base.julia_cmd()) --code-coverage=none --startup-file=no --compiled-modules=no
           --project=$(Base.active_project()) -e $script`
    # loading packages from source prints warnings on some Julia versions
    output = IOBuffer()
    ok = success(pipeline(cmd; stdout=output, stderr=output))
    ok || print(String(take!(output)))
    @test ok
end

# (older versions of Julia don't cache this code, or invalidate it for other reasons)
VERSION >= v"1.13" && @testset "extending `show` does not invalidate inference" begin
    # Packages extend `show(::IO, ::Type)`. That should not invalidate the code that infers
    # device code, which takes seconds to compile again.
    script = """
        using GPUCompiler
        # the code that is still valid
        function valid_code(method)
            codes = Core.CodeInstance[]
            for mi in Base.specializations(method)
                code = isdefined(mi, :cache) ? mi.cache : nothing
                while code !== nothing
                    code.max_world == typemax(UInt) && push!(codes, code)
                    code = isdefined(code, :next) ? code.next : nothing
                end
            end
            return codes
        end
        codes = valid_code(only(methods(GPUCompiler.drive_inference!)))
        isempty(codes) && error("inference is not precompiled")

        struct Foo end
        Base.show(io::IO, ::Type{Foo}) = print(io, "Foo")
        exit(all(code -> code.max_world == typemax(UInt), codes) ? 0 : 1)
        """
    cmd = `$(Base.julia_cmd()) --code-coverage=none --pkgimages=yes --startup-file=no
           --project=$(Base.active_project()) -e $script`
    @test success(pipeline(cmd; stdout, stderr))
end
