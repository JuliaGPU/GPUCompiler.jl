@testset "external calls" begin
    mod = @eval module $(gensym())
        import ..GPUCompiler: external_call, deferred_codegen
        struct Lib end
        struct Other end
        square(x) = external_call(Lib(), Val(:square), Float32, Tuple{Float32}, x)
        function kernel(p)
            unsafe_store!(p, square(unsafe_load(p)))
            return
        end
        # two calls of the same function, after converting the argument
        twice(p) = (unsafe_store!(p, square(square(1))); return)
        # a call whose result isn't used
        unused(p) = (square(1f0); return)
        # a call that is inlined at the call site
        forced(p) = (unsafe_store!(p, @inline external_call(Lib(), Val(:square), Float32,
                                                             Tuple{Float32}, 1f0)); return)
        # a call in code that is compiled as part of the kernel
        child(p) = (unsafe_store!(p, square(1f0)); return)
        deferred(p) = (unsafe_store!(p, deferred_codegen(Val(typeof(child)),
                                                         Val(Tuple{Ptr{Float32}}))); return)
        # a function that two libraries provide, also when one call is inlined
        function clash(p)
            unsafe_store!(p, square(1f0) +
                          external_call(Other(), Val(:square), Float32, Tuple{Float32}, 2f0))
            return
        end
        function forced_clash(p)
            unsafe_store!(p, square(1f0) +
                          @inline external_call(Other(), Val(:square), Float32,
                                                Tuple{Float32}, 2f0))
            return
        end
        # a function called with different signatures
        function mismatch(p)
            unsafe_store!(p, square(1f0))
            unsafe_store!(Ptr{Int32}(p), external_call(Lib(), Val(:square), Int32,
                                                       Tuple{Int32}, Int32(1)))
            return
        end
        # a name that the compiler uses itself
        reserved(p) = (unsafe_store!(p, external_call(Lib(), Val(:deferred_codegen), Float32,
                                                      Tuple{Float32,Float32}, 1f0, 2f0)); return)
        # a library that isn't a singleton
        unidentified(p) = (unsafe_store!(p, external_call(1, Val(:square), Float32,
                                                          Tuple{Float32}, 1f0)); return)
    end

    function libraries(f, types=Tuple{Ptr{Float32}})
        job, _ = Native.create_job(f, types; validate=true)
        JuliaContext() do ctx
            ir, meta = GPUCompiler.compile(:llvm, job)
            GPUCompiler.external_libraries(ir, meta.compiled)
        end
    end
    @test libraries(mod.kernel) == Dict("square" => mod.Lib())
    @test libraries(mod.twice) == Dict("square" => mod.Lib())
    @test libraries(mod.unused) == Dict("square" => mod.Lib())
    @test libraries(mod.forced) == Dict("square" => mod.Lib())
    @test libraries(mod.deferred, Tuple{Ptr{Ptr{Cvoid}}}) == Dict("square" => mod.Lib())

    # the call is a call of the external function, without a wrapper
    @test @filecheck begin
        @check_label "define{{.*}} @{{.*}}kernel"
        @check_not "call {{.*}}external_call"
        @check "call float @square(float"
        @check "declare float @square(float)"
        Native.code_llvm(mod.kernel, Tuple{Ptr{Float32}}; dump_module=true)
    end

    # the library's code can contain, e.g., barriers
    @test @filecheck begin
        @check "declare float @square(float) {{.*}}#[[ATTRS:[0-9]+]]"
        @check "attributes #[[ATTRS]] = { {{.*}}convergent"
        Native.code_llvm(mod.kernel, Tuple{Ptr{Float32}}; dump_module=true, raw=true)
    end

    @test_throws "called from both library" libraries(mod.clash)
    @test_throws "called from both library" libraries(mod.forced_clash)
    @test_throws "called with different signatures" libraries(mod.mismatch)
    @test_throws "is reserved by the compiler" libraries(mod.reserved)
    @test_throws "must be the instance of a singleton type" libraries(mod.unidentified)
end
