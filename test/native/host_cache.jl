# Device code that a package compiles while precompiling must not be used by the host: it
# is inferred with the method overlays of a back-end. On Julia 1.10, which keeps all code
# of a method instance in a single cache, a package image could contain such code, and
# loading it added that code to the native cache (JuliaGPU/KernelAbstractions.jl#1008).

# the code in the native cache, which is what the host executes
native_code_instances(mi) =
    filter(ci -> !hasfield(Core.CodeInstance, :owner) || ci.owner === nothing,
           code_instances(mi))

precompile_test_harness("Device code and the host's cache") do load_path
    create_standalone(load_path, "HostCacheCompiler", "native.jl")

    # code of another package that device code calls
    write(joinpath(load_path, "HostCallee.jl"), :(
        module HostCallee
        value() = 1
        # one for each way of inferring device code
        @noinline compiled() = value()
        @noinline validated() = value()
        @noinline reflected() = value()
        # also precompiled for the host
        @noinline shared() = value()
        end) |> string)
    Base.compilecache(Base.PkgId("HostCallee"), stderr, stdout)

    write(joinpath(load_path, "DeviceCodeUser.jl"), :(
        module DeviceCodeUser
        import HostCacheCompiler, HostCallee
        using HostCacheCompiler.GPUCompiler

        Base.Experimental.@MethodTable(method_table)
        Base.Experimental.@overlay method_table HostCallee.value() = 2

        compiled_kernel() = HostCallee.compiled() + HostCallee.shared()
        validated_kernel() = (HostCallee.validated(); nothing)
        reflected_kernel() = HostCallee.reflected()

        host_function() = HostCallee.shared()
        precompile(host_function, ())

        # back-ends may keep caches of device code in a global
        const code_caches = []

        let
            job, _ = HostCacheCompiler.Native.create_job(compiled_kernel, (); method_table)
            GPUCompiler.JuliaContext() do ctx
                ir, meta = GPUCompiler.compile(:llvm, job)
                # the kernel is compiled with the overlay
                occursin("ret i$(Sys.WORD_SIZE) 4", string(ir)) ||
                    error("kernel doesn't use the overlay")
            end

            @static if !GPUCompiler.HAS_INTEGRATED_CACHE
                push!(code_caches, GPUCompiler.get_code_cache(job))
            end

            # the return type of a kernel is inferred when validating it
            job, _ = HostCacheCompiler.Native.create_job(validated_kernel, (); method_table,
                                                      kernel=true)
            GPUCompiler.check_method(job)

            job, _ = HostCacheCompiler.Native.create_job(reflected_kernel, (); method_table)
            GPUCompiler.code_typed(job)
        end
        end) |> string)
    Base.compilecache(Base.PkgId("DeviceCodeUser"), stderr, stdout)

    @eval let
        import HostCacheCompiler, HostCallee, DeviceCodeUser

        # nothing has run these on the host yet, so there's no code for them
        for f in (DeviceCodeUser.compiled_kernel, DeviceCodeUser.validated_kernel,
                  DeviceCodeUser.reflected_kernel,
                  HostCallee.compiled, HostCallee.validated, HostCallee.reflected)
            mi = GPUCompiler.methodinstance(typeof(f), Tuple{})
            @test isempty(native_code_instances(mi))
        end

        # the host code that was precompiled is kept
        mi = GPUCompiler.methodinstance(typeof(HostCallee.shared), Tuple{})
        @test !isempty(native_code_instances(mi))

        # the host doesn't use the overlay
        @test HostCallee.compiled() == 1
        @test HostCallee.validated() == 1
        @test HostCallee.reflected() == 1
        @test HostCallee.shared() == 1
        @test DeviceCodeUser.compiled_kernel() == 2
        @test DeviceCodeUser.validated_kernel() === nothing
        @test DeviceCodeUser.reflected_kernel() == 1
        @test DeviceCodeUser.host_function() == 1

        @static if !GPUCompiler.HAS_INTEGRATED_CACHE
            # the code in a saved cache is not valid in any world
            cache = only(DeviceCodeUser.code_caches)
            @test !isempty(cache.dict)
            cis = collect(Iterators.flatten(values(cache.dict)))
            @test all(ci -> ci.min_world > ci.max_world, cis)
            # and the image doesn't contain its IR
            @test all(ci -> ci.inferred === nothing, cis)
            @test occursin("empty world range", sprint(show, MIME"text/plain"(), cache))

            # code compiled in this session is
            job, _ = HostCacheCompiler.Native.create_job(DeviceCodeUser.compiled_kernel, ();
                                                      DeviceCodeUser.method_table)
            GPUCompiler.code_typed(job)
            cache = GPUCompiler.get_code_cache(job)
            @test occursin(r"worlds \d+\+", sprint(show, MIME"text/plain"(), cache))
        end
    end
end
