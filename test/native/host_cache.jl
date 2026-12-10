# Device code that a package compiles while precompiling must not be used by the host: it
# is inferred with the method overlays of a back-end. On Julia 1.10, which keeps all code
# of a method instance in a single cache, a package image could contain such code, and
# loading it added that code to the native cache (JuliaGPU/KernelAbstractions.jl#1008).

# the code in the native cache, which is what the host executes
function native_code_instances(mi)
    cis = Core.CodeInstance[]
    ci = isdefined(mi, :cache) ? mi.cache : nothing
    while ci !== nothing
        if !hasfield(Core.CodeInstance, :owner) || ci.owner === nothing
            push!(cis, ci)
        end
        ci = isdefined(ci, :next) ? ci.next : nothing
    end
    return cis
end

precompile_test_harness("Device code and the host's cache") do load_path
    create_standalone(load_path, "NativeCompiler", "native.jl")

    # code of another package that device code calls
    write(joinpath(load_path, "HostCallee.jl"), :(
        module HostCallee
        value() = 1
        # one for each way of inferring device code
        @noinline compiled() = value()
        @noinline validated() = value()
        @noinline reflected() = value()
        end) |> string)
    Base.compilecache(Base.PkgId("HostCallee"), stderr, stdout)

    write(joinpath(load_path, "DeviceCodeUser.jl"), :(
        module DeviceCodeUser
        import NativeCompiler, HostCallee
        using NativeCompiler.GPUCompiler

        Base.Experimental.@MethodTable(method_table)
        Base.Experimental.@overlay method_table HostCallee.value() = 2

        compiled_kernel() = HostCallee.compiled()
        validated_kernel() = (HostCallee.validated(); nothing)
        reflected_kernel() = HostCallee.reflected()

        let
            job, _ = NativeCompiler.Native.create_job(compiled_kernel, (); method_table)
            GPUCompiler.JuliaContext() do ctx
                ir, meta = GPUCompiler.compile(:llvm, job)
                # the kernel is compiled with the overlay
                occursin("ret i64 2", string(ir)) || error("kernel doesn't use the overlay")
            end

            # the return type of a kernel is inferred when validating it
            job, _ = NativeCompiler.Native.create_job(validated_kernel, (); method_table,
                                                      kernel=true)
            GPUCompiler.check_method(job)

            job, _ = NativeCompiler.Native.create_job(reflected_kernel, (); method_table)
            GPUCompiler.code_typed(job)
        end
        end) |> string)
    Base.compilecache(Base.PkgId("DeviceCodeUser"), stderr, stdout)

    @eval let
        import HostCallee, DeviceCodeUser

        # nothing has run these on the host yet, so there's no code for them
        for f in (DeviceCodeUser.compiled_kernel, DeviceCodeUser.validated_kernel,
                  DeviceCodeUser.reflected_kernel,
                  HostCallee.compiled, HostCallee.validated, HostCallee.reflected)
            mi = GPUCompiler.methodinstance(typeof(f), Tuple{})
            @test isempty(native_code_instances(mi))

            # Julia 1.10 saves the invalidation callbacks of method instances
            if isdefined(mi, :callbacks)
                @test all(callback -> nfields(callback) == 0, mi.callbacks)
            end
        end

        # the host doesn't use the overlay
        @test HostCallee.compiled() == 1
        @test HostCallee.validated() == 1
        @test HostCallee.reflected() == 1
        @test DeviceCodeUser.compiled_kernel() == 1
        @test DeviceCodeUser.validated_kernel() === nothing
        @test DeviceCodeUser.reflected_kernel() == 1
    end
end
