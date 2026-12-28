# these test that package images keep device code, which needs the integrated cache
if VERSION >= v"1.11"

precompile_test_harness("Inference caching") do load_path
    # Write out the Native test setup as a micro package
    create_standalone(load_path, "NativeCompiler", "native.jl")

    write(joinpath(load_path, "NativeBackend.jl"), :(
        module NativeBackend
        import NativeCompiler
        using PrecompileTools

        function kernel(A, x)
            A[1] = x
            return
        end

        # a kernel that makes no calls, so its CodeInstance has no inference edges
        leaf_kernel(A) = nothing

        function kernel_w_global(A, x, sym)
            if sym == :A
                A[1] = x
            end
            return
        end

        function square(x)
            return x*x
        end

        function checked_convert(x)
            return Int(x)
        end

        mutable struct Results
            artifact::Any
            Results() = new(nothing)
        end

        persistent_kernel(x) = x + 1
        session_kernel(x) = x + 2

        # A back-end implementing relocation keeps results across sessions.
        let
            job, _ = NativeCompiler.Native.create_job(persistent_kernel, (Int,); relocations=:patch)
            precompile(job)
            NativeCompiler.GPUCompiler.cached_results(Results, job).artifact = "persistent"
        end

        # A plan for passing arguments through memory is kept with those results, for each
        # budget separately.
        function spill_kernel(t::NTuple{64,Float32}, i::Int, out::Ptr{Float32})
            unsafe_store!(out, @inbounds t[i])
            return
        end
        for budget in (64, 300)
            job, _ = NativeCompiler.Native.create_job(
                spill_kernel, (NTuple{64,Float32}, Int, Ptr{Float32});
                relocations=:patch, kernel=true, jlruntime=false, validate=false,
                kernel_param_budget=budget)
            NativeCompiler.GPUCompiler.JuliaContext() do ctx
                _, meta = NativeCompiler.GPUCompiler.compile(:llvm, job)
                NativeCompiler.GPUCompiler.cached_results(Results, job).artifact =
                    meta.param_spill
            end
        end

        # Default back-ends use the session-local store.
        let
            job, _ = NativeCompiler.Native.create_job(session_kernel, (Int,))
            precompile(job)
            NativeCompiler.GPUCompiler.cached_results(Results, job).artifact = "session"
        end

        let
            job, _ = NativeCompiler.Native.create_job(kernel, (Vector{Int}, Int))
            precompile(job)
        end

        let
            job, _ = NativeCompiler.Native.create_job(leaf_kernel, (Vector{Int},))
            precompile(job)
        end

        let
            job, _ = NativeCompiler.Native.create_job(kernel_w_global, (Vector{Int}, Int, Symbol))
            precompile(job)
        end

        let
            # Emit the func abi to box the return
            job, _ = NativeCompiler.Native.create_job(square, (Float64,), entry_abi=:func)
            precompile(job)
        end

        # identity is foreign
        @setup_workload begin
            job, _ = NativeCompiler.Native.create_job(identity, (Int,))
            @compile_workload begin
                precompile(job)
            end
        end

        @setup_workload begin
            job, _ = NativeCompiler.Native.create_job(checked_convert, (UInt,); validate=false)
            @compile_workload begin
                precompile(job)
            end
        end
    end) |> string)

    Base.compilecache(Base.PkgId("NativeBackend"), stderr, stdout)
    @eval let
        import NativeCompiler

        # Check that no cached entry is present
        identity_mis = Any[
            GPUCompiler.methodinstance(typeof(identity), Tuple{Int}),
            GPUCompiler.CompilerCaching.method_instance(identity, (Int,)),
        ]
        unique!(identity_mis)

        token = let
            job, _ = NativeCompiler.Native.create_job(identity, (Int,))
            GPUCompiler.cache_owner(job)
        end
        @test all(!check_presence(mi, token) for mi in identity_mis)

        using NativeBackend

        persistent_job, _ = NativeCompiler.Native.create_job(
            NativeBackend.persistent_kernel, (Int,); relocations=:patch)
        persistent_res = GPUCompiler.cached_results(NativeBackend.Results, persistent_job)
        @test persistent_res !== nothing
        if GPUCompiler.supports_relocatable_ir()
            @test persistent_res.artifact == "persistent"
        else
            @test persistent_res.artifact === nothing
        end

        for budget in (64, 300)
            spill_job, _ = NativeCompiler.Native.create_job(
                NativeBackend.spill_kernel, (NTuple{64,Float32}, Int, Ptr{Float32});
                relocations=:patch, kernel=true, jlruntime=false, validate=false,
                kernel_param_budget=budget)
            spill_res = GPUCompiler.cached_results(NativeBackend.Results, spill_job)
            @test spill_res !== nothing
            if GPUCompiler.supports_relocatable_ir()
                spilled = budget == 64 ? [GPUCompiler.SpilledParam(2, 256, 4, false)] :
                                         GPUCompiler.SpilledParam[]
                @test spill_res.artifact == GPUCompiler.ParamSpillPlan(
                    spilled, budget == 64 ? 24 : 272)
            end
        end

        session_job, _ = NativeCompiler.Native.create_job(NativeBackend.session_kernel, (Int,))
        session_res = GPUCompiler.cached_results(NativeBackend.Results, session_job)
        @test session_res !== nothing
        @test session_res.artifact === nothing

        # Check that kernel survived
        kernel_mi = GPUCompiler.methodinstance(typeof(NativeBackend.kernel), Tuple{Vector{Int}, Int})
        @test check_presence(kernel_mi, token)

        kernel_w_global_mi = GPUCompiler.methodinstance(typeof(NativeBackend.kernel_w_global), Tuple{Vector{Int}, Int, Symbol})
        @test check_presence(kernel_w_global_mi, token)

        # a CodeInstance without inference edges (a kernel making no calls) is
        # serialized with the revalidation sentinel but excluded from the edge
        # verification list on Julia 1.12 (jl_record_edges skips empty-edge CIs),
        # so it deserializes permanently invalid. Fixed by the serialization
        # rework in 1.13; 1.11 uses the old scheme and is unaffected.
        leaf_edges_lost = v"1.12-" <= VERSION < v"1.13-"
        leaf_kernel_mi = GPUCompiler.methodinstance(typeof(NativeBackend.leaf_kernel), Tuple{Vector{Int}})
        @test check_presence(leaf_kernel_mi, token) broken=leaf_edges_lost

        square_mi = GPUCompiler.methodinstance(typeof(NativeBackend.square), Tuple{Float64})
        @test check_presence(square_mi, token)

        # check that identity survived
        # NOTE: external CIs from the workload survive only flakily on 1.13
        #       (the 1.13.0-beta3 backport did not fully fix this), so skip the
        #       check there.
        ext_cis_lost = v"1.12.0-DEV.1268" <= VERSION < v"1.12.5" ||
                       v"1.14.0-" <= VERSION < v"1.14.0-DEV.1843"
        ext_cis_flaky = v"1.13.0-" <= VERSION < v"1.14-"
        if !ext_cis_flaky
            @test any(mi -> check_presence(mi, token), identity_mis) broken=ext_cis_lost
        end

        # Recompiling a foreign method after loading precompiled owner-token CIs
        # may also surface a native owner-less CI for the same MethodInstance.
        # GPUCompiler should prefer the owner-token CI instead of recording both.
        job, _ = NativeCompiler.Native.create_job(identity, (Int,))
        JuliaContext() do ctx
            _, meta = GPUCompiler.compile(:llvm, job)
            @test haskey(meta.compiled, job.source)
        end

        job, _ = NativeCompiler.Native.create_job(NativeBackend.checked_convert, (UInt,); validate=false)
        JuliaContext() do ctx
            _, meta = GPUCompiler.compile(:llvm, job)
            @test haskey(meta.compiled, job.source)
        end
    end
end

# Two package images that each cache code for the same callee hold distinct CodeInstances
# for it, and both are reachable from a kernel calling into both packages (see #1056).
precompile_test_harness("Duplicate CodeInstances") do load_path
    # a package name of its own, as the one loaded by the testset above would not match
    create_standalone(load_path, "DuplicateCompiler", "native.jl")

    write(joinpath(load_path, "SharedHelper.jl"), :(
        module SharedHelper
        @noinline helper(x) = x * 2f0 + 1f0
        end) |> string)
    for name in ("KernelsA", "KernelsB")
        write(joinpath(load_path, "$name.jl"), :(
            module $(Symbol(name))
            import DuplicateCompiler, SharedHelper
            @noinline step(x) = SharedHelper.helper(x) + 1f0
            kernel(x) = step(x)
            let
                job, _ = DuplicateCompiler.Native.create_job(kernel, (Float32,))
                precompile(job)
            end
            end) |> string)
    end
    Base.compilecache(Base.PkgId("KernelsA"), stderr, stdout)
    Base.compilecache(Base.PkgId("KernelsB"), stderr, stdout)

    @eval let
        import DuplicateCompiler, SharedHelper, KernelsA, KernelsB

        kernel(x) = KernelsA.step(x) + KernelsB.step(x)
        job, _ = DuplicateCompiler.Native.create_job(kernel, (Float32,))
        helper_mi = GPUCompiler.methodinstance(typeof(SharedHelper.helper), Tuple{Float32})
        JuliaContext() do ctx
            ir, meta = GPUCompiler.compile(:llvm, job)
            @test haskey(meta.compiled, helper_mi)
            @test count(f -> occursin("helper", LLVM.name(f)), LLVM.functions(ir)) == 1
        end
    end
end

precompile_test_harness("Deferred codegen") do load_path
    create_standalone(load_path, "DeferredCompiler", "native.jl")
    write(joinpath(load_path, "DeferredKernels.jl"), :(
        module DeferredKernels
        import DeferredCompiler, GPUCompiler
        child(p) = (unsafe_store!(p, 42); return)
        parent(p) = (unsafe_store!(p, GPUCompiler.deferred_codegen(
                         Val(typeof(child)), Val(Tuple{Ptr{Int}}))); return)
        let
            job, _ = DeferredCompiler.Native.create_job(parent, (Ptr{Ptr{Cvoid}},))
            precompile(job)
        end
        end) |> string)
    Base.compilecache(Base.PkgId("DeferredKernels"), stderr, stdout)

    @eval let
        import DeferredCompiler, DeferredKernels

        # the parent is inferred while precompiling, but the child is only requested in the
        # session that generates code
        job, _ = DeferredCompiler.Native.create_job(DeferredKernels.parent,
                                                    (Ptr{Ptr{Cvoid}},))
        parent_mi = GPUCompiler.methodinstance(typeof(DeferredKernels.parent),
                                               Tuple{Ptr{Ptr{Cvoid}}})
        @test check_presence(parent_mi, GPUCompiler.cache_owner(job))
        JuliaContext() do ctx
            ir, meta = GPUCompiler.compile(:llvm, job)
            child = only(f for f in LLVM.functions(ir) if occursin("child", LLVM.name(f)))
            @test occursin(LLVM.name(child), string(meta.entry))
        end
    end
end

precompile_test_harness("External calls") do load_path
    create_standalone(load_path, "ExternalCompiler", "native.jl")

    write(joinpath(load_path, "ExternalKernels.jl"), :(
        module ExternalKernels
        import ExternalCompiler, GPUCompiler
        struct Lib end
        square(x) = GPUCompiler.external_call(Lib(), Val(:square), Float32, Tuple{Float32}, x)
        kernel(p) = (unsafe_store!(p, square(unsafe_load(p))); return)
        # (also when inlined at the call site)
        forced(p) = (unsafe_store!(p, @inline GPUCompiler.external_call(
                         Lib(), Val(:square), Float32, Tuple{Float32}, unsafe_load(p))); return)
        for f in (kernel, forced)
            job, _ = ExternalCompiler.Native.create_job(f, (Ptr{Float32},))
            precompile(job)
        end
        end) |> string)
    Base.compilecache(Base.PkgId("ExternalKernels"), stderr, stdout)

    @eval let
        import ExternalCompiler, ExternalKernels

        # the library is found in code inferred while precompiling
        for f in (ExternalKernels.kernel, ExternalKernels.forced)
            job, _ = ExternalCompiler.Native.create_job(f, (Ptr{Float32},); validate=true)
            mi = GPUCompiler.methodinstance(typeof(f), Tuple{Ptr{Float32}})
            @test check_presence(mi, GPUCompiler.cache_owner(job))
            JuliaContext() do ctx
                ir, meta = GPUCompiler.compile(:llvm, job)
                @test GPUCompiler.external_libraries(ir, meta.compiled) ==
                      Dict("square" => ExternalKernels.Lib())
            end
        end
    end
end

else
    @test_skip "requires Julia 1.11"
end # VERSION >= v"1.11"
