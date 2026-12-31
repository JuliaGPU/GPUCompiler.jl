import InteractiveUtils

@testset "reflection" begin
    mod = @eval module $(gensym())
        f(x::Int) = x
    end
    job, _ = Native.create_job(mod.f, (Int,))

    @test only(GPUCompiler.code_lowered(job)) isa Core.CodeInfo

    gen_mod = @eval module $(gensym())
        @generated g(x::Int) = :(x + 1)
    end
    gen_job, _ = Native.create_job(gen_mod.g, (Int,))
    @test only(GPUCompiler.code_lowered(gen_job)) isa Core.CodeInfo

    ci, rt = only(GPUCompiler.code_typed(job))
    @test rt === Int

    @test @filecheck begin
        @check "MethodInstance for {{.*}}f"
        GPUCompiler.code_warntype(job)
    end

    @test @filecheck begin
        @check "@{{(julia|j)_f_[0-9]+}}"
        GPUCompiler.code_llvm(job)
    end

    @test @filecheck begin
        @check "@{{(julia|j)_f_[0-9]+}}"
        GPUCompiler.code_native(job)
    end
end

@testset "concurrent first compilation" begin
    # threads that compile at the same time look up LLVM targets, which must not be
    # registered concurrently. a corrupted target registry hangs target lookups, so this
    # runs in a separate process that we can kill.
    script = """
        using GPUCompiler, LLVM
        include($(repr(joinpath(@__DIR__, "helpers", "runtime.jl"))))
        include($(repr(joinpath(@__DIR__, "helpers", "native.jl"))))
        kernel(p) = (unsafe_store!(p, 1); return)
        go = Threads.Atomic{Bool}(false)
        tasks = map(1:Threads.nthreads()) do _
            Threads.@spawn (while !go[]; GC.safepoint(); end;
                            Native.code_native(devnull, kernel, Tuple{Ptr{Int}}))
        end
        go[] = true
        foreach(wait, tasks)
        targets = let targets = String[], t = LLVM.API.LLVMGetFirstTarget()
            while t != C_NULL && length(targets) <= 1000
                push!(targets, unsafe_string(LLVM.API.LLVMGetTargetName(t)))
                t = LLVM.API.LLVMGetNextTarget(t)
            end
            targets
        end
        allunique(targets) || exit(1)
        """
    cmd = `$(Base.julia_cmd()) --code-coverage=none --project=$(Base.active_project())
           --threads=8 -e $script`
    proc = run(pipeline(cmd; stdout, stderr); wait=false)
    # a process with threads stuck in LLVM doesn't respond to SIGTERM
    timedwait(() -> !process_running(proc), 600) === :ok || kill(proc, Base.SIGKILL)
    @test success(proc)
end

@testset "logging during compilation" begin
    # before Julia 1.12, compilation holds Julia's codegen lock, and a task waiting for it
    # spins without yielding. if logging switches tasks, e.g. while writing to a pipe, to
    # one that needs the lock, neither makes progress. this runs in a separate process,
    # with stderr piped, that we can kill.
    script = """
        using GPUCompiler, LLVM
        include($(repr(joinpath(@__DIR__, "helpers", "runtime.jl"))))
        include($(repr(joinpath(@__DIR__, "helpers", "native.jl"))))
        function GPUCompiler.finish_module!(@nospecialize(job::Native.NativeCompilerJob),
                                            mod::LLVM.Module, entry::LLVM.Function)
            # a task that needs Julia's codegen, which runs if the warning switches tasks
            schedule(Task(() -> Base.invokelatest(eval(:(() -> 42)))))
            @warn "logging during compilation"
            return entry
        end
        kernel(p) = (unsafe_store!(p, 1); return)
        Native.code_llvm(devnull, kernel, Tuple{Ptr{Int}})
        """
    cmd = `$(Base.julia_cmd()) --code-coverage=none --startup-file=no --threads=1
           --project=$(Base.active_project()) -e $script`
    err = Pipe()
    proc = run(pipeline(cmd; stdout, stderr=err); wait=false)
    close(err.in)
    output = @async read(err, String)
    timedwait(() -> !process_running(proc), 300) === :ok || kill(proc, Base.SIGKILL)
    @test success(proc)
    output = fetch(output)
    @test occursin("logging during compilation", output)
    success(proc) || println(output)
end

@testset "target machine before compiling" begin
    # LLVM's targets are registered when GPUCompiler is loaded. Julia only registers the
    # native one, so check another.
    script = """
        using GPUCompiler, LLVM
        tm = GPUCompiler.llvm_machine(PTXCompilerTarget(cap=v"7.0"))
        tm isa LLVM.TargetMachine || exit(1)
        LLVM.dispose(tm)
        """
    cmd = `$(Base.julia_cmd()) --code-coverage=none --startup-file=no
           --project=$(Base.active_project()) -e $script`
    if :NVPTX in LLVM.backends()
        @test success(pipeline(cmd; stdout, stderr))
    else
        @test_skip success(pipeline(cmd; stdout, stderr))
    end
end

@testset "compile do-block" begin
    mod = @eval module $(gensym())
        f(x::Int) = x + 1
    end
    job, _ = Native.create_job(mod.f, (Int,))

    # the block runs in the context of the IR
    name = GPUCompiler.compile(:llvm, job) do ir, meta
        @test context() == context(ir)
        @test meta.entry in ir.functions
        meta.entry.name
    end
    asm, entry = GPUCompiler.compile(:asm, job) do asm, meta
        @test meta.entry in meta.ir.functions
        asm, meta.entry.name
    end
    @test occursin(r"^(julia|j)_f_\d+$", name)
    @test occursin(r"^(julia|j)_f_\d+$", entry) && occursin(entry, asm)

    @test_throws "boom" GPUCompiler.compile((_, _) -> error("boom"), :llvm, job)
end

@testset "compile hook" begin
    mod = @eval module $(gensym())
        f(x::Int) = nothing
        g(x::Int) = nothing
    end

    # the hook sees every job compiled within its scope, and nothing outside it
    seen = []
    GPUCompiler.with_compile_hook(job -> push!(seen, job)) do
        Native.code_execution(mod.f, (Int,))
    end
    @test length(seen) == 1 && only(seen).source.def.name === :f
    @test GPUCompiler.active_compile_hook[] === nothing
    Native.code_execution(mod.g, (Int,))
    @test length(seen) == 1

    # the reflection macros go through the hook once per job, even when the user
    # code compiles the same job repeatedly
    lowered = GPUCompiler.@device_code_lowered begin
        Native.code_execution(mod.f, (Int,))
        Native.code_execution(mod.f, (Int,))
    end
    @test length(lowered) == 1
    @test_throws "no kernels executed" GPUCompiler.@device_code_native mod.f(1)

    # concurrent compilations within the scope are all observed, exactly once each
    mod2 = @eval module $(gensym())
        $((:($(Symbol(:f, i))(x::Int) = nothing) for i in 1:8)...)
    end
    fs = [getfield(mod2, Symbol(:f, i)) for i in 1:8]
    typed = GPUCompiler.@device_code_typed begin
        @sync for f in fs, _ in 1:2
            Threads.@spawn Native.code_execution(f, (Int,))
        end
    end
    @test length(typed) == 8
    @test Set(job.source.def.name for job in keys(typed)) == Set(Symbol(:f, i) for i in 1:8)

    # simultaneous scopes in unrelated tasks do not observe each other's jobs
    ready = Channel(2)
    proceed = Channel(2)
    tasks = map((mod.f, mod.g)) do f
        Threads.@spawn GPUCompiler.@device_code_typed begin
            put!(ready, nothing)
            take!(proceed)
            Native.code_execution(f, (Int,))
        end
    end
    take!(ready)
    take!(ready)
    put!(proceed, nothing)
    put!(proceed, nothing)
    outputs = fetch.(tasks)
    @test all(length(output) == 1 for output in outputs)
    @test Set(only(keys(output)).source.def.name for output in outputs) == Set((:f, :g))

    # scoped: tasks spawned inside the scope inherit the hook, others don't
    seen = []
    GPUCompiler.with_compile_hook(job -> push!(seen, job)) do
        wait(Threads.@spawn GPUCompiler.run_compile_hook(:inside))
    end
    wait(Threads.@spawn GPUCompiler.run_compile_hook(:outside))
    @test seen == [:inside]

    # the macros accept jobs of back-ends that do not compile through LLVM, as long
    # as they fire the hook and implement the reflection functions of their stages
    mod3 = @eval module $(gensym())
        struct ForeignJob
            name::Symbol
        end
        Base.show(io::IO, job::ForeignJob) = print(io, "ForeignJob(", job.name, ")")
        $GPUCompiler.code_lowered(job::ForeignJob) = Any[job.name]
        function $GPUCompiler.code_typed(job::ForeignJob; marker=job.name)
            @assert $GPUCompiler.active_compile_hook[] === nothing
            Any[marker]
        end
        $GPUCompiler.code_native(io::IO, job::ForeignJob; marker=job.name) = print(io, marker)
        $GPUCompiler.code_warntype(io::IO, job::ForeignJob) = println(io, "typed ", job.name)
        macro foreign_code(ex...)
            hook = (job; io::IO=stdout) -> print(io, job.name)
            $GPUCompiler.emit_hooked_compilation(hook, ex...; job_filter=job -> job isa ForeignJob)
        end
        report(job) = $GPUCompiler.run_compile_hook(job)
        function filtered(io)
            @foreign_code io=io begin
                report(:other_backend)
                report(ForeignJob(:foreign))
                report(ForeignJob(:foreign))
            end
        end
        rejected() = @foreign_code report(:other_backend)
    end
    typed = GPUCompiler.@device_code_typed begin
        mod3.report(mod3.ForeignJob(:foreign))
        mod3.report(mod3.ForeignJob(:foreign))
    end
    @test typed == Dict(mod3.ForeignJob(:foreign) => Any[:foreign])
    @test sprint(mod3.filtered) == "foreign"
    @test_throws "no kernels executed" mod3.rejected()
    warntype = sprint() do io
        GPUCompiler.@device_code_warntype io=io mod3.report(mod3.ForeignJob(:foreign))
    end
    @test occursin("ForeignJob(foreign)", warntype) && occursin("typed foreign", warntype)
    @test GPUCompiler.@device_code_lowered(mod3.report(mod3.ForeignJob(:foreign))) == [:foreign]
    typed = GPUCompiler.@device_code_typed marker=:forwarded begin
        mod3.report(mod3.ForeignJob(:foreign))
    end
    @test only(values(typed)) == [:forwarded]
    native = sprint() do io
        GPUCompiler.@device_code_native io=io marker=:assembly mod3.report(mod3.ForeignJob(:foreign))
    end
    @test occursin("assembly", native)
    @test_throws "code_llvm is not supported" GPUCompiler.@device_code_llvm(
        io=devnull, mod3.report(mod3.ForeignJob(:foreign)))
    @test_throws "code_native is not supported" GPUCompiler.code_native(devnull, :unsupported)
    mktempdir() do dir
        @test_throws "device_code is not supported" GPUCompiler.@device_code(
            dir=dir, mod3.report(mod3.ForeignJob(:foreign)))
        @test isempty(readdir(dir))
    end
    @test GPUCompiler.active_compile_hook[] === nothing

    # One expression can report both CompilerJobs and a back-end's own job type.
    mixed = GPUCompiler.@device_code_typed begin
        Native.code_execution(mod.f, (Int,))
        mod3.report(mod3.ForeignJob(:foreign))
        mod3.report(mod3.ForeignJob(:foreign))
    end
    @test length(mixed) == 2
    @test mixed[mod3.ForeignJob(:foreign)] == [:foreign]
    @test count(job -> job isa CompilerJob, keys(mixed)) == 1
end

@testset "compile hook and cached kernels" begin
    mod = @eval module $(gensym())
        mutable struct Results
            asm::Union{Nothing,String}
            Results() = new(nothing)
        end
        kernel(x::Int) = nothing
    end

    # a back-end that reports every lookup, like `GPUCompiler.cached_results` recommends
    compiles = Ref(0)
    function launch(job)
        GPUCompiler.run_compile_hook(job)
        res = GPUCompiler.cached_results(mod.Results, job)
        if res === nothing || res.asm === nothing
            asm = JuliaContext() do ctx
                asm, meta = GPUCompiler.compile(:asm, job)
                LLVM.dispose(meta.ir)
                asm
            end
            compiles[] += 1
            res = @something res GPUCompiler.cached_results(mod.Results, job)
            res.asm = asm
        end
        return res
    end
    job, _ = Native.create_job(mod.kernel, (Int,); kernel=true)
    launch(job)
    @test compiles[] == 1

    # reflection observes cached kernels without recompiling them
    lowered = GPUCompiler.@device_code_lowered begin
        launch(job)
        launch(job)
    end
    @test length(lowered) == 1
    @test compiles[] == 1

    # the same goes for the legacy `cached_compilation`, whose cache is keyed on the
    # world age, so both lookups have to happen in one function
    function legacy_lookups(job)
        cache = Dict{Any,Any}()
        linked = Ref(0)
        compiler(job) = nothing
        linker(job, asm) = (linked[] += 1; :kernel)
        GPUCompiler.cached_compilation(cache, job.source, job.config, compiler, linker)
        seen = []
        GPUCompiler.with_compile_hook(job -> push!(seen, job)) do
            GPUCompiler.cached_compilation(cache, job.source, job.config, compiler, linker)
        end
        return seen, linked[]
    end
    seen, linked = legacy_lookups(job)
    @test only(seen).source === job.source
    @test linked == 1

    # installing a hook through the deprecated `compile_hook` binding still works
    seen = []
    with(GPUCompiler.compile_hook => job -> push!(seen, job)) do
        launch(job)
    end
    @test only(seen) == job
end

@testset "reflection of failed compilations" begin
    mod = @eval module $(gensym())
        good(x::Int) = nothing
        bad(x::Int) = println(x)
        struct WrappedError <: Exception
            inner
        end
    end
    compile_good() = Native.code_execution(mod.good, (Int,))
    compile_bad() = Native.code_execution(mod.bad, (Int,))
    io = IOBuffer()
    inspected() = String(take!(io))

    # only the job that failed is inspected, after which the error propagates
    @test_throws InvalidIRError GPUCompiler.@device_code_warntype io=io only_failed=true begin
        compile_good()
        compile_bad()
    end
    output = inspected()
    @test occursin("bad", output) && !occursin("good", output)

    # which is what the error message suggests doing
    err = try compile_bad() catch err; err end
    @test occursin("@device_code_typed only_failed=true interactive=true", sprint(showerror, err))

    # without a failure, nothing is inspected and the macro returns as usual
    @test isempty(GPUCompiler.@device_code_typed only_failed=true compile_good())
    @test isempty(GPUCompiler.@device_code_typed only_failed=true nothing)

    # failures are found regardless of how the error that escapes is wrapped
    @test_throws CompositeException GPUCompiler.@device_code_warntype io=io only_failed=true begin
        @sync Threads.@spawn compile_bad()
    end
    @test occursin("bad", inspected())
    @test_throws LoadError GPUCompiler.@device_code_warntype io=io only_failed=true begin
        try
            compile_bad()
        catch err
            throw(LoadError("script.jl", 1, err))
        end
    end
    @test occursin("bad", inspected())
    @test_throws mod.WrappedError GPUCompiler.@device_code_warntype io=io only_failed=true begin
        try
            compile_bad()
        catch err
            throw(mod.WrappedError(err))
        end
    end
    @test occursin("bad", inspected())

    # failures the code recovers from are inspected too
    GPUCompiler.@device_code_warntype io=io only_failed=true begin
        try
            compile_bad()
        catch
        end
    end
    @test occursin("bad", inspected())

    # unrelated errors propagate without inspection
    @test_throws "unrelated" GPUCompiler.@device_code_warntype io=io only_failed=true error("unrelated")
    @test isempty(inspected())

    # a failure to inspect is reported, but does not replace the original error
    mod2 = @eval module $(gensym())
        macro broken_code(ex...)
            hook = (job;) -> error("broken reflection")
            $GPUCompiler.emit_hooked_compilation(hook, ex...)
        end
        macro broken_filter(ex...)
            $GPUCompiler.emit_hooked_compilation(identity, ex...;
                                                 job_filter=job -> error("broken filter"))
        end
        broken_code(f) = @broken_code only_failed=true f()
        broken_filter(f) = @broken_filter only_failed=true f()
    end
    for f in (mod2.broken_code, mod2.broken_filter)
        @test_logs (:error, r"Failed to inspect") match_mode=:any begin
            @test (try f(compile_bad) catch err; err end) isa InvalidIRError
        end
    end
end

@testset "interactive reflection" begin
    mod = @eval module $(gensym())
        kernel(x::Int) = nothing
    end
    job, _ = Native.create_job(mod.kernel, (Int,))

    # Cthulhu.jl is reached through the hook its package extension sets
    original = GPUCompiler.descender[]
    try
        GPUCompiler.descender[] = nothing
        @test_throws "using Cthulhu" GPUCompiler.code_typed(job; interactive=true)

        calls = []
        GPUCompiler.descender[] = (mi; kwargs...) -> push!(calls, (mi, NamedTuple(kwargs)))
        GPUCompiler.code_typed(job; interactive=true, optimize=false)
        GPUCompiler.code_warntype(job; interactive=true)
        @test length(calls) == 2
        # ... with the method instance that is compiled, not its signature to look up again
        @test all(((mi, _),) -> mi === job.source, calls)
        @test all(((_, kw),) -> kw.interp isa GPUCompiler.GPUInterpreter, calls)
        @test calls[1][2].warntype == false && calls[1][2].optimize == false
        @test calls[2][2].warntype == true
    finally
        GPUCompiler.descender[] = original
    end
end

@testset "method instances for type-valued callees and arguments" begin
    # JuliaLang/julia#62001: closed type-valued callees and arguments
    # dispatch on Core.TypeEgal keys instead of Type{T}
    mi = GPUCompiler.methodinstance(Base._stable_typeof(Vector{Int}), Tuple{typeof(undef), Int})
    @test mi isa Core.MethodInstance
    @test Base.isdispatchtuple(mi.specTypes)

    mi = GPUCompiler.methodinstance(typeof(identity), Tuple{Type{Int}})
    @test mi isa Core.MethodInstance
    @test Base.isdispatchtuple(mi.specTypes)
end

# on 1.10, `methodinstance` is the generic, allocating lookup
VERSION >= v"1.11.0-DEV.1552" && @testset "method instance lookups don't allocate" begin
    # back-ends look up the method instance on every kernel launch
    mod = @eval module $(gensym())
        import GPUCompiler
        kernel(args...) = nothing
        lookup() = GPUCompiler.methodinstance(typeof(kernel),
                                              $(Tuple{Vector{Int}, ntuple(_ -> Int, 40)...}))
        lookup_type() = GPUCompiler.methodinstance(typeof(kernel), Tuple{Type{Int}, Int})
    end
    mod.lookup()
    @test (@allocated mod.lookup()) == 0
    mod.lookup_type()
    @test (@allocated mod.lookup_type()) == 0
end

@testset "compilation" begin
    @testset "callable structs" begin
        mod = @eval module $(gensym())
            struct MyCallable end
            (::MyCallable)(a, b) = a+b
        end

        (ci, rt) = Native.code_typed(mod.MyCallable(), (Int, Int), kernel=false)[1]
        @test ci.slottypes[1] == Core.Compiler.Const(mod.MyCallable())
    end

    @testset "compilation database" begin
        mod = @eval module $(gensym())
            @noinline inner(x) = x+1
            function outer(x, sym)
                if sym == :a
                    return inner(x)
                end
                return x
            end
        end

        # A relocatable back-end keeps the Symbol reference symbolic in `:llvm`.
        job, _ = Native.create_job(mod.outer, (Int, Symbol); validate=false,
                                   relocations=:patch)
        JuliaContext() do ctx
            ir, meta = GPUCompiler.compile(:llvm, job)

            meth = only(methods(mod.outer, (Int, Symbol)))

            mis = filter(mi->mi.def == meth, keys(meta.compiled))
            @test length(mis) == 1

            other_mis = filter(mi->mi.def != meth, keys(meta.compiled))
            @test length(other_mis) == 1
            @test only(other_mis).def in methods(mod.inner)

            if GPUCompiler.supports_relocatable_ir()
                @test length(meta.relocations) == 1
                @test only(meta.relocations.records).target isa GPUCompiler.JuliaValueRef
            end
        end
    end

    @testset "advanced database" begin
        mod = @eval module $(gensym())
            @noinline inner(x) = x+1
            foo(x) = sum(inner, fill(x, 10, 10))
        end

        job, _ = Native.create_job(mod.foo, (Float64,); validate=false)
        JuliaContext() do ctx
            # shouldn't segfault
            ir, meta = GPUCompiler.compile(:llvm, job)

            meth = only(methods(mod.foo, (Float64,)))

            mis = filter(mi->mi.def == meth, keys(meta.compiled))
            @test length(mis) == 1

            inner_methods = filter(keys(meta.compiled)) do mi
                mi.def in methods(mod.inner) &&
                mi.specTypes == Tuple{typeof(mod.inner), Float64}
            end
            @test length(inner_methods) == 1
        end
    end

    @testset "compiled names after sanitization" begin
        # `a+b`, `a-b` and `a/b` all sanitize to `a_b`, and with the module-local name
        # counters of Julia 1.14 their functions get the same number too
        mod = @eval module $(gensym())
            @noinline var"a+b"(x) = x + 1
            @noinline var"a-b"(x) = x * 3
            @noinline var"a/b"(x) = x ⊻ 5
            outer(x) = var"a+b"(x) - var"a-b"(x) + var"a/b"(x)
        end

        job, _ = Native.create_job(mod.outer, (Int,); validate=false)
        JuliaContext() do ctx
            ir, meta = GPUCompiler.compile(:llvm, job)

            entry(f) = only(v for (mi, v) in meta.compiled if mi.def in methods(f))
            names = [entry(f).specfunc for f in (mod.var"a+b", mod.var"a-b", mod.var"a/b")]
            @test allunique(names)
            for (name, op) in zip(names, (" add ", " mul ", " xor "))
                @test GPUCompiler.safe_name(name) == name
                @test haskey(ir.functions, name)
                @test occursin(op, string(ir.functions[name]))
            end
        end
    end

    @testset "cached compilation" begin
        mod = @eval module $(gensym())
            @noinline child(i) = i
            kernel(i) = child(i)+1
        end

        # smoke test
        job, _ = Native.create_job(mod.kernel, (Int64,))
        @test @filecheck begin
            @check_label "define i64 @{{(julia|j)_kernel_[0-9]+}}"
            @check "add i64 %{{[0-9]+}}, 1"
            GPUCompiler.code_llvm(job)
        end

        # basic redefinition
        @eval mod kernel(i) = child(i)+2
        job, _ = Native.create_job(mod.kernel, (Int64,))
        @test @filecheck begin
            @check_label "define i64 @{{(julia|j)_kernel_[0-9]+}}"
            @check "add i64 %{{[0-9]+}}, 2"
            GPUCompiler.code_llvm(job)
        end
    end

    @testset "cached results" begin
        mod = @eval module $(gensym())
            Base.Experimental.@MethodTable(other_method_table)

            mutable struct Results
                asm::Union{Nothing,String}
                Results() = new(nothing)
            end
            mutable struct OtherResults
                data::Any
                OtherResults() = new(nothing)
            end

            @noinline child(i) = i
            kernel(i) = child(i)+1
        end

        job, _ = Native.create_job(mod.kernel, (Int64,))

        # before any code exists for the job, the lookup comes up empty
        @test GPUCompiler.cached_results(mod.Results, job) === nothing

        # get-or-create: first access after inference yields an empty struct, later
        # accesses return the same one
        precompile(job)
        res = GPUCompiler.cached_results(mod.Results, job)
        @test res isa mod.Results
        @test res.asm === nothing
        res.asm = "compiled"
        @test GPUCompiler.cached_results(mod.Results, job) === res

        # independent consumers get independent structs for the same job
        other = GPUCompiler.cached_results(mod.OtherResults, job)
        @test other isa mod.OtherResults
        @test GPUCompiler.cached_results(mod.Results, job) === res

        # results are keyed by the full config: a job differing only in codegen-level
        # settings (here: the kernel name) must not share artifacts
        named_job, _ = Native.create_job(mod.kernel, (Int64,); name="custom")
        @test named_job.source === job.source
        named_res = GPUCompiler.cached_results(mod.Results, named_job)
        @test named_res !== res
        @test named_res.asm === nothing

        # ... but an equal config constructed from scratch resolves to the same struct
        job2, _ = Native.create_job(mod.kernel, (Int64,))
        @test GPUCompiler.cached_results(mod.Results, job2) === res

        # an unrelated world-age advance keeps the existing CodeInstance valid
        @eval mod unrelated() = nothing
        later_job, _ = Native.create_job(mod.kernel, (Int64,))
        @test later_job.world > job.world
        @test GPUCompiler.cached_results(mod.Results, later_job) === res

        # vararg kernels: on 1.14+, inference caches these under the compilable
        # (vararg-widened) MethodInstance rather than the fully-specialized job.source,
        # which the lookup needs to chase
        vmod = @eval module $(gensym())
            kernel(args...) = nothing
        end
        vjob, _ = Native.create_job(vmod.kernel, (Int64, Int64))
        precompile(vjob)
        @test GPUCompiler.cached_results(mod.Results, vjob) isa mod.Results

        @static if GPUCompiler.HAS_INTEGRATED_CACHE
            # The compiler may report CIs for several foreign owners when the same MI has
            # been inferred through multiple interpreters. Codegen must select this job's
            # owner rather than treating every non-native CI as interchangeable.
            other_owner_job, _ = Native.create_job(
                mod.kernel, (Int64,); method_table=mod.other_method_table)
            precompile(other_owner_job)
            other_owner_res = GPUCompiler.cached_results(mod.Results, other_owner_job)
            @test other_owner_res !== res
            JuliaContext() do ctx
                _, meta = GPUCompiler.compile(:llvm, job)
                @test meta.compiled[job.source].ci.owner === GPUCompiler.cache_owner(job)
            end
        end

        # redefinition invalidates: a job in the new world gets a fresh struct
        @eval mod kernel(i) = child(i)+2
        new_job, _ = Native.create_job(mod.kernel, (Int64,))
        # ... after first showing up empty, as the old CodeInstance no longer covers
        # the new world
        @test GPUCompiler.cached_results(mod.Results, new_job) === nothing
        precompile(new_job)
        new_res = GPUCompiler.cached_results(mod.Results, new_job)
        @test new_res !== res
        @test new_res.asm === nothing

    end

    @testset "kernel parameter budget" begin
        mod = @eval module $(gensym())
            mutable struct Results
                plan::Any
                Results() = new(nothing)
            end
            function kernel(t::NTuple{64,Float32}, i::Int, out::Ptr{Float32})
                unsafe_store!(out, @inbounds t[i])
                return
            end

            # spilling `a` only moves padding before `b`, which spilling it then removes
            struct Aligned
                v::NTuple{2,VecElement{Float64}}
            end
            function padded(a::NTuple{4,Float32}, b::Aligned, out::Ptr{Float64})
                unsafe_store!(out, a[1] + b.v[1].value)
                return
            end

            # spilling `b`, the first of two equally large arguments, doesn't make the
            # parameters smaller, but spilling `d` alone makes them fit
            function either(a::UInt8, b::NTuple{9,UInt8}, c::Int32, d::NTuple{9,UInt8},
                            out::Ptr{UInt8})
                unsafe_store!(out, a + b[1] + c % UInt8 + d[1])
                return
            end

            # spilling either alone leaves `c` at the same offset, spilling both moves it
            function jointly(a::NTuple{3,UInt32}, b::NTuple{3,UInt32}, c::UInt128,
                             out::Ptr{UInt32})
                unsafe_store!(out, a[1] + b[1] + c % UInt32)
                return
            end

            # reads the argument in a function that isn't inlined (with constant indices, as
            # Julia 1.10 and 1.11 check bounds of `@inbounds` tuple indexing anyway)
            @noinline child(t, i) = t[1] + t[16] * i
            function indirect(t::NTuple{16,Int}, i::Int, out::Ptr{Int})
                unsafe_store!(out, child(t, i))
                return
            end

            using ..GPUCompiler: deferred_codegen
            const TT = Tuple{NTuple{64,Float32},Int,Ptr{Ptr{Cvoid}}}
            function recursive(t::NTuple{64,Float32}, i::Int, out::Ptr{Ptr{Cvoid}})
                unsafe_store!(out, deferred_codegen(Val(typeof(recursive)), Val(TT)), i)
                unsafe_store!(Ptr{Float32}(out), @inbounds t[i])
                return
            end
        end
        tt = (NTuple{64,Float32}, Int, Ptr{Float32})

        # the budget only affects code generation: jobs share inferred code, but not results
        # (without the Julia runtime, as Julia 1.10 and 1.11 pass the argument to it to throw
        # a bounds error, even with `@inbounds`, and without validating the GPU runtime calls
        # that replace that)
        job, _ = Native.create_job(mod.kernel, tt; kernel=true, jlruntime=false,
                                   validate=false)
        small_job, _ = Native.create_job(mod.kernel, tt; kernel=true, jlruntime=false,
                                         validate=false, kernel_param_budget=64)
        @test job.config != small_job.config
        @test hash(job.config) != hash(small_job.config)
        @test GPUCompiler.cache_owner(job) == GPUCompiler.cache_owner(small_job)
        @test CompilerConfig(small_job.config).kernel_param_budget == 64

        plans = map((job, small_job)) do job
            JuliaContext() do ctx
                _, meta = GPUCompiler.compile(:llvm, job)
                meta.param_spill
            end
        end
        @test plans[1] === nothing
        @test plans[2] == GPUCompiler.ParamSpillPlan([GPUCompiler.SpilledParam(2, 256, 4, false)], 24)

        @static if GPUCompiler.HAS_INTEGRATED_CACHE
            res = GPUCompiler.cached_results(mod.Results, job)
            small_res = GPUCompiler.cached_results(mod.Results, small_job)
            @test res isa mod.Results && small_res isa mod.Results
            @test res !== small_res
        end

        # the runtime library doesn't depend on it
        @test GPUCompiler.runtime_config(job) == GPUCompiler.runtime_config(small_job)

        pjob, _ = Native.create_job(mod.padded, (NTuple{4,Float32}, mod.Aligned, Ptr{Float64});
                                    kernel=true, jlruntime=false, validate=false,
                                    kernel_param_budget=24)
        @test JuliaContext() do ctx
            GPUCompiler.compile(:llvm, pjob)[2].param_spill
        end == GPUCompiler.ParamSpillPlan([GPUCompiler.SpilledParam(2, 16, 4, false),
                                           GPUCompiler.SpilledParam(3, 16, 16, false)], 24)

        # (UInt128 is only 16-byte aligned since Julia 1.12)
        if Base.datatype_alignment(UInt128) == 16
            jjob, _ = Native.create_job(mod.jointly,
                                        (NTuple{3,UInt32}, NTuple{3,UInt32}, UInt128,
                                         Ptr{UInt32});
                                        kernel=true, jlruntime=false, validate=false,
                                        kernel_param_budget=40)
            @test JuliaContext() do ctx
                GPUCompiler.compile(:llvm, jjob)[2].param_spill
            end == GPUCompiler.ParamSpillPlan([GPUCompiler.SpilledParam(2, 12, 4, false),
                                               GPUCompiler.SpilledParam(3, 12, 4, false)], 40)
        end

        # 1 + 9 (+ 2) + 4 + 9 (+ 7) + 8 bytes, or 1 (+ 7) + 8 + 4 + 9 (+ 3) + 8 when spilling
        # `b`, but 1 + 9 (+ 2) + 4 + 8 + 8 when spilling `d`
        ett = (UInt8, NTuple{9,UInt8}, Int32, NTuple{9,UInt8}, Ptr{UInt8})
        eplan(budget) = JuliaContext() do ctx
            ejob, _ = Native.create_job(mod.either, ett; kernel=true, jlruntime=false,
                                        validate=false, kernel_param_budget=budget)
            GPUCompiler.compile(:llvm, ejob)[2].param_spill
        end
        @test eplan(40) == GPUCompiler.ParamSpillPlan(GPUCompiler.SpilledParam[], 40)
        @test eplan(32) ==
              GPUCompiler.ParamSpillPlan([GPUCompiler.SpilledParam(5, 9, 1, false)], 32)

        # parameters that don't fit get the smallest layout, and the error names the kernel
        msg = try
            eplan(31)
            ""
        catch err
            @test err isa GPUCompiler.ParamBudgetError
            @test err.budget == 31
            @test err.plan ==
                  GPUCompiler.ParamSpillPlan([GPUCompiler.SpilledParam(5, 9, 1, false)], 32)
            sprint(showerror, err)
        end
        @test occursin(r"the arguments of .*either\(::UInt8, .*\) take 32 bytes", msg)

        # reading the argument directly from memory, or from a copy on the stack where the
        # function it's passed to can't take a pointer to global memory
        for spill_casts in (true, false)
            job, _ = Native.create_job(mod.indirect, (NTuple{16,Int}, Int, Ptr{Int});
                                       kernel=true, jlruntime=false, validate=false,
                                       spill_casts, kernel_param_budget=40)
            obj, entry, plan, ir = JuliaContext() do ctx
                GPUCompiler.compile(:obj, job) do obj, meta
                    Vector{UInt8}(codeunits(obj)), meta.entry.name, meta.param_spill,
                    string(meta.ir)
                end
            end
            @test plan == GPUCompiler.ParamSpillPlan(
                [GPUCompiler.SpilledParam(2, 128, 8, !spill_casts)], 24)
            @test occursin("llvm.memcpy", ir) == !spill_casts

            t = ntuple(i -> 10i, 16)
            out = Ref(0)
            fptr, lljit, _ = Native.load(obj, entry, GPUCompiler.Relocations())
            @dispose lljit=lljit begin
                ccall(fptr, Cvoid, (Ref{NTuple{16,Int}}, Int, Ptr{Int}), t, 5, out)
            end
            @test out[] == 10 + 160 * 5
        end

        # device code would call the kernel with its arguments by value
        rjob, _ = Native.create_job(mod.recursive, mod.TT; kernel=true, jlruntime=false,
                                    validate=false, kernel_param_budget=64)
        @test_throws "can't be requested from device code" JuliaContext() do ctx
            GPUCompiler.compile(:llvm, rjob)
        end

        # targets that can't pass arguments through memory only check the budget
        mod2 = @eval module $(gensym())
            kernel(t::NTuple{8,Int}) = return
        end
        bpf_plan(budget) = JuliaContext() do ctx
            bjob, _ = BPF.create_job(mod2.kernel, (NTuple{8,Int},); kernel=true,
                                     validate=false, kernel_param_budget=budget)
            GPUCompiler.compile(:llvm, bjob)[2].param_spill
        end
        @test bpf_plan(64) == GPUCompiler.ParamSpillPlan(GPUCompiler.SpilledParam[], 64)
        err = try
            bpf_plan(32)
        catch err
            err
        end
        @test err isa GPUCompiler.ParamBudgetError
        @test err.plan == GPUCompiler.ParamSpillPlan(GPUCompiler.SpilledParam[], 64)

        @test_throws "Invalid kernel_param_budget" CompilerConfig(
            BPFCompilerTarget(), Native.CompilerParams(); kernel_param_budget=-1)
        @test_throws "requires entry_abi=:specfunc" CompilerConfig(
            BPFCompilerTarget(), Native.CompilerParams(); entry_abi=:func,
            kernel_param_budget=64)
    end

    @testset "runtime cache invalidation" begin
        # The cached bitcode of a runtime function must follow the invalidation of its
        # CodeInstance, as runtime functions can be redefined during a session.
        @eval Native.Runtime signal_exception() = nothing

        func_job, _ = Native.create_job(identity, (Nothing,); entry_abi=:func, opt_level=3)
        rt_config = GPUCompiler.runtime_config(func_job)
        @test rt_config.entry_abi === :specfunc
        @test rt_config.opt_level == 0

        method = only(filter(m -> m.name === :signal_exception,
                             GPUCompiler.runtime_library(Native.Runtime).methods))
        function cached_bitcode()
            job, _ = Native.create_job(identity, (Nothing,))
            job = CompilerJob(job.source, job.config, Base.get_world_counter())
            JuliaContext() do ctx
                first(GPUCompiler.library_function(job, method; legalized=false))
            end
        end
        old = cached_bitcode()
        @test cached_bitcode() === old

        # An unrelated world change must not invalidate an otherwise-current function.
        Core.eval(Native.Runtime, :(runtime_cache_world_bump() = nothing))
        @test cached_bitcode() === old

        @eval Native.Runtime signal_exception() = return
        @test cached_bitcode() !== old
    end

    @testset "runtime relocations" begin
        # runtime functions like `box_bool` may reference Julia singletons through
        # `julia.constgv` globals. Keep their Julia identities with the cached bitcode
        # so the final kernel can resolve them in its own session.
        job, _ = Native.create_job(identity, (Nothing,))
        JuliaContext() do ctx
            rt, relocations = GPUCompiler.load_runtime(job)
            used = 0
            for gv in rt.globals
                haskey(gv.metadata, "julia.constgv") || continue
                isempty(gv.uses) && continue
                used += 1
                init = gv.initializer
                @test init === nothing
                rec = GPUCompiler.find_relocation(relocations, gv.name)
                @test rec !== nothing && rec.kind === GPUCompiler.SlotSite
            end
            if GPUCompiler.supports_relocatable_ir()
                # otherwise Julia embeds addresses without tagging globals
                @test used > 0
            end
        end
    end

    @testset "custom pass pipelines" begin
        # Reactant.jl and StaticRuntime.jl register GPUCompiler's passes themselves.
        # Reactant.jl first links the entire runtime.
        mod = @eval module $(gensym())
            allocate(x) = Ref(x)
        end
        job, _ = Native.create_job(mod.allocate, (Int,); optimize=false, cleanup=false,
                                   validate=false, libraries=false, jlruntime=false)
        JuliaContext() do ctx
            ir, meta = GPUCompiler.compile(:llvm, job)
            relocations = meta.relocations
            @test haskey(ir.functions, "julia.gc_alloc_obj")

            runtime, runtime_relocations = GPUCompiler.load_runtime(job)
            GPUCompiler.link_relocatable!(ir, relocations, runtime, runtime_relocations)
            @test !isdeclaration(ir.functions["gpu_gc_pool_alloc"])

            GPUCompiler.with_llvm_machine(job.config.target) do tm
                @dispose pb=PassBuilder() begin
                    register!(pb, GPUCompiler.GPULowerCPUFeaturesPass(job))
                    register!(pb, GPUCompiler.GPULowerPTLSPass(job))
                    register!(pb, GPUCompiler.GPULowerGCFramePass(job, relocations))
                    register!(pb, GPUCompiler.GPUInternalizeRuntimePass(job))
                    register!(pb, GPUCompiler.GPULinkLibrariesPass(job))
                    register!(pb, GPUCompiler.GPUFinishRuntimeIntrinsicsPass(job))
                    register!(pb, GPUCompiler.AddKernelStatePass(job))
                    register!(pb, GPUCompiler.LowerKernelStatePass(job))
                    register!(pb, GPUCompiler.CleanupKernelStatePass(job))
                    register!(pb, GPUCompiler.IRCEWithCleanupPass(job))
                    register!(pb, GPUCompiler.AnnotateThrowBranchesPass())
                    add!(pb, ModulePassManager()) do mpm
                        GPUCompiler.buildNewPMPipeline!(mpm, job, 2)
                    end
                    run!(pb, ir, tm)
                end
            end
            @test isempty(ir.functions["julia.gc_alloc_obj"].uses)
            @test !isempty(ir.functions["gpu_gc_pool_alloc"].uses)
        end
    end

    @testset "runtime boxing on the host" begin
        # sysimage builds and package images compile the runtime's boxing functions for the
        # host, so they can't refer to type objects by symbol: on Windows, these data
        # symbols don't link.
        for (T, t) in [Int8 => :int8, Int16 => :int16, Int32 => :int32, Int64 => :int64,
                       UInt8 => :uint8, UInt16 => :uint16, UInt32 => :uint32,
                       UInt64 => :uint64, Bool => :bool, Float32 => :float32,
                       Float64 => :float64]
            f = getfield(GPUCompiler.Runtime, Symbol("box_$t"))
            ir = sprint(io->InteractiveUtils.code_llvm(io, f, Tuple{T}; dump_module=true))
            @test !occursin(r"@jl_\w+_type\b", ir)

            # the tag is the one Julia writes
            tag = GPUCompiler.Runtime.type_tag(T)
            if tag isa Expr
                @test Core.eval(GPUCompiler.Runtime, tag) == UInt(pointer_from_objref(T))
            else
                @test GPUCompiler.small_typeof(tag) == Some(T)
            end
        end
    end

    @testset "boxed constant materialization" begin
        # Since JuliaLang/julia#55045, isbits union constants stay boxed. Device jobs must
        # embed copies instead of referring to GC-managed host boxes.
        device = (; jlruntime=false)
        mod = @eval module $(gensym())
            union_smalltag(cond::Bool, a::Int32) = cond ? a : Int64(0)
            union_float(cond::Bool, a::Float32) = cond ? a : 1.0
            union_ghost(cond::Bool, a::Int32) = cond ? a : nothing
            @noinline produce_true(cond::Bool, a::Int32) = cond ? a : true
            @noinline produce_false(cond::Bool, a::Int32) = cond ? a : false
            function consume_true(cond::Bool, a::Int32)
                x = produce_true(cond, a)
                x isa Bool && x && return Int32(1)
                return Int32(0)
            end
            function consume_false(cond::Bool, a::Int32)
                x = produce_false(cond, a)
                x isa Bool && !x && return Int32(1)
                return Int32(0)
            end
            function kernel(p::Ptr{Int64}, cond::Bool, a::Int32)
                x = cond ? a : Int64(0)
                unsafe_store!(p, Int64(x))
                return
            end
            function egal_kernel(p::Ptr{Bool}, cond::Bool, a::Int32)
                x = cond ? a : Int64(0)
                unsafe_store!(p, x === Int64(0))
                return
            end
        end

        # smalltag constants materialize fully session-portably
        ir = sprint(io->Native.code_llvm(io, mod.union_smalltag, Tuple{Bool, Int32};
                                         dump_module=true, validate=true, device...))
        @static if VERSION >= v"1.14.0-DEV.1348"
            @test occursin("_box", ir)
            @test !occursin("inttoptr", ir)
        end

        # non-smalltag constants carry a host type pointer in the box header,
        # but the payload is still device-resident
        ir = sprint(io->Native.code_llvm(io, mod.union_float, Tuple{Bool, Float32};
                                         dump_module=true, validate=true, device...))
        @static if VERSION >= v"1.14.0-DEV.1348"
            @test occursin("_box", ir)
        end

        # Boxed Bool leaves use canonical device boxes.
        for (f, name) in ((mod.consume_true, "jl_true"),
                          (mod.consume_false, "jl_false"))
            ir = sprint(io->Native.code_llvm(io, f, Tuple{Bool, Int32};
                                             dump_module=true, validate=true, device...))
            @static if VERSION >= v"1.14.0-DEV.1348"
                @test occursin("@$(name)_box = private unnamed_addr constant", ir)
                @test !occursin("@$name = external", ir)
                @test !occursin("inttoptr", ir)
            end
        end

        # zero-sized identity objects remain opaque host tokens
        ir = sprint(io->Native.code_llvm(io, mod.union_ghost, Tuple{Bool, Int32};
                                         dump_module=true, validate=true, device...))
        @test !occursin("_box", ir)

        # kernel compilation, including bits-egal on the materialized leaf
        Native.code_execution(mod.kernel, (Ptr{Int64}, Bool, Int32); device...)
        Native.code_execution(mod.egal_kernel, (Ptr{Bool}, Bool, Int32); device...)

        # Classification records whether the module stayed session-portable; eager
        # lowering then resolves any remaining relocation slots.
        collect_job, _ = Native.create_job(mod.kernel, (Ptr{Int64}, Bool, Int32); device...)
        namespace = GPUCompiler.relocation_namespace(collect_job)
        collect!(m, map) = GPUCompiler.collect_julia_value_relocations!(collect_job, m, map)
        JuliaContext() do ctx
            # Unlike Int128, vector-shaped tuples are 16-byte aligned on all
            # supported architectures and Julia versions.
            aligned = (VecElement(Int64(1)), VecElement(Int64(2)))
            @test Base.datatype_alignment(typeof(aligned)) > sizeof(Int)
            objs = Any[Int64(42), 1.25, :sym, aligned, Union{}]
            # pointers to the heap boxes rooted in `objs` (passing an element
            # through a specialized function would re-box, possibly on the stack)
            ptrs = [ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), x) for x in objs]
            function slot_module(ptr::Ptr{Cvoid})
                llvm_mod = LLVM.Module("test")
                name = "jl_global#0"
                LLVM.GlobalVariable(llvm_mod, LLVM.PointerType(LLVM.Int8Type()), name)
                llvm_mod, Dict(name => ptr)
            end

            # Bool JuliaVariables are absent from `gv_to_value`.
            @dispose m=LLVM.Module("bool singletons") begin
                for name in ("jl_true", "jl_false")
                    gv = LLVM.GlobalVariable(m, LLVM.PointerType(LLVM.Int8Type()), name)
                    gv.constant = true
                end
                relocs = collect!(m, Dict{String, Ptr{Cvoid}}())
                @test isempty(relocs)
                GPUCompiler.bake_relocations!(m, relocs)
                bool_ir = string(m)
                for name in ("jl_true", "jl_false")
                    # a fully-materialized box is private, so it needs no per-job namespace
                    @test haskey(m.globals, "$(name)_box")
                    @test occursin("@$name = private constant", bool_ir)
                end
                @test !occursin("external", bool_ir)
                @test !occursin("inttoptr", bool_ir)
            end

            GC.@preserve objs begin
                # smalltag isbits: materialized, portable
                m, map = slot_module(ptrs[1])
                @dispose m=m begin
                    relocs = collect!(m, map)
                    @test isempty(relocs)
                    GPUCompiler.bake_relocations!(m, relocs)
                    @test haskey(m.globals, "jl_global_0_box")
                end

                # Float64: the non-smalltag header is an interior relocation.
                m, map = slot_module(ptrs[2])
                @dispose m=m begin
                    relocs = collect!(m, map)
                    @test length(relocs) == 1
                    rec = only(relocs.records)
                    @test rec.kind === GPUCompiler.InteriorSite
                    @test rec.offset == 0
                    @test rec.target.value === Float64
                    # a relocatable box is addressed by name, so its name carries the namespace
                    @test startswith(rec.name, namespace)
                    box = m.globals[rec.name]
                    @test box.externally_initialized
                    @test box.linkage == LLVM.Linkage.External
                    header_idx = LLVM.element_at(m.datalayout, box.global_value_type, rec.offset)
                    @test convert(UInt, box.initializer.elements[header_idx]) == 0
                    GPUCompiler.bake_relocations!(m, relocs)
                    @test isempty(relocs)
                    @test !box.externally_initialized
                    @test box.constant
                    @test box.linkage == LLVM.Linkage.Private
                    @test convert(UInt, box.initializer.elements[header_idx]) ==
                          GPUCompiler.resolve_relocation_target(rec.target)
                end

                # Symbol: resolved address
                m, map = slot_module(ptrs[3])
                @dispose m=m begin
                    relocs = collect!(m, map)
                    rec = only(relocs.records)
                    @test rec.kind === GPUCompiler.SlotSite
                    @test rec.target.value === objs[3]
                    @test startswith(rec.name, namespace)
                    GPUCompiler.bake_relocations!(m, relocs)
                    @test isempty(relocs)
                    @test !haskey(m.globals, "jl_global_0_box")
                    @test occursin("inttoptr", string(m))
                end

                # Empty type objects have a zero-sized singleton representation.
                m, map = slot_module(ptrs[5])
                @dispose m=m begin
                    relocs = collect!(m, map)
                    rec = only(relocs.records)
                    @test rec.kind === GPUCompiler.SlotSite
                    @test rec.target.value === Union{}
                end

                # 16-byte-aligned payloads get padded past the header word
                m, map = slot_module(ptrs[4])
                @dispose m=m begin
                    relocs = collect!(m, map)
                    rec = only(relocs.records)
                    @test rec.offset == 8
                    GPUCompiler.bake_relocations!(m, relocs)
                    box = m.globals[rec.name]
                    @test length(box.global_value_type.elements) == 3
                end

                # Codegen can emit several slots for one value in a module (observed on
                # 1.11, whose backported GV API does not deduplicate); their
                # content-derived names collide, so later slots must alias the first.
                @dispose m=LLVM.Module("duplicate slots") begin
                    gvs = [LLVM.GlobalVariable(m, LLVM.PointerType(LLVM.Int8Type()),
                                               "jl_global#$i") for i in 1:2]
                    relocs = collect!(m, Dict("jl_global#1" => ptrs[3],
                                              "jl_global#2" => ptrs[3]))
                    rec = only(relocs.records)
                    @test rec.target.value === objs[3]
                    @test count(gv -> startswith(gv.name, namespace), m.globals) == 1
                    @test !any(gv -> startswith(gv.name, "jl_global#"), m.globals)
                end
            end

            # Distinct values can share an `objectid`, so names must not rely on it to
            # tell them apart (#1116).
            collide = @eval module $(gensym())
                struct Singleton{T} end
                struct Bits{T}; x::Int; end
            end
            for (a, b) in @eval collide ((Singleton{Vector}(), Singleton{Vector{Any}}()),
                                         (Singleton{Vector}, Singleton{Vector{Any}}),
                                         (Bits{Vector}(1), Bits{Vector{Any}}(1)))
                @test a !== b
                pair = Any[a, b]
                pair_ptrs = [ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), x) for x in pair]
                target(x) = isbits(x) && sizeof(x) > 0 ? typeof(x) : x
                GC.@preserve pair @dispose m=LLVM.Module("colliding values") begin
                    # each value is referenced through two globals
                    gvs = [LLVM.GlobalVariable(m, LLVM.PointerType(LLVM.Int8Type()),
                                               "jl_global#$i") for i in 1:4]
                    relocs = collect!(m, Dict("jl_global#$i" => pair_ptrs[mod1(i, 2)]
                                              for i in 1:4))
                    @test length(relocs) == 2
                    name(x) = only(rec.name for rec in relocs.records
                                   if rec.target.value === target(x))
                    @test name(a) != name(b)
                    @test haskey(m.globals, name(a)) && haskey(m.globals, name(b))
                    if only(unique(rec.kind for rec in relocs.records)) ===
                       GPUCompiler.InteriorSite
                        # every global points into the box of its own value
                        for (i, gv) in enumerate(gvs)
                            @test occursin("@$(name(pair[mod1(i, 2)])),",
                                           string(gv.initializer))
                        end
                    else
                        # the slots themselves were renamed, and the duplicates dropped
                        @test count(Returns(true), m.globals) == 2
                    end

                    # a suffix only tells colliding values apart: on its own, the second
                    # value gets the name the first one took here
                    m_alone, map = slot_module(pair_ptrs[2])
                    @dispose m_alone=m_alone begin
                        @test only(collect!(m_alone, map).records).name ==
                              name(objectid(a) == objectid(b) ? a : b)
                    end
                end
            end
        end
    end

    @testset "allowed mutable types" begin
        # when types have no fields, we should always allow them
        mod = @eval module $(gensym())
            struct Empty end
            accept_empty(::Empty) = nothing
            accept_symbol(::Symbol) = nothing
        end

        Native.code_execution(mod.accept_empty, (mod.Empty,))

        # this also applies to Symbols
        Native.code_execution(mod.accept_symbol, (Symbol,))
    end

    @testset "code coverage" begin
        mod = @eval module $(gensym())
            @inline inlined_callee(x) = x + one(x)
            @noinline noinline_callee(x) = x * 2
            entry(x) = noinline_callee(inlined_callee(x))

            # a genuinely multi-line function, so its definition (signature) line is
            # distinct from its body lines; compiled as its own entry below.
            function multiline(x)
                y = x + 1
                z = y * 2
                return z
            end
        end

        # whether any line in `lo:hi` of `file` has a nonzero execution count in an
        # lcov tracefile
        function lcov_any_covered(tracefile, file, lo, hi)
            in_block = false
            for l in eachline(tracefile)
                if startswith(l, "SF:")
                    in_block = (l == "SF:" * file)
                elseif l == "end_of_record"
                    in_block = false
                elseif in_block && startswith(l, "DA:")
                    ln, cnt = parse.(Int, split(l[4:end], ","))
                    lo <= ln <= hi && cnt >= 1 && return true
                end
            end
            return false
        end

        # the execution count recorded for an exact line of `file`, or `nothing` if that
        # line was not instrumented
        function lcov_line_count(tracefile, file, line)
            in_block = false
            for l in eachline(tracefile)
                if startswith(l, "SF:")
                    in_block = (l == "SF:" * file)
                elseif l == "end_of_record"
                    in_block = false
                elseif in_block && startswith(l, "DA:")
                    ln, cnt = parse.(Int, split(l[4:end], ","))
                    ln == line && return cnt
                end
            end
            return nothing
        end

        if Base.JLOptions().code_coverage == 0
            @test_skip "requires --code-coverage"
        else
            for entry in (mod.entry, mod.multiline)
                job, _ = Native.create_job(entry, (Int,))
                JuliaContext() do ctx
                    GPUCompiler.compile(:asm, job)
                end
            end

            # flush coverage in-process; device lines show covered despite never running.
            # bare mktempdir (cleaned at exit, after a GC) dodges the EBUSY `rm` race the
            # `do` form hits on Windows. jl_write_coverage_data needs a `.info` path.
            dir = mktempdir()
            tracefile = joinpath(dir, "coverage.info")
            ccall(:jl_write_coverage_data, Cvoid, (Cstring,), tracefile)
            for f in (mod.inlined_callee, mod.noinline_callee, mod.entry)
                m = only(methods(f))
                @test lcov_any_covered(tracefile, string(m.file), m.line, m.line + 1)
            end

            # the definition line must be covered too, not just the body (Julia covers
            # it separately at the prologue)
            m = only(methods(mod.multiline))
            @test lcov_line_count(tracefile, string(m.file), m.line) !== nothing
            @test something(lcov_line_count(tracefile, string(m.file), m.line), 0) >= 1
        end
    end
end

############################################################################################

@testset "IR" begin

@testset "basic reflection" begin
    mod = @eval module $(gensym())
        valid_kernel() = return
        invalid_kernel() = 1
    end

    @test @filecheck begin
        # module should contain our function + a generic call wrapper
        @check "@{{(julia|j)_valid_kernel_[0-9]+}}"
        Native.code_llvm(mod.valid_kernel, Tuple{}; optimize=false, dump_module=true)
    end

    @test Native.code_llvm(devnull, mod.invalid_kernel, Tuple{}) == nothing
    @test_throws KernelError Native.code_llvm(devnull, mod.invalid_kernel, Tuple{}; kernel=true) == nothing
end

@testset "DWARF version matches Julia's" begin
    # host code can be linked into Julia-generated modules (e.g. via `llvmcall`),
    # where conflicting module flags result in a warning
    mod = @eval module $(gensym())
        kernel(x) = x + 1
    end
    dwarf_version(ir) = match(r"!\"Dwarf Version\", i32 (\d+)", ir)[1]

    julia_ir = sprint(io->InteractiveUtils.code_llvm(io, mod.kernel, Tuple{Int};
                                                     dump_module=true, raw=true))
    native_ir = sprint(io->Native.code_llvm(io, mod.kernel, Tuple{Int};
                                            dump_module=true, raw=true))
    @test dwarf_version(native_ir) == dwarf_version(julia_ir)
end

# Julia 1.10 always uses the session's debug level
VERSION >= v"1.11" && @testset "debug level" begin
    mod = @eval module $(gensym())
        @noinline child(x) = x + 1
        kernel(x) = child(x) * 2
    end

    # what Julia emits depends on the job's debug level, not on the session's. variables in a
    # compile unit that only has line tables can crash LLVM.
    for debug_level in 0:2
        ir = sprint(io->Native.code_llvm(io, mod.kernel, Tuple{Int}; debug_level,
                                         dump_module=true, raw=true))
        @test occursin("!DILocation(", ir)
        @test occursin("!DILocalVariable(", ir) == (debug_level == 2)
    end
end

@testset "kernels may recurse" begin
    # unlike on GPUs, a kernel is an ordinary function that may be called from elsewhere
    mod = @eval module $(gensym())
        import ..sink
        @noinline child(i) = sink(i)
        function kernel(i)
            child(i)
            return
        end
    end

    @test @filecheck begin
        @check_not "norecurse"
        Native.code_llvm(mod.kernel, Tuple{Int64}; dump_module=true, kernel=true)
    end
end

@testset "unbound typevars" begin
    # suppress the warning Julia emits when defining a method with an unbound typevar
    mod = redirect_stderr(devnull) do
        @eval module $(gensym())
            invalid_kernel() where {unbound} = return
        end
    end
    @test_throws KernelError Native.code_llvm(devnull, mod.invalid_kernel, Tuple{})
end

@testset "throw branch weights" begin
    # branches into code from which all paths lead to `unreachable` are weighed as unlikely,
    # on either side; existing weights, and branches with both or neither side throwing, are
    # left alone. a loop that may never reach `unreachable` doesn't count as throwing.
    Context() do ctx
        ir = parse(LLVM.Module, """
            declare void @throw() noreturn
            define void @checked(i1 %ok) {
              br i1 %ok, label %pass, label %fail
            pass:
              ret void
            fail:
              call void @throw()
              unreachable
            }
            define void @nested(i1 %bad, i1 %c) {
              br i1 %bad, label %fail, label %pass
            pass:
              ret void
            fail:
              br i1 %c, label %fail1, label %fail2
            fail1:
              call void @throw()
              unreachable
            fail2:
              unreachable
            }
            define void @untouched(i1 %c1, i1 %c2, i1 %c3) {
              br i1 %c1, label %a, label %fail, !prof !0
            a:
              br i1 %c2, label %b, label %b
            b:
              ret void
            fail:
              br i1 %c3, label %fail1, label %fail2
            fail1:
              unreachable
            fail2:
              unreachable
            }
            define void @duplicate(i1 %ok, i1 %c) {
              br i1 %ok, label %pass, label %fail
            pass:
              ret void
            fail:
              br i1 %c, label %throw, label %throw
            throw:
              unreachable
            }
            define void @spin(i1 %c) {
              br i1 %c, label %loop, label %done
            loop:
              br i1 %c, label %loop, label %fail
            fail:
              unreachable
            done:
              ret void
            }
            !0 = !{!"branch_weights", i32 3, i32 5}""")
        annotate!(name) = GPUCompiler.annotate_throw_branches!(ir.functions[name])
        @test annotate!("checked") && annotate!("nested") && annotate!("duplicate") &&
              annotate!("spin")
        @test !annotate!("untouched")
        @test @filecheck begin
            @check_label "define void @checked"
            @check "br i1 %ok, label %pass, label %fail, !prof [[LIKELY:![0-9]+]]"
            @check_label "define void @nested"
            @check "br i1 %bad, label %fail, label %pass, !prof [[UNLIKELY:![0-9]+]]"
            @check_label "define void @untouched"
            @check "br i1 %c1, label %a, label %fail, !prof [[EXISTING:![0-9]+]]"
            @check "br i1 %c3, label %fail1, label %fail2{{\$}}"
            @check_label "define void @duplicate"
            @check "br i1 %ok, label %pass, label %fail, !prof [[LIKELY]]"
            @check "br i1 %c, label %throw, label %throw{{\$}}"
            @check_label "define void @spin"
            @check "br i1 %c, label %loop, label %done{{\$}}"
            @check "br i1 %c, label %loop, label %fail, !prof [[LIKELY]]"
            @check_dag "[[LIKELY]] = !{!\"branch_weights\", i32 2000, i32 1}"
            @check_dag "[[UNLIKELY]] = !{!\"branch_weights\", i32 1, i32 2000}"
            @check_dag "[[EXISTING]] = !{!\"branch_weights\", i32 3, i32 5}"
            string(ir)
        end
    end
end

@testset "range check elimination" begin
    mod = @eval module $(gensym())
        @inline function load(ptr, len, i)
            (i - 1) % UInt < len % UInt || throw(BoundsError())
            return unsafe_load(ptr, i)
        end
        # a short loop is fully unrolled instead of split into checked pre- and post-loops
        function short(ptr, len)
            acc = 0f0
            for j in 1:2, i in 1:2
                acc += load(ptr, len, i + 2j)
            end
            return acc
        end
        # a long loop still has the checks eliminated from its main loop
        function long(ptr, len, n)
            acc = 0f0
            for i in 1:n
                acc += load(ptr, len, i)
            end
            return acc
        end
        # a loop over a view, whose checks IRCE only recognizes once the loop is cleaned up
        function zero_slices(A)
            for e in axes(A, 3)
                v = view(A, :, :, e)
                for i in eachindex(v)
                    v[i] = 0.0
                end
            end
            return
        end
    end

    @test @filecheck begin
        @check_not "preloop"
        @check_not "postloop"
        Native.code_llvm(mod.short, Tuple{Ptr{Float32}, Int})
    end
    # (before LLVM 20, the check is hoisted out of this loop instead)
    if LLVM.version() >= v"20"
        @test @filecheck begin
            @check "postloop"
            Native.code_llvm(mod.long, Tuple{Ptr{Float32}, Int, Int})
        end
    end
    # (before LLVM 20, this check stays; with --check-bounds=yes, as Pkg.test uses, the
    # accesses Base marks `@inbounds` are checked too, and Julia's pipeline keeps them)
    if LLVM.version() >= v"20" && Base.JLOptions().check_bounds != 1
        @test @filecheck begin
            @check_not "throw_boundserror"
            Native.code_llvm(mod.zero_slices, Tuple{Array{Float64,3}})
        end
    end
end

@testset "signed remainder" begin
    mod = @eval module $(gensym())
        # an index is never `typemin`, so nothing guards the remainder
        index_rem(i::UInt32, y::Int64) = rem(Int64(i), y)

        # converts a linear index, computed from values that LLVM can't prove are not poison
        function linear_index(p::Ptr{UInt16})
            i = Int64(unsafe_load(p, 1)) * Int64(unsafe_load(p, 2)) + Int64(unsafe_load(p, 3))
            strides, extents, target = (1, 72, 72^2), (72, 72, 72), (72^2, 72, 1)
            o = 0
            @inbounds for d in 1:length(strides)
                o += (i ÷ strides[d]) % extents[d] * target[d]
            end
            return o
        end

        function rems!(out::Ptr{T}, xs::Ptr{T}, ys::Ptr{T}, n::Int) where {T}
            for i in 1:n
                unsafe_store!(out, rem(unsafe_load(xs, i), unsafe_load(ys, i)), i)
            end
            return
        end
    end

    @test @filecheck begin
        @check_label "define {{.*}}index_rem"
        @check_not "-1"
        @check "srem i64"
        @check_not "phi"
        @check "ret i64"
        Native.code_llvm(mod.index_rem, Tuple{UInt32, Int64})
    end

    # the guard doesn't hide that an index is not negative, so its divisions become unsigned
    # (#1206)
    @test @filecheck begin
        @check_label "define {{.*}}linear_index"
        @check_not "{{sdiv|srem}}"
        @check "udiv"
        @check_not "{{sdiv|srem}}"
        @check "ret i64"
        Native.code_llvm(mod.linear_index, Tuple{Ptr{UInt16}})
    end

    # the rewrite itself: the guard tests the numerator that the `srem` divides, and
    # a join block that tells the two paths apart by anything else is left alone
    function narrowed(extra_phi)
        Context() do ctx
            ir = parse(LLVM.Module, """
                define i64 @f(i64 %x, i64 %y, i64 %z) {
                top:
                  %m1 = icmp eq i64 %y, -1
                  br i1 %m1, label %minus1, label %oksrem
                minus1:
                  br label %after
                oksrem:
                  %r = srem i64 %x, %y
                  br label %after
                after:
                  %v = phi i64 [ 0, %minus1 ], [ %r, %oksrem ]
                  $(extra_phi ? "%w = phi i64 [ %z, %minus1 ], [ 0, %oksrem ]" : "")
                  ret i64 %v
                }""")
            GPUCompiler.narrow_srem_guards!(ir)
            string(ir)
        end
    end
    @test @filecheck begin
        @check "%[[MIN:.+]] = icmp eq i64 %x, -9223372036854775808"
        @check "%[[OVF:.+]] = and i1 %m1, %[[MIN]]"
        @check "br i1 %[[OVF]]"
        @check "srem i64 %x, %y"
        narrowed(false)
    end
    @test @filecheck begin
        @check "br i1 %m1"
        narrowed(true)
    end

    # only `typemin(T) % -1` overflows `srem`, and must still return 0
    for T in (Int8, Int16, Int32, Int64, Int128)
        vals = T[typemin(T), typemin(T) + 1, -7, -1, 0, 1, 7, typemax(T)]
        divs = filter(!iszero, vals)
        xs = repeat(vals, outer=length(divs))
        ys = repeat(divs, inner=length(vals))
        out = similar(xs)

        job, _ = Native.create_job(mod.rems!, Tuple{Ptr{T}, Ptr{T}, Ptr{T}, Int};
                                   validate=false)
        obj, entry = GPUCompiler.compile(:obj, job) do obj, meta
            Vector{UInt8}(codeunits(obj)), meta.entry.name
        end
        fptr, lljit, _ = Native.load(obj, entry, GPUCompiler.Relocations())
        @dispose lljit=lljit begin
            GC.@preserve out xs ys ccall(fptr, Cvoid,
                                         (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Int),
                                         out, xs, ys, length(xs))
        end
        @test out == rem.(xs, ys)
    end
end

@testset "bounds checks against a fresh array" begin
    # the bound of a loop over a fresh array is the product of the sizes its constructor
    # stored; those have to be forwarded into the bounds checks before IndVarSimplify
    mod = @eval module $(gensym())
        function fill_fresh_matrix(m, n)
            A = Matrix{Float64}(undef, m, n)
            for i in eachindex(A)
                A[i] = 0.0
            end
            return A
        end
    end
    # (before LLVM 20, this check stays)
    if LLVM.version() >= v"20"
        @test @filecheck begin
            @check_not "throw_boundserror"
            Native.code_llvm(mod.fill_fresh_matrix, Tuple{Int, Int})
        end
    end
end

@testset "child functions" begin
    # we often test using `@noinline sink` child functions, so test whether these survive
    mod = @eval module $(gensym())
        import ..sink
        @noinline child(i) = sink(i)
        parent(i) = child(i)
    end

    @test @filecheck begin
        @check_label "define i64 @{{(julia|j)_parent_[0-9]+}}"
        @check "call{{.*}} i64 @{{(julia|j)_child_[0-9]+}}"
        Native.code_llvm(mod.parent, Tuple{Int})
    end
end

@testset "sysimg" begin
    # bug: use a system image function
    mod = @eval module $(gensym())
        function foobar(a,i)
            Base.pointerset(a, 0, mod1(i,10), 8)
        end
    end

    @test @filecheck begin
        @check_not "jlsys_"
        Native.code_llvm(mod.foobar, Tuple{Ptr{Int},Int})
    end
end

@testset "synchronization scopes" begin
    # front-ends spell scopes like LLVM's SPIR-V back-end; CPUs only have the system scope
    mod = @eval module $(gensym())
        kernel() = Base.llvmcall("""
            fence syncscope("singlethread") seq_cst
            fence syncscope("subgroup") seq_cst
            fence syncscope("device") seq_cst
            fence syncscope("workgroup") seq_cst
            fence syncscope("workgroup-mem-none") seq_cst
            fence seq_cst
            fence syncscope("singlethread") seq_cst
            fence syncscope("system") acquire
            fence syncscope("agent") release
            ret void
            """, Nothing, Tuple{})
    end
    @test @filecheck implicit_check_not=["syncscope"] begin
        @check_label "define void @{{(julia|j)_kernel[0-9_]*}}"
        @check "fence syncscope(\"singlethread\") seq_cst"
        @check "fence seq_cst"
        @check "fence syncscope(\"singlethread\") seq_cst"
        @check "fence acquire"
        @check "fence release"
        Native.code_llvm(mod.kernel, Tuple{})
    end
end

@testset "atomic field modifications" begin
    # from Julia 1.13, `@atomic x.f += 1` is a call to the `julia.atomicmodify`
    # pseudo-intrinsic, which has to be expanded (JuliaLang/julia#57010)
    mod = @eval module $(gensym())
        mutable struct Counter
            @atomic n::Int
        end
        function increment(c::Counter)
            @atomic c.n += 1
            return
        end
    end

    @test @filecheck implicit_check_not=["julia.atomicmodify"] begin
        @check "{{atomicrmw add|cmpxchg}}"
        Native.code_llvm(mod.increment, Tuple{mod.Counter})
    end
end

@testset "type tag loads" begin
    # unlike on GPUs, native code may read objects that the host's GC is marking
    mod = @eval module $(gensym())
        function live_tag(y, x)
            unsafe_store!(y, unsafe_load(x) isa Float64 ? 1.0 : 2.0)
            return
        end
    end
    for jlruntime in (true, false)
        @test @filecheck begin
            @check "load atomic {{.*}}i64{{.*}} unordered"
            Native.code_llvm(mod.live_tag, Tuple{Ptr{Float64},Ptr{Any}}; jlruntime)
        end
    end
end

@testset "custom passes report the IR they change" begin
    # LLVM keeps every analysis when a pass reports no change (#1183)
    mod = @eval module $(gensym())
        kernel(p) = (unsafe_store!(p, fma(unsafe_load(p), 2f0, 1f0)); nothing)

        mutable struct Box
            x::Float32
        end
        mutable struct Holder
            b::Box
        end
        @noinline function store!(h, b)
            h.b = b
            return
        end
        function alloc_kernel(p)
            h = Holder(Box(0f0))
            store!(h, Box(unsafe_load(p)))
            unsafe_store!(p, h.b.x)
            return
        end
    end
    function unoptimized(f)
        job, _ = Native.create_job(f, (Ptr{Float32},); kernel=true, jlruntime=false,
                                   optimize=false, validate=false)
        job, GPUCompiler.compile(:llvm, job)...
    end

    JuliaContext() do ctx
        job, ir, meta = unoptimized(mod.kernel)
        @test haskey(ir.functions, "julia.cpu.have_fma.f32")
        @test GPUCompiler.CPUFeatures(job)(ir)
        @test !haskey(ir.functions, "julia.cpu.have_fma.f32")
        @test !GPUCompiler.CPUFeatures(job)(ir)

        # a function pass may only change the function it runs on: here the kernel
        # allocates, and the callee has a write barrier
        calls(f, pred) = count(inst -> inst isa LLVM.CallInst &&
                                       pred(inst.called_operand.name),
                               (inst for bb in f.blocks for inst in bb.instructions))
        allocs(f) = calls(f, ==("julia.gc_alloc_obj"))
        barriers(f) = calls(f, name -> occursin("write_barrier", name))
        function lower_gc_frame(target)
            job, ir, meta = unoptimized(mod.alloc_kernel)
            callee = only(f for f in ir.functions if !isempty(f.blocks) && barriers(f) > 0)
            kernel = meta.entry
            before = (; allocs=allocs(kernel), barriers=barriers(callee))
            pass = GPUCompiler.LowerGCFrame(job, meta.relocations)
            fun = target === :kernel ? kernel : callee
            changed = pass(fun)
            after = (; allocs=allocs(kernel), barriers=barriers(callee))
            changed, pass(fun), before, after
        end

        changed, changed_again, before, after = lower_gc_frame(:kernel)
        @test changed && !changed_again
        @test before.allocs > 0 && after.allocs == 0
        @test after.barriers == before.barriers > 0

        changed, changed_again, before, after = lower_gc_frame(:callee)
        @test changed && !changed_again
        @test before.barriers > 0 && after.barriers == 0
        @test after.allocs == before.allocs > 0
    end
end

@testset "tracked pointers" begin
    mod = @eval module $(gensym())
        function kernel(a)
            a[1] = 1
            return
        end
    end

    # this used to throw an LLVM assertion (#223)
    Native.code_llvm(devnull, mod.kernel, Tuple{Vector{Int}}; kernel=true)
    @test "We did not crash!" != ""
end

@testset "CUDA.jl#278" begin
    # codegen idempotency
    # NOTE: this isn't fixed, but surfaces here due to bad inference of checked_sub
    # NOTE: with the fix to print_to_string this doesn't error anymore,
    #       but still have a test to make sure it doesn't regress
    Native.code_llvm(devnull, Base.checked_sub, Tuple{Int,Int}; optimize=false)
    Native.code_llvm(devnull, Base.checked_sub, Tuple{Int,Int}; optimize=false)

    # breaking recursion in print_to_string makes it possible to compile
    # even in the presence of the above bug
    Native.code_llvm(devnull, Base.print_to_string, Tuple{Int,Int}; optimize=false)

    @test "We did not crash!" != ""
end

@testset "LLVM D32593" begin
    mod = @eval module $(gensym())
        struct D32593_struct
            foo::Float32
            bar::Float32
        end

        D32593(ptr) = unsafe_load(ptr).foo
    end

    Native.code_llvm(devnull, mod.D32593, Tuple{Ptr{mod.D32593_struct}})
    @test "We did not crash!" != ""
end

@testset "slow abi" begin
    mod = @eval module $(gensym())
        x = 2
        f = () -> x+1
    end
    @test @filecheck begin
        @check "define {{.+}} @julia"
        @check cond=typed_ptrs "define nonnull {}* @jfptr"
        @check cond=opaque_ptrs "define nonnull ptr @jfptr"
        @check "call {{.+}} @julia"
        Native.code_llvm(mod.f, Tuple{}; entry_abi=:func, dump_module=true)
    end
end

@testset "function entry safepoint emission" begin
    mod = @eval module $(gensym())
        f(::Nothing) = nothing
    end

    @test @filecheck begin
        @check_label "define void @{{(julia|j)_f_[0-9]+}}"
        @check_not "%safepoint"
        Native.code_llvm(mod.f, Tuple{Nothing}; entry_safepoint=false, optimize=false, dump_module=true)
    end

    # XXX: broken by JuliaLang/julia#57010,
    #      see https://github.com/JuliaLang/julia/pull/57010/files#r2079576894
    if VERSION < v"1.13.0-DEV.533"
        @test @filecheck begin
            @check_label "define void @{{(julia|j)_f_[0-9]+}}"
            @check "%safepoint"
            Native.code_llvm(mod.f, Tuple{Nothing}; entry_safepoint=true, optimize=false, dump_module=true)
        end
    end
end

@testset "always_inline" begin
    mod = @eval module $(gensym())
        import ..sink
        expensive(x) = $(foldl((e, _) -> :($sink($e) + $sink(x)), 1:100; init=:x))
        function g(x)
            expensive(x)
            return
        end
        function h(x)
            expensive(x)
            return
        end

        @noinline never(x) = sink(x)
        function i(x)
            expensive(x)
            never(x)
            return
        end
    end

    @test @filecheck begin
        @check "@{{(julia|j)_expensive_[0-9]+}}"
        Native.code_llvm(mod.g, Tuple{Int64}; dump_module=true, kernel=true)
    end

    @test @filecheck begin
        @check_not "@{{(julia|j)_expensive_[0-9]+}}"
        Native.code_llvm(mod.g, Tuple{Int64}; dump_module=true, kernel=true, always_inline=true)
    end

    @test @filecheck begin
        @check "@{{(julia|j)_expensive_[0-9]+}}"
        Native.code_llvm(mod.h, Tuple{Int64}; dump_module=true, kernel=true)
    end

    @test @filecheck begin
        @check_not "@{{(julia|j)_expensive_[0-9]+}}"
        Native.code_llvm(mod.h, Tuple{Int64}; dump_module=true, kernel=true, always_inline=true)
    end

    @test @filecheck begin
        @check_not "@{{(julia|j)_expensive_[0-9]+}}"
        @check "@{{(julia|j)_never_[0-9]+}}"
        Native.code_llvm(mod.i, Tuple{Int64}; dump_module=true, kernel=true, always_inline=true)
    end
end

@testset "Julia IR passes" begin
    mod = @eval module $(gensym())
        using ..GPUCompiler

        # a back-end adding a pass that records the functions it sees
        const seen = Symbol[]
        function record!(interp, opt, ir)
            push!(seen, opt.linfo.def.name)
            return ir
        end
        struct Params <: GPUCompiler.AbstractCompilerParams end
        module Runtime end
        GPUCompiler.runtime_module(::CompilerJob{<:Any,Params}) = Runtime
        GPUCompiler.julia_ir_passes(job::CompilerJob{<:Any,Params}) =
            (@invoke(GPUCompiler.julia_ir_passes(job::CompilerJob))..., record!)

        @noinline callee(x) = x + 1
        caller(x) = callee(x) * 2
    end

    source = methodinstance(typeof(mod.caller), Tuple{Int}, Base.get_world_counter())
    config = CompilerConfig(NativeCompilerTarget(), mod.Params(); kernel=false)
    GPUCompiler.code_typed(CompilerJob(source, config))
    @test :caller in mod.seen
    @test :callee in mod.seen
end

@testset "throw arguments" begin
    mod = @eval module $(gensym())
        # an exception object that Julia can prove removable
        removable(x) = x > 1 ? throw(InexactError(:removable, Int, x)) : x
        # a message with side effects, which have to stay
        eager(x) = x > 1 ? throw(ArgumentError(string("bad value ", x))) : x
    end
    # resolve callees like the pass does (on Julia 1.14, they aren't `GlobalRef`s anymore)
    CC = Core.Compiler
    is_throw(ci, stmt) = Meta.isexpr(stmt, :call) &&
        CC.singleton_type(CC.argextype(stmt.args[1], ci, CC.VarState[])) === Core.throw
    throws(ci) = filter(stmt -> is_throw(ci, stmt), ci.code)
    invokes(ci, name) = count(stmt -> Meta.isexpr(stmt, :invoke) &&
                                      occursin(name, string(stmt.args[2])), ci.code)

    # with the Julia runtime, exceptions are thrown as usual
    ci, _ = only(Native.code_typed(mod.removable, Tuple{Int}; jlruntime=true))
    @test !isempty(throws(ci))
    @test all(stmt -> stmt.args[2] isa Core.SSAValue, throws(ci))
    @test invokes(ci, "InexactError") == 1

    # without it, the thrown value is unused, and so is its construction
    ci, _ = only(Native.code_typed(mod.removable, Tuple{Int}; jlruntime=false))
    @test !isempty(throws(ci))
    @test all(stmt -> stmt.args[2] === nothing, throws(ci))
    @test invokes(ci, "InexactError") == 0

    # unless the construction isn't known to be free of side effects
    ci, _ = only(Native.code_typed(mod.eager, Tuple{Int}; jlruntime=false))
    @test !isempty(throws(ci))
    @test all(stmt -> stmt.args[2] === nothing, throws(ci))
    @test invokes(ci, "string") + invokes(ci, "print_to_string") >= 1
end

@testset "throw arguments: dead code" begin
    mod = @eval module $(gensym())
        # a constructor with a side effect
        struct Logged <: Exception
            code::Int
            @noinline function Logged(p::Ptr{Int}, code::Int)
                unsafe_store!(p, code)
                new(code)
            end
        end
        function side_effect(p::Ptr{Int}, x::Int)
            x > 1 && throw(Logged(p, x))
            return x
        end

        # exception values swapped around a loop (a dead phi cycle, only removed by ADCE)
        function loop_carried(x::Int)
            a = InexactError(:loop_carried, Int, x)
            b = InexactError(:loop_carried, Int, -x)
            i = 0
            while i < x
                i += 1
                a, b = b, a
            end
            x > 100 && throw(a)
            return i
        end

        # a `@nospecialize` helper, whose inferred source Julia < 1.12 used to discard
        @noinline throw_nospecialize(@nospecialize(x)) = throw(ArgumentError("nospecialize"))
        nospecialize(x::Int) = x > 1 ? throw_nospecialize(x) : x
    end
    invokes(ci, name) = count(stmt -> Meta.isexpr(stmt, :invoke) &&
                                      occursin(name, string(stmt.args[2])), ci.code)

    ci, _ = only(Native.code_typed(mod.side_effect, Tuple{Ptr{Int}, Int}; jlruntime=false))
    @test invokes(ci, "Logged") == 1

    ci, _ = only(Native.code_typed(mod.loop_carried, Tuple{Int}; jlruntime=false))
    @test invokes(ci, "InexactError") == 0
    @test !any(stmt -> stmt isa Core.PhiNode &&
                       any(v -> v isa Core.SSAValue && ci.ssavaluetypes[v.id] <: InexactError,
                           stmt.values), ci.code)

    @test @filecheck begin
        @check_label "define {{.*}} @{{(julia|j)_nospecialize_[0-9]+}}"
        @check_not "ArgumentError"
        Native.code_llvm(mod.nospecialize, Tuple{Int}; jlruntime=false, dump_module=true)
    end
end

@testset "function attributes" begin
    mod = @eval module $(gensym())
        @inline function convergent_barrier()
            Base.llvmcall(("""
                declare void @barrier() #1

                define void @entry() #0 {
                    call void @barrier()
                    ret void
                }

                attributes #0 = { alwaysinline }
                attributes #1 = { convergent }""", "entry"),
            Nothing, Tuple{})
        end
    end

    @test @filecheck begin
        @check "attributes #{{.}} = { convergent }"
        Native.code_llvm(mod.convergent_barrier, Tuple{}; dump_module=true, raw=true)
    end
end

@testset "relocation target resolution" begin
    ref = GPUCompiler.JuliaValueRef(:probe)
    @test_throws ArgumentError GPUCompiler.Relocation(GPUCompiler.SlotSite, "invalid", -1, ref)
    # a slot is a whole word, so only an interior record may carry an offset
    @test_throws ArgumentError GPUCompiler.Relocation(GPUCompiler.SlotSite, "slot", 8, ref)

    sym = :relocation_target_probe
    @test GPUCompiler.resolve_relocation_target(GPUCompiler.JuliaValueRef(sym)) ==
          UInt(pointer_from_objref(sym))

    singleton = nothing
    @test GPUCompiler.resolve_relocation_target(GPUCompiler.JuliaValueRef(singleton)) ==
          UInt(ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), singleton))

    # Isbits values resolve by egal identity to one globally rooted box.
    a, b = parse(Float64, "1.5"), parse(Float64, "1.5")
    word = GPUCompiler.resolve_relocation_target(GPUCompiler.JuliaValueRef(a))
    @test word == GPUCompiler.resolve_relocation_target(GPUCompiler.JuliaValueRef(b))
    @test unsafe_pointer_to_objref(Ptr{Cvoid}(word)) === 1.5

    # TLS slots that only Julia's JIT defines resolve to the words it stores there.
    getter = Ref{Ptr{Cvoid}}(C_NULL)
    key = Ref{UInt}(0)
    ccall(:jl_pgcstack_getkey, Cvoid, (Ptr{Ptr{Cvoid}}, Ptr{UInt}), getter, key)
    resolve_cglobal(sym) = GPUCompiler.resolve_relocation_target(GPUCompiler.CGlobalRef(sym))
    @test resolve_cglobal(:jl_pgcstack_func_slot) == UInt(getter[])
    @test resolve_cglobal(:jl_pgcstack_key_slot) == key[]
    @test resolve_cglobal(:jl_image_tls_offset) == unsafe_load(cglobal(:jl_tls_offset, UInt))
end

@testset "runtime-backed boxed constants" begin
    # Values returned through the boxed `:func` ABI must be valid GC-managed objects.
    if GPUCompiler.supports_relocatable_ir()
        mod = @eval module $(gensym())
            returns_bool(x::Float64) = x > 0
            # A `Union` keeps the `isbits` alternative boxed (JuliaLang/julia#55045).
            returns_float(cond::Bool) = cond ? 2.5 : nothing
        end
        valptr(@nospecialize x) = ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), x)

        for (f, args, expected) in ((mod.returns_bool, (1.0,), true),
                                    (mod.returns_bool, (-1.0,), false),
                                    (mod.returns_float, (true,), 2.5))
            types = map(typeof, args)
            # The other `Union` arm leaves an allocation in the module; only relocation is
            # under test here.
            ir = sprint(io->Native.code_llvm(io, f, Tuple{types...}; entry_abi=:func,
                                             dump_module=true, validate=false))
            @test !occursin(r"^@\S+_box = "m, ir)   # no materialized replica
            if expected isa Bool
                @test occursin("@jl_$expected = external", ir)
            end

            job, _ = Native.create_job(f, types; entry_abi=:func, relocations=:patch,
                                       validate=false)
            JuliaContext() do ctx
                obj, meta = GPUCompiler.compile(:obj, job)
                relocs = meta.relocations
                # Runtime objects use whole-word slots, never materialized box headers.
                @test all(rec -> rec.kind === GPUCompiler.SlotSite, relocs.records)
                if expected isa Bool
                    # `jl_true` and `jl_false` are libjulia pointer globals.
                    ref = GPUCompiler.CGlobalRef(Symbol("jl_$expected"))
                    @test any(rec -> GPUCompiler.same_relocation_target(rec.target, ref),
                              relocs.records)
                else
                    @test any(rec -> rec.target isa GPUCompiler.JuliaValueRef &&
                                     rec.target.value === expected, relocs.records)
                end

                fptr, lljit, _table = Native.load(Vector{UInt8}(codeunits(obj)),
                                                  meta.entry.name, relocs)
                @dispose lljit=lljit begin
                    boxed_args = Any[args...]
                    r = GC.@preserve boxed_args ccall(fptr, Any, (Any, Ptr{Any}, Int32),
                                                      f, pointer(boxed_args), length(args))
                    @test r === expected
                    expected_ptr = if expected isa Bool
                        valptr(expected)
                    else
                        Ptr{Cvoid}(GPUCompiler.resolve_relocation_target(
                            GPUCompiler.JuliaValueRef(expected)))
                    end
                    @test valptr(r) == expected_ptr
                    keep = Any[r]
                    GC.gc(true)
                    @test keep == Any[expected]
                end
            end
        end
    end
end

@testset "applied relocation execution" begin
    # A consumer that resolves the metadata into a module of its own instead of letting a
    # loader do it: it caches the `:llvm` result plus the relocation metadata, and in every
    # later session re-parses, `apply_relocations!`s, and emits an object with nothing left
    # symbolic. AllocCheck does exactly this for the module it analyzes.
    if GPUCompiler.supports_relocatable_ir()
        mod = @eval module $(gensym())
            # the boxed `1.0` alternative of the isbits union is an *interior* record (its
            # header word is a `Float64` type tag), while the Symbol is a whole-word slot;
            # `apply_relocations!` must handle both kinds
            @noinline produce(cond::Bool, a::Int32) = cond ? a : 1.0
            function f(cond::Bool)
                x = produce(cond, Int32(7))
                word = x isa Float64 ? reinterpret(UInt64, x) : UInt64(0)
                return word + UInt(pointer_from_objref(:applied_probe))
            end
        end
        job, _ = Native.create_job(mod.f, (Bool,); relocations=:patch, jlruntime=false)
        JuliaContext() do ctx
            ir, meta = GPUCompiler.compile(:llvm, job)
            relocs = meta.relocations
            @test all(rec -> rec.target isa GPUCompiler.JuliaValueRef, relocs.records)
            # both record kinds are exercised
            @test any(rec -> rec.kind === GPUCompiler.SlotSite, relocs.records)
            @test any(rec -> rec.kind === GPUCompiler.InteriorSite, relocs.records)

            # the cache artifact: session-portable bitcode + relocation metadata
            bitcode = let io = IOBuffer()
                write(io, ir)
                take!(io)
            end
            entry = meta.entry.name

            # a fresh session resolves the records into its own copy of the module, and only
            # then emits an object
            session_mod = parse(LLVM.Module, bitcode)
            GPUCompiler.apply_relocations!(session_mod, relocs)
            @test !isempty(relocs)   # the metadata is not consumed
            obj, _ = GPUCompiler.emit_asm(job, session_mod, LLVM.CodeGenFileType.Object)

            expected = reinterpret(UInt64, 1.0) +
                       GPUCompiler.resolve_relocation_target(
                           GPUCompiler.JuliaValueRef(:applied_probe))
            fptr, lljit, _table = Native.load(Vector{UInt8}(codeunits(obj)), entry,
                                              GPUCompiler.Relocations())
            @dispose lljit=lljit begin
                # the boxed alternative: its header tag decides the `isa`, so a stranded
                # interior record would show up as a wrong result rather than a crash
                @test ccall(fptr, UInt, (Bool,), false) == expected
                @test ccall(fptr, UInt, (Bool,), false) == mod.f(false)
                # ...and the inline alternative, which only reads the Symbol slot
                @test ccall(fptr, UInt, (Bool,), true) == mod.f(true)
            end
        end
    end
end

@testset "eager relocation resolution" begin
    # Eager resolution in `emit_llvm` leaves nothing for a loader.
    mod = @eval module $(gensym())
        probe() = UInt(pointer_from_objref(:eager_probe))
    end
    job, _ = Native.create_job(mod.probe, Tuple{})
    JuliaContext() do ctx
        ir, meta = GPUCompiler.compile(:llvm, job)
        @test isempty(meta.relocations)
        # nothing is left for a loader to patch or import
        @test !any(gv -> gv.externally_initialized, ir.globals)

        # This back-end can emit objects without threading relocation metadata.
        code, _ = GPUCompiler.emit_asm(job, ir, LLVM.CodeGenFileType.Object)
        @test !isempty(code)
    end
end

@testset "patchable relocation" begin
    # An object-caching consumer: the words are written into the loaded image, so a cached
    # object needs no compiler at all in a later session. CUDA does this with
    # `cuModuleGetGlobal` + `cuMemcpyHtoD`; the ORC JIT below proves the same works under
    # JITLink on macOS aarch64, the strictest W^X environment (only code pages are hardened).
    if GPUCompiler.supports_relocatable_ir()
        mod = @eval module $(gensym())
            f() = UInt(pointer_from_objref(:patch_probe))
        end
        job, _ = Native.create_job(mod.f, Tuple{}; relocations=:patch)
        JuliaContext() do ctx
            obj, meta = GPUCompiler.compile(:obj, job)
            relocs = meta.relocations
            @test !isempty(relocs)

            # every slot became a null-init, externally-initialized definition kept alive by
            # `llvm.used`; the loader patches each record after loading. Definitions are weak
            # so that two objects defining one record coalesce (see "shared patchable record").
            @test haskey(meta.ir.globals, "llvm.used")
            for rec in relocs.records
                gv = meta.ir.globals[rec.name]
                @test !isdeclaration(gv)
                @test gv.externally_initialized
                @test !gv.constant
                @test gv.linkage == LLVM.Linkage.WeakODR
                rec.kind === GPUCompiler.SlotSite && @test LLVM.isnull(gv.initializer)
            end

            bytes = Vector{UInt8}(codeunits(obj))
            entry = meta.entry.name
            probe = only(filter(rec -> rec.target isa GPUCompiler.JuliaValueRef &&
                                       rec.target.value === :patch_probe, relocs.records))
            expected = GPUCompiler.resolve_relocation_target(probe.target)
            fptr, lljit, _table = Native.load(bytes, entry, relocs)
            @dispose lljit=lljit begin
                @test ccall(fptr, UInt, ()) == expected
            end

            # The manifest now describes an emitted object, so dropping a record would leave
            # its definition holding a zero and mis-branch silently. Refuse instead.
            @test_throws "already been lowered" GPUCompiler.prune_dead_relocations!(
                meta.ir, relocs)
            @test_throws "already been lowered" GPUCompiler.add_relocation!(
                relocs, GPUCompiler.SlotSite, "late", 0, probe.target)

            # A consumer that also wants a session-resolved copy to analyze (AllocCheck reads
            # type tags out of one) applies the manifest *after* `emit_asm` froze it. That
            # works because resolution goes into a copy — which freezing could easily break.
            GPUCompiler.apply_relocations!(meta.ir, relocs)
            @test !isempty(relocs)
        end
    end
end

@testset "shared patchable record" begin
    # One record can be defined by two objects at once: a relocation-carrying runtime-library
    # function keeps its own job's namespace in every kernel it is linked into. An
    # AllocCheck-shaped loader puts every object in one JITDylib, where two definitions of a
    # symbol is an error unless they are weak. Construct the collision directly so this does
    # not depend on which runtime functions the test kernel happens to import.
    if GPUCompiler.supports_relocatable_ir()
        mod = @eval module $(gensym())
            f() = 0
        end
        job, _ = Native.create_job(mod.f, Tuple{}; relocations=:patch)
        JuliaContext() do ctx
            ptr(T) = GPUCompiler.supports_typed_pointers(ctx) ? "$T*" : "ptr"
            ref = GPUCompiler.JuliaValueRef(:shared_probe)
            function shared_object(entry)
                m = parse(LLVM.Module, """
                    @shared_reloc = external global i64

                    define i64 @$entry() {
                        %value = load i64, $(ptr("i64")) @shared_reloc
                        ret i64 %value
                    }""")
                relocs = GPUCompiler.Relocations(
                    [GPUCompiler.Relocation(GPUCompiler.SlotSite, "shared_reloc", 0, ref)])
                asm, _ = GPUCompiler.emit_asm(job, m, relocs, LLVM.CodeGenFileType.Object)
                @test m.globals["shared_reloc"].linkage == LLVM.Linkage.WeakODR
                return Vector{UInt8}(codeunits(asm)), relocs
            end

            obj_a, relocs_a = shared_object("shared_entry_a")
            obj_b, relocs_b = shared_object("shared_entry_b")
            expected = GPUCompiler.resolve_relocation_target(ref)

            # The linker coalesces whatever shares a name, so a loader with one symbol
            # namespace has to check that the records it puts there agree.
            shared = GPUCompiler.Relocations()
            for relocs in (relocs_a, relocs_b), rec in relocs.records
                GPUCompiler.add_relocation!(shared, rec)
            end
            @test length(shared) == 1
            @test_throws "conflicting values" GPUCompiler.add_relocation!(
                shared, GPUCompiler.SlotSite, "shared_reloc", 0,
                GPUCompiler.JuliaValueRef(:other))

            @dispose lljit=LLJIT(; tm=LLVM.JITTargetMachine()) begin
                jd = lljit.main_dylib
                add!(lljit, jd, MemoryBuffer(obj_a))
                add!(lljit, jd, MemoryBuffer(obj_b))   # the duplicate definition

                # patching the one surviving definition serves both objects
                for (rec, word) in GPUCompiler.resolved_relocations(shared)
                    addr = lookup(lljit, rec.name)
                    unsafe_store!(Ptr{UInt}(pointer(addr) + rec.offset), word)
                end
                for entry in ("shared_entry_a", "shared_entry_b")
                    @test ccall(pointer(lookup(lljit, entry)), UInt, ()) == expected
                end
            end
        end
    end
end

@testset "tabulated relocation" begin
    # A consumer with no access at all to loaded code: every record is rewritten into an
    # indexed load from a table of words the loader delivers as run-time data. Metal does
    # this through the kernel state; the test back-end reaches the table through a single
    # patchable global, so the strategy is covered off-device.
    if GPUCompiler.supports_relocatable_ir() && LLVM.version() >= v"17"
        mod = @eval module $(gensym())
            # both record kinds: an interior box header (the `Float64` tag) and a slot
            @noinline produce(cond::Bool, a::Int32) = cond ? a : 2.0
            function f(cond::Bool)
                x = produce(cond, Int32(7))
                word = x isa Float64 ? reinterpret(UInt64, x) : UInt64(0)
                return word + UInt(pointer_from_objref(:table_probe))
            end
        end
        job, _ = Native.create_job(mod.f, (Bool,); relocations=:table, jlruntime=false)
        JuliaContext() do ctx
            obj, meta = GPUCompiler.compile(:obj, job)
            relocs = meta.relocations
            @test !isempty(relocs)
            @test any(rec -> rec.kind === GPUCompiler.SlotSite, relocs.records)
            @test any(rec -> rec.kind === GPUCompiler.InteriorSite, relocs.records)

            # every record's global is gone: slots are erased, boxes demoted to allocas
            for rec in relocs.records
                @test !haskey(meta.ir.globals, rec.name)
            end
            # the words are read out of the table, not baked into the module
            @test haskey(meta.ir.globals, Native.RELOC_TABLE_BASE)

            expected = reinterpret(UInt64, 2.0) +
                       GPUCompiler.resolve_relocation_target(
                           GPUCompiler.JuliaValueRef(:table_probe))
            fptr, lljit, table = Native.load(Vector{UInt8}(codeunits(obj)),
                                             meta.entry.name, relocs; table=true)
            @dispose lljit=lljit begin
                GC.@preserve table begin
                    @test ccall(fptr, UInt, (Bool,), false) == expected
                    @test ccall(fptr, UInt, (Bool,), false) == mod.f(false)
                    @test ccall(fptr, UInt, (Bool,), true) == mod.f(true)
                end
            end

            # A record's index is its rank in the manifest, and that index is baked into the
            # emitted code — so recompiling the same kernel must produce the same manifest in
            # the same order, or a cached object and a freshly-resolved table would disagree.
            # (This is what makes a relocation-carrying kernel's *bytes* stable, which the
            # Metal.jl suite asserts on a real cache key.)
            _, again = GPUCompiler.compile(:obj, job)
            @test [(rec.kind, rec.name, rec.offset) for rec in again.relocations.records] ==
                  [(rec.kind, rec.name, rec.offset) for rec in relocs.records]

            # The delivered words follow the order the lowering fixed, not the record vector,
            # so losing records can no longer renumber the table. Pruning a copy drops *every*
            # record here (the lowering erased all their globals) and the words still stand.
            mutated = copy(relocs)
            GPUCompiler.prune_dead_relocations!(meta.ir, mutated)
            @test isempty(mutated)
            @test GPUCompiler.resolved_relocation_table(mutated) ==
                  GPUCompiler.resolved_relocation_table(relocs)

            # And the manifest itself refuses to be renumbered at all.
            @test_throws "already been lowered" GPUCompiler.prune_dead_relocations!(
                meta.ir, relocs)
        end
    end
end

@testset "tabulated relocation of several boxes" begin
    # Each demoted box reads its header from the table, whose base is computed once per
    # function: it must be available to every box, however many there are.
    if GPUCompiler.supports_relocatable_ir() && LLVM.version() >= v"17"
        mod = @eval module $(gensym())
            @noinline produce64(cond::Bool, a::Int32) = cond ? a : 2.0
            @noinline produce32(cond::Bool, a::Int32) = cond ? a : 3.0f0
            function f(cond::Bool)
                x = produce64(cond, Int32(7))
                y = produce32(cond, Int32(8))
                wx = x isa Float64 ? reinterpret(UInt64, x) : UInt64(0)
                wy = y isa Float32 ? UInt64(reinterpret(UInt32, y)) : UInt64(0)
                return wx + wy
            end
        end
        job, _ = Native.create_job(mod.f, (Bool,); relocations=:table, jlruntime=false)
        JuliaContext() do ctx
            obj, meta = GPUCompiler.compile(:obj, job)
            @test count(rec -> rec.kind === GPUCompiler.InteriorSite,
                        meta.relocations.records) == 2
            @test verification_error(meta.ir) === nothing

            fptr, lljit, table = Native.load(Vector{UInt8}(codeunits(obj)),
                                             meta.entry.name, meta.relocations; table=true)
            @dispose lljit=lljit begin
                GC.@preserve table begin
                    @test ccall(fptr, UInt, (Bool,), false) == mod.f(false)
                    @test ccall(fptr, UInt, (Bool,), true) == mod.f(true)
                end
            end
        end
    end
end

@testset "tabulated relocation of merged slots" begin
    # LLVM merges loads from different slots into one load from a `phi` or `select` of their
    # addresses (#959). The lowering substitutes table entry addresses while preserving
    # the existing PHIs and selects.
    if GPUCompiler.supports_relocatable_ir() && LLVM.version() >= v"17"
        mod = @eval module $(gensym())
            f() = nothing
        end
        job, _ = Native.create_job(mod.f, Tuple{}; relocations=:table, jlruntime=false)
        slots = ("merged_a", "merged_b", "merged_c", "merged_d")
        relocations() = GPUCompiler.Relocations(
            [GPUCompiler.Relocation(GPUCompiler.SlotSite, name, 0,
                                    GPUCompiler.JuliaValueRef(Symbol(name)))
             for name in slots])
        word(name) =
            GPUCompiler.resolve_relocation_target(GPUCompiler.JuliaValueRef(Symbol(name)))
        JuliaContext() do ctx
            m = parse(LLVM.Module, """
                @merged_a = external global ptr
                @merged_b = external global ptr
                @merged_c = external global ptr
                @merged_d = external addrspace(1) global ptr
                @jl_nothing = external global ptr

                define i64 @pick(i64 %i) {
                top:
                    switch i64 %i, label %other [ i64 1, label %one
                                                  i64 2, label %two ]
                one:
                    br label %join
                two:
                    br label %join
                other:
                    %large = icmp sgt i64 %i, 3
                    %other.addr = select i1 %large, ptr @jl_nothing, ptr @merged_c
                    br label %join
                join:
                    %addr = phi ptr [ @merged_a, %one ], [ @merged_b, %two ],
                                    [ %other.addr, %other ]
                    %word = load i64, ptr %addr, align 16
                    ret i64 %word
                }

                define i64 @constant_cast(i1 %cond) {
                    %addr = select i1 %cond, ptr @merged_a,
                        ptr addrspacecast (ptr addrspace(1) @merged_d to ptr)
                    %word = load i64, ptr %addr
                    ret i64 %word
                }

                define i64 @flip(i64 %n) {
                top:
                    br label %loop
                loop:
                    %k = phi i64 [ 0, %top ], [ %k.next, %loop ]
                    %addr = phi ptr [ @merged_a, %top ], [ %addr.next, %loop ]
                    %flip = icmp eq i64 %k, 2
                    %addr.next = select i1 %flip, ptr @merged_b, ptr %addr
                    %k.next = add i64 %k, 1
                    %done = icmp sge i64 %k.next, %n
                    br i1 %done, label %exit, label %loop
                exit:
                    %word = load ptr, ptr %addr.next
                    %int = ptrtoint ptr %word to i64
                    ret i64 %int
                }

                define i64 @cast(i1 %cond) {
                    %addr = select i1 %cond, ptr @merged_a, ptr @merged_b
                    %cast = addrspacecast ptr %addr to ptr addrspace(1)
                    %word = load i64, ptr addrspace(1) %cast
                    ret i64 %word
                }""")
            relocs = relocations()
            obj, _ = GPUCompiler.emit_asm(job, m, relocs, LLVM.CodeGenFileType.Object)
            # `jl_nothing` became a slot too, and all of them were replaced by the table
            @test length(relocs) == length(slots) + 1
            @test any(rec -> rec.target == GPUCompiler.CGlobalRef(:jl_nothing),
                      relocs.records)
            for rec in relocs.records
                @test !haskey(m.globals, rec.name)
            end
            LLVM.verify(m)
            @test all(inst.alignment <= sizeof(UInt)
                      for bb in m.functions["pick"].blocks for inst in bb.instructions
                      if inst isa LLVM.LoadInst)

            fptr, lljit, table = Native.load(Vector{UInt8}(codeunits(obj)), "pick", relocs;
                                             table=true)
            @dispose lljit=lljit begin
                GC.@preserve table begin
                    nothing_word = GPUCompiler.resolve_relocation_target(
                        GPUCompiler.CGlobalRef(:jl_nothing))
                    @test [ccall(fptr, UInt, (Int,), i) for i in 1:4] ==
                          [word("merged_a"), word("merged_b"), word("merged_c"), nothing_word]
                    constant_cast = pointer(lookup(lljit, "constant_cast"))
                    @test [ccall(constant_cast, UInt, (Bool,), c) for c in (true, false)] ==
                          word.(["merged_a", "merged_d"])
                    flip = pointer(lookup(lljit, "flip"))
                    @test [ccall(flip, UInt, (Int,), n) for n in 1:4] ==
                          word.(["merged_a", "merged_a", "merged_b", "merged_b"])
                    cast = pointer(lookup(lljit, "cast"))
                    @test [ccall(cast, UInt, (Bool,), c) for c in (true, false)] ==
                          word.(["merged_a", "merged_b"])
                end
            end

            # Mixed addresses need not share an address space on the target.
            m = parse(LLVM.Module, """
                @merged_a = external global ptr

                define i64 @mixed(i1 %cond, ptr %other) {
                    %addr = select i1 %cond, ptr @merged_a, ptr %other
                    %word = load i64, ptr %addr
                    ret i64 %word
                }""")
            @test_throws "merged with unsupported address" GPUCompiler.emit_asm(
                job, m, relocations(), LLVM.CodeGenFileType.Object)

            # The table contains whole, read-only words.
            for (body, message) in (
                ("%word = load i32, ptr %addr; ret i32 %word", "Unsupported relocation slot load"),
                ("store i64 0, ptr %addr; ret i32 0", "Unsupported use of relocation slot address"))
                m = parse(LLVM.Module, """
                    @merged_a = external global ptr
                    @merged_b = external global ptr
                    define i32 @unsupported(i1 %cond) {
                        %addr = select i1 %cond, ptr @merged_a, ptr @merged_b
                        $(replace(body, "; " => "\n"))
                    }""")
                @test_throws message GPUCompiler.emit_asm(
                    job, m, relocations(), LLVM.CodeGenFileType.Object)
            end

            # Slot addresses are not exposed as general storage.
            m = parse(LLVM.Module, """
                @merged_a = external global ptr
                @merged_b = external global ptr

                define i1 @compare(i1 %cond) {
                    %addr = select i1 %cond, ptr @merged_a, ptr @merged_b
                    %same = icmp eq ptr %addr, @merged_a
                    ret i1 %same
                }""")
            @test_throws "Unsupported use of relocation slot address" GPUCompiler.emit_asm(
                job, m, relocations(), LLVM.CodeGenFileType.Object)
        end
    end
end

@testset "pointer-valued relocation words" begin
    # Slots are generally loaded as pointers, which code may also return or dereference.
    # Whether a strategy patches, bakes or tabulates the word, that pointer must be the same.
    if GPUCompiler.supports_relocatable_ir() && LLVM.version() >= v"17"
        target = GPUCompiler.JuliaValueRef(:pointer_probe)
        expected = GPUCompiler.resolve_relocation_target(target)
        for strategy in (:bake, :patch, :table)
            job, _ = Native.create_job(identity, (Nothing,); relocations=strategy,
                                       jlruntime=false)
            JuliaContext() do ctx
                m = parse(LLVM.Module, """
                    @slot = external global ptr
                    @jl_float32_type = external global ptr

                    define ptr @value() {
                        %value = load ptr, ptr @slot, align 8, !nonnull !0, !invariant.load !0
                        ret ptr %value
                    }

                    define i64 @header() {
                        %value = load ptr, ptr @slot, align 8, !nonnull !0, !invariant.load !0
                        %header = getelementptr i64, ptr %value, i64 -1
                        %word = load i64, ptr %header
                        ret i64 %word
                    }

                    define ptr @type() {
                        %type = load ptr, ptr @jl_float32_type, align 8, !nonnull !0
                        ret ptr %type
                    }

                    !0 = !{}""")
                relocs = GPUCompiler.Relocations(
                    [GPUCompiler.Relocation(GPUCompiler.SlotSite, "slot", 0, target)])
                obj, _ = GPUCompiler.emit_asm(job, m, relocs, LLVM.CodeGenFileType.Object)
                @test verification_error(m) === nothing
                if strategy === :table
                    # the words are loaded as such, keeping what is known about the access,
                    # but not what was known about the pointer
                    loads = [inst for f in ("value", "type")
                                  for inst in m.functions[f].entry.instructions
                                  if inst isa LLVM.LoadInst]
                    @test all(load -> load.value_type == LLVM.Int64Type(), loads)
                    @test !any(load -> haskey(load.metadata, LLVM.MD_nonnull), loads)
                    @test any(load -> haskey(load.metadata, LLVM.MD_invariant_load), loads)
                end

                fptr, lljit, table = Native.load(Vector{UInt8}(codeunits(obj)), "value",
                                                 relocs; table=strategy === :table)
                @dispose lljit=lljit begin
                    GC.@preserve table begin
                        @test UInt(ccall(fptr, Ptr{Cvoid}, ())) == expected
                        header = pointer(lookup(lljit, "header"))
                        @test ccall(header, UInt, ()) ==
                              unsafe_load(Ptr{UInt}(expected - sizeof(UInt)))
                        type = pointer(lookup(lljit, "type"))
                        @test ccall(type, Ptr{Cvoid}, ()) == pointer_from_objref(Float32)
                    end
                end
            end
        end
    end
end

@testset "unlowered relocation table" begin
    # Emitting a `:table` module through the 3-argument `emit_asm` hands the lowering an
    # empty manifest, leaving the real one unlowered and the module's slots stranded. The
    # loader is the first thing to notice, so it must say so rather than deliver no words.
    if GPUCompiler.supports_relocatable_ir() && LLVM.version() >= v"17"
        mod = @eval module $(gensym())
            f() = UInt(pointer_from_objref(:unlowered_probe))
        end
        job, _ = Native.create_job(mod.f, Tuple{}; relocations=:table)
        JuliaContext() do ctx
            ir, meta = GPUCompiler.compile(:llvm, job)
            @test !isempty(meta.relocations)
            GPUCompiler.emit_asm(job, ir, LLVM.CodeGenFileType.Object)   # the 3-arg form
            @test_throws "never rewritten" GPUCompiler.resolved_relocation_table(
                meta.relocations)
        end
    end
end

@testset "relocation-free tabulated module" begin
    # A module without relocations must not gain any table access at all: the strategy is
    # free for the (overwhelmingly common) relocation-free kernel.
    if LLVM.version() >= v"17"
        mod = @eval module $(gensym())
            f(x::Int) = x + 1
        end
        job, _ = Native.create_job(mod.f, (Int,); relocations=:table)
        JuliaContext() do ctx
            _, meta = GPUCompiler.compile(:obj, job)
            @test isempty(meta.relocations)
            @test !haskey(meta.ir.globals, Native.RELOC_TABLE_BASE)
        end
    end
end

@testset "relocation validation errors" begin
    JuliaContext() do ctx
        word() = GPUCompiler.relocation_word_type()
        nop = (_rec, _gv) -> nothing
        ref = GPUCompiler.JuliaValueRef(:probe)
        reloc(kind, name, offset=0) = GPUCompiler.Relocations(
            [GPUCompiler.Relocation(kind, name, offset, ref)])
        slot(name) = reloc(GPUCompiler.SlotSite, name)
        interior(name, offset) = reloc(GPUCompiler.InteriorSite, name, offset)

        # a record whose global is absent from the module
        mod = LLVM.Module("errors")
        @test_throws "Missing relocation global" GPUCompiler.foreach_relocation(
            nop, mod, slot("absent"))

        # a slot must be word-sized
        mod = LLVM.Module("errors")
        GlobalVariable(mod, LLVM.Int32Type(), "narrow")
        @test_throws "has size" GPUCompiler.foreach_relocation(nop, mod, slot("narrow"))

        # an interior record must name a definition...
        mod = LLVM.Module("errors")
        GlobalVariable(mod, word(), "decl")
        @test_throws "is a declaration" GPUCompiler.foreach_relocation(
            nop, mod, interior("decl", 0))

        # ...whose initializer is a struct...
        mod = LLVM.Module("errors")
        gv = GlobalVariable(mod, word(), "flat")
        gv.initializer = ConstantInt(word(), 0)
        @test_throws "non-struct initializer" GPUCompiler.foreach_relocation(
            nop, mod, interior("flat", 0))

        # ...and it must land within that global
        mod = LLVM.Module("errors")
        gv = GlobalVariable(mod, LLVM.StructType([LLVM.Int64Type(), LLVM.Int64Type()]), "box")
        gv.initializer = ConstantStruct(LLVM.Constant[ConstantInt(0), ConstantInt(0)])
        @test_throws "outside its" GPUCompiler.foreach_relocation(
            nop, mod, interior("box", 16))
    end
end

@testset "prune dead relocations" begin
    JuliaContext() do ctx
        ptr(T) = GPUCompiler.supports_typed_pointers(ctx) ? "$T*" : "ptr"
        mod = parse(LLVM.Module, """
            @live = external global i64
            @dead = internal global { i64, i64 } { i64 0, i64 0 }
            define i64 @use() {
                %v = load i64, $(ptr("i64")) @live
                ret i64 %v
            }""")
        relocs = GPUCompiler.Relocations()
        for (name, kind) in ("live"   => GPUCompiler.SlotSite,
                             "dead"   => GPUCompiler.InteriorSite,  # unused definition
                             "absent" => GPUCompiler.SlotSite)      # global already gone
            GPUCompiler.add_relocation!(relocs, kind, name, 0,
                                        GPUCompiler.JuliaValueRef(Symbol(name)))
        end
        GPUCompiler.prune_dead_relocations!(mod, relocs)
        @test [rec.name for rec in relocs.records] == ["live"]
        @test haskey(mod.globals, "live")     # a used declaration survives
        @test !haskey(mod.globals, "dead")    # the dead definition is erased
    end
end

@testset "resolve zeroinitializer box" begin
    # An all-zero box (a patchable header over a zero payload) is folded by LLVM to a
    # `zeroinitializer`, a ConstantAggregateZero that reports no operands; resolution must
    # resolve its header word. Regresses JuliaGPU/oneAPI.jl's "#55: invalid integers created
    # by alloc_opt", where `SVector(0f0, 0f0)` boxed a zero payload.
    JuliaContext() do ctx
        mod = parse(LLVM.Module,
                    "@zero_box = private global { i64, [8 x i8] } zeroinitializer")
        gv = mod.globals["zero_box"]
        @test gv.initializer isa LLVM.ConstantAggregateZero   # the folded shape
        relocs = GPUCompiler.Relocations(
            [GPUCompiler.Relocation(GPUCompiler.InteriorSite, "zero_box", 0,
                                    GPUCompiler.JuliaValueRef(Float64))])
        GPUCompiler.bake_relocations!(mod, relocs)
        init = gv.initializer
        @test !(init isa LLVM.ConstantAggregateZero)   # rebuilt into explicit fields
        header = convert(UInt, init.elements[1])
        @test header == GPUCompiler.resolve_relocation_target(GPUCompiler.JuliaValueRef(Float64))
        @test gv.constant
        @test isempty(relocs)
    end
end

@testset "merged constant loads" begin
    # loads through a select or phi of baked relocation slots are folded to the selected
    # values, as nothing else folds them after target finalization
    fold(ir) = Context() do ctx
        mod = parse(LLVM.Module, ir)
        changed = GPUCompiler.fold_merged_constant_loads!(mod)
        LLVM.verify(mod)
        return changed, string(mod)
    end
    if !typed_ptrs
        slots = """
            @a = private constant i64 1
            @b = private constant i64 2
            """
        changed, ir = fold(slots * """
            define i64 @f(i1 %c, i1 %d) {
            entry:
              br i1 %d, label %loop, label %exit
            loop:
              %p = phi ptr [ @a, %entry ], [ %s, %loop ]
              %s = select i1 %c, ptr %p, ptr @b
              br i1 %c, label %loop, label %exit
            exit:
              %q = phi ptr [ @a, %entry ], [ %s, %loop ]
              %v = load i64, ptr %q
              ret i64 %v
            }""")
        @test changed
        @test !occursin("load", ir)
        @test count("select i1 %c, i64", ir) == 1   # (one value per address)

        # also with a cycle of selects, which is valid IR in an unreachable block
        changed, ir = fold(slots * """
            define i64 @f(i1 %c) {
            entry:
              ret i64 0
            dead:
              %s1 = select i1 %c, ptr %s2, ptr @a
              %s2 = select i1 %c, ptr %s1, ptr @b
              %v = load i64, ptr %s1
              ret i64 %v
            }""")
        @test changed
        @test !occursin("load", ir)

        # not when one of the addresses is something else, also when only reached through
        # a loop, or when a global's initializer could be overridden
        for (globals, other) in [(slots, "ptr %x"), (slots * "@w = weak constant i64 3\n", "ptr @w")]
            changed, ir = fold(globals * """
                define i64 @f(i1 %c, ptr %x) {
                entry:
                  br label %loop
                loop:
                  %p = phi ptr [ @a, %entry ], [ %s, %loop ], [ $(split(other)[2]), %other ]
                  %s = select i1 %c, ptr %p, ptr @b
                  br i1 %c, label %loop, label %other
                other:
                  br i1 %c, label %loop, label %exit
                exit:
                  %v = load i64, ptr %s
                  ret i64 %v
                }""")
            @test !changed
            @test occursin("load i64", ir)
        end

        # nor when the loaded type differs from the value's otherwise than integer and pointer
        changed, ir = fold("""
            @a = private constant ptr addrspace(1) null
            @b = private constant ptr addrspace(1) null
            define ptr @f(i1 %c) {
              %p = select i1 %c, ptr @a, ptr @b
              %v = load ptr, ptr %p
              ret ptr %v
            }""")
        @test !changed
    end
end

@testset "cglobal relocation" begin
    # JIT-private symbols like `jl_get_pgcstack_resolved` (JuliaLang/julia#61527) cannot
    # be looked up using `jl_cglobal`, so we should only resolve bindings that are
    # actually loaded from, leaving called functions alone.
    job, _ = Native.create_job(identity, (Nothing,))
    JuliaContext() do ctx
        ptr(T) = GPUCompiler.supports_typed_pointers(ctx) ? "$T*" : "ptr"
        word_ptr = ptr("i8")
        word_ptr_ptr = ptr(word_ptr)
        function_word_ptr(name) = GPUCompiler.supports_typed_pointers(ctx) ?
            "i64* bitcast (i64 ()* @$name to i64*)" : "ptr @$name"

        mod = parse(LLVM.Module, """
            declare void @jl_get_pgcstack_resolved()

            define void @entry() {
                call void @jl_get_pgcstack_resolved()
                ret void
            }""")
        GPUCompiler.prepare_execution!(job, mod)
        @test haskey(mod.functions, "jl_get_pgcstack_resolved")

        mod = parse(LLVM.Module, """
            @jl_float32_type = external global $word_ptr

            define $word_ptr @entry() {
                %value = load $word_ptr, $word_ptr_ptr @jl_float32_type
                ret $word_ptr %value
            }""")
        GPUCompiler.prepare_execution!(job, mod)
        ir = string(mod)
        @test !occursin("load $word_ptr, $word_ptr_ptr @jl_float32_type", ir)
        expected = GPUCompiler.resolve_relocation_target(
            GPUCompiler.CGlobalRef(:jl_float32_type))
        @test occursin("inttoptr (i64 $expected to $word_ptr)", ir)

        mod = parse(LLVM.Module, """
            @jl_float32_type = external global $word_ptr

            define $word_ptr @entry() {
                %value = load $word_ptr, $word_ptr_ptr @jl_float32_type
                ret $word_ptr %value
            }""")
        relocs = GPUCompiler.Relocations()
        @test GPUCompiler.collect_cglobal_relocations!(job, mod, relocs)
        rec = only(relocs.records)
        @test rec.target == GPUCompiler.CGlobalRef(:jl_float32_type)
        @test rec.kind === GPUCompiler.SlotSite
        @test rec.offset == 0
        # the slot is a symbol a loader addresses, so its name carries the job's namespace
        @test startswith(rec.name, GPUCompiler.relocation_namespace(job))
        @test occursin("@$(rec.name) = external global i64", string(mod))
        GPUCompiler.emit_patchable_relocations!(mod, relocs)
        @test occursin("externally_initialized global i64 0", string(mod))

        mod = parse(LLVM.Module, """
            declare i64 @jl_float32_type()

            define i64 @entry() {
                %value = load i64, $(function_word_ptr("jl_float32_type"))
                ret i64 %value
            }""")
        relocs = GPUCompiler.Relocations()
        @test GPUCompiler.collect_cglobal_relocations!(job, mod, relocs)
        rec = only(relocs.records)
        @test rec.target == GPUCompiler.CGlobalRef(:jl_float32_type)
        @test occursin("@$(rec.name) = external global i64", string(mod))
        GPUCompiler.emit_patchable_relocations!(mod, relocs)
        @test occursin("externally_initialized global i64 0", string(mod))

        # A global whose address is merged with others before being loaded from (e.g.
        # `jl_nothing` with the relocation slots of other singletons) takes its slot's address.
        merged_ir = """
            @jl_float32_type = external global $word_ptr
            @jl_float64_type = external global $word_ptr

            define $word_ptr @direct() {
                %value = load $word_ptr, $word_ptr_ptr @jl_float32_type, align 16
                ret $word_ptr %value
            }

            define $word_ptr @entry(i1 %cond) {
                %addr = select i1 %cond, $word_ptr_ptr @jl_float32_type,
                                         $word_ptr_ptr @jl_float64_type
                %value = load $word_ptr, $word_ptr_ptr %addr, align 16
                ret $word_ptr %value
            }"""
        mod = parse(LLVM.Module, merged_ir)
        relocs = GPUCompiler.Relocations()
        @test GPUCompiler.collect_cglobal_relocations!(job, mod, relocs)
        @test [rec.target for rec in relocs.records] ==
              [GPUCompiler.CGlobalRef(:jl_float32_type), GPUCompiler.CGlobalRef(:jl_float64_type)]
        addr = first(mod.functions["entry"].entry.instructions)
        @test !occursin(r"@jl_float(32|64)_type\b", string(addr))
        for rec in relocs.records
            @test occursin("@$(rec.name)", string(addr))
        end
        # Direct and merged references retain their load type, so that later optimization
        # sees consistent pointer expressions; only the `:table` lowering loads words.
        for f in ("direct", "entry")
            load = only(inst for bb in mod.functions[f].blocks for inst in bb.instructions
                        if inst isa LLVM.LoadInst)
            @test load.value_type isa LLVM.PointerType
            @test load.alignment == sizeof(UInt)
        end
        LLVM.verify(mod)
        mod = parse(LLVM.Module, merged_ir)
        GPUCompiler.prepare_execution!(job, mod)
        ir = string(mod)
        for T in (Float32, Float64)
            expected = GPUCompiler.resolve_relocation_target(
                GPUCompiler.CGlobalRef(Symbol("jl_$(lowercase(string(T)))_type")))
            @test expected == UInt(pointer_from_objref(T))
            @test occursin("inttoptr (i64 $expected to $word_ptr)", ir)
        end
        # a slot only holds a word, so anything else loaded is left, and reported, as is
        mod = parse(LLVM.Module, """
            @jl_float32_type = external global i32
            @jl_float64_type = external global i32

            define i32 @entry(i1 %cond) {
                %addr = select i1 %cond, $(ptr("i32")) @jl_float32_type,
                                         $(ptr("i32")) @jl_float64_type
                %value = load i32, $(ptr("i32")) %addr
                ret i32 %value
            }""")
        relocs = GPUCompiler.Relocations()
        @test !GPUCompiler.collect_cglobal_relocations!(job, mod, relocs)
        @test isempty(relocs)
        @test GPUCompiler.has_unresolved_cglobal_loads(mod, relocs)

        # Fold aggregate GEPs according to the module data layout.
        mod = parse(LLVM.Module, """
            target datalayout = "e-p:64:64-i64:64"
            @jl_layout = external global { i8, i64, [3 x i32] }

            define i32 @entry() {
                %value = load i32, $(ptr("i32")) getelementptr (
                    { i8, i64, [3 x i32] }, $(ptr("{ i8, i64, [3 x i32] }")) @jl_layout,
                    i64 0, i32 2, i64 1)
                ret i32 %value
            }""")
        load = first(mod.functions["entry"].entry.instructions)
        @test GPUCompiler.constexpr_byte_offset(load.pointer_operand, mod.datalayout) == 20
        @test_throws ArgumentError GPUCompiler.CGlobalRef(:jl_layout; offset=-1)

        # Julia codegen references small-tagged DataTypes through `jl_small_typeof` offsets.
        small_typeof = cglobal(:jl_small_typeof, Ptr{Cvoid})
        bool_index = findfirst(i -> unsafe_load(small_typeof, i) == pointer_from_objref(Bool),
                               1:(64 << 4) ÷ sizeof(Ptr{Cvoid}))
        bool_index === nothing && error("Bool is absent from jl_small_typeof")
        bool_offset = (bool_index - 1) * sizeof(Ptr{Cvoid})
        @test bool_offset > 0
        table_entry(offset) = GPUCompiler.supports_typed_pointers(ctx) ?
            "bitcast (i8* getelementptr (i8, i8* @jl_small_typeof, i64 $offset) to $word_ptr_ptr)" :
            "getelementptr (i8, ptr @jl_small_typeof, i64 $offset)"
        table_ir = """
            @jl_small_typeof = external global i8

            define $word_ptr @entry() {
                %bool = load $word_ptr, $word_ptr_ptr $(table_entry(bool_offset))
                %first = load $word_ptr, $word_ptr_ptr $(table_entry(0))
                %junk = ptrtoint $word_ptr %first to i64
                ret $word_ptr %bool
            }"""

        mod = parse(LLVM.Module, table_ir)
        relocs = GPUCompiler.Relocations()
        @test GPUCompiler.collect_cglobal_relocations!(job, mod, relocs)
        @test !GPUCompiler.has_unresolved_cglobal_loads(mod, relocs)
        @test length(relocs.records) == 2
        @test allunique(rec.name for rec in relocs.records)
        @test all(rec -> endswith(rec.name, "_$(rec.target.offset)"), relocs.records)
        @test Set(rec.target for rec in relocs.records) ==
              Set([GPUCompiler.CGlobalRef(:jl_small_typeof),
                   GPUCompiler.CGlobalRef(:jl_small_typeof; offset=bool_offset)])
        @test all(rec -> rec.kind === GPUCompiler.SlotSite && rec.offset == 0, relocs.records)
        @test GPUCompiler.resolve_relocation_target(
                  GPUCompiler.CGlobalRef(:jl_small_typeof; offset=bool_offset)) ==
              UInt(pointer_from_objref(Bool))

        mod = parse(LLVM.Module, table_ir)
        GPUCompiler.prepare_execution!(job, mod)
        @test occursin("inttoptr (i64 $(UInt(pointer_from_objref(Bool))) to $word_ptr)",
                       string(mod))

        # Never silently relocate a dynamically-indexed load to the base word.
        mod = parse(LLVM.Module, """
            @jl_small_typeof = external global i8
            @jl_float32_type = external global i8

            define $word_ptr @entry() {
                %value = load $word_ptr, $word_ptr_ptr $(GPUCompiler.supports_typed_pointers(ctx) ?
                    "bitcast (i8* getelementptr (i8, i8* @jl_small_typeof, i64 ptrtoint (i8* @jl_float32_type to i64)) to $word_ptr_ptr)" :
                    "getelementptr (i8, ptr @jl_small_typeof, i64 ptrtoint (ptr @jl_float32_type to i64))")
                ret $word_ptr %value
            }""")
        relocs = GPUCompiler.Relocations()
        @test_throws_message(ErrorException,
                             GPUCompiler.collect_cglobal_relocations!(job, mod, relocs)) do msg
            occursin("Unsupported cglobal 'jl_small_typeof' load", msg)
        end
    end
end

@testset "relocation linking" begin
    JuliaContext() do ctx
        ptr(T) = GPUCompiler.supports_typed_pointers(ctx) ? "$T*" : "ptr"

        function slot_module(name, entry)
            parse(LLVM.Module, """
                @$name = external global i64

                define i64 @$entry() {
                    %value = load i64, $(ptr("i64")) @$name
                    ret i64 %value
                }""")
        end

        slot_relocs(name, value) = GPUCompiler.Relocations(
            [GPUCompiler.Relocation(GPUCompiler.SlotSite, name, 0,
                                    GPUCompiler.JuliaValueRef(value))])

        # Per-job namespacing means a name never denotes two different words. Metadata for the
        # same word still merges, though — the runtime library is linked into every kernel.
        dest = slot_module("slot", "first")
        dest_relocs = slot_relocs("slot", :shared)
        src = slot_module("slot", "second")
        src_relocs = slot_relocs("slot", :shared)
        GPUCompiler.link_relocatable!(dest, dest_relocs, src, src_relocs)
        @test [rec.name for rec in dest_relocs.records] == ["slot"]
        @test occursin("@slot = external global i64", string(dest))

        # Conflicting metadata for one word is an inconsistency, not a merge.
        dest = slot_module("slot", "first")
        dest_relocs = slot_relocs("slot", :first)
        src = slot_module("slot", "second")
        src_relocs = slot_relocs("slot", :second)
        @test_throws "conflicting values" GPUCompiler.link_relocatable!(
            dest, dest_relocs, src, src_relocs)

        # ...as is disagreement about what the word even is.
        dest_relocs = slot_relocs("slot", :shared)
        src_relocs = GPUCompiler.Relocations(
            [GPUCompiler.Relocation(GPUCompiler.InteriorSite, "slot", 0,
                                    GPUCompiler.JuliaValueRef(:shared))])
        @test_throws "recorded as both" GPUCompiler.add_relocation!(
            dest_relocs, only(src_relocs.records))

        # `only_needed` must keep metadata for imported slots and discard metadata for
        # source globals that the LLVM linker did not import.
        dest = parse(LLVM.Module, """
            declare i64 @source()

            define i64 @entry() {
                %value = call i64 @source()
                ret i64 %value
            }""")
        src = parse(LLVM.Module, """
            @used = external global i64
            @unused = external global i64

            define i64 @source() {
                %value = load i64, $(ptr("i64")) @used
                ret i64 %value
            }""")
        src_relocs = GPUCompiler.Relocations()
        for name in ("used", "unused")
            GPUCompiler.add_relocation!(src_relocs, GPUCompiler.SlotSite, name, 0,
                                        GPUCompiler.JuliaValueRef(Symbol(name)))
        end
        dest_relocs = GPUCompiler.Relocations()
        GPUCompiler.link_relocatable!(dest, dest_relocs, src, src_relocs;
                                       only_needed=true)
        @test [rec.name for rec in dest_relocs.records] == ["used"]
        @test only(dest_relocs.records).target.value === :used

        # Metadata for interior globals not imported under `only_needed` is discarded too.
        dest = parse(LLVM.Module, """
            declare i64 @source_patch()
            define i64 @entry_patch() {
                %value = call i64 @source_patch()
                ret i64 %value
            }""")
        src = parse(LLVM.Module, """
            @used_patch = externally_initialized global { i64, i64 } { i64 0, i64 1 }

            define i64 @source_patch() {
                %value = load i64, $(ptr("i64")) getelementptr ({ i64, i64 }, $(ptr("{ i64, i64 }")) @used_patch, i32 0, i32 1)
                ret i64 %value
            }""")
        unused = GlobalVariable(src, LLVM.StructType([LLVM.Int64Type(), LLVM.Int64Type()]),
                                "unused_patch")
        unused.initializer = ConstantStruct(LLVM.Constant[ConstantInt(0), ConstantInt(1)])
        src_relocs = GPUCompiler.Relocations()
        for (name, T) in ("used_patch" => Float64, "unused_patch" => Int64)
            GPUCompiler.add_relocation!(src_relocs, GPUCompiler.InteriorSite, name, 0,
                                        GPUCompiler.JuliaValueRef(T))
        end
        dest_relocs = GPUCompiler.Relocations()
        GPUCompiler.link_relocatable!(dest, dest_relocs, src, src_relocs;
                                       only_needed=true)
        @test [rec.name for rec in dest_relocs.records] == ["used_patch"]
    end
end

end

############################################################################################

@testset "assembly" begin

@testset "basic reflection" begin
    mod = @eval module $(gensym())
        valid_kernel() = return
        invalid_kernel() = 1
    end

    @test Native.code_native(devnull, mod.valid_kernel, Tuple{}) == nothing
    @test Native.code_native(devnull, mod.invalid_kernel, Tuple{}) == nothing
    @test_throws KernelError Native.code_native(devnull, mod.invalid_kernel, Tuple{}; kernel=true)
end

@testset "idempotency" begin
    # bug: generate code twice for the same kernel (jl_to_ptx wasn't idempotent)
    mod = @eval module $(gensym())
        kernel() = return
    end
    Native.code_native(devnull, mod.kernel, Tuple{})
    Native.code_native(devnull, mod.kernel, Tuple{})

    @test "We did not crash!" != ""
end

@testset "compile for host after gpu" begin
    # issue #11: re-using host functions after GPU compilation
    mod = @eval module $(gensym())
        import ..sink
        @noinline child(i) = sink(i+1)

        function fromhost()
            child(10)
        end

        function fromptx()
            child(10)
            return
        end
    end

    Native.code_native(devnull, mod.fromptx, Tuple{})
    @test mod.fromhost() == 11
end

end

############################################################################################

@testset "errors" begin


@testset "non-isbits arguments" begin
    mod = @eval module $(gensym())
        import ..sink
        foobar(i) = (sink(unsafe_trunc(Int,i)); return)
    end

    @test_throws_message(KernelError,
                         Native.code_execution(mod.foobar, Tuple{BigInt})) do msg
        occursin("passing non-bitstype argument", msg) &&
        occursin("BigInt", msg)
    end

    # test that we get information about fields and reason why something is not isbits
    mod = @eval module $(gensym())
        struct CleverType{T}
            x::T
        end
        Base.unsafe_trunc(::Type{Int}, x::CleverType) = unsafe_trunc(Int, x.x)
        foobar(i) = (sink(unsafe_trunc(Int,i)); return)
    end
    @test_throws_message(KernelError,
                         Native.code_execution(mod.foobar, Tuple{mod.CleverType{BigInt}})) do msg
        occursin("passing non-bitstype argument", msg) &&
        occursin("CleverType", msg) &&
        occursin("BigInt", msg)
    end
end

@testset "non-singleton type arguments" begin
    mod = @eval module $(gensym())
        import ..sink
        foo(::Type{T}) where {T} = (sink(Int(Missing <: T)); return)
        bar(::Val{T}) where {T} = (sink(Int(Missing <: T)); return)
    end

    for T in (Union{Missing, Int}, Vector)
        if isdefined(Core, :TypeEgal)
            # `Core.TypeEgal` makes every closed type argument a singleton
            Native.code_execution(mod.foo, Tuple{Type{T}})
        else
            @test_throws_message(KernelError,
                                 Native.code_execution(mod.foo, Tuple{Type{T}})) do msg
                occursin("passing a non-singleton type argument", msg) &&
                occursin(string(T), msg)
            end
        end

        # the suggested alternative
        Native.code_execution(mod.bar, Tuple{Val{T}})
    end
end

@testset "invalid LLVM IR" begin
    mod = @eval module $(gensym())
        foobar(i) = println(i)
    end

    @test_throws_message(InvalidIRError,
                         Native.code_execution(mod.foobar, Tuple{Int})) do msg
        occursin("invalid LLVM IR", msg) &&
        (occursin(GPUCompiler.RUNTIME_FUNCTION, msg) ||
         occursin(GPUCompiler.UNKNOWN_FUNCTION, msg) ||
         occursin(GPUCompiler.DYNAMIC_CALL, msg)) &&
        occursin(r"\[\d+\] println", msg) &&
        occursin(r"\[\d+\] foobar", msg)
    end
end

@testset "unknown intrinsics" begin
    # Julia's codegen lowers these to a run-time error, which we report at compile time
    mod = @eval module $(gensym())
        kernel() = (ccall("llvm.nonexistent.intrinsic", llvmcall, Cvoid, ()); return)
    end

    @test_throws_message(InvalidIRError,
                         Native.code_execution(mod.kernel, Tuple{})) do msg
        occursin(GPUCompiler.UNKNOWN_INTRINSIC, msg) &&
        occursin(r"\[\d+\] kernel", msg)
    end
end

@testset "static assertions" begin
    mod = @eval module $(gensym())
        using ..GPUCompiler
        kernel() = (@static_assert true "this should disappear"; return)
    end

    llvm = sprint(io -> Native.code_llvm(io, mod.kernel, Tuple{}; dump_module=true))
    @test !occursin(GPUCompiler.STATIC_ASSERT_MARKER, llvm)
    @test Native.code_execution(mod.kernel, Tuple{}) !== nothing

    mod = @eval module $(gensym())
        using ..GPUCompiler
        kernel() = (@static_assert false "the target is too old"; return)
    end
    @test_throws_message(InvalidIRError,
                         Native.code_execution(mod.kernel, Tuple{})) do msg
        occursin(GPUCompiler.STATIC_ASSERTION, msg) &&
        occursin("the target is too old", msg) &&
        occursin("kernel", msg)
    end

    mod = @eval module $(gensym())
        using ..GPUCompiler
        function kernel(condition)
            @static_assert condition "condition was not proven"
            return
        end
    end
    @test_throws_message(InvalidIRError,
                         Native.code_execution(mod.kernel, Tuple{Bool}; opt_level=0)) do msg
        occursin(GPUCompiler.STATIC_ASSERTION, msg) &&
        occursin("condition was not proven", msg)
    end

    mod = @eval module $(gensym())
        using ..GPUCompiler
        function kernel()
            if false
                @static_assert false "dead assertion"
            end
            return
        end
    end
    @test Native.code_execution(mod.kernel, Tuple{}; opt_level=0) !== nothing

    mod = @eval module $(gensym())
        using ..GPUCompiler
        function kernel(condition)
            @static_assert condition "first failure"
            @static_assert condition "second failure"
            return
        end
    end
    @test_throws_message(InvalidIRError,
                         Native.code_execution(mod.kernel, Tuple{Bool})) do msg
        occursin("first failure", msg) && occursin("second failure", msg) &&
        !occursin("unknown function", msg)
    end

    mod = @eval module $(gensym())
        using ..GPUCompiler
        @inline assertion() = @static_assert false "inlined failure"
        kernel() = (assertion(); return)
    end
    @test_throws_message(InvalidIRError,
                         Native.code_execution(mod.kernel, Tuple{})) do msg
        occursin("inlined failure", msg) &&
        occursin("assertion", msg) && occursin("kernel", msg)
    end

    @test_throws ArgumentError macroexpand(mod, :(@static_assert true string("message")))
end

@testset "invalid LLVM IR (ccall)" begin
    mod = @eval module $(gensym())
        function foobar(p)
            unsafe_store!(p, ccall(:time, Cint, ()))
            return
        end
    end

    @test_throws_message(InvalidIRError,
                         Native.code_execution(mod.foobar, Tuple{Ptr{Int}})) do msg
        if VERSION >= v"1.11-"
            occursin("invalid LLVM IR", msg) &&
            occursin(GPUCompiler.LAZY_FUNCTION, msg) &&
            occursin("call to time", msg) &&
            occursin("[1] foobar", msg)
        else
            occursin("invalid LLVM IR", msg) &&
            occursin(GPUCompiler.POINTER_FUNCTION, msg) &&
            occursin("[1] foobar", msg)
        end
    end
end

@testset "delayed bindings" begin
    mod = @eval module $(gensym())
        function kernel()
            undefined
            return
        end
    end

    @test_throws_message(InvalidIRError,
                         Native.code_execution(mod.kernel, Tuple{})) do msg
        occursin("invalid LLVM IR", msg) &&
        occursin(GPUCompiler.DELAYED_BINDING, msg) &&
        occursin(r"use of '.*undefined'", msg) &&
        occursin("[1] kernel", msg)
    end
end

@testset "non-constant globals" begin
    mod = @eval module $(gensym())
        const c = 1
        x = 1
        global y::Int = 1
        function read_const(p)
            unsafe_store!(p, c)
            return
        end
        function read_untyped(p)
            unsafe_store!(p, x)
            return
        end
        function read_typed(p)
            unsafe_store!(p, y)
            return
        end
        function write_typed(p)
            global y = unsafe_load(p)
            return
        end
    end

    # most of these accesses do not call into the runtime, and on targets that cannot throw,
    # nothing else is left of them but a pointer to the binding's value
    strategies = GPUCompiler.supports_relocatable_ir() ? (:bake, :patch) : (:bake,)
    for jlruntime in (true, false), relocations in strategies
        Native.code_execution(mod.read_const, Tuple{Ptr{Int}}; jlruntime, relocations)

        for (f, name) in ((mod.read_untyped, :x), (mod.read_typed, :y),
                          (mod.write_typed, :y))
            @test_throws_message(InvalidIRError,
                                 Native.code_execution(f, Tuple{Ptr{Int}};
                                                       jlruntime, relocations)) do msg
                occursin("$(GPUCompiler.NONCONST_GLOBAL) ($mod.$name)", msg) &&
                !occursin(GPUCompiler.DELAYED_BINDING, msg) &&
                occursin("[1] $(nameof(f))", msg)
            end
        end
    end
end

@testset "global accesses through unknown addresses" begin
    # the address of the binding is not one we resolved, so it must not be dereferenced
    if GPUCompiler.supports_relocatable_ir()
        job, _ = Native.create_job(identity, (Nothing,))
        JuliaContext() do ctx
            load = LLVM.version() >= v"17" ? "load ptr, ptr inttoptr (i64 4096 to ptr)" :
                                             "load i8*, i8** inttoptr (i64 4096 to i8**)"
            mod = parse(LLVM.Module, """
                define void @f() {
                  %v = $load, !tbaa !0
                  ret void
                }
                !0 = !{!1, !1, i64 0}
                !1 = !{!"jtbaa_binding", !2, i64 0}
                !2 = !{!"jtbaa"}
                """)
            @test_throws_message(InvalidIRError, GPUCompiler.check_ir(job, mod)) do msg
                occursin(GPUCompiler.NONCONST_GLOBAL, msg)
            end
        end
    end
end

@testset "summarized runtime calls" begin
    mod = @eval module $(gensym())
        function kernel(p)
            println("hi")
            return
        end
    end

    err = try
        Native.code_execution(mod.kernel, Tuple{Ptr{Int}}; jlruntime=false)
        nothing
    catch err
        err
    end
    @test err isa InvalidIRError
    msg = sprint(showerror, err)
    @test occursin("$(GPUCompiler.NONCONST_GLOBAL) (Base.stdout)", msg)
    @test occursin("calls into the Julia runtime from the same code", msg)
    @test occursin("errors were summarized", msg)
    # every error is still available, but not every one is shown on its own
    @test count("Reason:", msg) < length(err.errors)
    @test any(GPUCompiler.is_runtime_call, err.errors)
end

@testset "errors in functions with several callers" begin
    function dynamic_call_error(kernel)
        err = try
            Native.code_execution(kernel, Tuple{Ptr{Float64},Float64})
            nothing
        catch err
            err
        end
        @test err isa InvalidIRError
        error = only(filter(error -> error[1] == GPUCompiler.DYNAMIC_CALL, err.errors))
        return err, error
    end
    paths(err, error) = [[(frame.func, frame.line) for frame in chain]
                         for chain in first(err.callers[error])]
    # (other errors, e.g. a call to `pthread_getspecific` on macOS, can have callers too)
    message(err, error) = sprint(showerror, InvalidIRError(err.job, [error], err.explanations,
                                                           err.callers))

    # each path is followed to the kernel, also when they share the call in `mid`
    mod = @eval module $(gensym())
        @noinline helper(x) = Base.inferencebarrier(sin)(x)::Float64
        @noinline function mid(p, x)
            unsafe_store!(p, helper(x))
            return
        end
        function kernel(p, x)
            unsafe_store!(p, helper(x))
            unsafe_store!(p, helper(x + 1))
            mid(p, x)
            mid(p, x + 1)
            return
        end
    end
    mid = first(methods(mod.mid)).line
    kernel = first(methods(mod.kernel)).line
    err, error = dynamic_call_error(mod.kernel)
    @test paths(err, error) == [[(:mid, mid + 1), (:kernel, kernel + 3)],
                                [(:mid, mid + 1), (:kernel, kernel + 4)],
                                [(:kernel, kernel + 1)],
                                [(:kernel, kernel + 2)]]
    msg = message(err, error)
    @test count("Reason: unsupported $(GPUCompiler.DYNAMIC_CALL)", msg) == 1
    @test occursin("Called from several places:", msg)
    @test count(r"\nor\n", msg) == 3
    @test !occursin("multiple call sites", msg)
    @test !occursin("or elsewhere", msg)

    # recursive calls are left out
    mod = @eval module $(gensym())
        @noinline helper(x, n) =
            n <= 0 ? Base.inferencebarrier(sin)(x)::Float64 : helper(x, n - 1) + 1
        function kernel(p, x)
            unsafe_store!(p, helper(x, 1))
            unsafe_store!(p, helper(x, 2))
            return
        end
    end
    kernel = first(methods(mod.kernel)).line
    err, error = dynamic_call_error(mod.kernel)
    @test paths(err, error) == [[(:kernel, kernel + 1)], [(:kernel, kernel + 2)]]

    # paths through mutually recursive functions do not depend on the order they are found
    mod = @eval module $(gensym())
        @noinline f(x) = Base.inferencebarrier(sin)(x)::Float64
        @noinline a(x, n) = f(x) + (n > 0 ? c(x, n - 1) : 0.0)
        @noinline b(x, n) = 2 * f(x)
        @noinline c(x, n) = a(x, n) + b(x, n)
        function kernel(p, x)
            unsafe_store!(p, a(x, 2))
            return
        end
    end
    line(f) = first(methods(f)).line
    err, error = dynamic_call_error(mod.kernel)
    @test paths(err, error) == [[(:a, line(mod.a)), (:kernel, line(mod.kernel) + 1)],
                                [(:b, line(mod.b)), (:c, line(mod.c)), (:a, line(mod.a)),
                                 (:kernel, line(mod.kernel) + 1)]]

    # a call back to the top of a long row of functions does not take exponential time
    mod = @eval module $(gensym()) end
    n = 30
    row(i) = Symbol(:row, i)
    @eval mod @noinline $(row(n))(x) =
        x > 1e6 ? $(row(1))(x - 1)::Float64 : Base.inferencebarrier(sin)(x)::Float64
    for i in (n - 1):-1:1
        @eval mod @noinline function $(row(i))(x)
            a = $(row(i + 1))(x)
            b = $(row(i + 1))(x + 1)
            return a + b
        end
    end
    @eval mod kernel(p, x) = (unsafe_store!(p, $(row(1))(x)); nothing)
    err, error = dynamic_call_error(mod.kernel)
    found = paths(err, error)
    @test !isempty(found)
    @test !last(err.callers[error])  # some paths were left out
    @test all(path -> first.(path) == [[row(i) for i in n-1:-1:1]; :kernel], found)

    # only a few paths are kept, and fewer are shown
    mod = @eval module $(gensym())
        @noinline helper(x) = Base.inferencebarrier(sin)(x)::Float64
        function kernel(p, x)
            unsafe_store!(p, helper(x))
            unsafe_store!(p, helper(x + 1))
            unsafe_store!(p, helper(x + 2))
            unsafe_store!(p, helper(x + 3))
            unsafe_store!(p, helper(x + 4))
            unsafe_store!(p, helper(x + 5))
            return
        end
    end
    err, error = dynamic_call_error(mod.kernel)
    @test length(first(err.callers[error])) == 5
    msg = message(err, error)
    @test count(r"\nor\n", msg) == 3
    @test occursin("or elsewhere", msg)

    # when the walk is cut short, the message says that paths may be missing
    ir = """
        define void @helper() {
          ret void
        }
        define void @b() !dbg !10 {
          call void @helper(), !dbg !11
          call void @helper(), !dbg !12
          call void @a(), !dbg !13
          ret void
        }
        define void @a() !dbg !20 {
          call void @b(), !dbg !21
          ret void
        }
        define void @kernel() !dbg !30 {
          call void @a(), !dbg !31
          ret void
        }

        !llvm.dbg.cu = !{!0}
        !llvm.module.flags = !{!3}
        !0 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !1)
        !1 = !DIFile(filename: "a.jl", directory: ".")
        !2 = !DISubroutineType(types: !{})
        !3 = !{i32 2, !"Debug Info Version", i32 3}
        !10 = distinct !DISubprogram(name: "b", file: !1, type: !2, unit: !0)
        !11 = !DILocation(line: 11, scope: !10)
        !12 = !DILocation(line: 12, scope: !10)
        !13 = !DILocation(line: 13, scope: !10)
        !20 = distinct !DISubprogram(name: "a", file: !1, type: !2, unit: !0)
        !21 = !DILocation(line: 21, scope: !20)
        !30 = distinct !DISubprogram(name: "kernel", file: !1, type: !2, unit: !0)
        !31 = !DILocation(line: 31, scope: !30)
        """
    (all_chains, all_complete), (some_chains, some_complete) = JuliaContext() do ctx
        helper = parse(LLVM.Module, ir).functions["helper"]
        GPUCompiler.caller_chains(helper, 5),
        GPUCompiler.caller_chains(helper, 5; max_revisits=0)
    end
    @test length(all_chains) == 2 && all_complete
    @test length(some_chains) == 1 && !some_complete
    @test some_chains ⊆ all_chains
    for (callers, truncated) in (((all_chains, true), false), ((some_chains, false), true))
        incomplete = InvalidIRError(err.job, [error], err.explanations, Dict(error => callers))
        @test occursin("or possibly elsewhere", sprint(showerror, incomplete)) == truncated
    end
end

@testset "explanations in Julia code" begin
    mod = @eval module $(gensym())
        f(x) = x + 1
        g = f
        h = f
        global typed::Function = f
        function kernel(p)
            unsafe_store!(p, g(1))
            return
        end
        function typed_kernel(p)
            unsafe_store!(p, typed(1))
            return
        end
        function ambiguous(p)
            unsafe_store!(p, g(1) + h(2.0))
            return
        end
    end

    @test_throws_message(InvalidIRError,
                         Native.code_execution(mod.kernel, Tuple{Ptr{Int}};
                                               jlruntime=false)) do msg
        occursin(r"Julia code.*: .*\.g\(::Int64\), with .*\.g::Any", msg) &&
        # Julia 1.14 types a type argument as `Core.TypeEgal{T}`
        occursin(r"Julia code.*: convert\(::(Type|Core\.TypeEgal)\{Int64\}, ::Any\)", msg)
    end
    @test_throws_message(InvalidIRError,
                         Native.code_execution(mod.typed_kernel, Tuple{Ptr{Int}};
                                               jlruntime=false)) do msg
        occursin(r"Julia code.*: .*\.typed\(::Int64\), with .*\.typed::Function", msg)
    end

    # neither callee is known, and both calls are on the same line (so that they are reported
    # as a single error)
    err = try
        Native.code_execution(mod.ambiguous, Tuple{Ptr{Int}}; jlruntime=false)
        nothing
    catch err
        err
    end
    @test err isa InvalidIRError
    explanations = [get(err.explanations, error, nothing) for error in err.errors
                    if error[1] == GPUCompiler.DYNAMIC_CALL && error[3] === nothing]
    @test !isempty(explanations)
    for explanation in explanations
        @test explanation !== nothing
        code, precision = explanation
        if VERSION >= v"1.14-"
            # the column of a debug location identifies the statement
            @test precision === :exact
        else
            @test precision === :ambiguous
            @test any(contains(".g(::Int64)"), code) && any(contains(".h(::Float64)"), code)
        end
    end
end

@testset "calls with no matching method" begin
    mod = @eval module $(gensym())
        f(x::Float64) = x + 1
        # a helper, so that the error originates from the same call as the allocation that
        # boxes `x`
        function g(r, x)
            # a builtin call that first stores its arguments to the frame that the call to
            # `f` uses
            defined = Core.isdefined(unsafe_pointer_to_objref(r), :x)
            f(x, defined)
        end
        function kernel(p, r, x)
            unsafe_store!(p, g(r, x))
            return
        end
    end

    err = try
        Native.code_execution(mod.kernel, Tuple{Ptr{Float64},Ptr{Cvoid},Float64};
                              jlruntime=false)
        nothing
    catch err
        err
    end
    @test err isa InvalidIRError
    # from Julia 1.12, these calls throw through `Core.throw_methoderror` instead of being
    # dispatched at run time
    kind = VERSION >= v"1.12-" ? GPUCompiler.NO_METHOD : GPUCompiler.DYNAMIC_CALL
    error = only(filter(error -> error[1] == kind, err.errors))
    @test error[3] === mod.f
    code, precision = err.explanations[error]
    @test precision in (:exact, :likely)
    @test code == "f(::Float64, ::Bool)"
    @test occursin("$kind (call to f)", sprint(showerror, err))
end

@testset "specialized vararg invoke" begin
    mod = @eval module $(gensym())
        @noinline child(x, xs...) = x + sum(xs)
        function kernel(out, x, y, z)
            unsafe_store!(out, child(x, y, z))
            return
        end
    end
    @test @filecheck begin
        @check_not "jl_invoke"
        @check_not "apply_generic"
        Native.code_llvm(mod.kernel, Tuple{Ptr{Int},Int,Int,Int}; dump_module=true)
    end
    Native.code_execution(mod.kernel, Tuple{Ptr{Int},Int,Int,Int})
end

@testset "dynamic call (invoke)" begin
    mod = @eval module $(gensym())
        @noinline nospecialize_child(@nospecialize(i)) = i
        kernel(a, b) = (unsafe_store!(b, nospecialize_child(a)); return)
    end

    # Preserve the inferred specialization despite @nospecialize (on 1.10, this relies on
    # keeping the inferred source, see `may_discard_trees`)
    @test @filecheck begin
        @check_label "define {{.*}} @{{(julia|j)_kernel_[0-9]+}}"
        @check_not "jl_invoke"
        @check_not "apply_generic"
        Native.code_llvm(mod.kernel, Tuple{Int,Ptr{Int}}; dump_module=true)
    end
    Native.code_execution(mod.kernel, Tuple{Int,Ptr{Int}})
end

@testset "dynamic call (apply)" begin
    mod = @eval module $(gensym())
        func(a) = (print(Base.inferencebarrier(a)); return)
    end

    @test_throws_message(InvalidIRError,
                         Native.code_execution(mod.func, Tuple{Int})) do msg
        occursin("invalid LLVM IR", msg) &&
        occursin(GPUCompiler.DYNAMIC_CALL, msg) &&
        occursin("call to print", msg) &&
        occursin(r"\[\d+\] func", msg)
    end
end

end

############################################################################################

@testset "overrides" begin
    mod = @eval module $(gensym())
        Base.Experimental.@MethodTable(method_table)

        kernel() = child()
        other_kernel() = child()
        @inline child() = 0
    end
    function check(kernel, ret)
        ir = sprint(io -> Native.code_llvm(io, kernel, Tuple{}; mod.method_table))
        return occursin("ret i64 $ret", ir)
    end

    @test check(mod.kernel, 0)

    # adding an overlay invalidates code that called the method it overrides (1.14+)
    @eval mod Base.Experimental.@overlay method_table child() = 1
    VERSION >= v"1.14-" && @test check(mod.kernel, 1)
    @test check(mod.other_kernel, 1)

    # ... as does redefining it
    @eval mod Base.Experimental.@overlay method_table child() = 2
    VERSION >= v"1.14-" && @test check(mod.kernel, 2)
    @test check(mod.other_kernel, 2)
end

VERSION >= v"1.14-" && @testset "overrides invalidation" begin
    # a back-end that caches results with the code
    mod = @eval module $(gensym())
        Base.Experimental.@MethodTable(method_table)
        Base.Experimental.@MethodTable(other_method_table)

        mutable struct Results
            asm::Union{Nothing,String}
            Results() = new(nothing)
        end

        kernel() = child()
        @inline child() = 0
        invoke_kernel() = invoke(invoked, Tuple{Any}, 1)
        @inline invoked(x) = 0
        applicable_kernel() = applicable(probe, 1) ? 1 : 0
        function probe end
    end
    function cached_llvm(f; kwargs...)
        job, _ = Native.create_job(f, (); kwargs...)
        res = GPUCompiler.cached_results(mod.Results, job)
        if res === nothing || res.asm === nothing
            asm = JuliaContext() do ctx
                ir, meta = GPUCompiler.compile(:llvm, job)
                string(ir)
            end
            res = @something res GPUCompiler.cached_results(mod.Results, job)
            res.asm = asm
        end
        return res.asm
    end
    tables = (mod.method_table, mod.other_method_table)

    @test occursin("ret i64 0", cached_llvm(mod.kernel; method_table=tables))
    @eval mod Base.Experimental.@overlay other_method_table child() = 1
    @test occursin("ret i64 1", cached_llvm(mod.kernel; method_table=tables))

    # an overlay in a more specific table overrides the one in a less specific table
    @eval mod Base.Experimental.@overlay method_table child() = 2
    @test occursin("ret i64 2", cached_llvm(mod.kernel; method_table=tables))

    # `invoke` depends on the lookup of the signature it is given
    @test occursin("ret i64 0", cached_llvm(mod.invoke_kernel; method_table=tables))
    @eval mod Base.Experimental.@overlay method_table invoked(x::Any) = 1
    @test occursin("ret i64 1", cached_llvm(mod.invoke_kernel; method_table=tables))

    # so do reflection queries
    @test occursin("ret i64 0", cached_llvm(mod.applicable_kernel; method_table=tables))
    @eval mod Base.Experimental.@overlay other_method_table probe(x::Int) = nothing
    @test occursin("ret i64 1", cached_llvm(mod.applicable_kernel; method_table=tables))
end

VERSION < v"1.14-" && @testset "overlay lookup backedges" begin
    # every insertion scans the list of these backedges, so it shouldn't grow with the amount
    # of code compiled (from 1.14 on, they are kept in a hash table)
    mod = @eval module $(gensym())
        Base.Experimental.@MethodTable(method_table)
        Base.Experimental.@MethodTable(other_method_table)
        child(::Val{N}) where {N} = N
    end
    tables = (mod.method_table, mod.other_method_table)
    # a list per method table, or from 1.12 on, a global one per type name
    function backedges()
        @static if VERSION >= v"1.12-"
            list = @ccall jl_eqtable_get(Core.methodtable.backedges::Any,
                                         typeof(mod.child).name::Any, nothing::Any)::Any
            return list === nothing ? 0 : length(list)
        else
            return sum(mt -> isdefined(mt, :backedges) ? length(mt.backedges) : 0, tables)
        end
    end
    function compile(i)
        kernel = @eval mod () -> child($(Val(i)))
        JuliaContext() do ctx
            GPUCompiler.compile(:llvm, Native.create_job(kernel, (); method_table=tables)[1])
        end
    end

    compile(1)
    count = backedges()
    for i in 2:4
        compile(i)
    end
    @test backedges() == count
end

@testset "shared method table" begin
    mod = @eval module $(gensym())
        using ..GPUCompiler

        Base.Experimental.@MethodTable(method_table)
        Base.Experimental.@MethodTable(other_method_table)

        @inline shared() = 0
        @inline stacked() = 0
        shared_kernel() = shared()
        stacked_kernel() = stacked()

        Base.Experimental.@overlay GPUCompiler.SHARED_METHOD_TABLE shared() = 1
        Base.Experimental.@overlay GPUCompiler.SHARED_METHOD_TABLE stacked() = 1
        Base.Experimental.@overlay other_method_table stacked() = 2
        Base.Experimental.@overlay method_table stacked() = 3
    end

    # shared overlays apply to code for devices, but not to code for the host
    if :NVPTX in LLVM.backends()
        @test @filecheck begin
            @check_label "@julia_shared_kernel"
            @check "ret i64 1"
            PTX.code_llvm(mod.shared_kernel, Tuple{})
        end
    end
    @test @filecheck begin
        @check_label "@julia_shared_kernel"
        @check "ret i64 0"
        Native.code_llvm(mod.shared_kernel, Tuple{})
    end
    @test mod.shared_kernel() == 0

    # the tables from `method_tables` come first, in order
    @test @filecheck begin
        @check_label "@julia_stacked_kernel"
        @check "ret i64 2"
        Native.code_llvm(mod.stacked_kernel, Tuple{}; method_table=mod.other_method_table)
    end
    @test @filecheck begin
        @check_label "@julia_stacked_kernel"
        @check "ret i64 3"
        Native.code_llvm(mod.stacked_kernel, Tuple{};
                         method_table=(mod.method_table, mod.other_method_table))
    end
    @test @filecheck begin
        @check_label "@julia_stacked_kernel"
        @check "ret i64 2"
        Native.code_llvm(mod.stacked_kernel, Tuple{};
                         method_table=(mod.other_method_table, mod.method_table))
    end

    # an overlay whose result differs from Julia's must not be concretely evaluated by Julia
    mod = @eval module $(gensym())
        using ..GPUCompiler
        flag() = true
        Base.@assume_effects :foldable probe() = flag()
        kernel() = probe()
        Base.Experimental.@overlay GPUCompiler.SHARED_METHOD_TABLE flag() = false
    end
    if :NVPTX in LLVM.backends()
        @test @filecheck begin
            @check_label "@julia_kernel"
            @check "ret i8 0"
            PTX.code_llvm(mod.kernel, Tuple{})
        end
    end
end

@testset "interpreter type doesn't depend on the method tables" begin
    # so that the inference code that GPUCompiler precompiles serves every back-end
    mod = @eval module $(gensym())
        Base.Experimental.@MethodTable(method_table)
        Base.Experimental.@MethodTable(other_method_table)
    end
    interpreter_type(method_table) =
        typeof(GPUCompiler.get_interpreter(Native.create_job(identity, (Int,); method_table)[1]))
    @test interpreter_type(mod.method_table) ==
          interpreter_type((mod.method_table, mod.other_method_table)) ==
          interpreter_type((mod.method_table, mod.other_method_table, mod.method_table))
end

@testset "kernel overrides" begin
    mod = @eval module $(gensym())
        Base.Experimental.@MethodTable(method_table)

        kernel() = 0
        Base.Experimental.@overlay method_table kernel() = 1
    end

    # an overlay of the function to compile is found through the view of its config
    # (JuliaGPU/GPUCompiler.jl#208)
    @test @filecheck begin
        # before 1.12, overlay methods are named `julia__kernel_N`
        @check_label "@{{(julia|j)_+kernel_[0-9]+}}"
        @check "ret i64 1"
        Native.code_llvm(mod.kernel, Tuple{}; mod.method_table)
    end

    # reflection shows the method instance that is compiled
    job, _ = Native.create_job(mod.kernel, (); mod.method_table)
    @test job.source.def.external_mt === mod.method_table
    lowered = only(GPUCompiler.code_lowered(job))
    @test lowered.code[end] == Core.ReturnNode(1)
    src, rt = only(GPUCompiler.code_typed(job))
    @test src.code[end] == Core.ReturnNode(1)
    @test rt === Int
    @test occursin("return 1", sprint(GPUCompiler.code_warntype, job))

    # ... also when that is not the method the job's tables would select
    job = CompilerJob(job; source=methodinstance(typeof(mod.kernel), Tuple{}))
    lowered = only(GPUCompiler.code_lowered(job))
    @test lowered.code[end] == Core.ReturnNode(0)
    src, _ = only(GPUCompiler.code_typed(job))
    @test src.code[end] == Core.ReturnNode(0)

    # ... also when its code is generated
    mod = @eval module $(gensym())
        Base.Experimental.@MethodTable(method_table)

        kernel(x) = 0
        Base.Experimental.@overlay method_table @generated kernel(x) = :(x + 1)
    end
    job, _ = Native.create_job(mod.kernel, (Int,); mod.method_table)
    lowered = only(GPUCompiler.code_lowered(job))
    @test any(stmt -> Meta.isexpr(stmt, :call) && 1 in stmt.args, lowered.code)

    # the function is looked up through the same view as the calls it makes
    mod = @eval module $(gensym())
        using ..GPUCompiler
        Base.Experimental.@MethodTable(method_table)
        Base.Experimental.@MethodTable(other_method_table)
        kernel() = 0
        function only_overlay end
        Base.Experimental.@overlay other_method_table only_overlay() = 3
        @noinline child() = 0
        Base.Experimental.@overlay method_table @noinline child() = 1
        function parent()
            ptr = GPUCompiler.deferred_codegen(Val(typeof(child)), Val(Tuple{}))
            ccall(ptr, Int, ())
        end
    end
    tables = (mod.method_table, mod.other_method_table)
    job, _ = Native.create_job(mod.kernel, (); method_table=tables)
    config_view = GPUCompiler.method_table_view(job.config, job.world)
    job_view = GPUCompiler.method_table_view(job)
    @test typeof(config_view) == typeof(job_view)
    @test config_view.world == job_view.world == job.world
    @test config_view.tables == job_view.tables == collect(tables)
    @test methodinstance(typeof(mod.kernel), Tuple{}, GPUCompiler.method_table_view(job)) ===
          methodinstance(typeof(mod.kernel), Tuple{}, job.world) === job.source

    # the overlay is picked up when it is added after compiling the function
    @test @filecheck begin
        @check_label "@julia_kernel"
        @check "ret i64 0"
        Native.code_llvm(mod.kernel, Tuple{}; method_table=tables)
    end
    @eval mod Base.Experimental.@overlay other_method_table kernel() = 1
    @test @filecheck begin
        @check_label "@{{(julia|j)_+kernel_[0-9]+}}"
        @check "ret i64 1"
        Native.code_llvm(mod.kernel, Tuple{}; method_table=tables)
    end
    # ... but not by a launch in a world from before it. `cached_lookup` caches by the world
    # it is called in, which is the one to look the function up in.
    @eval mod late() = 0
    lookup() = let world = GPUCompiler.tls_world_age()
        mi = methodinstance(typeof(mod.late), Tuple{},
                            GPUCompiler.method_table_view(job.config, world))
        isdefined(mi.def, :external_mt) ? 1 : 0
    end
    launch() = GPUCompiler.cached_lookup(lookup, Int, typeof(mod.late), Tuple{}, nothing)
    old_world = Base.get_world_counter()
    @eval mod Base.Experimental.@overlay method_table late() = 1
    @test Base.invoke_in_world(old_world, launch) == 0
    @test Base.invokelatest(launch) == 1
    @test Base.invoke_in_world(old_world, launch) == 0

    # ... from the first table that has one
    @eval mod Base.Experimental.@overlay method_table kernel() = 2
    @test @filecheck begin
        @check_label "@{{(julia|j)_+kernel_[0-9]+}}"
        @check "ret i64 2"
        Native.code_llvm(mod.kernel, Tuple{}; method_table=tables)
    end

    # a function that only has an overlay method
    @test @filecheck begin
        @check_label "@{{(julia|j)_+only_overlay_[0-9]+}}"
        @check "ret i64 3"
        Native.code_llvm(mod.only_overlay, Tuple{}; method_table=tables)
    end
    @test_throws MethodError Native.create_job(mod.only_overlay, (); mod.method_table)
    @test_throws MethodError methodinstance(typeof(mod.only_overlay), Tuple{}, job.world)

    # deferred compilation looks up what to compile in the tables of the job that asks
    @test @filecheck begin
        @check_label "define {{.*}} @{{(julia|j)_+child_[0-9]+}}"
        @check "ret i64 1"
        Native.code_llvm(mod.parent, Tuple{}; method_table=tables, dump_module=true)
    end
end

@testset "method tables of a back-end that only defines them for jobs" begin
    mod = @eval module $(gensym())
        using ..GPUCompiler
        import ..Native
        Base.Experimental.@MethodTable(method_table)

        struct LegacyParams <: AbstractCompilerParams end
        const LegacyJob = CompilerJob{NativeCompilerTarget,LegacyParams}
        GPUCompiler.runtime_module(::LegacyJob) = Native.Runtime
        GPUCompiler.method_tables(::LegacyJob) = (method_table,)

        kernel() = child()
        @inline child() = 0
        Base.Experimental.@overlay method_table child() = 1
        Base.Experimental.@overlay method_table kernel() = 2
    end
    config = CompilerConfig(NativeCompilerTarget(), mod.LegacyParams(); kernel=false)
    world = Base.get_world_counter()
    compiled(source) = JuliaContext() do ctx
        string(GPUCompiler.compile(:llvm, CompilerJob(source, config, world))[1])
    end

    # the compiler uses the tables for the calls in the code
    @test occursin("ret i64 1", compiled(methodinstance(typeof(mod.kernel), Tuple{}, world)))
    # ... but the view of the config doesn't know them, and finds Julia's method
    view = GPUCompiler.method_table_view(config, world)
    @test methodinstance(typeof(mod.kernel), Tuple{}, view) ===
          methodinstance(typeof(mod.kernel), Tuple{}, world)
    # ... unlike the view of a job
    job = CompilerJob(methodinstance(typeof(mod.kernel), Tuple{}, world), config, world)
    source = methodinstance(typeof(mod.kernel), Tuple{}, GPUCompiler.method_table_view(job))
    @test occursin("ret i64 2", compiled(source))
end

@testset "runtime functions from overlay methods" begin
    # runtime library functions (`signal_exception`, `malloc`, ...) should be resolved
    # through the job's method table, so that back-ends can keep GPU-only code out of
    # the global method table (JuliaGPU/GPUCompiler.jl#611)
    isdefined(Native.Runtime, :signal_exception) ||
        @eval Native.Runtime signal_exception() = nothing

    mod = @eval module $(gensym())
        using ..GPUCompiler
        import ..Native

        Base.Experimental.@MethodTable(method_table)

        Base.Experimental.@overlay method_table Native.Runtime.signal_exception() = nothing

        kernel(x) = x
    end

    method = only(filter(m -> m.name === :signal_exception,
                         GPUCompiler.runtime_library(Native.Runtime).methods))

    job, _ = Native.create_job(mod.kernel, (Int,); method_table=mod.method_table)
    mi = GPUCompiler.library_method_instance(job, method)
    @test mi.def.module === mod

    # the global definition is used with the global method table
    job, _ = Native.create_job(mod.kernel, (Int,); method_table=GPUCompiler.GLOBAL_METHOD_TABLE)
    mi = GPUCompiler.library_method_instance(job, method)
    @test mi.def.module === Native.Runtime
end

@testset "semi-concrete interpretation + overlay methods" begin
    # issue 366, caused dynamic deispatch
    mod = @eval module $(gensym())
        using ..GPUCompiler
        using StaticArrays

        function kernel(width, height)
            xy = SVector{2, Float32}(0.5f0, 0.5f0)
            res = SVector{2, UInt32}(width, height)
            floor.(UInt32, max.(0f0, xy) .* res)
            return
        end

        Base.Experimental.@MethodTable method_table
        Base.Experimental.@overlay method_table Base.isnan(x::Float32) =
            (ccall("extern __nv_isnanf", llvmcall, Int32, (Cfloat,), x)) != 0
    end

    @test @filecheck begin
        @check_label "@julia_kernel"
        @check_not "apply_generic"
        @check "llvm.floor"
        Native.code_llvm(mod.kernel, Tuple{Int, Int}; debuginfo=:none, mod.method_table)
    end
end

@testset "kwcall inference + overlay method" begin
    # originally broken by JuliaLang/julia#48097
    # broken again by JuliaLang/julia#51092, see JuliaGPU/GPUCompiler.jl#506

    mod = @eval module $(gensym())
        child(; kwargs...) = return
        function parent()
            child(; a=1f0, b=1.0)
            return
        end

        Base.Experimental.@MethodTable method_table
        # @consistent_overlay (Julia 1.11+) is needed for the compiler to optimize through the overlay
        @static if VERSION >= v"1.11-"
            Base.Experimental.@consistent_overlay method_table @noinline Core.throw_inexacterror(f::Symbol, ::Type{T}, val) where {T} = return
        else
            Base.Experimental.@overlay method_table @noinline Core.throw_inexacterror(f::Symbol, ::Type{T}, val) where {T} = return
        end
    end

    @test @filecheck begin
        @check_label "@julia_parent"
        @check_not "jl_invoke"
        @check_not "apply_iterate"
        @check_not "inttoptr"
        @check_not "apply_type"
        @check "ret void"
        Native.code_llvm(mod.parent, Tuple{}; debuginfo=:none, mod.method_table)
    end
end

@testset "reinterpret of tuples + overlay methods" begin
    # Base's padding queries need to be evaluated at compile time (#712)
    mod = @eval module $(gensym())
        split(x) = reinterpret(NTuple{2,UInt32}, x)
        join(x, y) = reinterpret(UInt64, (x, y))
    end

    @test @filecheck begin
        @check_label "@julia_split"
        @check_not "padding"
        @check_not "apply_iterate"
        @check "ret"
        Native.code_llvm(mod.split, Tuple{UInt64}; debuginfo=:none)
    end
    @test @filecheck begin
        @check_label "@julia_join"
        @check_not "padding"
        @check_not "apply_iterate"
        @check "ret"
        Native.code_llvm(mod.join, Tuple{UInt32, UInt32}; debuginfo=:none)
    end
end

@testset "deferred codegen" begin
    mod = @eval module $(gensym())
        import ..GPUCompiler: deferred_codegen
        import ..Enzyme
        # children are identified by the value they store
        a(p) = (unsafe_store!(p, 1); return)
        b(p) = (unsafe_store!(p, 2); return)
        req(f) = deferred_codegen(Val(typeof(f)), Val(Tuple{Ptr{Int}}))
        function parent(p)
            unsafe_store!(p, req(a), 1)
            unsafe_store!(p, req(b), 2)
            return
        end

        # children requesting a shared and a distinct grandchild
        g(p) = (unsafe_store!(p, 3); return)
        h(p) = (unsafe_store!(p, 4); return)
        c1(p) = (unsafe_store!(Ptr{Ptr{Cvoid}}(p), req(g)); return)
        c2(p) = (unsafe_store!(Ptr{Ptr{Cvoid}}(p), req(g), 1);
                 unsafe_store!(Ptr{Ptr{Cvoid}}(p), req(h), 2); return)
        function nested(p)
            unsafe_store!(p, req(c1), 1)
            unsafe_store!(p, req(c2), 2)
            return
        end

        # inlining the request at the call site
        forced(p) = (unsafe_store!(p, @inline(req(a))); return)

        # requesting itself
        recursive(p) = (unsafe_store!(p, deferred_codegen(Val(typeof(recursive)),
                                                          Val(Tuple{Ptr{Ptr{Cvoid}}}))); return)

        # a job registered by a back-end, under an id with the sign bit set (like an address
        # on a 32-bit system)
        const legacy_id = typemin(Int) + 42
        legacy(p) = (unsafe_store!(p, ccall("extern deferred_codegen", llvmcall, Ptr{Cvoid},
                                            (Int,), legacy_id)); return)
        # a child whose code changes after a job for it was registered
        value() = 5
        changing(p) = (unsafe_store!(p, value()); return)

        # a request in code that a sibling compiler compiles
        sibling(p) = (unsafe_store!(p, req(a)); return)
        function via_sibling(p)
            ptr = Enzyme.deferred_codegen(typeof(sibling), Tuple{Ptr{Ptr{Cvoid}}})
            ccall(ptr, Cvoid, (Ptr{Ptr{Cvoid}},), p)
            return
        end
    end
    llvm(f) = sprint(io->Native.code_llvm(io, f, Tuple{Ptr{Ptr{Cvoid}}};
                                          debuginfo=:none, dump_module=true))
    # the function that stores `n`, and the code of a function
    child(ir, n) = match(Regex("define internal void @([^(]+)\\([^\\n]*\\n[^}]*?store i$(Sys.WORD_SIZE) $n,"), ir)
    body(ir, name) = match(Regex("define [^\\n]*@$name[^\\n]*\\n[^}]*"), ir).match

    # every request resolves to its own child
    ir = llvm(mod.parent)
    @test !occursin("deferred_codegen", ir)
    a, b = child(ir, 1)[1], child(ir, 2)[1]
    code = body(ir, "(julia|j)_parent")
    @test 0 < findfirst(a, code)[1] < findfirst(b, code)[1]

    # children's requests are resolved too, sharing a grandchild they both request
    ir = llvm(mod.nested)
    @test !occursin("deferred_codegen", ir)
    g, h = child(ir, 3)[1], child(ir, 4)[1]
    @test count(Regex("define internal void @[^(]+\\([^\\n]*\\n[^}]*?store i$(Sys.WORD_SIZE) 3,"), ir) == 1
    c1 = body(ir, "(julia|j)_c1")
    c2 = body(ir, "(julia|j)_c2")
    @test occursin(g, c1) && !occursin(h, c1)
    @test 0 < findfirst(g, c2)[1] < findfirst(h, c2)[1]

    # a request for the function being compiled resolves to it
    ir = llvm(mod.recursive)
    @test !occursin("deferred_codegen", ir)
    @test count(r"define [^\n]*recursive", ir) == 1

    # a request that is inlined at the call site
    ir = llvm(mod.forced)
    @test !occursin("deferred_codegen", ir)
    @test child(ir, 1) !== nothing

    # children are compiled with the entry's ABI
    ir = sprint(io->Native.code_llvm(io, mod.parent, Tuple{Ptr{Ptr{Cvoid}}}; entry_abi=:func,
                                     debuginfo=:none, dump_module=true))
    @test !occursin("deferred_codegen", ir)
    @test occursin("store i$(Sys.WORD_SIZE) 1,", ir) && occursin("store i$(Sys.WORD_SIZE) 2,", ir)

    ir = llvm(mod.via_sibling)
    @test !occursin("deferred_codegen", ir)
    @test child(ir, 1) !== nothing

    # the legacy way of requesting deferred code generation (see deprecated.jl)
    GPUCompiler.deferred_codegen_jobs[mod.legacy_id] = (; ft=typeof(mod.b), tt=Tuple{Ptr{Int}})
    try
        ir = llvm(mod.legacy)
        @test !occursin("deferred_codegen", ir)
        @test child(ir, 2) !== nothing
    finally
        delete!(GPUCompiler.deferred_codegen_jobs, mod.legacy_id)
    end

    # a registered job is compiled in the world of the compilation it is linked into, whether
    # that is newer or older than the world the job was created in
    old_child, _ = Native.create_job(mod.changing, (Ptr{Int},))
    old_parent, _ = Native.create_job(mod.legacy, (Ptr{Ptr{Cvoid}},))
    @eval mod value() = 6
    new_child, _ = Native.create_job(mod.changing, (Ptr{Int},))
    try
        GPUCompiler.deferred_codegen_jobs[mod.legacy_id] = old_child
        ir = llvm(mod.legacy)
        @test child(ir, 6) !== nothing && child(ir, 5) === nothing

        GPUCompiler.deferred_codegen_jobs[mod.legacy_id] = new_child
        ir = sprint(io->GPUCompiler.code_llvm(io, old_parent; debuginfo=:none, dump_module=true))
        @test child(ir, 5) !== nothing && child(ir, 6) === nothing
    finally
        delete!(GPUCompiler.deferred_codegen_jobs, mod.legacy_id)
    end
end

@testset "deferred codegen from a back-end" begin
    mod = @eval module $(gensym())
        using ..GPUCompiler, ..LLVM
        import ..TestRuntime

        # a back-end whose kernels call a function that it only knows to be needed when
        # it has generated their code, like the RNG initialization of some back-ends
        struct Params <: AbstractCompilerParams end
        GPUCompiler.runtime_module(::CompilerJob{<:Any,Params}) = TestRuntime

        @noinline helper() = (unsafe_store!(Ptr{Int}(UInt(0x1000)), 42); return)
        needs_helper(job) = startswith(String(job.source.def.name), "uses_helper")

        # calls of the helper, emitted for each request (requesting it more than once)
        const requests = Ref(1)

        const BackendJob = CompilerJob{NativeCompilerTarget,Params}
        function GPUCompiler.finish_module!(@nospecialize(job::BackendJob),
                                            mod::LLVM.Module, entry::LLVM.Function)
            entry = invoke(GPUCompiler.finish_module!,
                           Tuple{CompilerJob{NativeCompilerTarget}, LLVM.Module, LLVM.Function},
                           job, mod, entry)
            needs_helper(job) || return entry
            src = methodinstance(typeof(helper), Tuple{}, job.world)
            helper_job = CompilerJob(src, CompilerConfig(job.config; kernel=false, name=nothing),
                                     job.world)
            @dispose builder=LLVM.IRBuilder() begin
                LLVM.position!(builder, LLVM.before(first(first(entry.blocks).instructions)))
                # calls of defined functions need a location in functions with debug info
                sp = LLVM.subprogram(entry)
                sp === nothing || LLVM.debug_location!(builder, LLVM.DILocation(0, 0, sp))
                ft = LLVM.FunctionType(LLVM.VoidType())
                for _ in 1:requests[]
                    ptr = GPUCompiler.deferred_codegen!(builder, helper_job)
                    ptr = LLVM.pointercast!(builder, ptr, LLVM.PointerType(ft))
                    LLVM.call!(builder, ft, ptr)
                end
            end
            return entry
        end

        uses_helper_kernel() = return
        uses_helper_child(p) = (unsafe_store!(p, 1); return)
        # also requesting a function from Julia, making the module contain the marker already
        uses_helper_parent(p) = (unsafe_store!(p, GPUCompiler.deferred_codegen(
                                     Val(typeof(uses_helper_child)), Val(Tuple{Ptr{Int}})));
                                 return)

        function ir(f, tt)
            source = methodinstance(typeof(f), tt)
            config = CompilerConfig(NativeCompilerTarget(), Params(); kernel=true,
                                    libraries=false, optimize=false, validate=false)
            JuliaContext() do ctx
                ir, meta = GPUCompiler.compile(:llvm, CompilerJob(source, config))
                string(ir)
            end
        end
    end
    W = Sys.WORD_SIZE

    # the helper is compiled and linked in, as a function that isn't an entry point
    ir = mod.ir(mod.uses_helper_kernel, Tuple{})
    @test !occursin("deferred_codegen", ir)
    @test occursin(Regex("define internal [^\\n]*helper[^\\n]*\\n(?:(?!\\n}\\n).)*store i$W 42,", "s"), ir)

    # requesting it again doesn't compile it again
    mod.requests[] = 2
    try
        ir = mod.ir(mod.uses_helper_kernel, Tuple{})
        @test !occursin("deferred_codegen", ir)
        @test count("store i$W 42,", ir) == 1
    finally
        mod.requests[] = 1
    end

    # next to requests from Julia, and from deferred children too, which request the same
    # helper once nested in the parent's compilation
    ir = mod.ir(mod.uses_helper_parent, Tuple{Ptr{Ptr{Cvoid}}})
    @test !occursin("deferred_codegen", ir)
    @test occursin("store i$W 1,", ir) && count("store i$W 42,", ir) == 1

    # requests for the same job are registered once
    @dispose ctx=Context() begin
        m = LLVM.Module("requests")
        f = LLVM.Function(m, "f", LLVM.FunctionType(LLVM.VoidType()))
        src = methodinstance(typeof(mod.helper), Tuple{})
        job = CompilerJob(src, CompilerConfig(NativeCompilerTarget(), mod.Params()))
        @dispose builder=IRBuilder() begin
            @test_throws ArgumentError GPUCompiler.deferred_codegen!(builder, job)
            position!(builder, LLVM.at_end(BasicBlock(f, "entry")))
            GPUCompiler.deferred_codegen!(builder, job)
            GPUCompiler.deferred_codegen!(builder, job)
            ret!(builder)
        end
        calls = [LLVM.user(use) for use in LLVM.uses(LLVM.functions(m)["deferred_codegen"])]
        @test length(calls) == 2
        @test first(LLVM.operands(calls[1])) == first(LLVM.operands(calls[2]))
        dispose(m)
    end
end

@testset "deferred codegen when compiling only the entry point" begin
    mod = @eval module $(gensym())
        using ..GPUCompiler, ..LLVM
        import ..TestRuntime

        struct Params <: AbstractCompilerParams end
        GPUCompiler.runtime_module(::CompilerJob{<:Any,Params}) = TestRuntime
        struct State
            data::Int
        end
        GPUCompiler.kernel_state_type(::CompilerJob{<:Any,Params}) = State
        @inline @generated kernel_state() = GPUCompiler.kernel_state_value(State)

        # a helper the back-end requests for each kernel, which uses the kernel state in a
        # function it calls
        @noinline reads_state(p) = (unsafe_store!(p, kernel_state().data); return)
        helper(p) = (reads_state(p); return)

        const BackendJob = CompilerJob{NativeCompilerTarget,Params}
        function GPUCompiler.finish_module!(@nospecialize(job::BackendJob),
                                            mod::LLVM.Module, entry::LLVM.Function)
            entry = invoke(GPUCompiler.finish_module!,
                           Tuple{CompilerJob{NativeCompilerTarget}, LLVM.Module, LLVM.Function},
                           job, mod, entry)
            job.config.kernel || return entry
            src = methodinstance(typeof(helper), Tuple{Ptr{Int}}, job.world)
            helper_job = CompilerJob(src, CompilerConfig(job.config; kernel=false, name=nothing),
                                     job.world)
            @dispose builder=LLVM.IRBuilder() begin
                LLVM.position!(builder, LLVM.before(first(first(entry.blocks).instructions)))
                sp = LLVM.subprogram(entry)
                sp === nothing || LLVM.debug_location!(builder, LLVM.DILocation(0, 0, sp))
                arg = LLVM.parameters(entry)[1]
                ft = LLVM.FunctionType(LLVM.VoidType(), [LLVM.value_type(arg)])
                ptr = GPUCompiler.deferred_codegen!(builder, helper_job)
                ptr = LLVM.pointercast!(builder, ptr, LLVM.PointerType(ft))
                LLVM.call!(builder, ft, ptr, [arg])
            end
            return entry
        end

        kernel(p) = return

        function ir(f, tt; kwargs...)
            source = methodinstance(typeof(f), tt)
            config = CompilerConfig(NativeCompilerTarget(), Params(); kernel=true,
                                    libraries=false, validate=false, kwargs...)
            JuliaContext() do ctx
                ir, meta = GPUCompiler.compile(:llvm, CompilerJob(source, config))
                string(ir)
            end
        end
    end

    # the entry calls the helper directly, passing the kernel state that the helper's
    # callee needs, as it does when compiling the whole module
    for only_entry in (false, true)
        @test @filecheck begin
            @check_label "define void @_Z6kernelP5Int64([1 x i64] %state"
            @check_not "deferred_codegen"
            @check "call fastcc void @{{(julia|j)_helper_[0-9]+}}([1 x i64] %state"
            @check "ret void"
            mod.ir(mod.kernel, Tuple{Ptr{Int}}; only_entry)
        end
    end
end

@testset "concurrent deferred codegen" begin
    # requests used to be registered while inferring the caller, which happens concurrently
    script = """
        using GPUCompiler
        include($(repr(joinpath(@__DIR__, "helpers", "runtime.jl"))))
        include($(repr(joinpath(@__DIR__, "helpers", "native.jl"))))
        const N = 32
        for i in 1:N
            @eval \$(Symbol(:child, i))(p) = (unsafe_store!(p, \$i); return)
            @eval \$(Symbol(:parent, i))(p) = (unsafe_store!(p,
                GPUCompiler.deferred_codegen(Val(typeof(\$(Symbol(:child, i)))),
                                             Val(Tuple{Ptr{Int}}))); return)
        end
        go = Threads.Atomic{Bool}(false)
        tasks = map(1:N) do i
            Threads.@spawn begin
                while !go[]; GC.safepoint(); end
                sprint(io -> Native.code_llvm(io, getfield(Main, Symbol(:parent, i)),
                                              Tuple{Ptr{Ptr{Cvoid}}}; dump_module=true))
            end
        end
        go[] = true
        irs = fetch.(tasks)
        # check which child each parent links in, not what the child's code looks like: on
        # Julia 1.12, concurrent inference can leave `unsafe_store!` out of line in the
        # child (fixed on release-1.12 by JuliaLang/julia#63080)
        children(ir) = Set(parse(Int, m[1]) for m in eachmatch(r"@julia_child(\\d+)_\\d+", ir))
        bad = filter(i -> children(irs[i]) != Set(i), 1:N)
        if !isempty(bad)
            for i in bad
                println(stderr, "parent\$i links in the wrong children:\\n", irs[i])
            end
            exit(1)
        end
        """
    cmd = `$(Base.julia_cmd()) --code-coverage=none --startup-file=no
           --project=$(Base.active_project()) --threads=8 -e $script`
    @test success(pipeline(cmd; stdout, stderr))
end

@testset "Mock Enzyme" begin
    function kernel(a)
        a[1] = a[1]^2
        return
    end

    function dkernel(a)
        ptr = Enzyme.deferred_codegen(typeof(kernel), Tuple{Vector{Float64}})
        ccall(ptr, Cvoid, (Vector{Float64},), a)
        return
    end

    ir = sprint(io->Native.code_llvm(io, dkernel, Tuple{Vector{Float64}};
                                     debuginfo=:none, dump_module=true))
    @test !occursin("deferred_codegen", ir)
    # the deferred call resolves to the entry point the sibling compiler returned, which is
    # only called from within the module, so it gets internalized
    @test @filecheck begin
        @check_label "define {{.*}} @{{(julia|j)_dkernel_[0-9]+}}"
        @check "call {{.*}} @enzyme_{{(julia|j)_kernel_[0-9]+}}"
        @check_label "define internal {{.*}} @enzyme_{{(julia|j)_kernel_[0-9]+}}"
        @check "call {{.*}} @{{(julia|j)_kernel_[0-9]+}}"
        Native.code_llvm(dkernel, Tuple{Vector{Float64}}; debuginfo=:none, dump_module=true)
    end
    @test occursin(r"define internal .*@julia_kernel", ir)

    # Enzyme's wrappers are `alwaysinline`, and should be dropped entirely once inlined
    function dkernel_inline(a)
        ptr = Enzyme.deferred_codegen(typeof(kernel), Tuple{Vector{Float64}};
                                      always_inline=true)
        ccall(ptr, Cvoid, (Vector{Float64},), a)
        return
    end

    ir = sprint(io->Native.code_llvm(io, dkernel_inline, Tuple{Vector{Float64}};
                                     debuginfo=:none, dump_module=true))
    @test !occursin("deferred_codegen", ir)
    @test !occursin(r"@(enzyme_)?(julia|j)_kernel", ir)
end

@testset "Mock Enzyme toplevel" begin
    # Enzyme jobs can also be compiled directly, returning the entry point Enzyme generated.
    # the primal function is inferred with Enzyme's own interpreter.
    mod = @eval module $(gensym())
        @noinline callee(x) = x + 1
        caller(x) = callee(x) * 2
        constant(x) = 42
    end
    for f in (mod.caller, mod.constant)
        source = methodinstance(typeof(f), Tuple{Int})
        target = Enzyme.EnzymeTarget()
        primal_job = CompilerJob(source, CompilerConfig(target.target,
                                                        Enzyme.PrimalCompilerParams();
                                                        kernel=false))
        @test GPUCompiler.get_interpreter(primal_job) isa Enzyme.MockInterpreter
        @test precompile(primal_job)

        job = CompilerJob(source, CompilerConfig(target, Enzyme.EnzymeCompilerParams();
                                                 kernel=false))
        JuliaContext() do ctx
            ir, meta = GPUCompiler.compile(:llvm, job)
            @test startswith(meta.entry.name, "enzyme_")
            @test haskey(meta.compiled, source)
            if f === mod.caller
                @test occursin(r"define .*@(julia|j)_callee", string(ir))
            end
        end
    end
end

@testset "Mock Enzyme deferred relocations" begin
    # A deferred child that references a Julia value produces its own relocations; those
    # must merge into the parent's metadata when the child module is linked in.
    mod = @eval module $(gensym())
        import ..Enzyme
        child(sym::Symbol) = sym === :deferred_reloc ? 1 : 2
        function parent(sym::Symbol)
            ptr = Enzyme.deferred_codegen(typeof(child), Tuple{Symbol})
            return ccall(ptr, Int, (Symbol,), sym)
        end
    end

    # Keep the merged relocation symbolic so we can inspect it.
    job, _ = Native.create_job(mod.parent, (Symbol,); relocations=:patch, validate=false)
    JuliaContext() do ctx
        ir, meta = GPUCompiler.compile(:llvm, job)
        @test !occursin("deferred_codegen", string(ir))
        if GPUCompiler.supports_relocatable_ir()
            @test any(meta.relocations.records) do rec
                rec.target isa GPUCompiler.JuliaValueRef &&
                    rec.target.value === :deferred_reloc
            end
        end
    end
end

@testset "types that extend `sizeof`" begin
    # A package can define the size of a type as something else than what it occupies in
    # memory (e.g. FortranFiles.jl's strings), which should not affect the code we generate.
    mod = @eval module $(gensym())
        struct Pair
            a::Int64
            b::Int64
        end
        Base.sizeof(::Type{Pair}) = 0
    end

    # the generator, as `alloca` itself doesn't see methods that are defined after it
    @test occursin("128", string(GPUCompiler.alloca_value(mod.Pair, 8, 0)))

    job, _ = Native.create_job(identity, (Int,); jlruntime=false)
    obj = Ref{Any}(mod.Pair(1, 2))
    JuliaContext() do ctx
        @dispose m=LLVM.Module("test") begin
            LLVM.GlobalVariable(m, LLVM.PointerType(LLVM.Int8Type()), "jl_global")
            GC.@preserve obj begin
                ptr = ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), obj[])
                GPUCompiler.collect_julia_value_relocations!(job, m, Dict("jl_global" => ptr))
            end
            @test occursin("[16 x i8] c\"\\01", string(m))
        end
    end
end

@testset "stack allocation intrinsic" begin
    mod = @eval module $(gensym())
        import ..GPUCompiler

        function scratch(x)
            p = GPUCompiler.alloca(Float32, Val(8), Val(0))
            @inbounds unsafe_store!(p, x, 1)
            @inbounds unsafe_store!(p, x, 8)
            return @inbounds unsafe_load(p, 1) + unsafe_load(p, 8)
        end

        # zero-element scratch yields a (null) pointer without emitting an alloca
        empty_scratch() = GPUCompiler.alloca(Float32, Val(0), Val(0)) === reinterpret(Core.LLVMPtr{Float32,0}, C_NULL)
    end

    # the intrinsic is materialized as a single entry-block alloca whose element type is
    # sized to the alignment (32 bytes of Float32 scratch → `[8 x i32], align 4`), and no
    # `julia.gpu.alloca` call/declaration survives lowering.
    @test @filecheck begin
        @check_label "define float @{{(julia|j)_scratch_[0-9]+}}"
        @check "alloca [8 x i32], align 4"
        @check_not "julia.gpu.alloca"
        Native.code_llvm(mod.scratch, Tuple{Float32}; optimize=false, dump_module=true)
    end

    # once optimized the slot is promoted away entirely (result is x + x).
    @test @filecheck begin
        @check_label "define float @{{(julia|j)_scratch_[0-9]+}}"
        @check_not "= alloca"
        @check_not "julia.gpu.alloca"
        Native.code_llvm(mod.scratch, Tuple{Float32})
    end

    # a zero-byte allocation lowers to a null pointer rather than a degenerate alloca.
    @test @filecheck begin
        @check_label "define {{.*}}@{{(julia|j)_empty_scratch_[0-9]+}}"
        @check_not "= alloca"
        @check_not "julia.gpu.alloca"
        Native.code_llvm(mod.empty_scratch, Tuple{})
    end
end
