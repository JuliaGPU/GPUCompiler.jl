# kernels compiled while building a trimmed program (see test/trim/kernels for builds).
# Linux only for now, like the builds: the process that compiles kernels is only tested there.
@testset "prebuilt kernels" begin
    mod = @eval module $(gensym())
        using ..GPUCompiler
        kernel(x) = return
        struct Unhandled end
        lookup(f::F, x) where {F} = GPUCompiler.prebuilt_kernel(F, Tuple{typeof(x)}, Unhandled)
        const signatures = (Tuple{Int}, Tuple{Float64})
        dynamic(i) = GPUCompiler.prebuilt_kernel(typeof(kernel), signatures[i], Unhandled)
    end

    # without a trimmed build, there are no images
    @test mod.lookup(mod.kernel, 1) === nothing
    @test mod.dynamic(1) === nothing

    # the build looks for calls in the code that JuliaC collects: code instances and their
    # optimized code, which keeps the calls although their result is known
    function collected(f, types)
        f(map(T -> T === Int ? 1 : T.instance, types)...)
        mi = GPUCompiler.methodinstance(typeof(f), Tuple{types...})
        src = only(code_typed(f, types; debuginfo=:source)).first
        return Any[mi.cache, src]
    end

    @static if VERSION >= v"1.12" && Sys.islinux()
        requests, unresolved = GPUCompiler.prebuilt_requests(
            collected(mod.lookup, (typeof(mod.kernel), Int)))
        key = (typeof(mod.kernel), Tuple{Int}, mod.Unhandled)
        @test collect(keys(requests)) == [key]
        @test occursin("launched from `lookup` at $(@__FILE__)", requests[key])
        @test isempty(unresolved)

        requests, unresolved = GPUCompiler.prebuilt_requests(collected(mod.dynamic, (Int,)))
        @test isempty(requests)
        @test only(unresolved) == "\n      launched from `dynamic` at $(@__FILE__):10"

        # requests that no back-end handles, and launches that can't be resolved, fail
        code = (; codeinfos=[collected(mod.lookup, (typeof(mod.kernel), Int));
                             collected(mod.dynamic, (Int,))])
        err = try
            GPUCompiler.__collect_hook__(code)
            nothing
        catch err
            sprint(showerror, err)
        end
        @test occursin("for arguments `Tuple{Int64}` with options `$(mod.Unhandled)`", err)
        @test occursin("no back-end compiles kernels with these options", err)
        @test occursin("a kernel launch with types that are only known when the program runs",
                       err)
        @test occursin("Launch kernels with arguments whose types are known", err)

        # nothing to do without launches
        @test GPUCompiler.__collect_hook__((; codeinfos=Any[])) == false

        # only GPUCompiler adds methods to `prebuilt_kernel`
        @eval mod GPUCompiler.prebuilt_kernel(
            ::Type{typeof(kernel)}, ::Type{Tuple{}}, ::Type{Unhandled}) = 1
        err = try
            GPUCompiler.__collect_hook__((; codeinfos=Any[]))
            nothing
        catch err
            sprint(showerror, err)
        end
        Base.delete_method(which(GPUCompiler.prebuilt_kernel,
            Tuple{Type{typeof(mod.kernel)}, Type{Tuple{}}, Type{mod.Unhandled}}))
        @test occursin("is a method of `prebuilt_kernel`, which only GPUCompiler adds", err)

        # the calls that a kernel's code depends on (also inlined ones, and those of a kernel
        # it launches from the device) must still dispatch to the same methods when the
        # program is built, looked up like the kernel's compiler does
        calls_mod = @eval module $(gensym())
            using ..GPUCompiler
            import Base.Experimental: @overlay
            launch(f) = GPUCompiler.deferred_codegen(Val(typeof(f)), Val(Tuple{Ptr{Int}}))
            value(x) = 1
            @inline inlined(x) = value(x) + 1
            kernel(p) = (unsafe_store!(p, inlined(1)); return)
            child(p) = (unsafe_store!(p, value(2)); return)
            parent(p) = (unsafe_store!(Ptr{Ptr{Cvoid}}(p), launch(child)); return)
            # a child whose function has an overlay for the compiler, which calls `helper`
            helper(x) = 1
            entry(p) = (unsafe_store!(p, 0); return)
            @overlay $(Native).test_method_table entry(p::Ptr{Int}) =
                (unsafe_store!(p, helper(1)); return)
            launcher(p) = (unsafe_store!(Ptr{Ptr{Cvoid}}(p), launch(entry)); return)
            replaced(x) = 1
            replaced_kernel(p) = (unsafe_store!(p, replaced(1)); return)
            overlaid(x) = 1
            overlaid_kernel(p) = (unsafe_store!(p, overlaid(1)); return)
            # compiled with two method tables, so by two compilers
            Base.Experimental.@MethodTable(other_table)
            mixed(x) = 1
            @overlay other_table mixed(x::Int) = 2
            mixed_kernel(p) = (unsafe_store!(p, mixed(1)); return)
            # a back-end that only defines its method tables for jobs, like real ones do
            struct JobParams <: AbstractCompilerParams end
            Base.Experimental.@MethodTable(job_table)
            GPUCompiler.method_tables(@nospecialize(job::CompilerJob{<:Any,JobParams})) = (job_table,)
            @overlay job_table value(x::Float64) = 3
        end
        mi_of(f) = GPUCompiler.methodinstance(typeof(f), Tuple{Ptr{Int}})
        calls_of(f; kw...) = (Native.code_llvm(devnull, f, Tuple{Ptr{Int}}; kw...);
                              GPUCompiler.kernel_calls(mi_of(f)))
        check(f, calls) = GPUCompiler.check_methods(mi_of(f), calls)
        calls_to(calls, f, T) = any(((owner, calls),) -> any(call -> call.first ==
                                    Tuple{typeof(f), T}, calls), calls)
        calls = calls_of(calls_mod.kernel)
        @test calls_to(calls, calls_mod.value, Int)
        @test calls_to(calls_of(calls_mod.parent), calls_mod.value, Int)
        @test check(calls_mod.kernel, calls) isa Vector
        @eval calls_mod value(::Int) = 2
        @test startswith(check(calls_mod.kernel, calls), "was compiled without `value(::")
        @test GPUCompiler.kernel_calls(GPUCompiler.methodinstance(
            typeof(calls_mod.value), Tuple{Float64})) isa String  # no GPU compiler's code

        # a child kernel is looked up like the compiler did, here finding its overlay
        calls = calls_of(calls_mod.launcher)
        @test calls_to(calls, calls_mod.helper, Int)
        @eval calls_mod helper(::Int) = 2
        @test startswith(check(calls_mod.launcher, calls), "was compiled without `helper(::")

        # once checked, the build's own methods: one evaluated again at the same place
        checked = check(calls_mod.replaced_kernel, calls_of(calls_mod.replaced_kernel))
        m = only(methods(calls_mod.replaced))
        Core.eval(calls_mod, Expr(:(=), :(replaced(x)),
                                  Expr(:block, LineNumberNode(Int(m.line), m.file), 2)))
        @test GPUCompiler.method_id(only(methods(calls_mod.replaced))) == GPUCompiler.method_id(m)
        @test startswith(check(calls_mod.replaced_kernel, checked),
                         "was compiled without `replaced(x)")

        # an overlay method in a table of the kernel's compiler
        calls = calls_of(calls_mod.overlaid_kernel)
        @eval calls_mod Base.Experimental.@overlay $(Native).test_method_table overlaid(x::Int) = 2
        @test occursin("was compiled without `overlaid(x::Int64)",
                       check(calls_mod.overlaid_kernel, calls))

        # the code of each compiler is looked up through that compiler's method tables
        Native.code_llvm(devnull, calls_mod.mixed_kernel, Tuple{Ptr{Int}};
                         method_table=calls_mod.other_table)
        calls = calls_of(calls_mod.mixed_kernel)
        @test calls isa Vector && length(calls) == 2
        @test check(calls_mod.mixed_kernel, calls) isa Vector
        @eval calls_mod @overlay other_table mixed(x::Int) = 3
        @test startswith(check(calls_mod.mixed_kernel, calls), "was compiled without `mixed(x::")

        # the tables of a job like the compiler's (also its inlining), and only for
        # GPUCompiler's compilers
        token = GPUCompiler.GPUCompilerCacheToken(NativeCompilerTarget(), calls_mod.JobParams(),
                                                  true)
        @test GPUCompiler.owner_job(token, mi_of(calls_mod.kernel)).config.always_inline
        view = GPUCompiler.method_view(token, mi_of(calls_mod.kernel))
        @test only(GPUCompiler.matching_methods(Tuple{typeof(calls_mod.value), Float64},
                                                view)).sig == Tuple{typeof(calls_mod.value), Float64}
        @test occursin("isn't GPUCompiler's",
                       GPUCompiler.method_view(:other, mi_of(calls_mod.kernel)))

        # the compiling process must return one result per kernel
        @test GPUCompiler.prebuilt_results(Any[("image", Any[])], 2) ==
              fill("the process that compiles kernels returned 1 results for 2 kernels", 2)

        # a compiling process that fails outside of a kernel tells in which phase
        result = redirect_stderr(devnull) do
            GPUCompiler.compile_prebuilt_kernels([(typeof(mod.kernel), Tuple{}, mod.Unhandled)])
        end
        @test only(result) == "the process that compiles kernels failed while reading the " *
                              "kernels; see its output above"
    end
end
