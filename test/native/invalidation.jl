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

# whether the code that was compiled for the only specialization of a function is still valid
isvalid_code = raw"""
        function isvalid_code((f, types))
            mi = only(Base.specializations(only(methods(f, types))))
            isdefined(mi, :cache) || return false
            code = mi.cache
            while code.max_world != typemax(UInt)
                isdefined(code, :next) || return false
                code = code.next
            end
            return true
        end
    """

@testset "extending Base functions does not invalidate the compiler" begin
    # Packages extend `show(::IO, ::Type)`, which should not invalidate the compiler just
    # because it prints types in, e.g., error messages. That happens when those types are not
    # known, so compile functions that use containers of values. The same goes for other
    # functions that packages extend, like `startswith` (Tables.jl), `!=` (ReverseDiff.jl),
    # `convert` to tuples (which errors are), `merge` (DataStructures.jl), or `sizeof` of types
    # (FortranFiles.jl). Errors that join values depend on `convert` to numbers
    # (ReverseDiff.jl) on Julia 1.12, through its support for annotated strings.
    script = isvalid_code * raw"""
        using GPUCompiler, LLVM

        # a front-end that sets options that inference doesn't know
        struct Params <: AbstractCompilerParams
            options::NamedTuple
        end
        GPUCompiler.optimization_options(@nospecialize(job::CompilerJob{<:Any,Params})) =
            job.config.params.options

        const Values = Vector{LLVM.Value}
        functions = [
            "nvvm_reflect!" =>
                ((jobs, mod) -> GPUCompiler.nvvm_reflect!(jobs[1], mod),
                 (Vector{CompilerJob}, LLVM.Module)),
            "check_allocation!" =>
                ((builder, vals, relocs) ->
                    GPUCompiler.check_allocation!(builder, vals[1], relocs),
                 (LLVM.IRBuilder, Values, GPUCompiler.Relocations)),
            "rewrite_state_uses!" =>
                ((vals, ft, f) -> GPUCompiler.rewrite_state_uses!(vals[1], ft, f, ft),
                 (Values, LLVM.FunctionType, LLVM.Function)),
            "rewrite_input_uses!" =>
                ((vals, n) -> GPUCompiler.rewrite_input_uses!(vals[1], vals[2], n),
                 (Values, Int)),
            "relocation_table_pointer" =>
                ((jobs, builder, f) ->
                    GPUCompiler.relocation_table_pointer(jobs[1], builder, f),
                 (Vector{CompilerJob{MetalCompilerTarget}}, LLVM.IRBuilder, LLVM.Function)),
            "unsupported_reflection" =>
                ((f, jobs) -> GPUCompiler.unsupported_reflection(f, jobs[1]),
                 (Symbol, Vector{Any})),
            "lower_external_calls!" =>
                ((mod, compiled) -> GPUCompiler.lower_external_calls!(mod, compiled),
                 (LLVM.Module, Dict{Any,Any})),
            "call!(::DeviceLibraryMethod)" =>
                ((jobs, builder, rt, vals) ->
                    LLVM.call!(builder, rt, [vals[1]]; job=jobs[1]),
                 (Vector{CompilerJob}, LLVM.IRBuilder, GPUCompiler.DeviceLibraryMethod, Values)),
            "emit_exception!" =>
                ((jobs, builder, names, vals) ->
                    GPUCompiler.emit_exception!(jobs[1], builder, names[1], vals[1]),
                 (Vector{CompilerJob}, LLVM.IRBuilder, Vector{Any}, Values)),
            "check_ir!" =>
                ((jobs, errors, mod, relocs) ->
                    GPUCompiler.check_ir!(jobs[1], errors, mod, relocs),
                 (Vector{CompilerJob}, Vector{GPUCompiler.IRError}, LLVM.Module,
                  GPUCompiler.Relocations)),
            "check_ir" =>
                ((jobs, mod, relocs) -> GPUCompiler.check_ir(jobs[1], mod, relocs),
                 (Vector{CompilerJob}, LLVM.Module, GPUCompiler.Relocations)),
            "optimization_option" =>
                ((jobs,) -> GPUCompiler.optimization_option(jobs[1], :instcombine, true),
                 (Vector{CompilerJob},)),
            "deserves_sret" =>
                ((types, llvmts) -> GPUCompiler.deserves_sret(types[1], llvmts[1]),
                 (Vector{DataType}, Vector{LLVM.LLVMType})),
            "signature_mismatch" =>
                ((mod, types) -> GPUCompiler.signature_mismatch(mod, "f", types[1]),
                 (LLVM.Module, Vector{LLVM.LLVMType})),
            "backtrace" =>
                (call -> GPUCompiler.backtrace(call), (LLVM.CallInst,)),
        ]
        # tested separately, as Julia's compiler, which this calls, depends on the other
        # functions that are extended below
        irgen_fn = ((jobs,) -> GPUCompiler.irgen(jobs[1]), (Vector{CompilerJob},))
        for (name, (f, types)) in [functions; "irgen" => irgen_fn]
            precompile(f, types) && isvalid_code((f, types)) || error("$name does not compile")
        end

        struct FakeMap end
        Base.merge(::FakeMap, others...) = FakeMap()
        irgen_valid_after_merge = isvalid_code(irgen_fn)

        struct Foo end
        Base.show(io::IO, ::Type{Foo}) = print(io, "Foo")
        Base.startswith(::Foo, ::AbstractString) = false
        Base.:(!=)(::Foo, ::Integer) = true
        Base.convert(::Type{T}, ::Foo) where {T<:Tuple} = error()
        Base.sizeof(::Type{Foo}) = 8
        struct Index <: Integer end
        (::Type{T})(::Index) where {T<:Union{Signed,Unsigned}} = T(1)
        Base.convert(::Type{T}, ::Index) where {T<:Real} = T(1)
        struct FakeDict{K,V} <: AbstractDict{K,V} end
        Base.iterate(::Base.KeySet{<:Any, <:FakeDict}, state=1) = nothing

        invalidated = [name for (name, f) in functions if !isvalid_code(f)]
        irgen_valid_after_merge || push!(invalidated, "irgen (after merge)")

        # On Julia 1.12 and 1.13, `>=` methods also invalidate this code in other ways.
        if VERSION >= v"1.14-"
            # Compile this one now, as the methods above also invalidate it.
            legalize = ((jobs, method, mod, relocs, opt_levels) ->
                            GPUCompiler.legalize_library_function(jobs[1], method, mod, relocs,
                                                                  opt_levels[1]),
                        (Vector{CompilerJob}, GPUCompiler.DeviceLibraryMethod, LLVM.Module,
                         GPUCompiler.Relocations, Vector{Any}))
            precompile(legalize...) && isvalid_code(legalize) ||
                error("legalize_library_function does not compile")
            Base.:(>=)(::Foo, ::Integer) = false
            isvalid_code(legalize) || push!(invalidated, "legalize_library_function")
        end

        isempty(invalidated) || println(stderr, "invalidated: ", join(invalidated, ", "))
        exit(isempty(invalidated) ? 0 : 1)
        """
    cmd = `$(Base.julia_cmd()) --code-coverage=none --startup-file=no
           --project=$(Base.active_project()) -e $script`
    @test success(pipeline(cmd; stdout, stderr))
end

@testset "defining a back-end does not invalidate the compiler" begin
    # Back-ends, and packages like Enzyme.jl, add methods to functions that the compiler calls
    # with a job of unknown type.
    script = isvalid_code * raw"""
        using GPUCompiler, LLVM

        const Jobs = Vector{CompilerJob}
        const Relocations = GPUCompiler.Relocations
        functions = [
            "get_interpreter" => (jobs -> GPUCompiler.get_interpreter(jobs[1]), (Jobs,)),
            "irgen" => (jobs -> GPUCompiler.irgen(jobs[1]), (Jobs,)),
            "emit_llvm" => (jobs -> GPUCompiler.emit_llvm(jobs[1]), (Jobs,)),
            "optimize!" =>
                ((jobs, mod, relocs) ->
                    GPUCompiler.optimize!(jobs[1], mod, relocs; opt_level=2),
                 (Jobs, LLVM.Module, Relocations)),
            "legalize_and_link!" =>
                ((jobs, mod, relocs) -> GPUCompiler.legalize_and_link!(jobs[1], mod, relocs),
                 (Jobs, LLVM.Module, Relocations)),
            "load_runtime" => (jobs -> GPUCompiler.load_runtime(jobs[1]), (Jobs,)),
            "lower_relocations!" =>
                ((jobs, mod, relocs) -> GPUCompiler.lower_relocations!(jobs[1], mod, relocs),
                 (Jobs, LLVM.Module, Relocations)),
        ]
        for (name, (f, types)) in functions
            precompile(f, types) && isvalid_code((f, types)) || error("$name does not compile")
        end

        struct Target <: AbstractCompilerTarget end
        struct Params <: AbstractCompilerParams end
        const Job = CompilerJob{Target,Params}
        Base.Experimental.@MethodTable(method_table)
        for (hook, def) in [
                :llvm_targetinfo => :(GPUCompiler.llvm_targetinfo(::Target) = nothing),
                :runtime_module => :(GPUCompiler.runtime_module(::Job) = Main),
                :method_tables =>
                    quote
                        GPUCompiler.method_tables(::CompilerConfig{Target,Params}) =
                            (method_table,)
                        GPUCompiler.method_tables(::Job) = (method_table,)
                    end,
                :kernel_state_type => :(GPUCompiler.kernel_state_type(::Job) = Int),
                :uses_exception_sites => :(GPUCompiler.uses_exception_sites(::Job) = true),
                :relocation_lowering => :(GPUCompiler.relocation_lowering(::Job) = :patch),
                :relocation_namespace => :(GPUCompiler.relocation_namespace(::Job) = ""),
                :link_libraries! =>
                    :(GPUCompiler.link_libraries!(::Job, ::LLVM.Module) = nothing),
                :finish_linked_module! =>
                    :(GPUCompiler.finish_linked_module!(::Job, ::LLVM.Module) = nothing),
                :legalize_device_ir! =>
                    :(GPUCompiler.legalize_device_ir!(::Job, ::LLVM.Module) = nothing)]
            eval(def)
            invalidated = [name for (name, f) in functions if !isvalid_code(f)]
            isempty(invalidated) || error("$hook invalidated ", join(invalidated, ", "))
        end
        """
    cmd = `$(Base.julia_cmd()) --code-coverage=none --startup-file=no
           --project=$(Base.active_project()) -e $script`
    @test success(pipeline(cmd; stdout, stderr))
end

@testset "compiled library functions are inferred" begin
    types = (CompilerJob, GPUCompiler.DeviceLibraryMethod)
    @test only(Base.return_types(GPUCompiler.compile_library_function, types)) ===
          Tuple{LLVM.Module, GPUCompiler.Relocations}
end
