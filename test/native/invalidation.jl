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

@testset "extending Base functions does not invalidate the compiler" begin
    # Packages extend `show(::IO, ::Type)`, which should not invalidate the compiler just
    # because it prints types in, e.g., error messages. That happens when those types are not
    # known, so compile functions that use containers of values. The same goes for other
    # functions that packages extend, like `startswith` (Tables.jl), `!=` and `>`
    # (ReverseDiff.jl), `convert` to tuples (which errors are), `merge` (DataStructures.jl),
    # `sizeof` of types (FortranFiles.jl), or `NamedTuple` (Tables.jl).
    script = raw"""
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
            "backtrace" =>
                (call -> GPUCompiler.backtrace(call), (LLVM.CallInst,)),
            "check_world" =>
                (jobs -> GPUCompiler.check_world(jobs[1]), (Vector{CompilerJob},)),
            "normalize_julia_symbol_names!" =>
                (mod -> GPUCompiler.normalize_julia_symbol_names!(mod), (LLVM.Module,)),
            "widen_bfloat16_operation!" =>
                ((builder, insts) ->
                    GPUCompiler.widen_bfloat16_operation!(builder, insts[1]),
                 (LLVM.IRBuilder, Vector{LLVM.Instruction})),
        ]
        # tested separately, as Julia's compiler, which this calls, depends on the other
        # functions that are extended below
        merge_functions = [
            "irgen" => ((jobs,) -> GPUCompiler.irgen(jobs[1]), (Vector{CompilerJob},)),
            "compile_unhooked" =>
                ((output, jobs) -> GPUCompiler.compile_unhooked(output, jobs[1]),
                 (Symbol, Vector{CompilerJob})),
        ]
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
        for (name, (f, types)) in [functions; merge_functions]
            precompile(f, types) && isvalid_code((f, types)) || error("$name does not compile")
        end

        struct FakeMap end
        Base.merge(::FakeMap, others...) = FakeMap()
        invalidated_after_merge = [
            "$name (after merge)" for (name, f) in merge_functions if !isvalid_code(f)
        ]

        struct Foo end
        Base.show(io::IO, ::Type{Foo}) = print(io, "Foo")
        Base.startswith(::Foo, ::AbstractString) = false
        Base.:(!=)(::Foo, ::Integer) = true
        Base.:(>)(::Foo, ::Integer) = false
        Base.convert(::Type{T}, ::Foo) where {T<:Tuple} = error()
        Base.sizeof(::Type{Foo}) = 8
        Base.NamedTuple(::Foo) = (;)
        struct Index <: Integer end
        (::Type{T})(::Index) where {T<:Union{Signed,Unsigned}} = T(1)
        struct FakeDict{K,V} <: AbstractDict{K,V} end
        Base.iterate(::Base.KeySet{<:Any, <:FakeDict}, state=1) = nothing

        invalidated = [name for (name, f) in functions if !isvalid_code(f)]
        append!(invalidated, invalidated_after_merge)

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
    # The compiler should call every function that back-ends can extend through the `Dynamic`
    # module, so extend all of those here. The back-end also has its own interpreter.
    script = raw"""
        using GPUCompiler, LLVM
        const CC = GPUCompiler.CC

        functions = [
            "compile_unhooked" =>
                ((output, jobs) -> GPUCompiler.compile_unhooked(output, jobs[1]),
                 (Symbol, Vector{CompilerJob})),
            "emit_llvm" =>
                (jobs -> GPUCompiler.emit_llvm(jobs[1]), (Vector{CompilerJob},)),
            "irgen" =>
                (jobs -> GPUCompiler.irgen(jobs[1]), (Vector{CompilerJob},)),
            "precompile" =>
                (jobs -> precompile(jobs[1]), (Vector{CompilerJob},)),
        ]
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
        for (name, f) in functions
            precompile(f...) && isvalid_code(f) || error("$name does not compile")
        end

        struct Target <: AbstractCompilerTarget end
        struct Params <: AbstractCompilerParams end
        struct Interpreter <: CC.AbstractInterpreter end
        struct View <: CC.MethodTableView end
        const Config = CompilerConfig{Target,Params}
        const Job = CompilerJob{Target,Params}

        module Extensions
            using GPUCompiler, LLVM
            using ..Main: Target, Params, Interpreter, View, Config, Job, CC
            const G = GPUCompiler

            G.source_code(::Target) = "text"
            G.llvm_triple(::Target) = "test"
            G.llvm_machine(::Target) = nothing
            G.llvm_library(::Target) = LLVM.julia_library
            G.llvm_datalayout(::Target) = nothing
            G.llvm_targetinfo(::Target) = nothing
            G.llvm_syncscope(::Target, name::String) = name
            G.have_fma(::Target, ::Type) = true
            G.dwarf_version(::Target) = Int32(4)
            G.nest_target(target::Target, ::AbstractCompilerTarget) = target

            G.nest_params(params::Params, ::AbstractCompilerParams) = params
            G.compiler_world(::Job) = nothing
            G.runtime_module(::Job) = Main
            G.runtime_cstring_type(::Job) = Ptr{Cchar}
            G.device_libraries(::Job) = ()
            G.uses_julia_runtime(::Job) = true
            G.isintrinsic(::Job, ::String) = true
            G.is_opaque_constant(::Job, value) = true
            G.valid_function_pointer(::Job, ::Ptr{Cvoid}) = true
            G.can_throw(::Job) = true
            G.can_safepoint(::Job) = true
            G.can_vectorize(::Job) = true
            G.optimization_options(::Job) = (;)
            G.uses_exception_sites(::Job) = true
            G.kernel_state_type(::Job) = Int
            G.pass_by_value(::Job) = true
            G.pass_by_ref(::Job) = true
            G.param_spill_address_space(::Job) = 0
            G.julia_reference_addrspace(::Job) = 0
            G.metal_global_constant_addrspace(::CompilerJob{MetalCompilerTarget,Params},
                                              ::LLVM.GlobalVariable) = 0
            G.llvm_debug_info(::Job) = LLVM.DebugEmissionKind.NoDebug
            G.relocation_lowering(::Job) = :table
            G.relocation_namespace(::Job) = "test"
            G.relocation_table_pointer(::Job, ::LLVM.IRBuilder, ::LLVM.Function) = nothing

            G.method_table(::Union{Config,Job}) = G.GLOBAL_METHOD_TABLE
            G.method_tables(::Union{Config,Job}) = (G.GLOBAL_METHOD_TABLE,)
            G.method_table_view(::Job) = View()
            G.inference_params(::Job) = CC.InferenceParams()
            G.optimization_params(::Job) = CC.OptimizationParams()
            G.julia_ir_passes(::Job) = ()
            G.get_interpreter(::Job) = Interpreter()
            G.cache_owner(::Job) = :test

            G.prepare_job!(::Job) = nothing
            G.finish_module!(::Job, ::LLVM.Module, entry::LLVM.Function) = entry
            G.link_libraries!(::Job, ::LLVM.Module) = nothing
            G.prepare_device_ir!(::Job, ::LLVM.Module) = nothing
            G.finish_linked_module!(::Job, ::LLVM.Module) = nothing
            G.legalize_device_ir!(::Job, ::LLVM.Module) = nothing
            G.optimize_module!(::Job, ::LLVM.Module) = nothing
            G.finish_ir!(::Job, ::LLVM.Module, entry::LLVM.Function) = entry
            G.validate_ir(::Job, ::LLVM.Module) = G.IRError[]

            G.drive_inference!(::Interpreter, ::Core.MethodInstance) = nothing
            G.method_table_view_world(::View) = UInt(0)
            CC.InferenceParams(::Interpreter) = CC.InferenceParams()
            CC.OptimizationParams(::Interpreter) = CC.OptimizationParams()
            Base.hash(::Target, h::UInt) = hash(:test, h)
            Base.hash(::Params, h::UInt) = hash(:test, h)
        end
        for name in setdiff(names(GPUCompiler.Dynamic; all=true),
                            [:Dynamic, :eval, :include,
                             # these are not extended themselves
                             :typeinf_type, :job_code_instance, :get_codeinfos])
            startswith(string(name), "#") && continue
            isdefined(GPUCompiler, name) && getfield(GPUCompiler, name) isa Function || continue
            any(m -> m.module === Extensions, methods(getfield(GPUCompiler, name))) ||
                error("this test does not extend $name")
        end

        invalidated = [name for (name, f) in functions if !isvalid_code(f)]
        isempty(invalidated) || println(stderr, "invalidated: ", join(invalidated, ", "))
        exit(isempty(invalidated) ? 0 : 1)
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
