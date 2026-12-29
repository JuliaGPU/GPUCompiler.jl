# LLVM IR generation

function irgen(@nospecialize(job::CompilerJob))
    mod, compiled, gv_to_value = @tracepoint "emission" compile_method_instance(job)
    relocations = collect_julia_value_relocations!(job, mod, gv_to_value)
    if job.config.entry_abi === :specfunc
        entry_fn = compiled[job.source].specfunc
    else
        entry_fn = compiled[job.source].func
    end
    @assert entry_fn !== nothing
    entry = mod.functions[entry_fn]

    # clean up incompatibilities
    @tracepoint "clean-up" begin
        for llvmf in mod.functions
            if Base.isdebugbuild()
                # only occurs in debug builds
                delete!(llvmf.function_attributes, :sspstrong)
            end

            delete!(llvmf.function_attributes, "probe-stack")

            if Sys.iswindows()
                llvmf.personality = nothing
            end

            # remove the non-specialized jfptr functions
            # TODO: Do we need to remove these?
            if job.config.entry_abi === :specfunc
                if startswith(llvmf.name, "jfptr_")
                    erase!(llvmf)
                end
            end
        end

        # remove the exception-handling personality function
        if Sys.iswindows() && haskey(mod.functions, "__julia_personality")
            llvmf = mod.functions["__julia_personality"]
            @compiler_assert isempty(llvmf.uses) job
            erase!(llvmf)
        end
    end

    # sanitize defined globals (external declaration names are part of their ABI)
    for val in collect(mod.globals)
        isdeclaration(val) && continue
        new_name = safe_name(val.name)
        if val.name != new_name
            val.name = new_name
        end
    end

    # sanitize defined functions (Julia doesn't when using the external codegen policy)
    #
    # `safe_name` is not injective, e.g. `julia_+_0` and `julia_-_0` both become
    # `julia___0`, and since Julia 1.14 function names carry counters that are local to
    # the module (JuliaLang/julia#60031), so such collisions are common. LLVM would unique
    # the second name with a `.N` suffix, which isn't safe, so pick a `_N` suffix instead.
    # Record the name each function gets, so that `compiled` keeps pointing at the right
    # functions, with names that `safe_name` leaves unchanged.
    renamed = Dict{String, String}()
    for val in collect(mod.functions)
        isdeclaration(val) && continue
        old_name = val.name
        base_name = safe_name(old_name)
        old_name == base_name && continue
        new_name = base_name
        i = 0
        while true
            val.name = new_name
            val.name == new_name && break
            i += 1
            new_name = "$(base_name)_$i"
        end
        renamed[old_name] = new_name
    end
    if !isempty(renamed)
        for (mi, entry) in compiled
            # `func` and `specfunc` are `nothing` for a function that wasn't emitted
            entry = entry::NamedTuple
            compiled[mi] = (; entry..., func = get(renamed, entry.func, entry.func),
                              specfunc = get(renamed, entry.specfunc, entry.specfunc))
        end
    end

    # identify requests for deferred code generation, before linking or inlining anything
    # (external calls first: they reject the names of markers the compiler interprets)
    lower_external_calls!(mod, compiled)
    lower_deferred_requests!(mod, compiled)

    # rename and process the entry point
    if job.config.name !== nothing
        entry.name = safe_name(job.config.name)
    elseif job.config.kernel
        entry.name = mangle_sig(job.source.specTypes)
    end
    compiled_entry = compiled[job.source]::NamedTuple
    if job.config.entry_abi === :specfunc
        func = compiled_entry.func
        specfunc = entry.name
    else
        func = entry.name
        specfunc = compiled_entry.specfunc
    end

    compiled[job.source] = (; compiled_entry..., func, specfunc)

    # minimal required optimization
    @tracepoint "rewrite" begin
        if job.config.kernel && Dynamic.pass_by_value(job)
            # pass all bitstypes by value; by default Julia passes aggregates by reference
            # (this improves performance, and is mandated by certain back-ends like SPIR-V).
            args = classify_arguments(job, entry.function_type)
            for arg in args
                if arg.cc == BITS_REF
                    llvm_typ = convert(LLVMType, arg.typ)
                    if Dynamic.pass_by_ref(job)
                        attr = TypeAttribute(:byref, llvm_typ)
                    else
                        attr = TypeAttribute(:byval, llvm_typ)
                    end
                    push!(entry.parameter_attributes[arg.idx], attr)
                end
            end
        end

        # back-end-provided runtime stubs (`Runtime.compile(:sym, ...)`) carry
        # a *weak* `gpu_<name>` body so CPU-AOT pipelines (juliac, sysimage,
        # PrecompileTools) can satisfy CPU symbol resolution. On the GPU path
        # we want the back-end's strong definition from the runtime library to
        # take over, but `InternalizePass` below would convert the weak body
        # to `internal` and `link!(...; only_needed=true)` would then refuse
        # to import the strong override (`Linker::linkIfNeeded` requires the
        # destination to be a true declaration, not merely weak). Erase the
        # stub bodies so each becomes a plain external declaration; the
        # runtime library's strong def is then linked in normally.
        for method in values(Runtime.methods)
            method.def isa Symbol || continue
            f = get(mod.functions, method.llvm_name, nothing)
            f === nothing && continue
            isdeclaration(f) && continue
            empty!(f)
            f.linkage = LLVM.Linkage.External
        end

        # internalize all functions and, but keep exported global variables.
        entry.linkage = LLVM.Linkage.External
        preserved_gvs = String[entry.name]
        for gvar in mod.globals
            push!(preserved_gvs, gvar.name)
        end
        @dispose pb=PassBuilder() begin
            add!(pb, InternalizePass(; preserved_gvs))
            add!(pb, AlwaysInlinerPass())
            with_llvm_machine(job.config.target) do tm
                run!(pb, mod, tm)
            end
        end

        Dynamic.can_throw(job) || lower_throw!(job, mod)
        erase_exception_info!(mod)

        # resolve the `julia.gpu.debug_level` intrinsic (see `kernel_debug_level_value`) to
        # the job's configured level, so device code can branch on it as a compile-time
        # constant that is part of the cache key (unlike reading the `-g` global directly).
        lower_debug_level!(job, mod)

        # materialize `GPUCompiler.alloca` intrinsics as real entry-block allocas, before the
        # optimizer runs so the slots can be promoted (see `lower_alloca!`).
        lower_alloca!(job, mod)

        # Julia 1.15 emits the narrowed guard itself (JuliaLang/julia#65218)
        @static if VERSION < v"1.15.0-DEV.1007"
            narrow_srem_guards!(mod)
        end
    end

    return mod, compiled, relocations
end


## exception handling

# the exception names reported for the run-time functions that codegen calls to throw;
# others are reported as a generic exception
const throw_function_names = Dict(
    "jl_error"                      => "error",
    "jl_argument_error"             => "argument error",
    "jl_atomic_error"               => "atomic error",
    "jl_type_error"                 => "type error",
    "jl_type_error_global"          => "type error",
    "jl_undefined_var_error"        => "undefined variable error",
    "jl_has_no_field_error"         => "field error",
    "jl_bounds_error_int"           => "bounds error",
    "jl_bounds_error_ints"          => "bounds error",
    "jl_bounds_error_tuple_int"     => "bounds error",
    "jl_bounds_error_unboxed_int"   => "bounds error",
)

# codegen declares the run-time functions it calls to throw as `noreturn`. identify them by
# that rather than by name, which a Julia function (e.g. `handle_jl_error`) can share.
function is_throw_function(f::LLVM.Function)
    isdeclaration(f) || return false
    fn = f.name
    startswith(fn, "jl_") || startswith(fn, "ijl_") || return false
    return haskey(f.function_attributes, :noreturn)
end

# this pass lowers `jl_throw` and friends to GPU-compatible exceptions, reporting the kind of
# exception and faking debug information (lacking a stack unwinder). the thrown values are not
# used: throws in Julia code already throw `nothing` (see `drop_throw_arguments!`), and what
# remains of the arguments of codegen's own throws (e.g. `jl_type_error`) is left to DCE.
function lower_throw!(@nospecialize(job::CompilerJob), mod::LLVM.Module)
    changed = false
    @tracepoint "lower throw" begin

    # Julia's codegen replaces an `llvmcall` of an intrinsic it doesn't know (e.g. one
    # removed from LLVM) by a run-time `jl_error`. report those at compile time instead.
    errors = IRError[]

    for f in mod.functions
        is_throw_function(f) || continue
        name = get(throw_function_names, chopprefix(f.name, "i"), "exception")

        for use in collect(f.uses)
            call = use.user::LLVM.CallInst
            if is_unknown_intrinsic_error(call)
                push!(errors, (UNKNOWN_INTRINSIC, backtrace(call), nothing))
            end

            # replace the throw with a PTX-compatible exception
            site_name, reason = something(thrown_exception_info(call), (name, ""))
            @dispose builder=IRBuilder() begin
                position!(builder, LLVM.before(call))
                emit_exception!(job, builder, site_name, call; reason)
            end

            # remove the call
            erase!(call)

            changed = true
        end

        @compiler_assert isempty(f.uses) job
    end

    end
    isempty(errors) || throw(InvalidIRError(job, errors))
    return changed
end

# report an exception in a GPU-compatible manner
#
# the exact behavior depends on the debug level. in all cases, a `trap` is emitted. on debug
# level 1, the exception name is printed, and on debug level 2 the individual stack frames (as
# recovered from the LLVM debug information) are printed as well. back-ends that
# `uses_exception_sites` only get the id of the throw site (see exception_sites.jl), which
# also identifies the `reason`.
#
# the `trap` here is *not* the final lowering of the exception: some targets cannot tolerate a
# hardware trap (on Apple M1 compute a `trap` wedges the whole GPU, JuliaGPU/Metal.jl#433; and
# SPIR-V/PoCL have no abort), so those backends strip it post-optimization in
# `lower_unreachable_control_flow!` and let the lane exit via a clean `ret`. the trap must
# nonetheless survive through `optimize!`: it is `noreturn`, and that is what stops InstCombine's
# `removeInstructionsBeforeUnreachable` (which erases instructions preceding an `unreachable`
# while `!mayThrow() && willReturn()`) from deleting the `signal_exception` call below and
# folding away the guarding bounds-check branch. so the trap is the optimizer-correctness guard;
# do not move its removal earlier than post-`optimize!`.
function emit_exception!(@nospecialize(job::CompilerJob), builder, name, inst;
                         reason::String="")
    bb = builder.insert_block
    fun = bb.parent
    mod = fun.parent

    if Dynamic.uses_exception_sites(job)
        emit_exception_site!(job, builder, String(name), reason, inst)
        emit_trap!(job, builder, mod, inst)
        return
    end

    # report the exception
    if job.config.debug_level >= 1
        name = globalstring_ptr!(builder, name, "exception")
        if job.config.debug_level == 1
            call!(builder, Runtime.get(:report_exception), LLVM.Value[name]; job)
        else
            call!(builder, Runtime.get(:report_exception_name), LLVM.Value[name]; job)
        end
    end

    # report each frame
    if job.config.debug_level >= 2
        rt = Runtime.get(:report_exception_frame)
        ft = runtime_function_type(job, rt)
        bt = backtrace(inst)
        for (i,frame) in enumerate(bt)
            idx = ConstantInt(ft.parameters[1], i)
            func = globalstring_ptr!(builder, String(frame.func), "di_func")
            file = globalstring_ptr!(builder, String(frame.file), "di_file")
            line = ConstantInt(ft.parameters[4], frame.line)
            call!(builder, rt, LLVM.Value[idx, func, file, line]; job)
        end
    end

    # signal the exception to the host (backend-specific: writes a `KernelState` mailbox).
    # the host reads this mailbox after synchronizing.
    call!(builder, Runtime.get(:signal_exception))

    emit_trap!(job, builder, mod, inst)
end

function emit_trap!(@nospecialize(job::CompilerJob), builder, mod, inst)
    trap = LLVM.Function(mod, Intrinsic("llvm.trap"))
    call!(builder, trap.function_type, trap)
end


## unreachable control flow handling

# check if a function contains unreachable control flow
# (`unreachable` terminator or `trap` call)
function has_unreachable_control_flow(f::LLVM.Function)
    for bb in f.blocks, inst in bb.instructions
        if isa(inst, LLVM.UnreachableInst)
            return true
        end
        if isa(inst, LLVM.CallInst)
            callee = inst.called_function
            if callee !== nothing && LLVM.isintrinsic(callee, Intrinsic("llvm.trap"))
                return true
            end
        end
    end
    return false
end

# force-inline every function with unreachable control flow into kernels, so that
# `lower_unreachable_control_flow!` can rewrite it into a `ret` soundly.
#
# this is a fixpoint iteration based on `has_unreachable_control_flow`: each round marks the
# functions that currently contain unreachable control flow and inlines them, which exposes it
# in their callers, until it has all been hoisted up into the kernels. this naturally handles
# the `kernel → A → B` case where only `B` traps: `A` is marked once `B` is inlined into it,
# without us having to reason about call-graph paths.
function inline_unreachable_control_flow!(@nospecialize(job::CompilerJob), mod::LLVM.Module)
    changed = false
    kernel_fns = kernels(mod)

    @tracepoint "inline unreachable control flow" begin
    while true
        marked = false
        for f in mod.functions
            isdeclaration(f) && continue
            # never inline a kernel, and don't bother marking a function with no call sites
            # (the inliner can't inline it anyway).
            (f in kernel_fns || isempty(f.uses)) && continue
            attrs = f.function_attributes
            haskey(attrs, :alwaysinline) && continue
            has_unreachable_control_flow(f) || continue

            delete!(attrs, :noinline)
            push!(attrs, EnumAttribute(:alwaysinline))
            marked = true
        end
        marked || break

        @dispose pb=PassBuilder() begin
            add!(pb, AlwaysInlinerPass())
            with_llvm_machine(job.config.target) do tm
                run!(pb, mod, tm)
            end
        end
        changed = true
    end
    end

    return changed
end

# demote `unordered` LLVM atomic loads and stores to plain ones
#
# Julia marks accesses to heap references `unordered`, so that a read racing with the GC or
# with another thread's write cannot observe a torn pointer. There is no device GC, and
# aligned accesses don't tear, so the ordering carries no meaning here. Not every back-end can
# express it, though: SPIR-V's OpAtomicLoad/OpAtomicStore only take scalar integer or
# floating-point operands, so the Khronos translator turns an atomic access of a pointer into
# an invalid pointer-typed atomic, and Metal only has atomics on device and threadgroup memory,
# while these accesses are often of objects passed by reference (e.g. an immutable struct
# with a `DataType` field, or with a reference to a mutable object). Rejecting allocations of
# objects with references (see `check_allocation!`) does not remove them, as they don't
# involve an allocation. Other orderings are left alone, because they are user atomics (e.g.
# UnsafeAtomics' `load`/`store!`) that the back-end must see.
function demote_unordered_atomics!(mod::LLVM.Module)
    changed = false
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        (inst isa LLVM.LoadInst || inst isa LLVM.StoreInst) || continue
        isatomic(inst) && inst.ordering == LLVM.AtomicOrdering.Unordered || continue
        inst.ordering = LLVM.AtomicOrdering.NotAtomic
        changed = true
    end
    return changed
end

# lower `trap` to a clean return to get rid of `unreachable` and `noreturn`
#
# this is for compatibility with back-ends that don't support (SPIR-V) or have
# problems with `trap` (Metal on Apple M1 and M2). note that the rewrite is not
# entirely correct: barriers may deadlock if a participating lane has exited.
# however, it's generally not possible to do better without hardware support.
function lower_unreachable_control_flow!(@nospecialize(job::CompilerJob), mod::LLVM.Module)
    changed = false
    @tracepoint "lower unreachable control flow" begin

    # the rewrite below only makes sense in a kernel: a function whose `ret` exits to the host rather
    # than to a caller. kernels are the only thing we emit, and their top-level `ret` is what we rely
    # on here; everything else is a callee that the inlining below folds into its kernel(s).

    # hoist every throwing function up into its kernel(s) first, so that each `unreachable` we
    # rewrite below belongs to a kernel whose `ret` is a genuine exit (see the comment above).
    changed |= inline_unreachable_control_flow!(job, mod)

    # this inlining duplicated throw sites, and is the last change to the code that reports
    # exceptions, so give them their ids. merging them needs to happen before the traps that
    # end them are removed.
    if Dynamic.uses_exception_sites(job)
        changed |= finalize_exception_sites!(job, mod)
        changed |= merge_exception_sites!(job, mod)
    end

    # defensively drop any dead leftovers before the back-end sees them. `AlwaysInlinerPass` already
    # erases the throwing helpers it fully inlines (they are `internal`, hence discardable), so in
    # practice this is a no-op; it is here only to catch dead remnants of partial inlining, since the
    # regular `cleanup` DCE ran before `finish_ir!` and won't see anything produced above.
    @dispose pb=PassBuilder() begin
        add!(pb, GlobalDCEPass())
        with_llvm_machine(job.config.target) do tm
            run!(pb, mod, tm)
        end
    end

    # lower the unreachable control flow, but *only* in the kernels: there, turning an `unreachable`
    # into a `ret` is a genuine exit. we deliberately do not touch any other function: one that still
    # contains `unreachable`/`trap` after the inlining above is one we couldn't hoist into a kernel
    # (recursive or address-taken throwing code), and rewriting its `unreachable` into a `ret` would
    # silently resume execution in the caller instead of exiting. we leave it as-is — keeping its
    # `trap`/`unreachable`, which the back-end may reject, but that honestly surfaces an unsupported
    # construct instead of quietly miscompiling it — and warn.
    kernel_fns = kernels(mod)
    for f in mod.functions
        isdeclaration(f) && continue
        if f in kernel_fns
            changed |= lower_unreachable_control_flow!(f)
        elseif has_unreachable_control_flow(f) && !isempty(f.uses)
            @safe_warn "Cannot lower unreachable control flow in '$(f.name)': it has callers but could not be inlined into a kernel (it is likely recursive or address-taken). Leaving its trap/unreachable in place; this may not be supported by the back-end."
        end
    end

    # scrub every `noreturn` attribute (functions *and* call sites), module-wide. after the rewrite
    # above the entry points no longer trap or run off into `unreachable`, but `noreturn` is a
    # cached fact that outlives the instructions it was derived from — and a stale `noreturn` lets
    # a trusting back-end (Metal's AIR optimizer, the SPIR-V translator) re-derive an
    # `unreachable`/`OpUnreachable`/trap right after the call and undo our work. we do this here,
    # not per-function, to also reach functions the rewrite skipped: `noreturn` declarations the
    # kernel calls, and genuinely-`noreturn` functions (e.g. infinite loops) we left out-of-line.
    # dropping it is always safe — it only relaxes an optimization hint; the back-end may re-infer
    # it on a function that really never returns, but with no trap to reconstruct that is harmless.
    for f in mod.functions
        delete!(f.function_attributes, :noreturn)
        for bb in f.blocks, inst in bb.instructions
            isa(inst, LLVM.CallInst) && delete!(inst.function_attributes, :noreturn)
        end
    end

    # erase the now-unused `llvm.trap` declaration. guarded by `isempty(uses(...))` so we only
    # ever drop it when the calls above are gone (other backends create their own `llvm.trap`
    # and never invoke this pass, so theirs is untouched).
    trap = get(mod.functions, "llvm.trap", nothing)
    if trap !== nothing
        if isempty(trap.uses)
            erase!(trap)
            changed = true
        end
    end

    end
    return changed
end

function lower_unreachable_control_flow!(f::LLVM.Function)
    changed = false

    # Pass 1: strip every `llvm.trap` call, regardless of shape.
    for bb in f.blocks, inst in collect(bb.instructions)
        if isa(inst, LLVM.CallInst)
            callee = inst.called_function
            if callee !== nothing && LLVM.isintrinsic(callee, Intrinsic("llvm.trap"))
                erase!(inst)
                changed = true
            end
        end
    end

    # Pass 2: lower every `unreachable` terminator to a branch to a return
    # block. this also covers `unreachable` not preceded by a trap.
    unreachables = Instruction[]
    exit_blocks = BasicBlock[]
    for bb in f.blocks, inst in bb.instructions
        if isa(inst, LLVM.UnreachableInst)
            push!(unreachables, inst)
        end
        if isa(inst, LLVM.RetInst)
            push!(exit_blocks, bb)
        end
    end
    isempty(unreachables) && return changed

    @dispose builder=IRBuilder() begin
        local return_block
        if isempty(exit_blocks)
            # the function has no normal return (e.g. a kernel whose only path is a `throw`).
            # synthesize a return block so we can turn the `unreachable` into a clean return.
            return_block = BasicBlock(f, "ret")
            position!(builder, LLVM.at_end(return_block))
            rt = f.function_type.return_type
            if rt == LLVM.VoidType()
                ret!(builder)
            else
                ret!(builder, UndefValue(rt))
            end
        else
            # if we have multiple exit blocks, take the last one, which is hopefully the least
            # divergent (assuming divergent control flow is the root of the problem here).
            exit_block = last(exit_blocks)
            ret = exit_block.terminator

            # create a return block with only the return instruction, so that we only have to
            # care about any values returned, and not about any other SSA value in the block.
            if first(exit_block.instructions) == ret
                # we can reuse the exit block if it only contains the return
                return_block = exit_block
            else
                # split the exit block right before the ret
                return_block = BasicBlock(f, "ret")
                move!(return_block, LLVM.after(exit_block))

                # emit a branch
                position!(builder, LLVM.before(ret))
                br!(builder, return_block)

                # move the return
                move!(ret, LLVM.at_end(return_block))
            end

            # when returning a value, add a phi node to the return block, so that we can later
            # add incoming undef values when branching from `unreachable` blocks
            if !isempty(ret.operands)
                position!(builder, LLVM.before(ret))
                # XXX: support aggregate returns?
                val = only(ret.operands)
                phi = phi!(builder, val.value_type)
                for pred in return_block.predecessors
                    push!(phi.incoming, (val, pred))
                end
                ret.operands[1] = phi
            end
        end

        # replace the unreachable with a branch to the return block
        for unreachable in unreachables
            bb = unreachable.parent

            position!(builder, LLVM.before(unreachable))
            br!(builder, return_block)
            erase!(unreachable)

            # patch up any phi nodes in the return block
            for inst in return_block.instructions
                if isa(inst, LLVM.PHIInst)
                    undef = UndefValue(inst.value_type)
                    vals = inst.incoming
                    push!(vals, (undef, bb))
                end
            end
        end
    end

    return true
end


## kernel promotion

@enum ArgumentCC begin
    BITS_VALUE      # bitstype, passed as value
    BITS_REF        # bitstype, passed as pointer
    MUT_REF         # jl_value_t*, or the anonymous equivalent
    GHOST           # not passed
    KERNEL_STATE    # the kernel state argument
end

# Compare an LLVM type converted from a Julia type against one read off a kernel signature,
# ignoring pointer address spaces. Post-optimization the two legitimately disagree there:
# `RemoveJuliaAddrspacesPass` strips Julia's tracked/derived address spaces during
# optimization, and a back-end may then move parameters into a target address space (Metal's
# device space, say), while `convert(LLVMType, T; allow_boxed=true)` keeps reporting
# `addrspace(10)`. Everything else about the shape still has to match.
function same_type_modulo_addrspaces(@nospecialize(a::LLVMType), @nospecialize(b::LLVMType))
    a == b && return true
    (a isa LLVM.PointerType && b isa LLVM.PointerType) || return false
    supports_typed_pointers(context()) || return true
    return same_type_modulo_addrspaces(a.element_type, b.element_type)
end

# Determine the calling convention of a the arguments of a Julia function, given the
# LLVM function type as generated by the Julia code generator. Returns an vector with one
# element for each Julia-level argument, containing a tuple with the following fields:
# - `cc`: the calling convention of the argument
# - `typ`: the Julia type of the argument
# - `name`: the name of the argument
# - `idx`: the index of the argument in the LLVM function type, or `nothing` if the argument
#          is not passed at the LLVM level.
const ArgumentInfo = @NamedTuple{cc::ArgumentCC, typ::Any, name::Symbol,
                                 idx::Union{Nothing,Int}}
function classify_arguments(@nospecialize(job::CompilerJob), codegen_ft::LLVM.FunctionType;
                            post_optimization::Bool=false)
    source_sig = job.source.specTypes::DataType
    source_types = collect(Any, source_sig.parameters)

    source_argnames = Base.method_argnames(job.source.def)
    while length(source_argnames) < length(source_types)
        # this is probably due to a trailing vararg; repeat its name
        push!(source_argnames, source_argnames[end])
    end

    codegen_types = codegen_ft.parameters

    args = ArgumentInfo[]
    state = post_optimization ? Dynamic.kernel_state_type(job) : Nothing
    if state !== Nothing
        push!(args, (cc=KERNEL_STATE, typ=state, name=:kernel_state, idx=1))
        codegen_i = 2
    else
        codegen_i = 1
    end
    for (source_typ, source_name) in zip(source_types, source_argnames)
        if isghosttype(source_typ) || Core.Compiler.isconstType(source_typ)
            push!(args, (cc=GHOST, typ=source_typ, name=source_name, idx=nothing))
            continue
        end

        codegen_typ = codegen_types[codegen_i]

        if codegen_typ isa LLVM.PointerType
            llvm_source_typ = convert(LLVMType, source_typ; allow_boxed=true)
            # pointers are used for multiple kinds of arguments
            # - literal pointer values
            if source_typ <: Ptr || source_typ <: Core.LLVMPtr
                @assert llvm_source_typ == codegen_typ
                push!(args, (cc=BITS_VALUE, typ=source_typ, name=source_name, idx=codegen_i))
            # - boxed values
            #   XXX: use `deserves_retbox` instead?
            elseif llvm_source_typ isa LLVM.PointerType
                # a boxed argument is `addrspace(10)`-tracked when Julia emits it, but lands
                # in whatever address space the back-end picked once optimization has run
                @assert llvm_source_typ == codegen_typ ||
                        (post_optimization &&
                         same_type_modulo_addrspaces(llvm_source_typ, codegen_typ))
                push!(args, (cc=MUT_REF, typ=source_typ, name=source_name, idx=codegen_i))
            # - references to aggregates
            else
                @assert llvm_source_typ != codegen_typ
                push!(args, (cc=BITS_REF, typ=source_typ, name=source_name, idx=codegen_i))
            end
        else
            push!(args, (cc=BITS_VALUE, typ=source_typ, name=source_name, idx=codegen_i))
        end

        codegen_i += 1
    end

    return args
end

function is_immutable_datatype(T::Type)
    isa(T,DataType) && !Base.ismutabletype(T)
end

function is_concrete_immutable(T::Type)
    is_immutable_datatype(T) && T.layout !== C_NULL
end

function is_pointerfree(T::Type)
    if !is_immutable_datatype(T)
        return false
    end
    return Base.datatype_pointerfree(T)
end

# mirrors `deserves_stack` in Julia's codegen. `allocatedinline` is the same check as its
# `jl_datatype_isinlinealloc`, which also boxes immutables with GC pointers whose field
# descriptors need 32 bits.
function deserves_stack(@nospecialize(T))
    if !is_concrete_immutable(T)
        return false
    end
    return allocatedinline(T)
end

deserves_argbox(T) = !deserves_stack(T)
deserves_retbox(T) = deserves_argbox(T)
function deserves_sret(T, llvmT)
    @assert isa(T,DataType)
    Core.sizeof(T) > sizeof(Ptr{Cvoid}) && !isa(llvmT, LLVM.FloatingPointType) && !isa(llvmT, LLVM.VectorType)
end


# byval lowering
#
# some back-ends don't support byval, or support it badly, so lower it eagerly ourselves
# https://reviews.llvm.org/D79744
function lower_byval(@nospecialize(job::CompilerJob), mod::LLVM.Module, f::LLVM.Function)
    ft = f.function_type
    @tracepoint "lower byval" begin

    # find the byval parameters
    byval = BitVector(undef, length(ft.parameters))
    types = Vector{LLVMType}(undef, length(ft.parameters))
    for i in 1:length(byval)
        attr = get(f.parameter_attributes[i], :byval, nothing)
        byval[i] = attr !== nothing
        byval[i] && (types[i] = attr.value)
    end

    # fixup metadata
    #
    # Julia tags loads from by-pointer arguments with const-region metadata (`!tbaa jtbaa_const`,
    # `!invariant.load`, and the `jnoalias_const`/`jnoalias_stack` `!alias.scope`/`!noalias`
    # package). Materializing the byval as a caller stack slot below makes that metadata false, so
    # we strip it (JuliaLang/julia#44285).
    #
    # We cannot defer this to Julia the way the inliner does. `CleanupIR` runs back in `optimize!`,
    # while this is still a real by-pointer const argument whose metadata is true; the
    # materialization that breaks it happens here, after the last Julia pass, so nothing downstream
    # repairs it. `CleanupIR` also never touches `!alias.scope`/`!noalias`. The inliner copes with
    # that because it clones alias scopes per instance, but `clone_into!` below copies the metadata
    # verbatim, so we strip the whole package ourselves.
    for (i, param) in enumerate(f.parameters)
        byval[i] && strip_julia_const_region_metadata_from_derived_uses!(param)
    end

    # generate the new function type & definition
    new_types = LLVM.LLVMType[]
    for (i, param) in enumerate(ft.parameters)
        if byval[i]
            llvm_typ = convert(LLVMType, types[i])
            push!(new_types, llvm_typ)
        else
            push!(new_types, param)
        end
    end
    new_ft = LLVM.FunctionType(ft.return_type, new_types)
    new_f = LLVM.Function(mod, "", new_ft)
    new_f.linkage = f.linkage
    for (arg, new_arg) in zip(f.parameters, new_f.parameters)
        new_arg.name = arg.name
    end

    # emit IR performing the "conversions"
    new_args = LLVM.Value[]
    @dispose builder=IRBuilder() begin
        entry = BasicBlock(new_f, "conversion")
        position!(builder, LLVM.at_end(entry))

        # perform argument conversions
        for (i, param) in enumerate(ft.parameters)
            if byval[i]
                # copy the argument value to a stack slot, and reference it.
                llvm_typ = convert(LLVMType, types[i])
                ptr = alloca!(builder, llvm_typ)
                if param.addrspace != 0
                    ptr = addrspacecast!(builder, ptr, param)
                end
                store!(builder, new_f.parameters[i], ptr)
                push!(new_args, ptr)
            else
                push!(new_args, new_f.parameters[i])
                append!(new_f.parameter_attributes[i], f.parameter_attributes[i])
            end
        end

        # map the arguments
        value_map = Dict{LLVM.Value, LLVM.Value}(
            param => new_args[i] for (i,param) in enumerate(f.parameters)
        )

        value_map[f] = new_f
        clone_into!(new_f, f; value_map,
                    changes=LLVM.CloneFunctionChangeType.GlobalChanges)

        # fall through
        br!(builder, new_f.blocks[2])
    end

    # remove the old function
    # NOTE: if we ever have legitimate uses of the old function, create a shim instead
    @assert isempty(f.uses)
    replace_metadata_uses!(f, new_f)
    take_name!(new_f, f)
    erase!(f)

    return new_f

    end
end

const JuliaConstRegionMetadataKinds =
    (MD_invariant_load, MD_tbaa, MD_tbaa_struct, MD_alias_scope, MD_noalias)

function strip_julia_const_region_metadata!(inst::LLVM.Instruction)
    changed = false
    md = inst.metadata
    for kind in JuliaConstRegionMetadataKinds
        if haskey(md, kind)
            delete!(md, kind)
            changed = true
        end
    end
    return changed
end

function is_pointer_derivation_inst(v)
    return v isa LLVM.BitCastInst ||
           v isa LLVM.GetElementPtrInst ||
           v isa LLVM.AddrSpaceCastInst ||
           # a pointer that may be derived from the root
           ((v isa LLVM.PHIInst || v isa LLVM.SelectInst) &&
            LLVM.value_type(v) isa LLVM.PointerType)
end

function strip_julia_const_region_metadata_from_derived_uses!(root)
    changed = false
    seen = Base.IdSet{LLVM.Value}()  # `IdSet` is not visible unqualified on Julia 1.10
    worklist = Vector{LLVM.Instruction}(collect(root.users))
    while !isempty(worklist)
        inst = popfirst!(worklist)
        inst in seen && continue
        push!(seen, inst)

        changed |= strip_julia_const_region_metadata!(inst)

        is_pointer_derivation_inst(inst) || continue
        append!(worklist, collect(inst.users))
    end
    return changed
end


# reading arguments in place
#
# `lower_byval` copies every aggregate argument of a kernel to the stack, which is what the
# optimizer handles best. it removes those copies, except where the kernel indexes the
# argument dynamically or passes it to a function that isn't inlined. there, every thread
# keeps a copy of the whole argument in local memory (JuliaGPU/CUDA.jl#215). after
# optimization, pass the arguments whose remaining copies the kernel only reads `byval`
# again, and read those copies from the argument, which back-ends serve from parameter
# space. kernels without such copies are left alone.
#
# `calls` determines whether a copy can be passed to functions that only read it, which
# needs the back-end to pass them a generic pointer to the parameter.
function read_byval_in_place!(@nospecialize(job::CompilerJob), mod::LLVM.Module,
                              f::LLVM.Function; calls::Bool)
    # (kernels launched from device code have their address taken)
    isempty(LLVM.uses(f)) || return f
    dl = LLVM.datalayout(mod)
    first_arg = Dynamic.kernel_state_type(job) === Nothing ? 1 : 2
    params = [i for (i, param) in enumerate(f.parameters)
              if i >= first_arg && !isempty(read_only_copies(dl, param, calls))]
    isempty(params) && return f

    @tracepoint "read byval in place" begin

    # pass the arguments by value again, loading the value they were in the body from it
    ft = f.function_type
    new_types = Union{Nothing,LLVMType}[
        i in params ? (supports_typed_pointers(context()) ?
                       LLVM.PointerType(ft.parameters[i]) : LLVM.PointerType()) : nothing
        for i in 1:length(ft.parameters)]
    new_f = clone_with_converted_args!(mod, f, new_types,
        (builder, param, i) -> load!(builder, ft.parameters[i], param))
    for i in params
        T = ft.parameters[i]
        attrs = new_f.parameter_attributes[i]
        push!(attrs, TypeAttribute(:byval, T))
        # (the parameter layout of the kernel doesn't change)
        push!(attrs, EnumAttribute(:align, LLVM.abi_alignment(dl, T)))
        push!(attrs, EnumAttribute(:readonly))
        push!(attrs, LLVM.version() >= v"21" ? EnumAttribute(:captures, 0) :
                                               EnumAttribute(:nocapture))
    end
    # the kernel now reads memory through its arguments
    for attr in collect(new_f.function_attributes)
        Symbol(LLVM.kind(attr)) in (:memory, :readnone, :readonly, :writeonly, :argmemonly,
                                     :inaccessiblememonly) &&
            delete!(new_f.function_attributes, attr)
    end
    replace_function!(f, new_f)

    # read the copies, and the rest of the value, from the parameter
    @dispose builder=IRBuilder() begin
        # make the cloned entry block the entry block again, so that the stack slots in it
        # stay static, reconstructing the values there
        conversion, entry = LLVM.blocks(new_f)[1:2]
        position!(builder, LLVM.before(first(LLVM.instructions(entry))))
        for i in params
            old = only(LLVM.uses(new_f.parameters[i])).user
            new = load!(builder, ft.parameters[i], new_f.parameters[i])
            replace_uses!(old, new)
            erase!(old)
        end
        erase!(LLVM.terminator(conversion))
        erase!(conversion)

        for i in params
            ptr = new_f.parameters[i]
            value = only(LLVM.uses(ptr)).user::LLVM.LoadInst
            for (slot, offset, writes) in read_only_copies(dl, value, calls)
                foreach(erase_with_operands!, writes)
                position!(builder, LLVM.before(slot))
                addr = byte_offset!(builder, ptr, offset, LLVM.value_type(slot))
                replace_uses!(slot, addr)
                erase!(slot)
            end
            for use in collect(LLVM.uses(value))
                inst = use.user
                inst isa LLVM.ExtractValueInst || continue
                T, offset = aggregate_offset(dl, LLVM.value_type(value), LLVM.indices(inst))
                position!(builder, LLVM.before(inst))
                field = load!(builder, T, byte_offset!(builder, ptr, offset,
                                                       LLVM.PointerType(T)))
                LLVM.alignment!(field, min(LLVM.abi_alignment(dl, T),
                                           gcd(LLVM.abi_alignment(dl, ft.parameters[i]), offset)))
                replace_uses!(inst, field)
                erase!(inst)
            end
            # (stores of the whole value to other slots read it from the parameter)
            isempty(LLVM.uses(value)) && erase!(value)
        end
    end

    return new_f

    end
end

# erase `inst`, and the casts and element extractions only it used
function erase_with_operands!(inst::LLVM.Instruction)
    operands = collect(LLVM.operands(inst))
    erase!(inst)
    for op in operands
        (op isa LLVM.ExtractValueInst || op isa LLVM.GetElementPtrInst ||
         op isa LLVM.BitCastInst) && isempty(LLVM.uses(op)) && erase_with_operands!(op)
    end
end

# `ptr` plus `offset` bytes, as a pointer of type `T` (when pointers are typed)
function byte_offset!(builder::IRBuilder, ptr::LLVM.Value, offset::Int, T::LLVMType)
    typed = supports_typed_pointers(context())
    if offset != 0
        T_int8 = LLVM.Int8Type()
        typed && (ptr = bitcast!(builder, ptr, LLVM.PointerType(T_int8)))
        ptr = inbounds_gep!(builder, T_int8, ptr, [ConstantInt(offset)])
    end
    typed && LLVM.value_type(ptr) != T && (ptr = bitcast!(builder, ptr, T))
    return ptr
end

# the type and byte offset of the element at `indices` in an aggregate of type `T`
function aggregate_offset(dl::LLVM.DataLayout, T::LLVMType, indices)
    offset = 0
    for i in indices
        if T isa LLVM.StructType
            offset += LLVM.offsetof(dl, T, i+1)
            T = LLVM.elements(T)[i+1]
        else
            T = LLVM.element_type(T)
            offset += i * LLVM.abi_size(dl, T)
        end
    end
    return T, offset
end

# whether `gep` indexes into a vector, whose elements the in-process LLVM can lay out
# differently than the back-end
function indexes_vector(gep::LLVM.GetElementPtrInst)
    T = LLVM.source_element_type(gep)
    for index in LLVM.indices(gep)[2:end]
        T isa LLVM.VectorType && return true
        T = T isa LLVM.StructType ? LLVM.elements(T)[convert(Int, index)+1] :
                                    LLVM.element_type(T)
    end
    return false
end

# the byte offset in `value` of `v`, if `v` is `value` or an element of it
function value_offset(dl::LLVM.DataLayout, v::LLVM.Value, value::LLVM.Value)
    v == value && return 0
    v isa LLVM.ExtractValueInst || return nothing
    aggregate = LLVM.operands(v)[1]
    base = value_offset(dl, aggregate, value)
    base === nothing && return nothing
    return base + aggregate_offset(dl, LLVM.value_type(aggregate), LLVM.indices(v))[2]
end

# the stack slots that hold a copy of (part of) the aggregate `value`, which is only read,
# as tuples of the slot, the offset of the copy in `value`, and the instructions that write
# the slot. returns none if `value` is used in other ways than by stores and by reading its
# elements, as reading it from memory could then be a pessimization.
function read_only_copies(dl::LLVM.DataLayout, value::LLVM.Value, calls::Bool)
    T = LLVM.value_type(value)
    T isa LLVM.StructType || T isa LLVM.ArrayType || return []
    size = LLVM.abi_size(dl, T)
    align = LLVM.abi_alignment(dl, T)

    # the slots (elements of) the value are stored to
    slots = Set{LLVM.AllocaInst}()
    worklist = LLVM.Value[value]
    while !isempty(worklist)
        v = pop!(worklist)
        for use in LLVM.uses(v)
            inst = use.user
            if inst isa LLVM.ExtractValueInst
                push!(worklist, inst)
            elseif inst isa LLVM.StoreInst && use.operand_index == 1
                slot = stack_slot(inst)
                slot === nothing && v == value && return []
                slot === nothing || push!(slots, slot)
            elseif v == value
                return []
            end
        end
    end

    copies = []
    isempty(slots) && return copies
    entry = LLVM.parent(first(slots))
    index = Dict(inst => i for (i, inst) in enumerate(LLVM.instructions(entry)))
    for slot in slots
        copy = read_only_copy(dl, slot, value, calls, index)
        copy === nothing && continue
        offset, writes = copy
        # the copy lies within the argument, and is as aligned there as the slot
        slot_size = LLVM.abi_size(dl, LLVM.allocated_type(slot))
        0 <= offset && offset + slot_size <= size || continue
        gcd(align, offset) % LLVM.alignment(slot) == 0 || continue
        push!(copies, (slot, offset, writes))
    end
    return copies
end

# the stack slot in the entry block that a store writes to, looking through GEPs and casts
function stack_slot(store::LLVM.StoreInst)
    ptr = LLVM.operands(store)[2]
    while ptr isa LLVM.GetElementPtrInst || ptr isa LLVM.BitCastInst
        ptr = LLVM.operands(ptr)[1]
    end
    ptr isa LLVM.AllocaInst || return nothing
    LLVM.addrspace(LLVM.value_type(ptr)) == 0 || return nothing
    count = LLVM.operands(ptr)[1]
    count isa ConstantInt && convert(Int, count) == 1 || return nothing
    LLVM.parent(ptr) == first(LLVM.blocks(LLVM.parent(LLVM.parent(ptr)))) || return nothing
    return ptr
end

# if the stack slot `slot` holds a copy of (part of) `value`, written in the entry block
# before it's read, and is only read otherwise, return the offset of the copy in `value` and
# the instructions that write the slot. `index` gives the position of the instructions in
# the entry block.
function read_only_copy(dl::LLVM.DataLayout, slot::LLVM.AllocaInst, value::LLVM.Value,
                        calls::Bool, index::Dict)
    entry = LLVM.parent(slot)
    offset = nothing
    writes = LLVM.Instruction[]
    written = Tuple{Int,Int}[]  # the byte ranges stored to
    reads = LLVM.Instruction[]

    # pointers derived from the slot, with their offset into it when constant
    worklist = Tuple{LLVM.Value,Union{Int,Nothing}}[(slot, 0)]
    while !isempty(worklist)
        ptr, ptr_offset = pop!(worklist)
        for use in LLVM.uses(ptr)
            inst = use.user
            if inst isa LLVM.GetElementPtrInst
                LLVM.value_type(inst) isa LLVM.PointerType && !indexes_vector(inst) ||
                    return nothing
                inner = ptr_offset === nothing ? nothing : LLVM.constant_offset(Int, inst, dl)
                push!(worklist, (inst, inner === nothing ? nothing : ptr_offset + inner))
            elseif inst isa LLVM.BitCastInst
                push!(worklist, (inst, ptr_offset))
            elseif inst isa LLVM.LoadInst
                (inst.volatile || isatomic(inst)) && return nothing
                LLVM.alignment(inst) <= LLVM.alignment(slot) || return nothing
                push!(reads, inst)
            elseif inst isa LLVM.StoreInst
                # a write, which has to store an element of the value, in the entry block
                use.operand_index == 2 && ptr_offset !== nothing || return nothing
                (inst.volatile || isatomic(inst)) && return nothing
                LLVM.parent(inst) == entry || return nothing
                source = value_offset(dl, LLVM.operands(inst)[1], value)
                source === nothing && return nothing
                # (stores of integers that don't fill their bytes extend them)
                T = LLVM.value_type(LLVM.operands(inst)[1])
                T isa LLVM.IntegerType && LLVM.width(T) % 8 != 0 && return nothing
                something(offset, source - ptr_offset) == source - ptr_offset || return nothing
                offset = source - ptr_offset
                push!(writes, inst)
                push!(written, (ptr_offset, LLVM.storage_size(dl, LLVM.value_type(LLVM.operands(inst)[1]))))
            elseif inst isa LLVM.CallInst
                callee = LLVM.called_operand(inst)
                # (only as an argument: operand bundles could capture it)
                use.operand_index <= length(LLVM.arguments(inst)) || return nothing
                if callee isa LLVM.Function && startswith(LLVM.name(callee), "llvm.lifetime.")
                    push!(writes, inst)
                elseif is_memcpy_source(use)
                    exceeds_alignment(inst.argument_attributes[2],
                                      Int(LLVM.alignment(slot))) && return nothing
                    push!(reads, inst)
                elseif calls && !(callee isa LLVM.Function && LLVM.isintrinsic(callee)) &&
                       LLVM.does_not_capture(inst, use.operand_index) &&
                       LLVM.only_reads_memory(inst, use.operand_index) &&
                       !exceeds_alignment(inst.argument_attributes[use.operand_index],
                                          Int(LLVM.alignment(slot))) &&
                       !(callee isa LLVM.Function &&
                         exceeds_alignment(callee.parameter_attributes[use.operand_index],
                                           Int(LLVM.alignment(slot))))
                    push!(reads, inst)
                else
                    return nothing
                end
            else
                return nothing
            end
        end
    end
    offset === nothing && return nothing

    # the stores have to initialize everything but the padding of the slot, before
    # anything reads it
    sort!(written)
    covered = Tuple{Int,Int}[]
    for (start, len) in written
        if !isempty(covered) && start <= covered[end][2]
            covered[end] = (covered[end][1], max(covered[end][2], start + len))
        else
            push!(covered, (start, start + len))
        end
    end
    for (start, len) in data_ranges(dl, LLVM.allocated_type(slot))
        any(((from, to),) -> from <= start && start + len <= to, covered) || return nothing
    end
    last_write = maximum(write -> write isa LLVM.StoreInst ? index[write] : 0, writes)
    any(read -> get(index, read, typemax(Int)) < last_write, reads) && return nothing

    return offset, writes
end

# the byte ranges of a value of type `T` that aren't padding, as offsets and lengths
function data_ranges(dl::LLVM.DataLayout, T::LLVMType, offset::Int=0)
    if T isa LLVM.StructType
        mapreduce(vcat, enumerate(LLVM.elements(T)); init=Tuple{Int,Int}[]) do (i, U)
            data_ranges(dl, U, offset + LLVM.offsetof(dl, T, i))
        end
    elseif T isa LLVM.ArrayType
        U = LLVM.element_type(T)
        mapreduce(vcat, 0:T.length-1; init=Tuple{Int,Int}[]) do i
            data_ranges(dl, U, offset + i * LLVM.abi_size(dl, U))
        end
    else
        [(offset, LLVM.storage_size(dl, T))]
    end
end


# kernel state arguments
#
# to facilitate passing stateful information to kernels without having to recompile, e.g.,
# the storage location for exception flags, or the location of a I/O buffer, we enable the
# back-end to specify a Julia object that will be passed to the kernel by-value, and to
# every called function by-reference. Access to this object is done using the
# `julia.gpu.state_getter` intrinsic. after optimization, these intrinsics will be lowered
# to refer to the state argument.
#
# note that we deviate from the typical Julia calling convention, by always passing the
# state objects by value instead of by reference, this to ensure that the state object
# is not copied to the stack (because LLVM doesn't see that all uses are read-only).
# in principle, `readonly byval` should be equivalent, but LLVM doesn't realize that.
# also see https://github.com/JuliaGPU/CUDA.jl/pull/1167 and the comments in that PR.
# once LLVM supports this pattern, consider going back to passing the state by reference,
# so that the julia.gpu.state_getter` can be simplified to return an opaque pointer.

# add the functions using `val` (looking through constant expressions) to `additions`,
# unless they are already part of `worklist`
function add_using_functions!(additions, worklist, val)
    for use in val.uses
        user = use.user
        if user isa Instruction
            f = user.parent.parent
            in(f, worklist) || push!(additions, f)
        elseif user isa ConstantExpr
            add_using_functions!(additions, worklist, user)
        else
            error("Don't know how to check uses of $user. Please file an issue.")
        end
    end
end

# add a state argument to every function in the module, starting from the kernel entry point
struct AddKernelState
    job::CompilerJob
end
function (self::AddKernelState)(mod::LLVM.Module)
    # check if we even need a kernel state argument
    self.job.config.kernel || return false
    state = Dynamic.kernel_state_type(self.job)
    if state === Nothing
        return false
    end
    T_state = convert(LLVMType, state)

    # intrinsic returning an opaque pointer to the kernel state.
    # this is both for extern uses, and to make this transformation a two-step process.
    state_intr = kernel_state_intr(mod, T_state)
    state_intr_ft = LLVM.FunctionType(T_state)

    # determine which functions need a kernel state argument
    #
    # previously, we add the argument to every function and relied on unused arg elim to
    # clean-up the IR. however, some libraries do Funny Stuff, e.g., libdevice bitcasting
    # function pointers. such IR is hard to rewrite, so instead be more conservative.
    worklist = Set{LLVM.Function}([state_intr, kernels(mod)...])
    worklist_length = 0
    while worklist_length != length(worklist)
        # iteratively discover functions that use the intrinsic or any function calling it
        worklist_length = length(worklist)
        additions = LLVM.Function[]
        for f in worklist
            add_using_functions!(additions, worklist, f)
        end
        for f in additions
            push!(worklist, f)
        end
    end
    delete!(worklist, state_intr)

    # add a state argument
    # Clones are appended in processing order, so don't iterate the pointer-hashed worklist.
    ordered_worklist = [f for f in mod.functions if f in worklist]
    workmap = Dict{LLVM.Function, LLVM.Function}()
    for f in ordered_worklist
        fn = f.name
        ft = f.function_type
        f.name = fn * ".stateless"

        # create a new function
        new_param_types = pushfirst!(collect(LLVMType, ft.parameters), T_state)
        new_ft = LLVM.FunctionType(ft.return_type, new_param_types)
        new_f = LLVM.Function(mod, fn, new_ft)
        new_f.parameters[1].name = "state"
        new_f.linkage = f.linkage
        for (arg, new_arg) in zip(f.parameters, new_f.parameters[2:end])
            new_arg.name = arg.name
        end

        workmap[f] = new_f
    end

    # clone and rewrite the function bodies, replacing uses of the old stateless function
    # with the newly created definition that includes the state argument.
    #
    # most uses are rewritten by LLVM by putting the functions in the value map.
    # a separate value materializer is used to recreate constant expressions.
    #
    # note that this only _replaces_ the uses of these functions, we'll still need to
    # _correct_ the uses (i.e. actually add the state argument) afterwards.
    function materializer(val)
        if val isa ConstantExpr
            if val.opcode == LLVM.Opcode.BitCast
                target = val.operands[1]
                if target isa LLVM.Function && haskey(workmap, target)
                    # the function is being bitcasted to a different function type.
                    # we need to mutate that function type to include the state argument,
                    # or we'd be invoking the original function in an invalid way.
                    #
                    # XXX: ptrtoint/inttoptr pairs can also lose the state argument...
                    #      is all this even sound?
                    typ = val.value_type::LLVM.PointerType
                    ft = typ.element_type::LLVM.FunctionType
                    new_params = pushfirst!(collect(LLVMType, ft.parameters), T_state)
                    new_ft = LLVM.FunctionType(ft.return_type, new_params)
                    return const_bitcast(workmap[target], LLVM.PointerType(new_ft, typ.addrspace))
                end
            elseif val.opcode == LLVM.Opcode.PtrToInt
                target = val.operands[1]
                if target isa LLVM.Function && haskey(workmap, target)
                    return const_ptrtoint(workmap[target], val.value_type)
                end
            end
        end
        return nothing # do not claim responsibility
    end
    for f in ordered_worklist
        new_f = workmap[f]
        # use a value mapper for rewriting function arguments
        value_map = Dict{LLVM.Value, LLVM.Value}()
        for (param, new_param) in zip(f.parameters, new_f.parameters[2:end])
            new_param.name = param.name
            value_map[param] = new_param
        end

        # rewrite references to the old function
        merge!(value_map, workmap)

        clone_into!(new_f, f; value_map, materializer,
                    changes=LLVM.CloneFunctionChangeType.GlobalChanges)

        # remove the function IR so that we won't have any uses left after this pass.
        empty!(f)
    end

    # ensure the old (stateless) functions don't have uses anymore, and remove them
    for f in keys(workmap)
        remove_dead_constant_users!(f)
        @assert isempty(f.uses)
        replace_metadata_uses!(f, workmap[f])
        erase!(f)
    end

    # update uses of the new functions, modifying call sites to include the kernel state
    for f in values(workmap)
        ft = f.function_type
        rewrite_state_uses!(f, ft, state_intr, state_intr_ft)
    end

    return true
end
AddKernelStatePass(job) = ModulePass("AddKernelStatePass", AddKernelState(job))

# modify the call sites of `f` (of type `ft`) to pass the kernel state
function rewrite_state_uses!(f, ft, state_intr, state_intr_ft)
    @dispose builder=IRBuilder() begin
        for use in collect(f.uses)
            val = use.user
            if val isa LLVM.CallBase && val.called_operand == f
                # NOTE: we don't rewrite calls using Julia's jlcall calling convention,
                #       as those have a fixed argument list, passing actual arguments
                #       in an array of objects. that doesn't matter, for now, since
                #       GPU back-ends don't support such calls anyhow. but if we ever
                #       want to support kernel state passing on more capable back-ends,
                #       we'll need to update the argument array instead.
                if val.callconv == 37 || val.callconv == 38
                    # TODO: update for LLVM 15 when JuliaLang/julia#45088 is merged.
                    continue
                end

                # forward the state argument
                position!(builder, LLVM.before(val))
                state_arg = call!(builder, state_intr_ft, state_intr, Value[], "state")::LLVM.CallInst
                new_val = if val isa LLVM.CallInst
                    call!(builder, ft, f, Value[state_arg; val.arguments],
                          val.operand_bundles)
                else
                    # TODO: invoke and callbr
                    error("Rewrite of $(nameof(typeof(val)))-based calls is not implemented: $val")
                end
                new_val.callconv = val.callconv
                copy_call_attributes!(new_val, val)

                replace_uses!(val, new_val)
                @assert isempty(val.uses)
                erase!(val)
            elseif val isa LLVM.CallBase
                # the function is being passed as an argument. to avoid having to
                # rewrite the target function, instead case the rewritten function to
                # the old stateless type.
                # XXX: we won't have to do this with opaque pointers.
                position!(builder, LLVM.before(val))
                target_ft = val.called_type
                new_args = Value[]
                for (param_typ, arg) in zip(target_ft.parameters, val.arguments)
                    push!(new_args, arg.value_type != param_typ ?
                                    const_bitcast(arg, param_typ) : arg)
                end
                new_val = call!(builder, val.called_type, val.called_operand, new_args,
                                val.operand_bundles)
                new_val.callconv = val.callconv

                replace_uses!(val, new_val)
                @assert isempty(val.uses)
                erase!(val)
            elseif val isa LLVM.StoreInst
                # the function is being stored, which again we'll permit like before.
            elseif val isa ConstantExpr
                rewrite_state_uses!(val, ft, state_intr, state_intr_ft)
            else
                error("Cannot rewrite $(nameof(typeof(val))) use of function: $val")
            end
        end
    end
end

# keep the attributes that keep the report of a throw site out of line until it is
# finalized (see `emit_exception_site!`). others may refer to arguments by index, which the
# rewrites above shift.
function copy_call_attributes!(new_call::LLVM.CallInst, call::LLVM.CallInst)
    for kind in (:noinline, :nomerge)
        haskey(call.function_attributes, kind) &&
            push!(new_call.function_attributes, EnumAttribute(String(kind)))
    end
end

# lower calls to the state getter intrinsic. this is a two-step process, so that the state
# argument can be added before optimization, and that optimization can introduce new uses
# before the intrinsic getting lowered late during optimization.
struct LowerKernelState
    job::CompilerJob
end
function (self::LowerKernelState)(fun::LLVM.Function)
    mod = fun.parent
    changed = false

    # check if we even need a kernel state argument
    state = Dynamic.kernel_state_type(self.job)
    if state === Nothing
        return false
    end

    # fixup all uses of the state getter to use the newly introduced function state argument
    state_intr = get(mod.functions, "julia.gpu.state_getter", nothing)
    if state_intr !== nothing
        state_arg = nothing # only look-up when needed

        @dispose builder=IRBuilder() begin
            for use in collect(state_intr.uses)
                inst = use.user
                @assert inst isa LLVM.CallInst
                bb = inst.parent
                bb.parent == fun || continue

                position!(builder, LLVM.before(inst))
                bb = inst.parent
                f = bb.parent

                if state_arg === nothing
                    # find the kernel state argument. this should be the first argument of
                    # the function, but only when this function needs the state!
                    params = fun.parameters
                    if isempty(params)
                        # `add_kernel_state!` should have given every function that uses the
                        # state intrinsic a state argument. if it didn't, fail with a clear
                        # message (naming the offending function) instead of an opaque
                        # `BoundsError`, so the bug is diagnosable from the error alone.
                        error("""kernel state lowering: function `$(fun.name)` uses the \
                                 kernel state intrinsic but was not given a state argument. \
                                 This is a GPUCompiler bug; please file an issue.""")
                    end
                    state_arg = params[1]
                    T_state = convert(LLVMType, state)
                    @assert state_arg.value_type == T_state
                end

                replace_uses!(inst, state_arg)

                @assert isempty(inst.uses)
                erase!(inst)

                changed = true
            end
        end
    end

    return changed
end
LowerKernelStatePass(job) = FunctionPass("LowerKernelStatePass", LowerKernelState(job); required=true)

struct CleanupKernelState
    job::CompilerJob
end
function (self::CleanupKernelState)(mod::LLVM.Module)
    changed = false

    # remove the getter intrinsic
    intr = get(mod.functions, "julia.gpu.state_getter", nothing)
    if intr !== nothing
        if isempty(intr.uses)
            # if we're not emitting a kernel, we can't resolve the intrinsic to an argument.
            erase!(intr)
            changed = true
        end
    end

    return changed
end
CleanupKernelStatePass(job) = ModulePass("CleanupKernelStatePass", CleanupKernelState(job))

function kernel_state_intr(mod::LLVM.Module, T_state)
    state_intr = get!(mod.functions, "julia.gpu.state_getter") do
        LLVM.Function(mod, "julia.gpu.state_getter", LLVM.FunctionType(T_state))
    end
    state_intr.memory_effects = MemoryEffects(:none)

    return state_intr
end

"""
    kernel_state_value(state::Type)

An expression that evaluates to the kernel state, for use in a `@generated` function. `state`
is the type that [`kernel_state_type`](@ref) returns.

```julia
@inline @generated kernel_state() = GPUCompiler.kernel_state_value(KernelState)
```
"""
kernel_state_value(state) = generate_llvmcall(state, Tuple{}) do builder
    T_state = convert(LLVMType, state)
    state_intr = kernel_state_intr(current_module(builder), T_state)
    call!(builder, state_intr.function_type, state_intr, Value[], "state")
end
@public kernel_state_value


## debug level

# device code can query the job's configured debug level as a compile-time constant via
# `kernel_debug_level()`, which emits the `julia.gpu.debug_level` intrinsic; `lower_debug_level!`
# (run from `irgen`, with `job` in scope) replaces it with the constant. this keeps
# the level part of the cache key (it lives in `CompilerConfig`), unlike reading the `-g`
# global at parse time (which would bake the wrong level under pkgimage reuse across `-g`).

function debug_level_intr(mod::LLVM.Module)
    intr = get!(mod.functions, "julia.gpu.debug_level") do
        LLVM.Function(mod, "julia.gpu.debug_level", LLVM.FunctionType(LLVM.Int32Type()))
    end
    intr.memory_effects = MemoryEffects(:none)

    return intr
end

# run-time equivalent: emits a call to the debug-level intrinsic, returning the job's
# configured `debug_level` as an `Int32` (lowered to a constant by `lower_debug_level!`).
kernel_debug_level_value() = generate_llvmcall(Int32, Tuple{}) do builder
    intr = debug_level_intr(current_module(builder))
    call!(builder, intr.function_type, intr, Value[], "debug_level")
end

"""
    kernel_debug_level()::Int32

The debug level of the job that is being compiled, as a compile-time constant. This is for the
device code of back-ends, e.g., to only report details of exceptions at higher levels.
"""
@inline @generated kernel_debug_level() = kernel_debug_level_value()
export kernel_debug_level

# replace every `julia.gpu.debug_level` call with the job's configured level
function lower_debug_level!(@nospecialize(job::CompilerJob), mod::LLVM.Module)
    intr = get(mod.functions, "julia.gpu.debug_level", nothing)
    intr === nothing && return false
    level = ConstantInt(LLVM.Int32Type(), job.config.debug_level)
    for use in collect(intr.uses)
        inst = use.user
        @assert inst isa LLVM.CallInst
        replace_uses!(inst, level)
        erase!(inst)
    end
    @assert isempty(intr.uses)
    erase!(intr)

    return true
end


## signed remainder

# `rem(x, y)` on signed integers must return 0 for `typemin(T) % -1`, where LLVM's `srem`
# overflows. Julia's codegen (`emit_checked_srem_int`) therefore skips the `srem` for every
# divisor of -1:
#
#       %m1 = icmp eq iN %y, -1
#       br i1 %m1, label %minus1, label %oksrem
#   minus1:
#       br label %after
#   oksrem:
#       %r = srem iN %x, %y
#       br label %after
#   after:
#       %v = phi iN [ 0, %minus1 ], [ %r, %oksrem ]
#
# Keeping the `srem` conditional can block CSE of identical remainders, hoisting, and pairing
# with an `sdiv` of the same operands. Only `(typemin(T), -1)` overflows, and
# `x % -1 == 0` for every other `x`, so we narrow the guard to that pair. LLVM then drops it
# whenever either operand rules the pair out (e.g. a zero-extended index), leaving a plain
# `srem`. This runs on Julia's unoptimized IR, where the pattern is still intact.
#
# Julia 1.15 emits the narrowed guard itself (JuliaLang/julia#65218), so this pass only runs
# on older versions and can go once those are no longer supported.
function narrow_srem_guards!(mod::LLVM.Module)
    changed = false
    @dispose builder=IRBuilder() begin
        for f in mod.functions, bb in f.blocks
            br = LLVM.terminator(bb)
            br isa LLVM.BrInst && LLVM.isconditional(br) || continue
            cond = LLVM.condition(br)
            cond isa LLVM.ICmpInst && LLVM.predicate(cond) == LLVM.API.LLVMIntEQ || continue
            y, minus1 = LLVM.operands(cond)
            T = LLVM.value_type(y)
            T isa LLVM.IntegerType && minus1 == LLVM.all_ones(T) || continue

            # the remainder block: only the `srem`, falling through to the join block
            succ_m1, succ_rem = LLVM.successors(br)
            insts = collect(LLVM.instructions(succ_rem))
            length(insts) == 2 || continue
            r, jump = insts
            r isa LLVM.Instruction && LLVM.opcode(r) == LLVM.API.LLVMSRem || continue
            LLVM.operands(r)[2] == y || continue
            jump isa LLVM.BrInst && !LLVM.isconditional(jump) || continue
            join = only(LLVM.successors(jump))
            length(LLVM.predecessors(succ_rem)) == 1 || continue

            # the -1 edge reaches the join block directly or through an empty block
            if succ_m1 == join
                m1_pred = bb
            elseif length(collect(LLVM.instructions(succ_m1))) == 1 &&
                   LLVM.terminator(succ_m1) isa LLVM.BrInst &&
                   !LLVM.isconditional(LLVM.terminator(succ_m1)) &&
                   only(LLVM.successors(LLVM.terminator(succ_m1))) == join
                m1_pred = succ_m1
            else
                continue
            end

            # the join block may only distinguish the two paths by the remainder,
            # which is 0 on the -1 edge
            ok = true
            for phi in LLVM.instructions(join)
                phi isa LLVM.PHIInst || break
                v_m1 = v_rem = nothing
                for (val, blk) in LLVM.incoming(phi)
                    blk == m1_pred && (v_m1 = val)
                    blk == succ_rem && (v_rem = val)
                end
                if v_m1 === nothing || v_rem === nothing
                    ok = false
                elseif v_rem == r
                    ok &= v_m1 == LLVM.null(T)
                else
                    ok &= v_m1 == v_rem
                end
            end
            ok || continue

            # like Julia, assume that `x` isn't poison, which would make this branch UB. a
            # `freeze` would rule that out, but hides the range of `x` from LLVM, e.g. that
            # an index isn't negative, so that its divisions stay signed.
            position!(builder, LLVM.before(br))
            x = LLVM.operands(r)[1]
            tmin = ConstantInt(T, big(1) << (LLVM.width(T) - 1))
            overflows = and!(builder, cond, icmp!(builder, LLVM.API.LLVMIntEQ, x, tmin))
            LLVM.condition!(br, overflows)
            changed = true
        end
    end
    return changed
end


## stack allocation

# device code can request a fixed-size, per-workitem stack scratch buffer via
# `alloca(T, Val(N), Val(AS))`, returning an `LLVMPtr{T,AS}` to uninitialized storage for `N`
# elements of `T` in address space `AS`. this emits a call to the `julia.gpu.alloca` intrinsic
# with the size and alignment as constant operands, which `lower_alloca!` (run from `irgen`,
# before the optimizer) materializes as a real entry-block `alloca`.
#
# this exists because emitting an `alloca` directly through `llvmcall` is unsound/ineffective:
# the `Ptr` round-trip through `ptrtoint`/`inttoptr` blocks SROA/mem2reg promotion, the target
# stack address space (e.g. AS 5 on NVPTX/AMDGPU) isn't known at the front-end, and the
# LangRef lifetime of an `alloca` is tied to the (inlined) `llvmcall` wrapper. lowering it
# ourselves lets us place the slot in the kernel entry block, in the datalayout's alloca
# address space, early enough for the optimizer to promote it.

function alloca_intr(mod::LLVM.Module, T_ptr::LLVMType)
    name = "julia.gpu.alloca"
    intr = get!(mod.functions, name) do
        # takes the size in bytes and the alignment as constant operands, and returns a
        # pointer in the requested address space; intentionally *not* readnone/speculatable,
        # as each call must yield a distinct slot and must not be hoisted or CSE'd. a module
        # only ever targets a single address space, so one declaration suffices.
        T_i64 = LLVM.Int64Type()
        LLVM.Function(mod, name, LLVM.FunctionType(T_ptr, [T_i64, T_i64]))
    end
    return intr
end

# run-time equivalent: emits a call to the alloca intrinsic, returning an `LLVMPtr{T,AS}` to
# scratch storage for `N` elements of `T` in address space `AS` (materialized by
# `lower_alloca!`).
function alloca_value(@nospecialize(T), N::Int, AS::Int)
    isbitstype(T) ||
        error("GPUCompiler.alloca only supports `isbits` element types, got $T")
    N >= 0 || throw(ArgumentError("GPUCompiler.alloca count must be non-negative, got $N"))

    bytes = Core.sizeof(T) * N
    align = Base.datatype_alignment(T)

    # a zero-byte allocation has no storage to point at; hand back a null pointer rather than
    # emitting a degenerate 0-element alloca.
    if bytes == 0
        return :(reinterpret(Core.LLVMPtr{$T,$AS}, C_NULL))
    end

    generate_llvmcall(Core.LLVMPtr{T,AS}, Tuple{}) do builder
        # `LLVMPtr{T,AS}` lowers to an (i8/opaque) pointer in address space `AS`; match that
        # as the intrinsic's return type so the `llvmcall` boundary type-checks.
        T_ptr = convert(LLVMType, Core.LLVMPtr{T,AS})
        intr = alloca_intr(current_module(builder), T_ptr)
        args = Value[ConstantInt(LLVM.Int64Type(), bytes),
                     ConstantInt(LLVM.Int64Type(), align)]
        call!(builder, intr.function_type, intr, args, "alloca")
    end
end

# device-facing accessor: an `LLVMPtr{T,AS}` to per-workitem stack scratch for `N` elements of
# `T` in address space `AS`. the storage is uninitialized and only valid within the calling
# kernel. `T` must be `isbits` (an `alloca` of GC-tracked references would be unrooted).
# intended as a building block for higher-level scratch abstractions (e.g. KernelAbstractions'
# `@private`).
@inline @generated alloca(::Type{T}, ::Val{N}, ::Val{AS}) where {T,N,AS} = alloca_value(T, N, AS)

# pick the element type for a `bytes`-sized, `align`-aligned stack slot. rather than a flat
# `[bytes x i8]`, emit aligned integer chunks: SROA takes a hint from the element type and
# will happily shred an i8 array into unaligned scalars (terrible for vectorization), whereas
# an element size equal to the alignment makes it split into aligned pieces instead. the
# element size is capped at 64 bits since not all back-ends support wider integers. mirrors
# Julia's `emit_static_alloca` (src/codegen.cpp).
function alloca_slot_type(bytes::Integer, align::Integer)
    elsize = min(align, 8)
    padded = cld(bytes, elsize) * elsize
    eltyp = LLVM.IntType(elsize * 8)
    # a single element covers the whole slot; don't bother wrapping it in a length-1 array.
    return padded == elsize ? eltyp : LLVM.ArrayType(eltyp, padded ÷ elsize)
end

# replace every `julia.gpu.alloca` call with an entry-block alloca in the containing function
function lower_alloca!(@nospecialize(job::CompilerJob), mod::LLVM.Module)
    intr = get(mod.functions, "julia.gpu.alloca", nothing)
    intr === nothing && return false

    @dispose builder=IRBuilder() begin
        for use in collect(intr.uses)
            call = use.user
            @assert call isa LLVM.CallInst
            bytes, align = convert.(Int, call.arguments[1:2])
            f = call.parent.parent

            # materialize the slot at the top of the entry block so that it is a static
            # alloca (promotable, and allocated once rather than per loop iteration).
            position!(builder, LLVM.at_begin(f.entry))
            slot = alloca!(builder, alloca_slot_type(bytes, align), "alloca"; align)

            # `alloca!` placed the slot in the datalayout's alloca address space; cast it to
            # the intrinsic's return type, i.e. the address space requested by the caller
            # (emitting an addrspacecast when it differs from the alloca address space).
            ptr = pointercast!(builder, slot, call.value_type)

            replace_uses!(call, ptr)
            erase!(call)
        end
    end

    @assert isempty(intr.uses)
    erase!(intr)

    return true
end

# convert kernel state argument from pass-by-value to pass-by-reference
#
# the kernel state argument is always passed by value to avoid codegen issues with byval.
# some back-ends however do not support passing kernel arguments by value, so this pass
# serves to convert that argument (and is conceptually the inverse of `lower_byval`).
function kernel_state_to_reference!(@nospecialize(job::CompilerJob), mod::LLVM.Module,
                                    f::LLVM.Function)
    ft = f.function_type

    # check if we even need a kernel state argument
    state = Dynamic.kernel_state_type(job)
    if state === Nothing
        return f
    end

    T_state = convert(LLVMType, state)

    # find the kernel state parameter (should be the first argument)
    if isempty(ft.parameters) || f.parameters[1].value_type != T_state
        return f
    end

    @tracepoint "kernel state to reference" begin
        # turn the leading kernel-state value parameter into a pointer the body loads from
        new_types = Union{Nothing,LLVM.LLVMType}[
            i == 1 ? LLVM.PointerType(T_state) : nothing for i in 1:length(ft.parameters)]
        new_f = clone_with_converted_args!(mod, f, new_types,
            (builder, param, i) -> load!(builder, T_state, param, "state"))
        new_f.parameters[1].name = "state_ptr"

        # set the attributes for the state pointer parameter
        attrs = new_f.parameter_attributes[1]
        # the pointer itself cannot be captured since we immediately load from it.
        # `nocapture` was replaced by `captures(none)` (an integer-valued IntAttr,
        # value 0 == CaptureInfo::none()) in LLVM 21.
        push!(attrs, LLVM.version() >= v"21" ? EnumAttribute(:captures, 0)
                                             : EnumAttribute(:nocapture))
        # each kernel state is separate
        push!(attrs, EnumAttribute(:noalias))
        # the state is read-only
        push!(attrs, EnumAttribute(:readonly))

        # remove the old function
        replace_function!(f, new_f)

        # minimal optimization
        @dispose pb=PassBuilder() begin
            add!(pb, SimplifyCFGPass())
            with_llvm_machine(job.config.target) do tm
                run!(pb, new_f, tm)
            end
        end

        return new_f
    end
end

function add_input_arguments!(@nospecialize(job::CompilerJob), mod::LLVM.Module,
                              entry::LLVM.Function, kernel_intrinsics::Dict)
    entry_fn = entry.name

    # figure out which intrinsics are used and need to be added as arguments
    used_intrinsics = filter(keys(kernel_intrinsics)) do intr_fn
        haskey(mod.functions, intr_fn)
    end |> collect
    # intrinsics for the same argument share it: aliases, and the same value at different
    # integer widths, which are truncated from the widest one
    inputs = Tuple{String,LLVMType}[]       # argument name and type
    input_index = Dict{String,Int}()        # intrinsic => index into `inputs`
    int_width(T) = (T isa LLVM.VectorType ? T.element_type : T).width
    shape(T) = T isa LLVM.VectorType ? T.length : 0
    for intr_fn in used_intrinsics
        name = kernel_intrinsics[intr_fn].name
        T = convert(LLVMType, kernel_intrinsics[intr_fn].typ)
        i = findfirst(((n, U),) -> n == name && shape(U) == shape(T), inputs)
        if i === nothing
            push!(inputs, (name, T))
            i = length(inputs)
        elseif int_width(T) > int_width(inputs[i][2])
            inputs[i] = (name, T)
        end
        input_index[intr_fn] = i
    end
    nargs = length(inputs)

    # determine which functions need these arguments
    worklist = Set{LLVM.Function}([entry])
    for intr_fn in used_intrinsics
        push!(worklist, mod.functions[intr_fn])
    end
    worklist_length = 0
    while worklist_length != length(worklist)
        # iteratively discover functions that use an intrinsic or any function calling it
        worklist_length = length(worklist)
        additions = Set{LLVM.Function}()
        for f in worklist
            add_using_functions!(additions, worklist, f)
        end
        for f in additions
            push!(worklist, f)
        end
    end
    for intr_fn in used_intrinsics
        delete!(worklist, mod.functions[intr_fn])
    end

    # add the arguments
    # NOTE: we don't need to be fine-grained here, as unused args will be removed during opt
    # Clones are appended in processing order, so don't iterate the pointer-hashed worklist.
    ordered_worklist = [f for f in mod.functions if f in worklist]
    workmap = Dict{LLVM.Function, LLVM.Function}()
    for f in ordered_worklist
        fn = f.name
        ft = f.function_type
        f.name = fn * ".orig"
        # create a new function
        new_param_types = collect(LLVMType, ft.parameters)

        for (_, T) in inputs
            push!(new_param_types, T)
        end
        new_ft = LLVM.FunctionType(ft.return_type, new_param_types)
        new_f = LLVM.Function(mod, fn, new_ft)
        new_f.linkage = f.linkage
        for (arg, new_arg) in zip(f.parameters, new_f.parameters)
            new_arg.name = arg.name
        end
        for ((name, _), new_arg) in zip(inputs, new_f.parameters[end-nargs+1:end])
            new_arg.name = name
        end

        workmap[f] = new_f
    end

    # clone and rewrite the function bodies.
    # we don't need to rewrite much as the arguments are added last.
    for f in ordered_worklist
        new_f = workmap[f]
        # map the arguments
        value_map = Dict{LLVM.Value, LLVM.Value}()
        for (param, new_param) in zip(f.parameters, new_f.parameters)
            new_param.name = param.name
            value_map[param] = new_param
        end

        # calls of `f` to itself keep calling `f`, so that `rewrite_input_uses!` passes the
        # input arguments on like for any other call
        clone_into!(new_f, f; value_map,
                    changes=LLVM.CloneFunctionChangeType.LocalChangesOnly)

        # we can't remove this function yet, as we might still need to rewrite any called,
        # but remove the IR already
        empty!(f)
    end

    # drop unused constants that may be referring to the old functions
    # XXX: can we do this differently?
    for f in worklist
        remove_dead_constant_users!(f)
    end

    # update other uses of the old functions, modifying call sites to pass the arguments
    for (f, new_f) in workmap
        rewrite_input_uses!(f, new_f, nargs)
        remove_dead_constant_users!(f)
        @assert isempty(f.uses)
        replace_metadata_uses!(f, new_f)
        erase!(f)
    end

    # replace uses of the intrinsics with references to the input arguments
    for intr_fn in used_intrinsics
        i = input_index[intr_fn]
        intr = mod.functions[intr_fn]
        for use in collect(intr.uses)
            val = use.user
            callee_f = val.parent.parent
            if val isa LLVM.CallInst || val isa LLVM.InvokeInst || val isa LLVM.CallBrInst
                arg = callee_f.parameters[end-nargs+i]
                if arg.value_type != val.value_type
                    arg = @dispose builder=IRBuilder() begin
                        position!(builder, LLVM.before(val))
                        trunc!(builder, arg, val.value_type)
                    end
                end
                replace_uses!(val, arg)
            else
                error("Cannot rewrite unknown use of function: $val")
            end

            @assert isempty(val.uses)
            erase!(val)
        end
        @assert isempty(intr.uses)
        erase!(intr)
    end

    return mod.functions[entry_fn]
end

# modify the call sites of `f` to call `new_f`, passing on the trailing `nargs` arguments
function rewrite_input_uses!(f, new_f, nargs)
    @dispose builder=IRBuilder() begin
        for use in collect(f.uses)
            val = use.user
            if val isa LLVM.CallInst || val isa LLVM.InvokeInst || val isa LLVM.CallBrInst
                callee_f = val.parent.parent
                # forward the arguments
                position!(builder, LLVM.before(val))
                new_val = if val isa LLVM.CallInst
                    call!(builder, new_f.function_type, new_f,
                          Value[val.arguments; callee_f.parameters[end-nargs+1:end]],
                          val.operand_bundles)
                else
                    # TODO: invoke and callbr
                    error("Rewrite of $(nameof(typeof(val)))-based calls is not implemented: $val")
                end
                new_val.callconv = val.callconv
                copy_call_attributes!(new_val, val)

                replace_uses!(val, new_val)
                @assert isempty(val.uses)
                erase!(val)
            elseif val isa LLVM.ConstantExpr && val.opcode == LLVM.Opcode.BitCast
                # XXX: why isn't this caught by the value materializer above?
                target = val.operands[1]
                @assert target == f
                new_val = LLVM.const_bitcast(new_f, val.value_type)
                rewrite_input_uses!(val, new_val, nargs)
                # we can't simply replace this constant expression, as it may be used
                # as a call, taking arguments (so we need to rewrite it to pass the input
                # arguments). the old constant is dropped by the caller, once it's unused.
            else
                error("Cannot rewrite unknown use of function: $val")
            end
        end
    end
end
