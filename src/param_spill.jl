## passing large kernel arguments through memory

# Back-ends limit how many bytes of parameters a kernel launch can pass: 4 KiB or 32764 bytes
# with CUDA, the device's `maxArgumentsSize` (2048 bytes on current Intel GPUs) with Level
# Zero. Julia kernels take their arguments by value, including large immutable structs. With
# a `kernel_param_budget`, the largest aggregate arguments that don't fit are instead passed
# as a pointer to a copy of the value in global memory, which the back-end uploads before
# launching the kernel.
#
# The kernel reads the copy directly: the parameter becomes a global pointer and its uses are
# rewritten to load through it, so that dynamically indexing into the value doesn't need a
# local copy. That is only done for arguments the kernel reads and doesn't otherwise depend
# on the address of (see `param_spill_obstacle`). Julia's metadata for loads from constant memory
# (`!tbaa` const, `!invariant.load`, alias scopes) is kept, which requires that back-ends
# write the copy before the launch and don't modify or reuse it while the kernel runs.

@public SpilledParam, ParamSpillPlan, ParamBudgetError, param_spill_address_space

"""
    SpilledParam(position, size, align)

An argument that a kernel takes as a pointer to a copy of its value in global memory: the
argument at `position` in `(f, args...)`, whose copy takes `size` bytes and must be aligned
to `align` bytes.
"""
struct SpilledParam
    position::Int
    size::Int
    align::Int
end

"""
    ParamSpillPlan(spilled, declined, param_size)

How a kernel compiled with a `kernel_param_budget` takes its arguments, as returned in
`meta.param_spill`. The arguments in `spilled` (see [`SpilledParam`](@ref)) are passed as a
pointer to a copy of their value in global memory instead of by value. `declined` lists the
positions of the arguments that were considered for that but can't be, because of how the
kernel uses them. `param_size` is the number of bytes counted against the budget, which it
doesn't exceed (or compilation throws a [`ParamBudgetError`](@ref)): the kernel state first,
if the back-end has one, then each parameter at its ABI alignment according to the target's
data layout, with spilled arguments as a pointer. A back-end's launch ABI may take fewer
bytes, e.g. when it caps the alignment of parameters.

Positions are indices in `(f, args...)`, counting arguments that aren't passed (e.g.
singletons).

To launch the kernel, the back-end uploads each spilled argument to global memory and
passes a pointer to it. As kernels treat the copy as constant memory, it has to be written
completely before the kernel starts, may not be modified or reused until the kernel has
finished, and may not be reachable from user code. Take the plan from the result of the
compilation that produced the code, and store it with that code.
"""
struct ParamSpillPlan
    spilled::Vector{SpilledParam}
    declined::Vector{Int}
    param_size::Int
end

Base.:(==)(a::ParamSpillPlan, b::ParamSpillPlan) =
    a.spilled == b.spilled && a.declined == b.declined && a.param_size == b.param_size
Base.hash(plan::ParamSpillPlan, h::UInt) =
    hash(plan.param_size, hash(plan.declined, hash(plan.spilled, h)))

"""
    param_spill_address_space(job)

The address space of the pointers that kernels compiled for `job` take arguments as when
they don't fit their `kernel_param_budget`, or `nothing` if the target doesn't support that.
"""
param_spill_address_space(@nospecialize(job::CompilerJob)) = nothing

# whether uses of a spilled argument that can't be rewritten to use the global pointer, i.e.
# call operands, may receive the pointer cast to `as`, the address space Julia uses there.
# this isn't valid where Julia's address spaces are private memory.
param_spill_generic_casts(@nospecialize(job::CompilerJob), as::Int) = false

# called when a spilled argument is cast for a call operand (see `param_spill_generic_casts`)
param_spill_generic_cast!(@nospecialize(job::CompilerJob), mod::LLVM.Module) = nothing

# the bytes the parameters with the given sizes and alignments take, laid out in order
function param_footprint(slots)
    size = 0
    for (sz, align) in slots
        size = cld(size, align) * align + sz
    end
    return size
end

# why the uses of `param`, a pointer to an argument, keep it from being replaced by a pointer
# to a copy in global memory that is aligned to `align` bytes, or `nothing` if they don't.
# that is the case if the kernel only reads from the argument, and doesn't otherwise use
# its address.
function param_spill_obstacle(@nospecialize(job::CompilerJob), param::LLVM.Argument,
                              align::Int)
    LLVM.only_reads_memory(param) || return "it may be written to"
    LLVM.does_not_capture(param) || return "its address may be captured"
    # pointers derived from the argument, and whether only by `inbounds` GEPs
    worklist = Tuple{LLVM.Value,Bool}[(param, true)]
    while !isempty(worklist)
        val, inbounds = pop!(worklist)
        for use in LLVM.uses(val)
            inst = use.user
            if inst isa LLVM.GetElementPtrInst
                # (as the base pointer: the indices are integers)
                push!(worklist, (inst, inbounds && inst.inbounds))
            elseif inst isa LLVM.BitCastInst
                push!(worklist, (inst, inbounds))
            elseif inst isa LLVM.AddrSpaceCastInst
                # only between the generic address space and Julia's, as the uses get the
                # pointer in the global address space instead
                as = LLVM.addrspace(LLVM.value_type(inst))
                as in julia_addrspaces ||
                    return "its address is cast to address space $as"
                push!(worklist, (inst, inbounds))
            elseif inst isa LLVM.LoadInst
                inst.volatile && return "it is loaded from with a volatile load"
            elseif is_memcpy_source(use)
                continue
            elseif inbounds && is_null_check(inst)
                # a pointer into the argument isn't null, and neither is one into the copy
                continue
            elseif inst isa LLVM.CallInst && use.operand_index <= length(LLVM.arguments(inst))
                callee = LLVM.called_operand(inst)
                name = callee isa LLVM.Function ? "`$(LLVM.name(callee))`" : "a function"
                as = LLVM.addrspace(LLVM.value_type(val))
                param_spill_generic_casts(job, as) || return "it is passed to $name"
                # intrinsics can depend on the memory the pointer points to, e.g. whether
                # it's local, or because they access it volatilely
                callee isa LLVM.Function && LLVM.isintrinsic(callee) &&
                    return "it is passed to $name"
                # the cast pointer still points to the argument, so the call only needs to
                # leave it alone, as Julia promises for pointers to immutable values
                i = use.operand_index
                (LLVM.does_not_capture(inst, i) && LLVM.only_reads_memory(inst, i)) ||
                    return "it is passed to $name, which may write to it or capture it"
                if exceeds_alignment(inst.argument_attributes[i], align) ||
                   (callee isa LLVM.Function &&
                    exceeds_alignment(callee.parameter_attributes[i], align))
                    return "it is passed to $name, which requires a larger alignment"
                end
            else
                # e.g. stores, comparisons, merging pointers with a phi or select, or
                # calling the pointer
                opcode = lowercase(chopprefix(last(split(string(LLVM.opcode(inst)), '.')),
                                              "LLVM"))
                return "its address is used by `$opcode`"
            end
        end
    end
    return nothing
end

# the generic address space, and the ones Julia uses for pointers to its values
const julia_addrspaces = (0, 10, 11, 12, 13)

function exceeds_alignment(attrs, align::Int)
    attr = get(attrs, :align, nothing)
    return attr !== nothing && LLVM.value(attr) > align
end

function is_null_check(inst::LLVM.Instruction)
    inst isa LLVM.ICmpInst || return false
    LLVM.predicate(inst) in (LLVM.IntPredicate.EQ, LLVM.IntPredicate.NE) || return false
    return any(op -> op isa LLVM.PointerNull, LLVM.operands(inst))
end

# whether `use` is the source operand of a non-volatile `memcpy` or `memmove`
function is_memcpy_source(use::LLVM.Use)
    call = use.user
    call isa LLVM.CallInst && use.operand_index == 2 || return false
    callee = LLVM.called_operand(call)
    callee isa LLVM.Function && LLVM.isintrinsic(callee) || return false
    LLVM.name(LLVM.Intrinsic(callee)) in ("llvm.memcpy", "llvm.memmove") || return false
    args = LLVM.arguments(call)
    return args[1] != args[2] && args[4] == ConstantInt(LLVM.Int1Type(), 0) &&
           isempty(LLVM.operand_bundles(call))
end

"""
    ParamBudgetError

The arguments of a kernel don't fit its `kernel_param_budget` (`err.budget` bytes), even
when passing the largest ones that can be through memory as `err.plan` describes. (Arguments
are chosen largest first, which doesn't find every layout that fits when they need padding.)
"""
struct ParamBudgetError <: Exception
    budget::Int
    plan::ParamSpillPlan
    details::String
end

function Base.showerror(io::IO, err::ParamBudgetError)
    print(io, "The arguments of this kernel take $(err.plan.param_size) bytes, which exceeds ",
              "the limit of $(err.budget) bytes")
    isempty(err.plan.spilled) || print(io, ", also when passing some of them through memory")
    print(io, ".\n", err.details)
end

# Pass the largest aggregate arguments of `entry`, a kernel, through memory, until its
# parameters fit `job.config.kernel_param_budget`. Returns the new entry point and the
# `ParamSpillPlan`, or throws a `ParamBudgetError`.
function spill_params!(@nospecialize(job::CompilerJob), mod::LLVM.Module, entry::LLVM.Function)
    budget = job.config.kernel_param_budget::Int
    as = param_spill_address_space(job)
    as === nothing && error("$(typeof(job.config.target)) does not support a kernel_param_budget")
    job.config.entry_abi === :specfunc ||
        error("A kernel_param_budget requires the :specfunc entry ABI")

    dl = LLVM.datalayout(mod)
    ft = entry.function_type
    args = classify_arguments(job, ft)
    T_ptr = LLVM.PointerType(LLVM.Int8Type(), as)
    ptr_slot = (LLVM.abi_size(dl, T_ptr), LLVM.abi_alignment(dl, T_ptr))

    # the parameters as launched: the kernel state (added during optimization), then the
    # arguments, with aggregates passed by value. `lower_byval` and `wrap_byval` turn those
    # into a parameter of (a struct containing) the aggregate type.
    byval_types = Vector{Union{Nothing,LLVMType}}(nothing, length(ft.parameters))
    slots = Tuple{Int,Int}[]
    state = kernel_state_type(job)
    if state !== Nothing
        T_state = convert(LLVMType, state)
        push!(slots, (LLVM.abi_size(dl, T_state), LLVM.abi_alignment(dl, T_state)))
    end
    first_slot = length(slots)
    for (i, param) in enumerate(ft.parameters)
        attr = get(entry.parameter_attributes[i], :byval, nothing)
        typ = attr === nothing ? param : LLVM.value(attr)
        attr === nothing || (byval_types[i] = typ)
        push!(slots, (LLVM.abi_size(dl, typ), LLVM.abi_alignment(dl, typ)))
    end
    sizes = first.(slots)
    param_size = param_footprint(slots)

    # pass the largest aggregates through memory first, until the parameters fit. spilling
    # one doesn't always make them smaller (e.g. when it only moves padding), so only check
    # the total once it does
    spilled = SpilledParam[]
    declined = Int[]
    obstacles = Dict{Int,String}()
    if param_size > budget
        candidates = [pos for (pos, arg) in enumerate(args)
                      if arg.idx !== nothing && byval_types[arg.idx] !== nothing &&
                         sizes[first_slot + arg.idx] > ptr_slot[1]]
        sort!(candidates; by=pos -> sizes[first_slot + args[pos].idx], rev=true)
        for pos in candidates
            param_size <= budget && break
            i = args[pos].idx

            # the copy needs the alignment the kernel assumes the argument to have
            typ = byval_types[i]
            align = LLVM.abi_alignment(dl, typ)
            attr = get(entry.parameter_attributes[i], :align, nothing)
            attr === nothing || (align = max(align, Int(LLVM.value(attr))))

            obstacle = param_spill_obstacle(job, entry.parameters[i], align)
            if obstacle !== nothing
                push!(declined, pos)
                obstacles[pos] = obstacle
                continue
            end
            push!(spilled, SpilledParam(pos, LLVM.abi_size(dl, typ), align))
            slots[first_slot + i] = ptr_slot
            param_size = param_footprint(slots)
        end
        sort!(spilled; by=p -> p.position)
        sort!(declined)
    end
    plan = ParamSpillPlan(spilled, declined, param_size)
    if param_size > budget
        details = IOBuffer()
        println(details, "Parameters (not counting padding):")
        state === Nothing || println(details, "  - kernel state: ", slots[1][1], " bytes")
        for (pos, arg) in enumerate(args)
            arg.idx === nothing && continue
            what = pos == 1 ? "the function" : "argument $(pos - 1)"
            print(details, "  - ", what, " (", arg.typ, "): ", slots[first_slot + arg.idx][1],
                  " bytes")
            if any(p -> p.position == pos, spilled)
                print(details, ", a pointer to its ", sizes[first_slot + arg.idx],
                      " bytes in memory")
            elseif haskey(obstacles, pos)
                print(details, ", which can't be passed through memory, as ", obstacles[pos])
            end
            println(details)
        end
        throw(ParamBudgetError(budget, plan, String(take!(details))))
    end
    isempty(spilled) && return entry, plan

    # rewrite the kernel to take the spilled arguments as global pointers
    spilled_idx = Dict(args[p.position].idx => p for p in spilled)
    new_types = Union{Nothing,LLVMType}[
        !haskey(spilled_idx, i) ? nothing :
        supports_typed_pointers(context()) ? LLVM.PointerType(byval_types[i], as) :
                                             LLVM.PointerType(as)
        for i in 1:length(ft.parameters)]
    new_entry = clone_with_converted_args!(mod, entry, new_types,
        (builder, param, i) -> addrspacecast!(builder, param, ft.parameters[i]))

    # `CloneFunctionInto` only copies the attributes of parameters it maps to a parameter of
    # the new function. the pointer attributes Julia emitted still hold for the copy, as long
    # as it is aligned like the argument (which `SpilledParam` requires).
    for (i, p) in spilled_idx
        attrs = new_entry.parameter_attributes[i]
        for attr in collect(entry.parameter_attributes[i])
            Symbol(LLVM.kind(attr)) in (:byval, :align) && continue
            push!(attrs, attr)
        end
        push!(attrs, EnumAttribute("align", p.align))
    end

    @dispose builder=IRBuilder() begin
        for i in keys(spilled_idx)
            param = new_entry.parameters[i]
            cast = only(LLVM.uses(param)).user
            retarget_uses!(job, builder, cast, param)
            @assert isempty(LLVM.uses(cast))
            # keep the argument's debug location. before LLVM 18, metadata can only refer
            # to a value of the same type, so it is lost there.
            LLVM.version() >= v"18" && replace_metadata_uses!(cast, param)
            erase!(cast)
        end
    end

    replace_function!(entry, new_entry)
    return new_entry, plan
end

# the pointer `new`, in the global address space, with the pointee type of `old` (for typed
# pointers)
function retype_pointer(builder::IRBuilder, new::LLVM.Value, old::LLVM.Value)
    T_old = LLVM.value_type(old)::LLVM.PointerType
    T_new = LLVM.value_type(new)::LLVM.PointerType
    supports_typed_pointers(context()) || return new
    T_old.element_type == T_new.element_type && return new
    return bitcast!(builder, new, LLVM.PointerType(T_old.element_type, T_new.addrspace))
end

# replace the uses of `old`, a pointer derived from a spilled argument, with ones of `new`,
# the same pointer in the global address space. `param_spill_obstacle` determined which uses
# there can be.
function retarget_uses!(@nospecialize(job::CompilerJob), builder::IRBuilder,
                        old::LLVM.Value, new::LLVM.Value)
    for use in collect(LLVM.uses(old))
        inst = use.user
        position!(builder, LLVM.before(inst))
        if inst isa LLVM.GetElementPtrInst
            base = retype_pointer(builder, new, old)
            indices = collect(LLVM.operands(inst))[2:end]
            T_source = LLVM.source_element_type(inst)
            gep = inst.inbounds ? inbounds_gep!(builder, T_source, base, indices) :
                                  gep!(builder, T_source, base, indices)
            retarget_uses!(job, builder, inst, gep)
        elseif inst isa LLVM.BitCastInst
            retarget_uses!(job, builder, inst, retype_pointer(builder, new, inst))
        elseif inst isa LLVM.AddrSpaceCastInst
            retarget_uses!(job, builder, inst, retype_pointer(builder, new, inst))
        elseif inst isa LLVM.LoadInst
            LLVM.operands(inst)[1] = retype_pointer(builder, new, old)
            continue
        elseif is_null_check(inst)
            # fold it, as LLVM doesn't know that pointers to global memory aren't null
            # (and the SPIR-V optimizer crashes on such comparisons)
            not_null = LLVM.predicate(inst) == LLVM.IntPredicate.NE
            replace_uses!(inst, ConstantInt(LLVM.Int1Type(), not_null))
        elseif is_memcpy_source(use)
            src = retype_pointer(builder, new, old)
            call_args = collect(LLVM.arguments(inst))
            call_args[2] = src
            intr = LLVM.Intrinsic(LLVM.called_operand(inst)::LLVM.Function)
            T_args = LLVMType[LLVM.value_type(call_args[1]), LLVM.value_type(src),
                              LLVM.value_type(call_args[3])]
            callee = LLVM.Function(LLVM.parent(LLVM.parent(LLVM.parent(inst))), intr, T_args)
            new_call = call!(builder, LLVM.function_type(callee), callee, call_args)
            for i in 1:length(call_args)
                append!(new_call.argument_attributes[i], collect(inst.argument_attributes[i]))
            end
            for (kind, md) in LLVM.metadata(inst)
                LLVM.metadata(new_call)[kind] = md
            end
            loc = LLVM.debug_location(inst)
            loc === nothing || LLVM.debug_location!(new_call, loc)
        else
            # a call operand (see `param_spill_obstacle`)
            LLVM.operands(inst)[use.operand_index] =
                addrspacecast!(builder, new, LLVM.value_type(old))
            param_spill_generic_cast!(job, LLVM.parent(LLVM.parent(LLVM.parent(inst))))
            continue
        end
        @assert isempty(LLVM.uses(inst))
        erase!(inst)
    end
end
