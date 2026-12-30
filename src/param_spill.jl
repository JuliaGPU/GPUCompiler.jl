## passing large kernel arguments through memory

# Back-ends limit how many bytes of parameters a kernel launch can pass: 4 KiB or 32764 bytes
# with CUDA, the device's `maxArgumentsSize` (2048 bytes on current Intel GPUs) with Level
# Zero. Julia kernels take their arguments by value, including large immutable structs. With
# a `kernel_param_budget`, as few aggregate arguments as it takes for the parameters to fit,
# preferably the largest, are instead passed as a pointer to a copy of the value in global
# memory, which the back-end uploads before launching the kernel.
#
# Where it can, the kernel reads the copy directly: the parameter becomes a global pointer
# and its uses are rewritten to load through it, so that dynamically indexing into the value
# doesn't need a local copy. That is only possible for arguments the kernel reads and doesn't
# otherwise depend on the address of (see `param_spill_obstacle`). Julia's metadata for loads
# from constant memory (`!tbaa` const, `!invariant.load`, alias scopes) is kept, which requires
# that back-ends write the copy before the launch and don't modify or reuse it while the
# kernel runs. Other arguments are copied from global memory to the stack when the kernel
# starts, like `lower_byval` copies the ones passed by value.

@public SpilledParam, ParamSpillPlan, ParamBudgetError, param_spill_address_space

"""
    SpilledParam(position, size, align, copied)

An argument that a kernel takes as a pointer to a copy of its value in global memory: the
argument at `position` in `(f, args...)`, whose copy takes `size` bytes and must be aligned
to `align` bytes. If `copied`, the kernel copies the value to the stack when it starts,
because it uses the argument in a way that the copy in global memory can't serve. Otherwise
it reads from the copy in global memory directly.
"""
struct SpilledParam
    position::Int
    size::Int
    align::Int
    copied::Bool
end

"""
    ParamSpillPlan(spilled, param_size)

How a kernel compiled with a `kernel_param_budget` takes its arguments, as returned in
`meta.param_spill`. The arguments in `spilled` (see [`SpilledParam`](@ref)) are passed as a
pointer to a copy of their value in global memory instead of by value. `param_size` is the
number of bytes counted against the budget, which it doesn't exceed (or compilation throws a
[`ParamBudgetError`](@ref)): the kernel state first, if the back-end has one, then each
parameter at its ABI alignment according to the target's data layout, with spilled
arguments as a pointer. A back-end's launch ABI may take fewer bytes, e.g. when it caps the
alignment of parameters.

Positions are indices in `(f, args...)`, counting arguments that aren't passed (e.g.
singletons).

To launch the kernel, the back-end uploads each spilled argument to global memory and
passes a pointer to it. As kernels treat the copy as constant memory, it has to be written
completely before the kernel starts, may not be modified or reused until the kernel has
finished, and may not be reachable from user code. Take the plan from the result of the
compilation that produced the code, and store it with that code.

Arguments that the kernel copies to the stack (see `SpilledParam`) take as much stack
memory as they would by value, which with large ones and dynamic indexing can exhaust the
stack or the scratch memory of a launch.
"""
struct ParamSpillPlan
    spilled::Vector{SpilledParam}
    param_size::Int
end

Base.:(==)(a::ParamSpillPlan, b::ParamSpillPlan) =
    a.spilled == b.spilled && a.param_size == b.param_size
Base.hash(plan::ParamSpillPlan, h::UInt) = hash(plan.param_size, hash(plan.spilled, h))

"""
    param_spill_address_space(job)

The address space of the pointers that kernels compiled for `job` take arguments as when
they don't fit their `kernel_param_budget`, or `nothing` if the target doesn't support that.
"""
param_spill_address_space(@nospecialize(job::CompilerJob)) = nothing

# whether uses of a spilled argument that can't be rewritten to use the global pointer, i.e.
# call operands, may receive the pointer cast to `as`, the address space of the operand (one
# of Julia's). this isn't valid where that address space ends up being private memory.
param_spill_generic_casts(@nospecialize(job::CompilerJob), as::Int) = false

# where a parameter with the given size and alignment ends when placed at `offset` or after
param_end(offset::Int, (size, align)) = cld(offset, align) * align + size

# the bytes the parameters with the given sizes and alignments take, laid out in order
function param_footprint(slots)
    size = 0
    for slot in slots
        size = param_end(size, slot)
    end
    return size
end

# the fewest bytes the parameters with the given sizes and alignments (`slots`) take when
# those `spill` marks `true` are passed as a pointer (with the size and alignment `ptr`),
# those it marks `false` are not, and at most `k` of those it leaves undecided (`nothing`)
# are. as where a parameter ends only grows with where the previous one does, it suffices to
# track the smallest offset reached for each number of pointers so far.
function min_param_footprint(slots, ptr, spill::Vector{Union{Nothing,Bool}}, k::Int)
    unreachable = typemax(Int)
    place(offset, slot) = offset == unreachable ? unreachable : param_end(offset, slot)
    # by one plus the number of undecided parameters passed as a pointer so far
    ends = fill(unreachable, k + 1)
    ends[1] = 0
    for (slot, s) in zip(slots, spill)
        for j in k+1:-1:1
            if s === nothing
                ends[j] = min(place(ends[j], slot),
                              j == 1 ? unreachable : place(ends[j-1], ptr))
            else
                ends[j] = place(ends[j], s ? ptr : slot)
            end
        end
    end
    return minimum(ends)
end

# which of the parameters `candidates` to pass as a pointer (with the size and alignment
# `ptr`) for the parameters `slots` to fit `budget`: the fewest that do, or if none do, that
# make them as small as they get. of as many, the first in the order of `candidates`, which
# are decided one at a time: passed as a pointer if the remaining ones can still get the
# parameters that small, otherwise not.
function choose_spills(slots, ptr, candidates::Vector{Int}, budget::Int)
    spill = Union{Nothing,Bool}[false for _ in slots]
    spill[candidates] .= nothing
    target = max(budget, min_param_footprint(slots, ptr, spill, length(candidates)))
    k = 0
    while min_param_footprint(slots, ptr, spill, k) > target
        k += 1
    end
    chosen = Int[]
    for i in candidates
        spill[i] = true
        if k > 0 && min_param_footprint(slots, ptr, spill, k - 1) <= target
            k -= 1
            push!(chosen, i)
        else
            spill[i] = false
        end
    end
    return chosen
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

The arguments of the kernel compiled for `err.job` don't fit its `kernel_param_budget`
(`err.budget` bytes), whichever of them are passed through memory. `err.plan` describes the
smallest layout of its parameters: passing the fewest arguments through memory that get them
that small, or none if the target doesn't support that (see
[`param_spill_address_space`](@ref)).
"""
struct ParamBudgetError <: Exception
    job::CompilerJob
    budget::Int
    plan::ParamSpillPlan
    details::String
end

function Base.showerror(io::IO, err::ParamBudgetError)
    print(io, "ParamBudgetError: the arguments of ", err.job.source, " take ",
              err.plan.param_size, " bytes, which exceeds the limit of ", err.budget, " bytes")
    isempty(err.plan.spilled) || print(io, ", also when passing some of them through memory")
    print(io, ".\n", err.details)
end

# Pass as few aggregate arguments of `entry`, a kernel, through memory as it takes for its
# parameters to fit `job.config.kernel_param_budget`, if the target supports that. Returns
# the new entry point and the `ParamSpillPlan`, or throws a `ParamBudgetError`.
function spill_params!(@nospecialize(job::CompilerJob), mod::LLVM.Module, entry::LLVM.Function)
    budget = job.config.kernel_param_budget::Int
    as = Dynamic.param_spill_address_space(job)

    dl = LLVM.datalayout(mod)
    ft = entry.function_type
    args = classify_arguments(job, ft)

    # the parameters as launched: the kernel state (added during optimization), then the
    # arguments, with aggregates passed by value. `lower_byval` and `wrap_byval` turn those
    # into a parameter of (a struct containing) the aggregate type.
    byval_types = Vector{Union{Nothing,LLVMType}}(nothing, length(ft.parameters))
    slots = Tuple{Int,Int}[]
    state = Dynamic.kernel_state_type(job)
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

    # pass the fewest aggregates through memory that make the parameters fit, preferring the
    # largest, and of equally large ones those that don't need a copy. passing one doesn't
    # always make the parameters smaller (it can add padding, or only move it), and ones that
    # don't help alone can together, so they aren't simply taken in that order until the
    # parameters fit (see `choose_spills`).
    spilled = SpilledParam[]
    obstacles = Dict{Int,String}()
    if param_size > budget && as !== nothing
        T_ptr = LLVM.PointerType(LLVM.Int8Type(), as)
        ptr_slot = (LLVM.abi_size(dl, T_ptr), LLVM.abi_alignment(dl, T_ptr))
        # (passing an aggregate that's no larger than a pointer, and so not more aligned,
        # through memory doesn't make the parameters smaller)
        candidates = [pos for (pos, arg) in enumerate(args)
                      if arg.idx !== nothing && byval_types[arg.idx] !== nothing &&
                         sizes[first_slot + arg.idx] > ptr_slot[1]]
        aligns = Dict{Int,Int}()
        for pos in candidates
            # the copy needs the alignment the kernel assumes the argument to have
            i = args[pos].idx
            align = LLVM.abi_alignment(dl, byval_types[i])
            attr = get(entry.parameter_attributes[i], :align, nothing)
            attr === nothing || (align = max(align, Int(LLVM.value(attr))))
            aligns[pos] = align
            obstacle = param_spill_obstacle(job, entry.parameters[i], align)
            obstacle === nothing || (obstacles[pos] = obstacle)
        end
        sort!(candidates; by=pos -> (-sizes[first_slot + args[pos].idx],
                                     haskey(obstacles, pos)))

        chosen = choose_spills(slots, ptr_slot,
                               [first_slot + args[pos].idx for pos in candidates], budget)
        for pos in candidates
            i = args[pos].idx
            first_slot + i in chosen || continue
            push!(spilled, SpilledParam(pos, sizes[first_slot + i], aligns[pos],
                                        haskey(obstacles, pos)))
            slots[first_slot + i] = ptr_slot
        end
        param_size = param_footprint(slots)
        sort!(spilled; by=p -> p.position)
    end
    plan = ParamSpillPlan(spilled, param_size)
    if param_size > budget
        details = IOBuffer()
        println(details, "Parameters (not counting padding):")
        state === Nothing || println(details, "  - kernel state: ", slots[1][1], " bytes")
        for (pos, arg) in enumerate(args)
            arg.idx === nothing && continue
            what = pos == 1 ? "the function" : "argument $(pos - 1)"
            print(details, "  - ", what, " (", arg.typ, "): ", slots[first_slot + arg.idx][1],
                  " bytes")
            p = findfirst(p -> p.position == pos, spilled)
            if p !== nothing
                print(details, ", a pointer to its ", sizes[first_slot + arg.idx],
                      " bytes in memory")
                spilled[p].copied &&
                    print(details, ", which the kernel copies to the stack, as ",
                          obstacles[pos])
            end
            println(details)
        end
        throw(ParamBudgetError(job, budget, plan, String(take!(details))))
    end
    isempty(spilled) && return entry, plan

    # rewrite the kernel to take the spilled arguments as global pointers
    spilled_idx = Dict(args[p.position].idx => p for p in spilled)
    new_types = Union{Nothing,LLVMType}[
        !haskey(spilled_idx, i) ? nothing :
        supports_typed_pointers(context()) ? LLVM.PointerType(byval_types[i], as) :
                                             LLVM.PointerType(as)
        for i in 1:length(ft.parameters)]

    # the copies on the stack are written by the kernel, so Julia's metadata for loads from
    # constant memory doesn't hold for them (see `lower_byval`)
    for (i, p) in spilled_idx
        p.copied && strip_julia_const_region_metadata_from_derived_uses!(entry.parameters[i])
    end

    new_entry = clone_with_converted_args!(mod, entry, new_types,
        function (builder, param, i)
            p = spilled_idx[i]
            p.copied || return addrspacecast!(builder, param, ft.parameters[i])
            slot = alloca!(builder, byval_types[i])
            LLVM.alignment!(slot, p.align)
            memcpy!(builder, slot, p.align, param, p.align,
                    ConstantInt(LLVM.Int64Type(), p.size))
            LLVM.addrspace(ft.parameters[i]) == 0 && return slot
            return addrspacecast!(builder, slot, ft.parameters[i])
        end)

    # `CloneFunctionInto` only copies the attributes of parameters it maps to a parameter of
    # the new function. the pointer attributes Julia emitted still hold for the copy when the
    # kernel reads it directly, as long as it is aligned like the argument (which
    # `SpilledParam` requires). a copied one is only read by the `memcpy`.
    for (i, p) in spilled_idx
        attrs = new_entry.parameter_attributes[i]
        if p.copied
            push!(attrs, LLVM.version() >= v"21" ? EnumAttribute("captures", 0) :
                                                   EnumAttribute("nocapture"))
            push!(attrs, EnumAttribute("readonly"))
            push!(attrs, EnumAttribute("nonnull"))
            push!(attrs, EnumAttribute("dereferenceable", p.size))
        else
            for attr in collect(entry.parameter_attributes[i])
                Symbol(LLVM.kind(attr)) in (:byval, :align) && continue
                push!(attrs, attr)
            end
        end
        push!(attrs, EnumAttribute("align", p.align))
    end

    @dispose builder=IRBuilder() begin
        for (i, p) in spilled_idx
            p.copied && continue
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
            continue
        end
        @assert isempty(LLVM.uses(inst))
        erase!(inst)
    end
end
