# Julia objects that survive optimization (e.g. a mutable struct passed to a function that
# isn't inlined) are allocated with the `julia.gpu.alloc_object` intrinsic. Device code has
# no garbage collector, and some back-ends (Metal) treat object pointers loaded from memory as
# thread pointers, so these objects get thread-private storage that lives until the kernel
# returns:
#
# - an object that doesn't escape the function allocating it gets an `alloca` there;
# - any other object gets a slot in a frame on the kernel's stack, at an offset fixed per
#   call site. Functions that need slots take a pointer to their part of the frame as an
#   extra, trailing argument. A call whose slots are only reachable through its result is
#   treated like an allocation in the caller.
#
# Every slot belongs to a single allocation site, so an object that could still be live when
# its site executes again is rejected: one that outlives a loop iteration or recursive call,
# or that is returned from a non-kernel entry point.

const ALLOC_OBJECT = "julia.gpu.alloc_object"

# alignment of every object, as Julia assumes for heap objects
const OBJECT_ALIGNMENT = 16

# Keep the call side-effecting so two allocations of the same size stay distinct.
function alloc_object_intr(mod::LLVM.Module)
    get!(mod.functions, ALLOC_OBJECT) do
        T_ptr = supports_typed_pointers(context()) ? LLVM.PointerType(LLVM.Int8Type()) :
                                                     LLVM.PointerType()
        f = LLVM.Function(mod, ALLOC_OBJECT, LLVM.FunctionType(T_ptr, [LLVM.Int64Type()]))
        push!(f.function_attributes, EnumAttribute("nounwind"))
        push!(f.return_attributes, EnumAttribute("noalias"))
        f
    end
end

# device-side counterpart, for the runtime library (see `Runtime.box`). this declares the
# intrinsic like GC lowering does, which a `ccall` wouldn't before Julia 1.12, where it lowers
# `Ptr` to an integer.
alloc_object_value() = generate_llvmcall(Ptr{Cvoid}, Tuple{Csize_t}, :sz) do builder, sz
    intr = alloc_object_intr(current_module(builder))
    obj = call!(builder, intr.function_type, intr, [sz])
    T = current_function(builder).function_type.return_type
    T isa LLVM.IntegerType ? ptrtoint!(builder, obj, T) : obj
end
@inline @generated alloc_object(sz::Csize_t) = alloc_object_value()


# With typed pointers, a call through a different signature needs a cast.
function called_function(call::LLVM.CallInst)
    callee = call.called_operand
    while callee isa LLVM.ConstantExpr &&
          callee.opcode in (LLVM.Opcode.BitCast, LLVM.Opcode.AddrSpaceCast)
        callee = callee.operands[1]
    end
    return callee isa LLVM.Function ? callee : nothing
end


## escape analysis

# how references to an object can reach beyond its function (or loop iteration), as bits
const NO_ESCAPE = 0x0   # only used within the function, and within one loop iteration
const RETURNED  = 0x1   # returned from the function
const ESCAPES   = 0x2   # anything else: stored to memory, merged with other pointers, ...

const ADDRESS_INTRINSICS = ("llvm.lifetime.", "llvm.dbg.", "llvm.memcpy", "llvm.memmove",
                            "llvm.memset", "llvm.invariant.", "llvm.assume",
                            "llvm.experimental.noalias.scope.decl")

# Stop at memory, phi and select, so a reference classified as local cannot reach
# another iteration. Cache every value, including call results. Passing the same object
# twice to each of a chain of calls would otherwise double the work at each step.
function escape_kind(v::LLVM.Value, summaries::Dict)
    haskey(summaries, v) && return summaries[v]
    summaries[v] = RETURNED | ESCAPES  # conservative for recursive calls
    kind = NO_ESCAPE
    for use in v.uses
        kind |= use_escape_kind(use.user, v, summaries)
        kind == RETURNED | ESCAPES && break
    end
    return summaries[v] = kind
end

function use_escape_kind(@nospecialize(user), v::LLVM.Value, summaries::Dict)
    if user isa LLVM.LoadInst || user isa LLVM.ICmpInst
        return NO_ESCAPE
    elseif user isa LLVM.StoreInst
        return user.value_operand == v ? ESCAPES : NO_ESCAPE
    elseif user isa LLVM.AtomicRMWInst
        return user.operands[2] == v ? ESCAPES : NO_ESCAPE
    elseif user isa LLVM.AtomicCmpXchgInst
        return (user.operands[2] == v || user.operands[3] == v) ? ESCAPES : NO_ESCAPE
    elseif user isa LLVM.GetElementPtrInst
        return user.operands[1] == v ? escape_kind(user, summaries) : ESCAPES
    elseif user isa LLVM.BitCastInst || user isa LLVM.AddrSpaceCastInst ||
           user isa LLVM.FreezeInst
        return escape_kind(user, summaries)
    elseif user isa LLVM.RetInst
        return RETURNED
    elseif user isa LLVM.CallInst
        user.called_operand == v && return ESCAPES
        callee = called_function(user)
        callee === nothing && return ESCAPES
        if isdeclaration(callee)
            return any(startswith(callee.name, prefix) for prefix in ADDRESS_INTRINSICS) ?
                   NO_ESCAPE : ESCAPES
        end
        args = user.arguments
        count(==(v), args) == count(use -> use.user == user, v.uses) || return ESCAPES
        kind = NO_ESCAPE
        for (i, arg) in enumerate(args)
            arg == v || continue
            i <= length(callee.parameters) || return ESCAPES
            k = escape_kind(callee.parameters[i], summaries)
            # a returned parameter aliases the call's result
            if k & RETURNED != 0
                k = (k & ~RETURNED) | escape_kind(user, summaries)
            end
            kind |= k
        end
        return kind
    else
        return ESCAPES
    end
end


## frame layout

struct FrameItem
    inst::LLVM.CallInst     # an allocation, or a call to a function that needs a frame
    size::Int
    offset::Int             # in the frame, or -1 for an `alloca` in the function itself
end

struct Frame
    size::Int               # bytes the callers have to provide
    kind::UInt8             # how the objects in the frame escape the function
    items::Vector{FrameItem}
end

# Once we lose track of a reference, even an integer result could carry its address.
may_return(f::LLVM.Function, k::UInt8) =
    k & RETURNED != 0 || (k & ESCAPES != 0 && returns_value(f))
returns_value(f::LLVM.Function) =
    !(LLVM.return_type(f.function_type) isa LLVM.VoidType) ||
    any(i -> haskey(f.parameter_attributes[i], :sret), 1:length(f.parameters))

struct AllocationError
    inst::LLVM.CallInst
    reason::String
end

struct FrameAnalysis
    owners::Set{LLVM.Function}          # functions that own a frame: kernels, entry points
    frameless::Dict{LLVM.Function,String}   # functions that can't take a frame, and why
    frames::Dict{LLVM.Function,Frame}
    summaries::Dict{LLVM.Value,UInt8}
    errors::Vector{AllocationError}
end

function FrameAnalysis(mod::LLVM.Module)
    defined = [f for f in mod.functions if !isdeclaration(f)]
    owners = Set{LLVM.Function}(f for f in defined
                                if !(f.linkage in (LLVM.Linkage.Internal, LLVM.Linkage.Private)))

    # a frame is passed by the caller, at an offset fixed per call site, so it can't be given
    # to a function that may be active more than once, or that isn't called directly. (for
    # an owner, that would be its own frame, which a recursive call would see go away)
    frameless = Dict{LLVM.Function,String}()
    callees = Dict(f => LLVM.Function[g for bb in f.blocks for inst in bb.instructions
                                       if inst isa LLVM.CallInst
                                       for g in (called_function(inst),)
                                       if g !== nothing && !isdeclaration(g)]
                   for f in defined)
    for f in cyclic_nodes(callees)
        frameless[f] = "in a recursive function"
    end
    for f in defined
        (f in owners || haskey(frameless, f)) && continue
        if LLVM.isvararg(f.function_type)
            frameless[f] = "in a variadic function"
        elseif !only_called_directly(f)
            frameless[f] = "in a function that isn't only called directly"
        end
    end

    analysis = FrameAnalysis(owners, frameless, Dict(), Dict(), [])
    for f in defined
        frame!(analysis, f)
    end
    return analysis
end

function only_called_directly(v::LLVM.Value)
    for use in v.uses
        user = use.user
        if user isa LLVM.ConstantExpr &&
           user.opcode in (LLVM.Opcode.BitCast, LLVM.Opcode.AddrSpaceCast)
            only_called_directly(user) || return false
        elseif !(user isa LLVM.CallInst && user.called_operand == v &&
                 count(use -> use.user == user, v.uses) == 1)
            return false
        end
    end
    return true
end

# Both recursion and loops can execute an allocation more than once. Find cycles in
# the call graph and control-flow graphs with Tarjan's algorithm, including self-edges.
function cyclic_nodes(edges::Dict{T,Vector{T}}) where T
    state = (; edges, index=Dict{T,Int}(), lowlink=Dict{T,Int}(),
             stack=T[], onstack=Set{T}(), cyclic=Set{T}())
    for v in keys(edges)
        haskey(state.index, v) || visit_scc!(state, v)
    end
    return state.cyclic
end

function visit_scc!(state, v)
    (; edges, index, lowlink, stack, onstack, cyclic) = state
    index[v] = lowlink[v] = length(index)
    push!(stack, v)
    push!(onstack, v)
    for w in edges[v]
        if !haskey(index, w)
            visit_scc!(state, w)
            lowlink[v] = min(lowlink[v], lowlink[w])
        elseif w in onstack
            lowlink[v] = min(lowlink[v], index[w])
        end
    end
    if lowlink[v] == index[v]
        cycle = last(stack) != v || v in edges[v]
        while true
            w = pop!(stack)
            delete!(onstack, w)
            cycle && push!(cyclic, w)
            w == v && break
        end
    end
    return
end

function allocation_size(call::LLVM.CallInst)
    sz = call.arguments[1]
    sz isa LLVM.ConstantInt || return nothing
    return cld(max(convert(Int, sz), 1), OBJECT_ALIGNMENT) * OBJECT_ALIGNMENT
end

function frame!(analysis::FrameAnalysis, f::LLVM.Function)
    haskey(analysis.frames, f) && return analysis.frames[f]
    # recursion only reaches frameless functions, which don't need a frame
    analysis.frames[f] = Frame(0, NO_ESCAPE, FrameItem[])

    cyclic = nothing
    items = FrameItem[]
    size = 0
    kind = NO_ESCAPE
    for bb in f.blocks, inst in bb.instructions
        inst isa LLVM.CallInst || continue
        callee = called_function(inst)
        callee === nothing && continue

        if callee.name == ALLOC_OBJECT
            bytes = allocation_size(inst)
            if bytes === nothing
                push!(analysis.errors, AllocationError(inst, "with a size that isn't constant"))
                bytes = OBJECT_ALIGNMENT
            end
            k = escape_kind(inst, analysis.summaries)
        elseif !isdeclaration(callee) && !(callee in analysis.owners)
            callee_frame = frame!(analysis, callee)
            callee_frame.size == 0 && continue
            bytes = callee_frame.size
            # if the objects in the callee's frame are only reachable through its result,
            # the call is like an allocation of them
            k = callee_frame.kind == RETURNED ? escape_kind(inst, analysis.summaries) : ESCAPES
        else
            continue
        end

        if k == NO_ESCAPE
            push!(items, FrameItem(inst, bytes, -1))
            continue
        end

        # the object needs storage that outlives the function
        if cyclic === nothing
            edges = Dict(b => collect(LLVM.BasicBlock, LLVM.successors(b.terminator))
                         for b in f.blocks)
            cyclic = cyclic_nodes(edges)
        end
        reason = if bb in cyclic
            "that may outlive the loop iteration that allocates it"
        elseif haskey(analysis.frameless, f)
            analysis.frameless[f]
        elseif f in analysis.owners && may_return(f, k)
            "that is returned from the compiled function"
        end
        if reason !== nothing
            push!(analysis.errors, AllocationError(inst, reason))
            # keep the IR valid until validation reports the error
            if haskey(analysis.frameless, f)
                push!(items, FrameItem(inst, bytes, -1))
                continue
            end
        end
        push!(items, FrameItem(inst, bytes, size))
        size += bytes
        kind |= k
    end

    return analysis.frames[f] = Frame(size, kind, items)
end


## lowering

const THREAD_ALLOCATION_MARKER = "gpu_unsupported_thread_allocation"

# Lower every call to `julia.gpu.alloc_object` to thread-private memory, as described at the top
# of this file. Needs the whole program, so only runs on top-level jobs.
function lower_object_allocations!(@nospecialize(job::CompilerJob), mod::LLVM.Module)
    job.config.toplevel || return false
    intr = get(mod.functions, ALLOC_OBJECT, nothing)
    (intr === nothing || isempty(intr.uses)) && return false

    @tracepoint "lower object allocations" begin
        # give the functions that need a frame from their caller an extra parameter for it
        initial = FrameAnalysis(mod)
        needs_frame = [f for f in mod.functions
                       if haskey(initial.frames, f) && initial.frames[f].size > 0 &&
                          !(f in initial.owners)]
        T_frame = frame_pointer_type(mod)
        analysis = if isempty(needs_frame)
            initial
        else
            # Cloning replaces the instructions referred to by the layout.
            add_frame_parameters!(mod, needs_frame, T_frame)
            FrameAnalysis(mod)
        end
        @dispose builder=IRBuilder() begin
            for error in analysis.errors
                position!(builder, LLVM.before(error.inst))
                builder.debug_location = error.inst.debug_location
                emit_allocation_error!(builder, mod, error.reason)
            end

            for (f, frame) in analysis.frames
                isempty(frame.items) && continue
                # A tail call promises not to access the caller's stack. The callee
                # may now reach an alloca, even indirectly through an aggregate.
                if f in analysis.owners || any(item -> item.offset == -1, frame.items)
                    for bb in f.blocks, inst in bb.instructions
                        if inst isa LLVM.CallInst && inst.tailcall
                            inst.tailcall = false
                        end
                    end
                end
                base = if frame.size == 0
                    nothing
                elseif f in analysis.owners
                    entry_alloca!(builder, f, frame.size)
                else
                    last(f.parameters)
                end
                for item in frame.items
                    storage = if item.offset == -1
                        entry_alloca!(builder, f, item.size)
                    else
                        position!(builder, LLVM.before(item.inst))
                        frame_slot!(builder, base, item.offset)
                    end
                    position!(builder, LLVM.before(item.inst))
                    lower_frame_item!(builder, item.inst, storage, T_frame)
                end
            end
        end
        remove_dead_constant_users!(intr)
        @assert isempty(intr.uses)
        erase!(intr)
    end

    return true
end

function frame_pointer_type(mod::LLVM.Module)
    as = LLVM.alloca_addrspace(LLVM.datalayout(mod))
    return supports_typed_pointers(context()) ? LLVM.PointerType(LLVM.Int8Type(), as) :
                                                LLVM.PointerType(as)
end

# a `bytes`-sized, object-aligned `alloca` at the start of `f`, as an `i8` pointer
function entry_alloca!(builder::IRBuilder, f::LLVM.Function, bytes::Int)
    position!(builder, LLVM.at_begin(f.entry))
    slot = alloca!(builder, alloca_slot_type(bytes, OBJECT_ALIGNMENT), "object";
                   align=OBJECT_ALIGNMENT)
    T_ptr = supports_typed_pointers(context()) ?
            LLVM.PointerType(LLVM.Int8Type(), slot.value_type.addrspace) : slot.value_type
    return pointercast!(builder, slot, T_ptr)
end

function frame_slot!(builder::IRBuilder, base::LLVM.Value, offset::Int)
    offset == 0 && return base
    return inbounds_gep!(builder, LLVM.Int8Type(), base,
                         [ConstantInt(LLVM.Int64Type(), offset)], "frame.slot")
end

# replace an allocation by its storage, or pass a frame to a call that needs one
function lower_frame_item!(builder::IRBuilder, inst::LLVM.CallInst, storage::LLVM.Value,
                           T_frame::LLVMType)
    callee = called_function(inst)::LLVM.Function
    if callee.name == ALLOC_OBJECT
        replace_uses!(inst, pointercast!(builder, storage, inst.value_type))
    else
        args = LLVM.Value[inst.arguments..., pointercast!(builder, storage, T_frame)]
        new_call = call!(builder, callee.function_type, callee, args, inst.operand_bundles)
        new_call.callconv = inst.callconv
        new_call.debug_location = inst.debug_location
        append!(new_call.function_attributes, inst.function_attributes)
        append!(new_call.return_attributes, inst.return_attributes)
        for i in 1:length(inst.arguments)
            append!(new_call.argument_attributes[i], inst.argument_attributes[i])
        end
        replace_uses!(inst, new_call)
    end
    erase!(inst)
    return
end

function emit_allocation_error!(builder::IRBuilder, mod::LLVM.Module, reason::String)
    msg = globalstring_ptr!(builder, reason, "allocation_error")
    marker_type = LLVM.FunctionType(LLVM.VoidType(), [msg.value_type])
    marker = get!(mod.functions, THREAD_ALLOCATION_MARKER) do
        LLVM.Function(mod, THREAD_ALLOCATION_MARKER, marker_type)
    end
    call!(builder, marker_type, marker, [msg])
    return
end

# replace each function in `fs` by one that takes a pointer to its frame as an extra, trailing
# parameter. calls keep their argument list; `lower_frame_item!` adds the frame afterwards.
function add_frame_parameters!(mod::LLVM.Module, fs::Vector{LLVM.Function}, T_frame::LLVMType)
    workmap = Dict{LLVM.Function,LLVM.Function}()
    for f in fs
        ft = f.function_type
        new_ft = LLVM.FunctionType(ft.return_type, [ft.parameters..., T_frame])
        new_f = LLVM.Function(mod, "", new_ft)
        new_f.linkage = f.linkage
        new_f.callconv = f.callconv
        last(new_f.parameters).name = "frame"
        workmap[f] = new_f
    end
    for f in fs
        new_f = workmap[f]
        value_map = Dict{LLVM.Value,LLVM.Value}(zip(f.parameters, new_f.parameters))
        clone_into!(new_f, f; value_map, changes=LLVM.CloneFunctionChangeType.GlobalChanges)
        empty!(f)
    end
    # calls (including those in the clones) now target the new function with the old
    # argument list. typed pointers need a cast, as the function types differ.
    for f in fs
        new_f = workmap[f]
        remove_dead_constant_users!(f)
        replace_uses!(f, supports_typed_pointers(context()) ?
                         const_bitcast(new_f, f.value_type) : new_f)
        replace_function!(f, new_f)
    end
    return
end
