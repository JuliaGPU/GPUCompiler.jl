# binding overlays: reads of host globals that have another meaning in device code
#
# A back-end declares these with `GPUToolbox.Overlays.@binding_overlay`, in the method tables
# it also keeps its method overlays in. For code compiled with those tables, a read that
# reaches the overlaid binding (the source) reads the declared value instead. It is one more
# hop in the walk Julia does from a name, through its imports, to the binding that holds the
# value.
#
# Julia only asks the interpreter about a global during inference: the optimizer and codegen
# look at the binding again. So the read is replaced before inference, in the frame's copy of
# the lowered code, by the value itself.

using GPUToolbox: Overlays

const EVERY_WORLD = CC.WorldRange(typemin(UInt), typemax(UInt))


## reading bindings in a world

@static if VERSION >= v"1.12-"

partition_worlds(partition::Core.BindingPartition) =
    CC.WorldRange(partition.min_world, partition.max_world)

# Follow `binding` through the import partitions that link bindings, as a read does, to the
# binding and partition that hold the value. Also returns the worlds in which every
# partition on the way is the current one.
function walk_binding(world::UInt, binding::Core.Binding)
    valid_worlds = EVERY_WORLD
    while true
        partition = CC.lookup_binding_partition(world, binding)
        valid_worlds = CC.intersect(valid_worlds, partition_worlds(partition))
        CC.is_some_binding_imported(CC.binding_kind(partition)) ||
            return binding, partition, valid_worlds
        binding = CC.partition_restriction(partition)::Core.Binding
    end
end

# What a read of `g` gives in `world`: `:global` and the binding that is loaded from (as a
# `GlobalRef`), `:constant` and the value, or `:other`; and the worlds in which it does.
function read_binding(world::UInt, g::GlobalRef)
    binding, partition, valid_worlds = walk_binding(world, convert(Core.Binding, g))
    kind = CC.binding_kind(partition)
    if kind == Base.PARTITION_KIND_GLOBAL || kind == Base.PARTITION_KIND_DECLARED
        return :global, binding.globalref, valid_worlds
    elseif CC.is_defined_const_binding(kind) && kind != Base.PARTITION_KIND_BACKDATED_CONST
        # (a constant that is defined in a later world reads as undefined until then)
        return :constant, CC.partition_restriction(partition), valid_worlds
    end
    return :other, nothing, valid_worlds
end

# The declared type of the global `g`, which can change from 1.12 on.
function global_type(world::UInt, g::GlobalRef)
    partition = CC.lookup_binding_partition(world, convert(Core.Binding, g))
    CC.binding_kind(partition) == Base.PARTITION_KIND_GLOBAL || return Any
    return CC.partition_restriction(partition)
end

else

# Without binding partitions, a binding resolves once, and its owner holds the value. A
# global that is declared but not assigned yet is a global too: code that reads it has to
# depend on the overlays like code that reads it once it is assigned.
function read_binding(world::UInt, g::GlobalRef)
    defined = isdefined(g.mod, g.name)    # (resolves it)
    binding = ccall(:jl_get_module_binding, Any, (Any, Any, Cint), g.mod, g.name, false)
    binding isa Core.Binding && isdefined(binding, :owner) || return :other, nothing, EVERY_WORLD
    binding = binding.owner
    (; mod, name) = binding.globalref
    if isconst(mod, name)
        defined || return :other, nothing, EVERY_WORLD
        return :constant, getglobal(mod, name), EVERY_WORLD
    end
    return :global, binding.globalref, EVERY_WORLD
end

# (checked when the overlay is declared)
global_type(world::UInt, g::GlobalRef) = Any

end

# Reads of functions, types, modules and constants without identity are never overlaid, so
# the code that makes them doesn't depend on the overlays.
# - A read of a global is overlaid by binding. Compiled code loads from the binding, and
#   Julia invalidates it when a name comes to refer to another one (from 1.14 on, where
#   the binding is part of `binding_access_key`).
# - A read of a constant is overlaid by the object it gives. For constants Julia only tracks
#   the value: code is not invalidated when a name moves between bindings that hold the
#   same value. So the overlay applies to every name bound to the object.
# Returns what identifies the read (see `BindingOverlay`), and the worlds in which it does.
function overlayable_read(world::UInt, g::GlobalRef)
    kind, key, valid_worlds = read_binding(world, g)
    kind === :global || (kind === :constant && Overlays.has_identity(key)) ||
        return nothing
    return key, valid_worlds
end


## the overlays of a stack of method tables

# A declaration, and what identifies a read of its source: the binding it loads from if the
# source is a global, or the object it gives if the source is a constant (a `GlobalRef`,
# which compares by content, is never such an object); or `nothing`, if the source doesn't
# qualify in this world (anymore).
struct BindingOverlay
    method::Method
    source::GlobalRef
    value::Any
    key::Any
end

@static if VERSION >= v"1.14.0-DEV.3088"
    find_declarations(mt::Core.MethodTable, world::UInt) =
        CC._findall(Overlays.binding_overlay_signature(mt), mt, world, -1, false)
else
    find_declarations(mt::Core.MethodTable, world::UInt) =
        CC._findall(Overlays.binding_overlay_signature(mt), mt, world, -1)
end

# The binding overlays in `tables` in `world`, from the most to the least specific table,
# and the worlds in which they are these.
function binding_overlays(world::UInt, tables::Tuple)
    list = BindingOverlay[]
    valid_worlds = EVERY_WORLD
    for mt in tables
        result = find_declarations(mt, world)::CC.MethodLookupResult
        valid_worlds = CC.intersect(valid_worlds, result.valid_worlds)
        first_in_table = length(list) + 1
        for match in result.matches
            method = (match::Core.MethodMatch).method
            source, value = Overlays.binding_overlay_declaration(method)
            kind, key, worlds = read_binding(world, source)
            valid_worlds = CC.intersect(valid_worlds, worlds)
            # (a source that has become a name for another global, or a global of another
            #  type, doesn't apply)
            if kind === :global
                key == source && value isa global_type(world, source) || (key = nothing)
            elseif !(kind === :constant && Overlays.has_identity(key))
                key = nothing
            end
            overlay = BindingOverlay(method, source, value, key)
            if key !== nothing
                for other in view(list, first_in_table:length(list))
                    other.key === key &&
                        error("""Binding overlays in $(mt.module).$(mt.name) apply to the same reads:
                                 - $(other.source), declared at $(other.method.file):$(other.method.line)
                                 - $(source), declared at $(method.file):$(method.line)""")
                end
            end
            push!(list, overlay)
        end
    end
    return list, valid_worlds
end

# Code that looked up the declarations in `tables` depends on none being added there ...
function record_declaration_lookups!(edges::Vector{Any}, tables::Tuple)
    for mt in tables
        record_overlay_lookup!(edges, Overlays.binding_overlay_signature(mt), (mt,))
    end
    return
end

# ... and on the declaration a read selected not being deleted or replaced. That is an
# `invoke` of the method declaring it, which Julia validates in package images (by the
# method's own table) and whose backedge it invalidates when the method goes away.
function record_declaration_use!(interp::GPUInterpreter, edges::Vector{Any}, method::Method)
    mi = CC.specialize_method(method, method.sig, Core.svec())
    @static if VERSION >= v"1.12-"
        CC.add_invoke_edge!(edges, method.sig, mi)
    else
        push!(edges, method.sig, mi)
    end
    @static if !HAS_INTEGRATED_CACHE
        # GPUCompiler's own cache learns of invalidations through callbacks on the
        # instances it depends on, which this one, never compiled, doesn't have yet
        add_codecache_callback!(interp.code_cache, mi)
    end
    return
end


## static reads in lowered code

@static if VERSION >= v"1.14-"
    narrow_valid_worlds!(sv::CC.InferenceState, world::UInt, worlds::CC.WorldRange) =
        CC.update_valid_age!(sv, world, worlds)
else
    narrow_valid_worlds!(sv::CC.InferenceState, world::UInt, worlds::CC.WorldRange) =
        CC.update_valid_age!(sv, worlds)
end

# The value of an operand that names a constant, a `GlobalRef` or a static module read (see
# below), and the worlds in which it does; or `nothing`. (An operand that was replaced by the
# value of an overlay is not one: a module that an overlay provides isn't static.)
function static_constant(world::UInt, code::Vector{Any}, @nospecialize(x))
    x isa Core.SSAValue && (x = code[x.id])
    x isa Module && return x, EVERY_WORLD
    valid_worlds = EVERY_WORLD
    if !(x isa GlobalRef)
        read = static_module_read(world, code, x)
        read === nothing && return nothing
        x, valid_worlds = read
    end
    kind, value, worlds = read_binding(world, x)
    kind === :constant || return nothing
    return value, CC.intersect(valid_worlds, worlds)
end

# `M.name` and `getglobal(M, :name)` read the binding `name` in `M` if `M` names a constant
# module (or is such a read itself, as in `A.B.name`) and the name is a literal. The function
# is named likewise, e.g. as `Core.getglobal`. Until Julia 1.12, lowering resolved `M.name`
# to a `GlobalRef` itself. Returns that `GlobalRef`, and the worlds in which the statement
# means this. (The reads that name the function and the module are statements of their
# own, which Julia records the dependencies of.)
#
# `M.name` is taken to be what Base defines it as, a read of the global. A back-end that
# overlays `getproperty` for modules isn't supported.
#
# A module that inference only knows to be constant doesn't count. A copy of a function
# that is specialized on a constant module would then read the overlay, where the generic
# one reads the host binding at run time.
function static_module_read(world::UInt, code::Vector{Any}, @nospecialize(stmt))
    stmt isa Expr && stmt.head === :call && length(stmt.args) == 3 || return nothing
    f, m, name = stmt.args
    name isa QuoteNode && (name = name.value)
    name isa Symbol || return nothing
    # (from 1.12 on, lowering gives every `GlobalRef` read a statement of its own)
    f = static_constant(world, code, f)
    f === nothing && return nothing
    f, valid_worlds = f
    (f === Base.getproperty || f === Core.getglobal) || return nothing
    m = static_constant(world, code, m)
    m === nothing && return nothing
    m, worlds = m
    m isa Module || return nothing
    return GlobalRef(m, name), CC.intersect(valid_worlds, worlds)
end

# The edges to record the dependencies of a frame's code in: before 1.12, those of its
# lowered code (a copy, as they may be a generator's), which Julia adds to the frame's when
# it is finished.
@static if VERSION >= v"1.12-"
    dependency_edges!(sv::CC.InferenceState) = sv.edges
else
    dependency_edges!(sv::CC.InferenceState) =
        sv.src.edges = sv.src.edges === nothing ? Any[] : Any[sv.src.edges...]
end

# A frame whose reads of overlaid bindings are being replaced. What these depend on is only
# recorded once a read could be overlaid.
mutable struct BindingReads
    const interp::GPUInterpreter
    const sv::CC.InferenceState
    const world::UInt
    const tables::Tuple
    overlays::Vector{BindingOverlay}
    edges::Vector{Any}
    selected::Vector{Method}
    BindingReads(interp, sv, world, tables) = new(interp, sv, world, tables)
end

# The replacement for a read of `g`, or `g`.
function redirect!(reads::BindingReads, g::GlobalRef, worlds::CC.WorldRange=EVERY_WORLD)
    (; interp, sv, world, tables) = reads
    read = overlayable_read(world, g)
    read === nothing && return g
    key, read_worlds = read
    if !isdefined(reads, :overlays)
        # This code depends on the set of overlays: declaring one that applies to this read
        # inserts a method, and should invalidate it ...
        overlays, overlay_worlds = binding_overlays(world, tables)
        reads.overlays, reads.edges, reads.selected = overlays, dependency_edges!(sv), Method[]
        narrow_valid_worlds!(sv, world, overlay_worlds)
        record_declaration_lookups!(reads.edges, tables)
        @static if VERSION >= v"1.12-"
            # ... and on what the sources are bound to
            for overlay in overlays
                push!(sv.edges, convert(Core.Binding, overlay.source))
            end
        end
    end
    i = findfirst(overlay -> overlay.key === key, reads.overlays)
    i === nothing && return g
    overlay = reads.overlays[i]
    narrow_valid_worlds!(sv, world, CC.intersect(worlds, read_worlds))
    # ... on the declaration that applies
    if !(overlay.method in reads.selected)
        push!(reads.selected, overlay.method)
        record_declaration_use!(interp, reads.edges, overlay.method)
    end
    @static if VERSION >= v"1.12-"
        # ... and on what the name refers to (Julia finds the `GlobalRef`s in a method's
        # source itself, but not the binding that `M.name` names)
        push!(sv.edges, convert(Core.Binding, g))
    end
    # Like code that calls an overlay method, this computes something else than the host
    # would, so it may not be evaluated by running host code. (The other half of that rule,
    # the interpreter having overlays at all, holds: they are declared in its method tables.)
    sv.ipo_effects = CC.Effects(sv.ipo_effects; nonoverlayed=OVERLAYED)
    return QuoteNode(overlay.value)
end

# Make the reads of overlaid bindings in a frame's lowered code reads of their values, and
# record what that depends on.
function redirect_binding_reads!(interp::GPUInterpreter, sv::CC.InferenceState)
    tables = overlay_tables(interp.method_table_view)
    (tables === nothing || isempty(tables)) && return sv
    world = get_inference_world(interp)
    code = sv.src.code
    # after `:latestworld`, reads are not resolved in the world code is inferred in
    any(stmt -> Meta.isexpr(stmt, :latestworld), code) && return sv
    reads = BindingReads(interp, sv, world, tables)

    for i in eachindex(code)
        stmt = code[i]
        rhs = Meta.isexpr(stmt, :(=)) ? stmt.args[2] : stmt
        if rhs isa GlobalRef
            new = redirect!(reads, rhs)
        elseif rhs === nothing || Meta.isexpr(rhs, :isdefined)
            continue    # (`isdefined` asks about the host binding)
        else
            new = rhs
            read = static_module_read(world, code, rhs)
            if read !== nothing
                new = redirect!(reads, read...)
                new === read[1] && (new = rhs)
            end
            if new === rhs
                # the operands that Julia's own scan for `GlobalRef`s in a method looks at,
                # which leaves out the binding that a store assigns to
                urs = CC.userefs(rhs)
                it = CC.iterate(urs)
                while it !== nothing
                    ur, state = it
                    op = CC.getindex(ur)
                    if op isa GlobalRef
                        target = redirect!(reads, op)
                        target === op || CC.setindex!(ur, target)
                    end
                    it = CC.iterate(urs, state)
                end
                new = CC.getindex(urs)
            end
        end
        new === rhs && continue
        code[i] = Meta.isexpr(stmt, :(=)) ? Expr(:(=), stmt.args[1], new) : new
    end
    return sv
end

const OVERLAYED = @static VERSION >= v"1.11-" ? CC.ALWAYS_FALSE : false

# Frames for methods are created through this constructor, with a copy of the method's
# source of their own: the ones for calls, for constant propagation, and for reflection.
# (Julia also creates frames from given source, for top-level code.)
const CacheMode = VERSION >= v"1.11-" ? UInt8 : Symbol
function CC.InferenceState(result::CC.InferenceResult, cache_mode::CacheMode,
                           interp::GPUInterpreter)
    sv = @invoke CC.InferenceState(result::CC.InferenceResult, cache_mode::CacheMode,
                                   interp::CC.AbstractInterpreter)
    sv === nothing && return nothing
    return redirect_binding_reads!(interp, sv)
end
