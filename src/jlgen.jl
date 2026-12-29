# Julia compiler integration


## world age lookups

@static if isdefined(Base, :tls_world_age)
    import Base: tls_world_age
else
    tls_world_age() = ccall(:jl_get_tls_world_age, UInt, ())
end
@public tls_world_age


## looking up method instances

export methodinstance, generic_methodinstance

# JuliaLang/julia#62001 specializes closed type-valued callees and arguments on
# `Core.TypeEgal` dispatch keys, making `Type{T}` elements non-dispatchable, so
# normalize them when constructing signature types.
@static if isdefined(Core, :TypeEgal)
    @inline function dispatch_key(@nospecialize(t))
        if Base.isType(t)
            u = Base.type_parameter(t)
            !Base.has_free_typevars(u) && return Core.TypeEgal{u}
        end
        return t
    end

    @inline function signature_type_by_tt(ft::Type, tt::Type)
        u = Base.unwrap_unionall(tt)::DataType
        # `methodinstance` calls this on every kernel launch, so for constant `ft` and `tt`
        # this needs to fold to a constant, which `map` over the parameters prevents by
        # allocating a `Vector`. Without `Type{...}` elements, plain splatting is cheapest.
        sig = if Base.isType(ft) || any(Base.isType, u.parameters)
            Tuple{dispatch_key(ft), (dispatch_key(p) for p in u.parameters)...}
        else
            Tuple{ft, u.parameters...}
        end
        return Base.rewrap_unionall(sig, tt)
    end
else
    @inline function signature_type_by_tt(ft::Type, tt::Type)
        u = Base.unwrap_unionall(tt)::DataType
        return Base.rewrap_unionall(Tuple{ft, u.parameters...}, tt)
    end
end

# create a MethodError from a function type
# TODO: fix upstream
function unsafe_function_from_type(ft::Type)
    if isdefined(ft, :instance)
        ft.instance
    else
        # HACK: dealing with a closure or something... let's do somthing really invalid,
        #       which works because MethodError doesn't actually use the function
        Ref{ft}()[]
    end
end
global MethodError
function MethodError(ft::Type{<:Function}, tt::Type, world::Integer=typemax(UInt))
    Base.MethodError(unsafe_function_from_type(ft), tt, world)
end
MethodError(ft, tt, world=typemax(UInt)) = Base.MethodError(ft, tt, world)

"""
    methodinstance(ft::Type, tt::Type, [world::UInt])
    methodinstance(ft::Type, tt::Type, view::Core.Compiler.MethodTableView)

Look up the method instance that corresponds to invoking the function with type `ft` with
argument typed `tt`. If the `world` argument is specified, the look-up is static and will
always return the same result. If the `world` argument is not specified, the look-up is
dynamic and the returned method instance will depende on the current world age. If no method
is found, a `MethodError` is thrown.

With a `view`, methods are looked up through it, in its world, like inference does for the
calls in code that is compiled with it (see [`method_table_view`](@ref)). That finds an
overlay method for the function, where the other forms only know Base's method table.

The forms without a view are highly optimized, and results do not need to be cached
additionally. Looking up through a view is slower, as it searches every table, and belongs
where a launch is not already cached (see [`cached_lookup`](@ref)).

Only use this function with concrete signatures, i.e., using the types of values you would
pass at run time. For non-concrete signatures, use `generic_methodinstance` instead. That
selects the single method that covers the whole signature, as `invoke` does, where a call
with such argument types could dispatch to several.
"""
methodinstance

"""
    generic_methodinstance(ft::Type, tt::Type, [world::UInt]; method_table_view=nothing)

Look up a method instance like [`methodinstance`](@ref), but also for signatures that are not
concrete: this selects the single method that covers the whole signature. With a
`method_table_view`, methods from its overlay tables take precedence.
"""
function generic_methodinstance(@nospecialize(ft::Type), @nospecialize(tt::Type),
                                world::Integer=tls_world_age();
                                method_table_view::Union{Nothing,CC.MethodTableView}=nothing)
    method_table_view === nothing ||
        return generic_methodinstance(ft, tt, method_table_view, world)
    sig = signature_type_by_tt(ft, tt)
    match = first(CC._findsup(sig, nothing, world))
    match === nothing && throw(MethodError(ft, tt, world))
    return CC.specialize_method(match)::MethodInstance
end

# through a view, e.g. of overlay tables: prefer their methods, falling back to the global
# table. `world` is only used to report a failure.
function generic_methodinstance(@nospecialize(ft::Type), @nospecialize(tt::Type),
                                view::CC.MethodTableView,
                                world::Union{Nothing,Integer}=nothing)
    sig = signature_type_by_tt(ft, tt)
    match = first(CC.findsup(sig, view))
    match === nothing &&
        throw(MethodError(ft, tt, @something(world, Dynamic.method_table_view_world(view))))
    return CC.specialize_method(match)::MethodInstance
end


# On 1.11+ (JuliaLang/julia#52572 / JuliaLang/julia#52233) `jl_method_lookup_by_tt` returns
# a usable `MethodInstance` directly, so we just call it.
@static if VERSION >= v"1.11.0-DEV.1552"

@inline function methodinstance(@nospecialize(ft::Type), @nospecialize(tt::Type),
                                world::Integer=tls_world_age())
    sig = signature_type_by_tt(ft, tt)
    @assert Base.isdispatchtuple(sig)   # JuliaLang/julia#52233

    mi = ccall(:jl_method_lookup_by_tt, Any,
               (Any, Csize_t, Any),
               sig, world, #=method_table=# nothing)
    mi === nothing && throw(MethodError(ft, tt, world))
    mi = mi::MethodInstance

    # `jl_method_lookup_by_tt` and `jl_method_lookup` can return a unspecialized mi
    if !Base.isdispatchtuple(mi.specTypes)
        mi = CC.specialize_method(mi.def, sig, mi.sparam_vals)::MethodInstance
    end

    return mi
end

methodinstance(@nospecialize(ft::Type), @nospecialize(tt::Type), view::CC.MethodTableView) =
    generic_methodinstance(ft, tt, view)

# On 1.10 we always use the generic lookup. (A @generated fast path used to exist,
# but it was unreachable: the (ft::Type, tt::Type) method above it always won dispatch.)
else
const methodinstance = generic_methodinstance
end


## method overrides

Base.Experimental.@MethodTable(GLOBAL_METHOD_TABLE)

"""
    GPUCompiler.SHARED_METHOD_TABLE

Overlays that apply to all code GPUCompiler compiles for a device, whatever the back-end.
This is meant for package extensions that provide generic device overrides, e.g., for a
package that should behave differently when its code isn't compiled for the host:

```julia
Base.Experimental.@overlay GPUCompiler.SHARED_METHOD_TABLE MyPackage.is_native() = false
```

The default [`method_table_view`](@ref) consults this table after the back-end's own
tables (see [`method_tables`](@ref)), and before Base. The native target, which compiles
code for the host like Julia does, doesn't use it. Neither do back-ends that still override
`method_table_view`, or interpreters that use `GLOBAL_METHOD_TABLE` directly (like Enzyme's
for CPU code), so code compiled that way behaves as if it were compiled by Julia.
"""
Base.Experimental.@MethodTable(SHARED_METHOD_TABLE)
@public SHARED_METHOD_TABLE

# On Julia 1.10, `in(x, ::Tuple)` is a loop that inference doesn't evaluate, so with e.g.
# `sizeof(T) in (4, 8)` it's up to LLVM to remove the branch that isn't taken. That matters on
# GPUs, where code that is never executed can still fail to compile (e.g. a dynamic call), but
# from version 17 on, LLVM often doesn't unroll the loop: `JumpThreadingPass`, which exposes
# its trip count, does nothing for GPUs. So use the definition from Julia 1.12, which inference
# unrolls (JuliaLang/julia#54026).
#
# An overlay hides every method of Base's table that it covers, so only do this for types that
# aren't expected to have methods of their own.
@static if VERSION < v"1.11-"
    const TupleElement = Union{Number,AbstractChar,Type}
    Base.Experimental.@overlay SHARED_METHOD_TABLE Base.in(x::TupleElement, itr::Tuple{Vararg{TupleElement}}) =
        in_tuple(x, itr, false)

    function in_tuple(x, @nospecialize(itr::Tuple), anymissing::Bool)
        @inline
        isempty(itr) && return anymissing ? missing : false
        v = (itr[1] == x)
        if ismissing(v)
            anymissing = true
        elseif v
            return true
        end
        return in_tuple(x, Base.tail(itr), anymissing)
    end
    # like Base, don't unroll long tuples
    in_tuple(x, itr::Base.Any32, ::Bool) = invoke(in, Tuple{Any,Any}, x, itr)
end

# Priority-lookup method table. On 1.11+ we re-export CompilerCaching's; the 1.10 copy
# (with the older `MethodMatchResult`-returning `findall` signature) lives in deprecated.jl.
@static if HAS_INTEGRATED_CACHE
    using CompilerCaching: StackedMethodTable
end

# Look up methods in each table in turn, then in Base. Unlike nesting `StackedMethodTable`s,
# this has the same type for every stack depth, so `GPUInterpreter` has one concrete type for
# all back-ends using the default `method_table_view`, and the inference specializations
# precompiled in GPUCompiler's own image are reused by every back-end.
struct MethodTableStack <: CC.MethodTableView
    world::UInt
    tables::Vector{Core.MethodTable}
end

CC.isoverlayed(table::MethodTableStack) = !isempty(table.tables)

@static if VERSION >= v"1.14.0-DEV.3088"
    stack_findall(@nospecialize(sig::Type), mt::Union{Nothing,Core.MethodTable}, world::UInt,
                  limit::Int, include_ambiguous::Bool) =
        CC._findall(sig, mt, world, limit, include_ambiguous)
else
    stack_findall(@nospecialize(sig::Type), mt::Union{Nothing,Core.MethodTable}, world::UInt,
                  limit::Int, ::Nothing) =
        CC._findall(sig, mt, world, limit)
end

# Equivalent to the nested `StackedMethodTable` lookup: accumulate matches from each table
# until one fully covers `sig`, falling back to Base if none does.
function stack_findall(@nospecialize(sig::Type), table::MethodTableStack, limit::Int,
                       include_ambiguous)
    acc = nothing
    for mt in table.tables
        result = stack_findall(sig, mt, table.world, limit, include_ambiguous)
        result === nothing && return nothing # too many matches
        acc = acc === nothing ? result : merge_lookup(acc, result)
        nr = CC.length(result)
        if nr >= 1 && CC.getindex(result, nr).fully_covers
            return acc, true
        end
    end
    result = stack_findall(sig, nothing, table.world, limit, include_ambiguous)
    result === nothing && return nothing
    overlayed = acc !== nothing && !CC.isempty(acc)
    return (acc === nothing ? result : merge_lookup(acc, result)), overlayed
end

merge_lookup(a::CC.MethodLookupResult, b::CC.MethodLookupResult) =
    CC.MethodLookupResult(
        CC.vcat(a.matches, b.matches),
        CC.WorldRange(CC.max(a.valid_worlds.min_world, b.valid_worlds.min_world),
                      CC.min(a.valid_worlds.max_world, b.valid_worlds.max_world)),
        a.ambig | b.ambig)

@static if VERSION >= v"1.14.0-DEV.3088"
    function CC.findall(@nospecialize(sig::Type), table::MethodTableStack;
                        limit::Int=-1, include_ambiguous::Bool=false)
        r = stack_findall(sig, table, limit, include_ambiguous)
        r === nothing ? nothing : r[1]
    end
elseif HAS_INTEGRATED_CACHE
    function CC.findall(@nospecialize(sig::Type), table::MethodTableStack; limit::Int=-1)
        r = stack_findall(sig, table, limit, nothing)
        r === nothing ? nothing : r[1]
    end
else
    # 1.10 wraps the lookup in a `MethodMatchResult` that records overlay use
    function CC.findall(@nospecialize(sig::Type), table::MethodTableStack; limit::Int=-1)
        r = stack_findall(sig, table, limit, nothing)
        r === nothing ? nothing : CC.MethodMatchResult(r[1], r[2])
    end
end

function CC.findsup(@nospecialize(sig::Type), table::MethodTableStack)
    min_world, max_world = typemin(UInt), typemax(UInt)
    for mt in table.tables
        match, valid_worlds = CC._findsup(sig, mt, table.world)
        min_world = max(min_world, valid_worlds.min_world)
        max_world = min(max_world, valid_worlds.max_world)
        if match !== nothing
            @static if HAS_INTEGRATED_CACHE
                return match, CC.WorldRange(min_world, max_world)
            else
                return match, CC.WorldRange(min_world, max_world), true
            end
        end
    end
    match, valid_worlds = CC._findsup(sig, nothing, table.world)
    min_world = max(min_world, valid_worlds.min_world)
    max_world = min(max_world, valid_worlds.max_world)
    @static if HAS_INTEGRATED_CACHE
        return match, CC.WorldRange(min_world, max_world)
    else
        return match, CC.WorldRange(min_world, max_world), false
    end
end

stack_method_tables(world::UInt, mts::Core.MethodTable...) =
    MethodTableStack(world, Core.MethodTable[mts...])

# the world a view looks methods up in, for the views we know
method_table_view_world(view::CC.MethodTableView) = typemax(UInt)
method_table_view_world(view::Union{CC.InternalMethodTable,CC.OverlayMethodTable,
                                    MethodTableStack,StackedMethodTable}) = view.world
@static if isdefined(CC, :CachedMethodTable)
    method_table_view_world(view::CC.CachedMethodTable) = method_table_view_world(view.table)
end


## interpreter

@static if VERSION >= v"1.11.0-DEV.1498"
    import Core.Compiler: get_inference_world
    using Base: get_world_counter
else
    import Core.Compiler: get_world_counter, get_world_counter as get_inference_world
end

if isdefined(Core.Compiler, :CachedMethodTable)
    using Core.Compiler: CachedMethodTable
    maybe_cached(mtv::CC.MethodTableView) = CachedMethodTable(mtv)
else
    maybe_cached(mtv::CC.MethodTableView) = mtv
end

get_method_table_view(world::UInt, mt::CC.MethodTable) = CC.OverlayMethodTable(world, mt)

# VERSION >= v"1.14.0-DEV.1691"
const INFERENCE_CACHE_TYPE = isdefined(CC, :InferenceCache) ? CC.InferenceCache : Vector{CC.InferenceResult}

"""
    GPUInterpreter

Foreign abstract interpreter that drives Julia inference for GPU compilation.

The interpreter is partitioned by an `owner` token (1.11+) or an in-process
`CodeCache` (1.10, see [`deprecated.jl`](deprecated.jl)). The owner is what
makes per-job CIs distinct in the integrated cache; together with the world
age it is all CompilerCaching needs to drive inference into the integrated
cache. Compilation results are not attached during inference at all — they
are attached lazily when looked up (see [`cached_results`](@ref)).
"""
struct GPUInterpreter{MTV<:CC.MethodTableView} <: CC.AbstractInterpreter
    world::UInt
    method_table_view::MTV

@static if HAS_INTEGRATED_CACHE
    owner::Any
else
    code_cache::CodeCache
end
    inf_cache::INFERENCE_CACHE_TYPE
    inf_params::CC.InferenceParams
    opt_params::CC.OptimizationParams

    always_inline::Bool

    # passes to run over the optimized Julia IR (see `julia_ir_passes`)
    julia_ir_passes::Tuple
end

@static if HAS_INTEGRATED_CACHE
function GPUInterpreter(world::UInt=Base.get_world_counter();
                        method_table_view::CC.MethodTableView,
                        owner::Any,
                        inf_params::CC.InferenceParams,
                        opt_params::CC.OptimizationParams,
                        always_inline::Bool=false,
                        julia_ir_passes::Tuple=())
    @assert world <= Base.get_world_counter()
    return GPUInterpreter{typeof(method_table_view)}(
        world, method_table_view, owner, INFERENCE_CACHE_TYPE(),
        inf_params, opt_params, always_inline, julia_ir_passes)
end

function GPUInterpreter(interp::GPUInterpreter;
                        world::UInt=interp.world,
                        method_table_view::CC.MethodTableView=interp.method_table_view,
                        owner::Any=interp.owner,
                        inf_cache::INFERENCE_CACHE_TYPE=interp.inf_cache,
                        inf_params::CC.InferenceParams=interp.inf_params,
                        opt_params::CC.OptimizationParams=interp.opt_params,
                        always_inline::Bool=interp.always_inline,
                        julia_ir_passes::Tuple=interp.julia_ir_passes)
    return GPUInterpreter{typeof(method_table_view)}(
        world, method_table_view, owner, inf_cache,
        inf_params, opt_params, always_inline, julia_ir_passes)
end

CC.cache_owner(interp::GPUInterpreter) = interp.owner

else # 1.10: in-process CodeCache

function GPUInterpreter(world::UInt=Base.get_world_counter();
                        method_table_view::CC.MethodTableView,
                        code_cache::CodeCache,
                        inf_params::CC.InferenceParams,
                        opt_params::CC.OptimizationParams,
                        always_inline::Bool=false,
                        julia_ir_passes::Tuple=())
    @assert world <= Base.get_world_counter()
    return GPUInterpreter{typeof(method_table_view)}(
        world, method_table_view, code_cache, Vector{CC.InferenceResult}(),
        inf_params, opt_params, always_inline, julia_ir_passes)
end

function GPUInterpreter(interp::GPUInterpreter;
                        world::UInt=interp.world,
                        method_table_view::CC.MethodTableView=interp.method_table_view,
                        code_cache::CodeCache=interp.code_cache,
                        inf_cache::Vector{CC.InferenceResult}=interp.inf_cache,
                        inf_params::CC.InferenceParams=interp.inf_params,
                        opt_params::CC.OptimizationParams=interp.opt_params,
                        always_inline::Bool=interp.always_inline,
                        julia_ir_passes::Tuple=interp.julia_ir_passes)
    return GPUInterpreter{typeof(method_table_view)}(
        world, method_table_view, code_cache, inf_cache,
        inf_params, opt_params, always_inline, julia_ir_passes)
end

CC.code_cache(interp::GPUInterpreter) = WorldView(interp.code_cache, interp.world)

end # HAS_INTEGRATED_CACHE

CC.InferenceParams(interp::GPUInterpreter) = interp.inf_params
CC.OptimizationParams(interp::GPUInterpreter) = interp.opt_params
#=CC.=#get_inference_world(interp::GPUInterpreter) = interp.world
CC.get_inference_cache(interp::GPUInterpreter) = interp.inf_cache

function CC.add_remark!(interp::GPUInterpreter, sv::CC.InferenceState, msg)
    @safe_debug "Inference remark during GPU compilation of $(sv.linfo): $msg"
end

CC.may_optimize(interp::GPUInterpreter) = true
CC.may_compress(interp::GPUInterpreter) = true
# before Julia 1.12, codegen looks up callees in our cache itself (see
# `compile_method_instance`), and re-infers those whose inferred source was discarded
# (non-inlineable functions with a non-compileable signature, e.g. `@nospecialize` helpers)
# with Julia's native interpreter, bypassing our method tables. keep the source of
# everything we infer there; later versions recover it using our interpreter.
CC.may_discard_trees(interp::GPUInterpreter) = VERSION >= v"1.12.0-DEV.1823"
@static if VERSION <= v"1.12.0-DEV.1531"
CC.verbose_stmt_info(interp::GPUInterpreter) = false
end
CC.method_table(interp::GPUInterpreter) = interp.method_table_view

# `Base.struct_subpadding`, which `reinterpret` branches on, is `:foldable`, but unresolved
# calls in its body taint it as possibly reaching an overlay (JuliaLang/julia#49518). It
# then isn't concretely evaluated for the device, and `reinterpret` of a tuple compiles to
# run-time calls (#712). Treat it as a consistent overlay instead, which assumes back-ends
# don't overlay the methods it calls with ones that compute something else.
# JuliaLang/julia#62771 rewrote it to fold on its own.
@static if VERSION < v"1.14.0-DEV.3035"
    function ignore_overlay_taint(result::CC.MethodCallResult)
        nonoverlayed = @static VERSION >= v"1.11-" ? CC.CONSISTENT_OVERLAY : true
        effects = CC.Effects(result.effects; nonoverlayed)
        fields = map(fieldnames(CC.MethodCallResult)) do name
            name === :effects ? effects : getfield(result, name)
        end
        return CC.MethodCallResult(fields...)
    end
end

# semi-concrete interepretation is broken with overlays (JuliaLang/julia#47349)
function CC.concrete_eval_eligible(interp::GPUInterpreter,
    @nospecialize(f), result::CC.MethodCallResult, arginfo::CC.ArgInfo, sv::CC.InferenceState)
    @static if VERSION < v"1.14.0-DEV.3035"
        if f === Base.struct_subpadding && !CC.is_nonoverlayed(result.effects)
            result = ignore_overlay_taint(result)
        end
    end
    ret = @invoke CC.concrete_eval_eligible(interp::CC.AbstractInterpreter,
        f::Any, result::CC.MethodCallResult, arginfo::CC.ArgInfo, sv::CC.InferenceState)
    if ret === :semi_concrete_eval
        return :none
    end
    return ret
end
function CC.concrete_eval_eligible(interp::GPUInterpreter,
    @nospecialize(f), result::CC.MethodCallResult, arginfo::CC.ArgInfo)
    ret = @invoke CC.concrete_eval_eligible(interp::CC.AbstractInterpreter,
        f::Any, result::CC.MethodCallResult, arginfo::CC.ArgInfo)
    ret === false && return nothing
    return ret
end

# Costs saturate at `MAX_INLINE_COST`, so raising the threshold cannot implement
# `always_inline`. Mark eligible sources cheap instead. Unlike #795's source-policy
# override, this preserves call-site guards and constant propagation (#797).
function force_inlineable(interp::GPUInterpreter, mi::MethodInstance,
                          declared_inline::Bool, declared_noinline::Bool,
                          @nospecialize(rt))
    interp.always_inline || return false
    declared_noinline && return false
    isa(mi.def, Method) || return false
    sig = Base.unwrap_unionall(mi.specTypes)
    (isa(sig, DataType) && sig.name === Tuple.name) || return false
    (declared_inline || rt !== Union{}) || return false
    return true
end
@static if isdefined(CC, :compute_inlining_cost)
    # 1.13+
    function CC.inline_cost_model(interp::GPUInterpreter, result::CC.InferenceResult,
                                  inline_flag::UInt8, ir::CC.IRCode)
        if force_inlineable(interp, result.linfo,
                            inline_flag === CC.SRC_FLAG_DECLARED_INLINE,
                            inline_flag === CC.SRC_FLAG_DECLARED_NOINLINE,
                            CC.widenslotwrapper(result.result))
            return CC.MIN_INLINE_COST
        end
        return @invoke CC.inline_cost_model(interp::CC.AbstractInterpreter,
            result::CC.InferenceResult, inline_flag::UInt8, ir::CC.IRCode)
    end
else
    # 1.10-1.12
    function CC.finish(interp::GPUInterpreter, opt::CC.OptimizationState,
                       ir::CC.IRCode, caller::CC.InferenceResult)
        ir = run_julia_ir_passes(interp.julia_ir_passes, interp, opt, ir)
        ret = @invoke CC.finish(interp::CC.AbstractInterpreter, opt::CC.OptimizationState,
                                ir::CC.IRCode, caller::CC.InferenceResult)
        src = opt.src
        if src isa CodeInfo &&
           force_inlineable(interp, opt.linfo, CC.is_declared_inline(src),
                            CC.is_declared_noinline(src), CC.widenslotwrapper(caller.result))
            CC.set_inlineable!(src, true)
        end
        return ret
    end
end


## overlay dependencies
#
# Julia only records that a call depends on the absence of a method when the methods it
# found do not fully cover the call. A call that misses in the overlay tables and resolves
# to a method in a later table or in Base's table thus has no dependency on the overlay
# tables, and adding an overlay later does not invalidate it (JuliaGPU/GPUCompiler.jl#207).
# Record that dependency for every method lookup when inference finishes a function.
#
# Only from Julia 1.14 on, which keeps these backedges in a hash table
# (JuliaLang/julia#62733). Before, Julia keeps them in lists (one per type name on 1.12 and
# 1.13, one per method table on older versions) which it scans linearly on every insertion.
# With one backedge per call, the lists grow with all code compiled, making compilation
# quadratic. There, adding an overlay does not invalidate code that called the method it
# overrides.
#
# These dependencies are recorded by `record_overlay_lookup!` and
# `add_overlay_dependencies!`. This is a stopgap. Either Julia tracks overlay lookups itself
# (JuliaLang/julia#64726, #64727), or we need to verify our own forward edges instead of
# relying on Julia's backedges (JuliaLang/julia#63959).

# the overlay tables a method table view consults before Base's, from most to least
# specific, or `nothing` for views that may do something else
overlay_tables(mtv::CC.MethodTableView) = nothing
overlay_tables(mtv::CC.InternalMethodTable) = ()
@static if isdefined(CC, :CachedMethodTable)
    overlay_tables(mtv::CC.CachedMethodTable) = overlay_tables(mtv.table)
end
overlay_tables(mtv::CC.OverlayMethodTable) = (mtv.mt,)
function overlay_tables(mtv::StackedMethodTable)
    tables = overlay_tables(mtv.parent)
    return tables === nothing ? nothing : (mtv.mt, tables...)
end
overlay_tables(mtv::MethodTableStack) = (mtv.tables...,)

@static if isdefined(CC, :ForwardToBackedgeIterator)

# Make code with forward edges `edges` depend on no method being added for `sig` to the
# overlay tables `tables`.
#
# On 1.12+, such a missing-method edge is a `(sig, Core.methodtable)` pair in the forward
# edges. These backedges are kept globally and checked when inserting into any method table,
# overlay tables included, so a single edge covers all of them.
function record_overlay_lookup!(edges::Vector{Any}, @nospecialize(sig), tables::Tuple)
    for j in 2:length(edges)
        edges[j] === Core.methodtable && edges[j-1] == sig && return
    end
    push!(edges, sig, Core.methodtable)
    return
end

@static if VERSION >= v"1.14-"

# record all overlay lookups in one pass over `edges`
function add_overlay_dependencies!(edges::Vector{Any}, tables::Tuple)
    sigs = Any[]
    # identity suffices here as Julia deduplicates backedges by `==`
    recorded = Base.IdSet{Any}()
    i = 1
    while i <= length(edges)
        item = edges[i]
        if item isa Int             # a lookup: count, signature, then the matches
            push!(sigs, edges[i+1])
            i += 2 + abs(item)
        elseif item isa CodeInstance
            push!(sigs, CC.get_ci_mi(item).specTypes)
            i += 1
        elseif item isa MethodInstance
            push!(sigs, item.specTypes)
            i += 1
        elseif item isa Type        # an `invoke` signature, or a missing-method edge
            if edges[i+1] === Core.methodtable
                push!(recorded, item)
            else
                push!(sigs, item)
            end
            i += 2
        else                        # bindings, methods
            i += 1
        end
    end
    for sig in sigs
        sig in recorded && continue
        push!(recorded, sig)
        push!(edges, sig, Core.methodtable)
    end
    return
end

function CC.finish!(interp::GPUInterpreter, caller::CC.InferenceState,
                    validation_world::UInt, time_before::UInt64)
    tables = overlay_tables(interp.method_table_view)
    if tables !== nothing && !isempty(tables)
        # the optimizer shares and extends the frame's edges, so add to the final ones
        opt = caller.result.src
        edges = opt isa CC.OptimizationState ? opt.inlining.edges : caller.edges
        add_overlay_dependencies!(edges, tables)
    end
    return @invoke CC.finish!(interp::CC.AbstractInterpreter, caller::CC.InferenceState,
                              validation_world::UInt, time_before::UInt64)
end

end

else

# Make code with edges `edges` depend on no method being added for `sig` to the overlay
# tables `tables`. (Only used for the few lookups of binding overlay declarations.)
#
# Before 1.12, such a missing-method edge is a `(mt, sig)` pair, and its backedge is kept in
# that table, so we need one for every overlay table.
function record_overlay_lookup!(edges::Vector{Any}, @nospecialize(sig), tables::Tuple)
    for mt in tables
        exists = false
        for j in 1:length(edges)-1
            if edges[j] === mt && edges[j+1] == sig
                exists = true
                break
            end
        end
        exists || push!(edges, mt, sig)
    end
    return
end

end


## Julia IR passes

# run Julia IR passes (see `julia_ir_passes`) on the IR of a function, as optimized by Julia.
# this is independent of the interpreter, so that other interpreters compiling for GPUCompiler
# jobs can run the job's passes too.
function run_julia_ir_passes(passes::Tuple, interp::CC.AbstractInterpreter,
                             opt::CC.OptimizationState, ir::CC.IRCode)
    for pass in passes
        ir = pass(interp, opt, ir)::CC.IRCode
    end
    return ir
end

# Julia's optimizer hands its final IR of every function to `finish` (1.10-1.12, overridden
# above) or `finishopt!` (1.13+), which determine inlineability and store the IR for inlining
# into callers, caching and code generation. that is where we run the passes.
@static if isdefined(CC, :finishopt!)
    # `finishopt!` was introduced together with `compute_inlining_cost`, which selects the
    # `inline_cost_model` override above instead of the `finish` one
    function CC.finishopt!(interp::GPUInterpreter, opt::CC.OptimizationState, ir::CC.IRCode)
        ir = run_julia_ir_passes(interp.julia_ir_passes, interp, opt, ir)
        return @invoke CC.finishopt!(interp::CC.AbstractInterpreter,
                                     opt::CC.OptimizationState, ir::CC.IRCode)
    end
end

@static if hasfield(CC.InstructionStream, :stmt)
    ir_stmts(ir::CC.IRCode) = ir.stmts.stmt
else
    ir_stmts(ir::CC.IRCode) = ir.stmts.inst
end

# remove the statements a pass made dead: `compact!` removes unused statements whose effects
# allow it, transitively, and `adce_pass!` also dead phi cycles (as Julia's own pipeline does)
function julia_ir_dce!(ir::CC.IRCode, opt::CC.OptimizationState)
    ir = CC.compact!(ir)
    res = CC.adce_pass!(ir, opt.inlining)
    if res isa CC.IRCode    # 1.10
        ir = CC.compact!(res, true)
    else                    # 1.11+: `ir => made_changes`
        ir, made_changes = res
        made_changes && (ir = CC.compact!(ir, true))
    end
    return ir
end

# replace the argument of every `throw` by `nothing`
#
# Targets that cannot throw (see `can_throw`) lower `throw` to an exception report that does
# not look at the thrown value (see `lower_throw!`), so building that value is wasted work.
# Worse, it often survives: Julia does not inline into throw blocks, exception constructors
# allocate (e.g. `InexactError`'s boxed `args` tuple) through the device allocator, which LLVM
# cannot remove, and Julia's GC lowering puts atomic orderings on the stores into such dead
# objects that some back-ends cannot express. Without the use, Julia's DCE removes every
# construction whose effects it proved `removable_if_unused`, which covers the exceptions Base
# throws with lazily-built messages. Constructions that are not proven removable, like eagerly
# building a message string, stay.
function drop_throw_arguments!(::CC.AbstractInterpreter, opt::CC.OptimizationState,
                               ir::CC.IRCode)
    stmts = ir_stmts(ir)
    changed = false
    for i in eachindex(stmts)
        stmt = stmts[i]
        (stmt isa Expr && stmt.head === :call && length(stmt.args) == 2) || continue
        stmt.args[2] === nothing && continue
        CC.singleton_type(CC.argextype(stmt.args[1], ir)) === Core.throw || continue
        stmts[i] = Expr(:call, stmt.args[1], nothing)
        changed = true
    end
    return changed ? julia_ir_dce!(ir, opt) : ir
end


## driving inference and walking callees

# Drive type inference on `mi` using `interp`. On 1.11+ this is `CompilerCaching.typeinf!`,
# which (on 1.12+) recursively walks callees so their CIs carry stored source for
# `CompilerCaching.get_codeinfos` to read back into the `jl_emit_native` payload. Returns
# the root `CodeInstance` (or `nothing` if inference failed).
#
# This only relies on the `AbstractInterpreter` interface, so that back-ends can provide
# their own interpreter through `get_interpreter`.
@static if HAS_INTEGRATED_CACHE
    drive_inference!(interp::CC.AbstractInterpreter, mi::MethodInstance) =
        CompilerCaching.typeinf!(interp, mi)
else
    # 1.10: an inline copy that talks to the per-interpreter `CodeCache` instead of the
    # integrated one. Returns `nothing` (no integrated CI to hand back; the caller
    # fetches via `code_cache(interp)`).
    function drive_inference!(interp::CC.AbstractInterpreter, mi::MethodInstance)
        src = CC.typeinf_ext_toplevel(interp, mi)
        @assert src !== nothing "Inference of $mi failed"

        # For const-return CIs the inference result wasn't recorded — set it from the
        # returned source so callers re-using the CI don't need to re-infer.
        world = get_inference_world(interp)
        wvc = WorldView(CC.code_cache(interp), world, world)
        if CC.haskey(wvc, mi)
            ci = CC.getindex(wvc, mi)
            if ci.inferred === nothing
                @atomic ci.inferred = src
            end
        end
        return nothing
    end
end


## codegen/inference integration

const HAS_LLVM_GET_CIS = (
    VERSION >= v"1.13.0-DEV.1120" || (
        Libdl.dlsym(
            unsafe_load(cglobal(:jl_libjulia_handle, Ptr{Cvoid})), :jl_get_llvm_cis, throw_error = false
        ) !== nothing
    )
)

# JuliaLang/julia#62303 added a `ci_order` argument to `jl_emit_native`, together with the
# `jl_get_llvm_mi_cache_order` export; JuliaLang/julia#65269 removed both again. That
# happened on 1.14 pre-releases and on master, and the revert is being backported, so
# detect the export instead of trying to enumerate the affected versions.
const JL_EMIT_NATIVE_TAKES_CI_ORDER = Libdl.dlsym(
    unsafe_load(cglobal(:jl_libjulia_handle, Ptr{Cvoid})), :jl_get_llvm_mi_cache_order, throw_error = false
) !== nothing

@enum CompilationPolicy::Cint begin
    CompilationPolicyDefault = 0
    CompilationPolicyExtern = 1
end

"""
    precompile(job::CompilerJob)

Compile the GPUCompiler job. In particular this will run inference using the foreign
abstract interpreter.
"""
function Base.precompile(@nospecialize(job::CompilerJob))
    if job.source.def.primary_world > job.world
        error("Cannot compile $(latest_string(job.source)) for world $(job.world); method is only valid from world $(job.source.def.primary_world) onwards")
    end
    invoke_compiler(job) do job
        Dynamic.drive_inference!(Dynamic.get_interpreter(job), job.source)
    end
    return true
end


## code coverage

# When the host process runs with `--code-coverage`, lowered code contains
# `:code_coverage_effect` expressions, which the compiler only inserts for code that is
# actually being tracked. Device code cannot count executions, as it cannot call into the
# Julia runtime, so instead we mark those lines as visited when compiling them: Coverage of
# device code thus means "this code was compiled", with counts reflecting the number of
# compilations rather than executions.
function coverage_visit_line(@nospecialize(file), line::Integer)
    file isa Symbol || return
    filename = String(file)
    (isempty(filename) || line <= 0) && return
    ccall(:jl_coverage_visit_line, Cvoid, (Cstring, Csize_t, Cint),
          filename, ncodeunits(filename), line)
    return
end

function record_coverage(mi::MethodInstance, src::CodeInfo)
    tracked = false
    for (pc, stmt) in enumerate(src.code)
        (stmt isa Expr && stmt.head === :code_coverage_effect) || continue
        tracked = true
        @static if VERSION >= v"1.12-"
            scopes = Base.IRShow.buildLineInfoNode(src.debuginfo, nothing, pc)
            isempty(scopes) && continue
            loc = scopes[end]   # innermost scope, i.e., the inlined callee
            file, line = loc.file, loc.line
        else
            lineidx = src.codelocs[pc]
            lineidx == 0 && continue
            loc = src.linetable[lineidx]::Core.LineInfoNode
            file, line = loc.file, loc.line
        end
        coverage_visit_line(file, line)
    end

    # the definition (signature) line isn't a `:code_coverage_effect`; Julia's codegen
    # visits it separately at the prologue. Mirror that, gated on the body being tracked,
    # or the signature reads as missed while the body is hit.
    if tracked
        def = mi.def
        if def isa Method
            coverage_visit_line(def.file, def.line)
        end
    end
    return
end

# the codegen lookup callback for platforms without closure `@cfunction` support, used
# before Julia 1.12.0-DEV.1823. as process-wide state, it relies on `@locked` holding the
# codegen lock, which it no longer does on some development versions before that.
const _method_instances = Ref{Any}()
const _lookup_cache = Ref{Any}()
function _lookup_fun(mi, min_world, max_world)
    push!(_method_instances[], mi)
    lookup_ci(_lookup_cache[], mi, min_world, max_world)
end

# Resolve a `(MI, world)` to a CodeInstance, on whatever cache shape we have:
# `WorldView{CodeCache}` on 1.10, an `owner` token on 1.11+.
@static if HAS_INTEGRATED_CACHE
function lookup_ci(owner, mi::MethodInstance, min_world::UInt, max_world::UInt)
    @static if VERSION >= v"1.14-"
        wvc = CC.InternalCodeCache(owner, CC.WorldRange(min_world, max_world))
    else
        wvc = WorldView(CC.InternalCodeCache(owner), CC.WorldRange(min_world, max_world))
    end
    return CC.get(wvc, mi, nothing)
end
else
function lookup_ci(cache::CodeCache, mi::MethodInstance, min_world::UInt, max_world::UInt)
    wvc = WorldView(cache, min_world, max_world)
    ci = CC.get(wvc, mi, nothing)
    if ci !== nothing && ci.inferred === nothing
        # rettype-only CI without source — pretend we don't have it so we re-infer
        return nothing
    end
    return ci
end
end

# Julia before 1.12 casts pointers into `jl_small_typeof` to the generic address space with a
# `bitcast`: for constant references to small-tagged types in imaging mode, as used during
# precompilation (fixed in 1.11 by JuliaLang/julia#51517), and when looking up the type of a
# boxed value (fixed in 1.12). That's invalid IR on targets that put globals in another
# address space, like SPIR-V, so turn those bitcasts into address space casts.
function fix_small_typeof_casts!(mod::LLVM.Module)
    haskey(mod.globals, "jl_small_typeof") || return false

    function isaddrspacechange(val)
        isa(val, LLVM.ConstantExpr) && val.opcode == LLVM.Opcode.BitCast ||
            isa(val, LLVM.BitCastInst) || return false
        src_typ = first(val.operands).value_type
        dst_typ = val.value_type
        return isa(src_typ, LLVM.PointerType) && isa(dst_typ, LLVM.PointerType) &&
               src_typ.addrspace != dst_typ.addrspace
    end

    # find the bad casts first, looking through the GEPs that index the table
    casts = LLVM.Value[]
    worklist = LLVM.Value[mod.globals["jl_small_typeof"]]
    while !isempty(worklist)
        val = pop!(worklist)
        for use in val.uses
            usr = use.user
            if isaddrspacechange(usr)
                push!(casts, usr)
            elseif isa(usr, LLVM.GetElementPtrInst) || isa(usr, LLVM.BitCastInst) ||
                   isa(usr, LLVM.ConstantExpr) &&
                   usr.opcode in (LLVM.Opcode.GetElementPtr, LLVM.Opcode.BitCast)
                push!(worklist, usr)
            end
        end
    end

    for cast in unique(casts)
        src = first(cast.operands)
        typ = cast.value_type
        if isa(cast, LLVM.ConstantExpr)
            replace_uses!(cast, const_addrspacecast(src, typ))
        else
            @dispose builder=IRBuilder() begin
                position!(builder, LLVM.before(cast))    # also picks up its debug location
                replace_uses!(cast, addrspacecast!(builder, src, typ))
            end
            erase!(cast)
        end
    end
    return !isempty(casts)
end

# set the value of a module flag, keeping the behavior if it already exists
function set_module_flag!(mod::LLVM.Module, name::String, value::Integer)
    md = Metadata(ConstantInt(Int32(value)))
    if haskey(mod.flags, name)
        flags = mod.metadata["llvm.module.flags"].operands
        for i in 1:length(flags)
            behavior, key, _ = flags[i].operands
            String(key) == name && (flags[i] = MDNode(Metadata[behavior, key, md]))
        end
    else
        mod.flags[name, LLVM.ModuleFlagBehavior.Warning] = md
    end
    return
end

# Julia's runtime symbol lookup passes the library-handle global directly to
# jl_load_and_lookup, whose third parameter is a generic pointer. On targets with a
# nonzero global address space (e.g. GCN or SPIR-V), that produces invalid IR before optimization.
# TODO: version-gate once JuliaLang/julia#63715 lands in 1.14 and is backported to 1.13.
function fix_runtime_lookup_casts!(mod::LLVM.Module)
    changed = false
    for name in ("jl_load_and_lookup", "ijl_load_and_lookup")
        haskey(mod.functions, name) || continue
        fn = mod.functions[name]
        typ = fn.function_type.parameters[3]
        for user in fn.users
            user isa LLVM.CallInst || continue
            user.called_operand == fn || continue
            arg = user.arguments[3]
            arg.value_type == typ && continue
            arg isa LLVM.GlobalVariable || continue
            user.arguments[3] = const_addrspacecast(arg, typ)
            changed = true
        end
    end
    return changed
end

# Julia has no API to free native code without dumping it, but dumping it without any
# outputs frees it as well.
function free_native_code(native_code::Ptr{Cvoid})
    @static if false
        # TODO: enable on the version of Julia that adds `jl_free_native`
        #       (JuliaLang/julia#63960), which doesn't rely on that implementation detail.
        @ccall jl_free_native(native_code::Ptr{Cvoid})::Cvoid
    elseif VERSION >= v"1.14.0-DEV.2885"
        @ccall jl_dump_native(native_code::Ptr{Cvoid},
                              C_NULL::Cstring, C_NULL::Cstring, C_NULL::Cstring, C_NULL::Cstring,
                              C_NULL::Ptr{Cvoid}, 0::UInt32, C_NULL::Cstring,
                              C_NULL::Ptr{Cvoid})::Cvoid
    elseif VERSION >= v"1.11.0-DEV.384"
        @ccall jl_dump_native(native_code::Ptr{Cvoid},
                              C_NULL::Cstring, C_NULL::Cstring, C_NULL::Cstring, C_NULL::Cstring,
                              C_NULL::Ptr{Cvoid}, C_NULL::Ptr{Cvoid},
                              C_NULL::Ptr{Cvoid})::Cvoid
    else
        @ccall jl_dump_native(native_code::Ptr{Cvoid},
                              C_NULL::Cstring, C_NULL::Cstring, C_NULL::Cstring, C_NULL::Cstring,
                              C_NULL::Ptr{Cvoid}, C_NULL::Ptr{Cvoid})::Cvoid
    end
end

# Replace the functions emitted for `dup` by those of `kept`, two `compiled` entries for the
# same method instance, if their CodeInstances share an ABI (as in Julia's `jl_is_ci_equiv`).
# Otherwise both copies stay, but only `kept` is recorded in `compiled`.
function merge_functions!(mod::LLVM.Module, kept, dup)
    kept.ci.rettype === dup.ci.rettype || return
    names = ((kept.func, dup.func), (kept.specfunc, dup.specfunc))
    for (k, d) in names
        (k === nothing) == (d === nothing) || return
        k === nothing && continue
        mod.functions[k].function_type == mod.functions[d].function_type || return
    end
    for (k, d) in names
        (d === nothing || k == d) && continue
        f = mod.functions[d]
        replace_uses!(f, mod.functions[k])
        erase!(f)
    end
end

function compile_method_instance(@nospecialize(job::CompilerJob))
    if job.source.def.primary_world > job.world
        error("Cannot compile $(latest_string(job.source)) for world $(job.world); method is only valid from world $(job.source.def.primary_world) onwards")
    end

    # drive inference
    interp = Dynamic.get_interpreter(job)
    root_ci = Dynamic.drive_inference!(interp, job.source)

    # the cache handle for callback lookups: an owner token on 1.11+, a CodeCache on 1.10
    cache_handle = @static if HAS_INTEGRATED_CACHE
        Dynamic.cache_owner(job)
    else
        CC.code_cache(interp).cache
    end

    # gather (CI, CodeInfo) pairs for jl_emit_native (1.12+).
    codeinfo_pairs = if VERSION >= v"1.12.0-DEV.1823" && root_ci !== nothing
        Dynamic.get_codeinfos(interp, root_ci)
    else
        nothing
    end

    # record line coverage of all compiled code (on older versions of Julia, where
    # inference does not return sources, this happens after codegen instead)
    if Base.JLOptions().code_coverage != 0 && codeinfo_pairs !== nothing
        for (ci′, src) in codeinfo_pairs
            record_coverage(ci′.def::MethodInstance, src::CodeInfo)
        end
    end

    # create a callback to look-up function in our cache,
    # and keep track of the method instances we needed.
    method_instances = []
    lookup_cb = @static if VERSION < v"1.12.0-DEV.1823"
        if Sys.ARCH == :x86 || Sys.ARCH == :x86_64
            function lookup_fun(mi, min_world, max_world)
                push!(method_instances, mi)
                lookup_ci(cache_handle, mi, min_world, max_world)
            end
            @cfunction($lookup_fun, Any, (Any, UInt, UInt))
        else
            _lookup_cache[] = cache_handle
            _method_instances[] = method_instances
            @cfunction(_lookup_fun, Any, (Any, UInt, UInt))
        end
    else
        # `jl_emit_native` takes CodeInstances directly and does not need a lookup callback.
        # Avoid creating one: a closure `@cfunction` lowers to `llvm.init.trampoline`, which
        # with LLVM 22 marks the object's `.note.GNU-stack` as executable, and lld 22 then
        # refuses to link the pkgimage (`requires an executable stack`).
        nothing
    end

    # set-up the compiler interface
    debug_info_kind = Dynamic.llvm_debug_info(job)
    cgparams = (;
        track_allocations  = false,
        code_coverage      = false,
        prefer_specsig     = true,
        gnu_pubnames       = false,
        debug_info_kind    = Cint(debug_info_kind),
        safepoint_on_entry = Dynamic.can_safepoint(job),
        gcstack_arg        = false)
    if VERSION >= v"1.11"
        # defaults to the session's `-g` level, which can mismatch the job's emission kind.
        # always emit locations, as validation errors use them.
        cgparams = (; debug_info_level = Cint(max(1, job.config.debug_level)), cgparams...)
    end
    if VERSION < v"1.12.0-DEV.1667"
        cgparams = (; lookup = Base.unsafe_convert(Ptr{Nothing}, lookup_cb), cgparams... )
    end
    if v"1.12.0-DEV.2126" <= VERSION < v"1.13-" || VERSION >= v"1.13.0-DEV.285"
        cgparams = (; force_emit_all = true , cgparams...)
    end
    params = Base.CodegenParams(; cgparams...)

    # Looking up the data layout can take a Julia lock and resume on a different
    # thread. Do this before wrapping the module, so we never yield while holding
    # the thread-owned mutex of an ORC context.
    triple = Dynamic.llvm_triple(job.config.target)
    dl = julia_datalayout(job.config.target)
    mod = LLVM.Module("start")
    mod.triple = triple
    if dl !== nothing
        @dispose dl=dl begin
            mod.datalayout = dl
        end
    end
    ts_mod = ThreadSafeModule(mod)
    GC.@preserve lookup_cb begin
        # the native code moves the module out of `ts_mod` into a thread-safe module of its
        # own (or, from Julia 1.14, uses `ts_mod` as is), which `jl_get_llvm_module` returns.
        native_code = if VERSION >= v"1.12.0-DEV.1823"
            codeinfos = Any[]
            for (ci′, src) in codeinfo_pairs
                # each item in the list is a CodeInstance followed by a CodeInfo
                # indicating something to compile
                push!(codeinfos, ci′::CodeInstance)
                push!(codeinfos, src::CodeInfo)
            end
            if JL_EMIT_NATIVE_TAKES_CI_ORDER
                @ccall jl_emit_native(codeinfos::Vector{Any}, C_NULL::Ptr{Cvoid}, ts_mod::LLVM.API.LLVMOrcThreadSafeModuleRef, Ref(params)::Ptr{Base.CodegenParams}, #=extern linkage=# false::Cint)::Ptr{Cvoid}
            else
                @ccall jl_emit_native(codeinfos::Vector{Any}, ts_mod::LLVM.API.LLVMOrcThreadSafeModuleRef, Ref(params)::Ptr{Base.CodegenParams}, #=extern linkage=# false::Cint)::Ptr{Cvoid}
            end
        elseif VERSION >= v"1.12.0-DEV.1667"
            ccall(:jl_create_native, Ptr{Cvoid},
                (Vector{MethodInstance}, LLVM.API.LLVMOrcThreadSafeModuleRef, Ptr{Base.CodegenParams}, Cint, Cint, Cint, Csize_t, Ptr{Cvoid}),
                [job.source], ts_mod, Ref(params), CompilationPolicyExtern, #=imaging mode=# 0, #=external linkage=# 0, job.world, Base.unsafe_convert(Ptr{Nothing}, lookup_cb))
        else
            ccall(:jl_create_native, Ptr{Cvoid},
                (Vector{MethodInstance}, LLVM.API.LLVMOrcThreadSafeModuleRef, Ptr{Base.CodegenParams}, Cint, Cint, Cint, Csize_t),
                [job.source], ts_mod, Ref(params), CompilationPolicyExtern, #=imaging mode=# 0, #=external linkage=# 0, job.world)
        end
        @assert native_code != C_NULL

        llvm_mod_ref =
            ccall(:jl_get_llvm_module, LLVM.API.LLVMOrcThreadSafeModuleRef,
                  (Ptr{Cvoid},), native_code)
        @assert llvm_mod_ref != C_NULL
        llvm_ts_mod = ThreadSafeModule(llvm_mod_ref; borrowed=true)

        # take the module out of the native code. the queries below only use the native
        # code's tables of functions and global variables, which point into the module.
        llvm_mod = @static if LLVM.version() >= v"16"
            LLVM.unsafe_take_module!(llvm_ts_mod)
        else
            # LLVM 15 (Julia 1.10) can't move the module out of a thread-safe module, so we
            # borrow it, and hand out a copy once we're done with the native code.
            LLVM.unsafe_module(llvm_ts_mod)
        end
    end

    # Older Julia merges the per-CodeInstance modules in pointer order; restore emission
    # order so the layout we hand downstream is the same in every session.
    @static if VERSION < v"1.13.0-rc4"
        canonicalize_module_layout!(llvm_mod)
    end

    @static if VERSION < v"1.12-"
        fix_small_typeof_casts!(llvm_mod)
    end

    fix_runtime_lookup_casts!(llvm_mod)

    # declare the debug info we emit only now: Julia gives modules it creates its own DWARF
    # version, and links some into ours, e.g. "globals" with the globals that look up C
    # functions (1.11 to 1.13). LLVM warns when that conflicts with what our module declares.
    set_module_flag!(llvm_mod, "Dwarf Version", Dynamic.dwarf_version(job.config.target))
    set_module_flag!(llvm_mod, "Debug Info Version", DEBUG_METADATA_VERSION())

    # Since Julia 1.13, the caller is responsible for initializing global variables that
    # point to global values or bindings with their address in memory. Similarly on earlier
    # versions where `HAS_LLVM_GVS_GLOBALS` is true (see
    # https://github.com/JuliaGPU/GPUCompiler.jl/issues/753).
    gvs = nothing
    inits = nothing
    @static if VERSION >= v"1.13.0-DEV.623"
        num_gvars = Ref{Csize_t}(0)
        @ccall jl_get_llvm_gvs(native_code::Ptr{Cvoid}, num_gvars::Ptr{Csize_t},
            C_NULL::Ptr{Cvoid}
        )::Nothing
        gvs = Vector{Ptr{LLVM.API.LLVMOpaqueValue}}(undef, num_gvars[])
        @ccall jl_get_llvm_gvs(native_code::Ptr{Cvoid}, num_gvars::Ptr{Csize_t},
            gvs::Ptr{LLVM.API.LLVMOpaqueValue}
        )::Nothing

        inits = Vector{Ptr{Cvoid}}(undef, num_gvars[])
        @ccall jl_get_llvm_gv_inits(native_code::Ptr{Cvoid}, num_gvars::Ptr{Csize_t},
                                    inits::Ptr{Cvoid})::Nothing
    elseif HAS_LLVM_GVS_GLOBALS
        if VERSION >= v"1.12.0-DEV.1703"
            num_gvars = Ref{Csize_t}(0)
            @ccall jl_get_llvm_gvs(native_code::Ptr{Cvoid}, num_gvars::Ptr{Csize_t},
                C_NULL::Ptr{Cvoid}
            )::Nothing
            gvs = Vector{Ptr{LLVM.API.LLVMOpaqueValue}}(undef, num_gvars[])
            @ccall jl_get_llvm_gvs_globals(native_code::Ptr{Cvoid}, num_gvars::Ptr{Csize_t},
                gvs::Ptr{LLVM.API.LLVMOpaqueValue}
            )::Nothing
            inits = Vector{Ptr{Cvoid}}(undef, num_gvars[])
            @ccall jl_get_llvm_gvs(native_code::Ptr{Cvoid}, num_gvars::Ptr{Csize_t},
                inits::Ptr{Cvoid}
            )::Nothing
        else
            gvs = get_llvm_global_vars(native_code)
            inits = get_llvm_global_inits(native_code)
        end
    end

    # Map global variables to their rooted Julia values without embedding addresses in IR.
    gv_to_value = Dict{String, Ptr{Cvoid}}()
    if gvs === nothing
        # Without a reliable GV table, recover addresses from existing initializers. Julia
        # before 1.10.11 leaves them null when generating output (e.g. during precompilation)
        # and offers no way to look up their values, so those globals stay null (see #753).
        for gv in llvm_mod.globals
            if !haskey(gv.metadata, "julia.constgv")
                continue
            end
            val = gv.initializer
            if val === nothing
                continue
            end
            while isa(val, LLVM.ConstantExpr)
                if in(val.opcode, (LLVM.Opcode.BitCast, LLVM.Opcode.PtrToInt, LLVM.Opcode.AddrSpaceCast, LLVM.Opcode.IntToPtr))
                    val = val.operands[1]
                    continue
                end
                break
            end
            if isa(val, LLVM.ConstantInt)
                gv_to_value[gv.name] = reinterpret(Ptr{Cvoid}, convert(UInt, val))
            end
        end
    else
        @assert inits !== nothing
        for (gv_ref, init) in zip(gvs, inits)
            gv = GlobalVariable(gv_ref)
            gv_to_value[gv.name] = init
        end
        # Discard session addresses. Declarations survive optimization until relocation
        # lowering; null definitions could be folded away first.
        for gv in llvm_mod.globals
            haskey(gv_to_value, gv.name) || continue
            gv.initializer = nothing
            gv.linkage = LLVM.Linkage.External
        end
    end

    code_instances = CodeInstance[]

    if HAS_LLVM_GET_CIS
        # on sufficiently recent versions of Julia, we can query the CIs compiled.
        num_cis = Ref{Csize_t}(0)
        @ccall jl_get_llvm_cis(native_code::Ptr{Cvoid}, num_cis::Ptr{Csize_t},
                               C_NULL::Ptr{Cvoid})::Nothing
        resize!(code_instances, num_cis[])
        @ccall jl_get_llvm_cis(native_code::Ptr{Cvoid}, num_cis::Ptr{Csize_t},
            code_instances::Ptr{Cvoid}
        )::Nothing
    elseif VERSION >= v"1.12.0-DEV.1703"
        # slightly older versions of Julia used MIs directly
        num_mis = Ref{Csize_t}(0)
        @ccall jl_get_llvm_mis(native_code::Ptr{Cvoid}, num_mis::Ptr{Csize_t},
                               C_NULL::Ptr{Cvoid})::Nothing
        resize!(method_instances, num_mis[])
        @ccall jl_get_llvm_mis(native_code::Ptr{Cvoid}, num_mis::Ptr{Csize_t},
                               method_instances::Ptr{Cvoid})::Nothing
    end

    if !HAS_LLVM_GET_CIS
        for mi in method_instances
            ci′ = lookup_ci(cache_handle, mi, job.world, job.world)
            ci′ === nothing && continue

            llvm_func_idx = Ref{Int32}(-1)
            llvm_specfunc_idx = Ref{Int32}(-1)
            ccall(
                :jl_get_function_id, Nothing,
                (Ptr{Cvoid}, Any, Ptr{Int32}, Ptr{Int32}),
                native_code, ci′, llvm_func_idx, llvm_specfunc_idx
            )
            if llvm_func_idx[] == -1
                continue
            end
            push!(code_instances, ci′)
        end
    else
        # `jl_get_llvm_cis` can report stale CIs that no longer cover the world
        # this job was compiled in. The explicit cache lookup path already filters
        # by world; do the same here before de-duplicating by MI.
        filter!(code_instances) do ci′
            ci′.min_world <= job.world <= ci′.max_world
        end

        # `jl_get_llvm_cis` may return CIs belonging to several foreign interpreters as
        # well as a native owner-less CI for the same MI. Keep only this job's owner, and
        # retain an owner-less CI only when this job has no owned entry for that method.
        # Treating every non-nothing owner as ours breaks when multiple GPU back-ends are
        # loaded in the same process and eventually creates duplicate compiled entries.
        owner = Dynamic.cache_owner(job)
        owned_mis = Set{MethodInstance}()
        for ci′ in code_instances
            if ci′.owner === owner
                push!(owned_mis, ci′.def::MethodInstance)
            end
        end
        filter!(code_instances) do ci′
            return ci′.owner === owner ||
                   (ci′.owner === nothing && ci′.def ∉ owned_mis)
        end
    end

    unique!(code_instances)

    # record line coverage of all compiled code (on newer versions of Julia, this happens
    # based on the sources returned by inference instead)
    if Base.JLOptions().code_coverage != 0 && codeinfo_pairs === nothing
        for ci in code_instances
            src = ci.inferred
            if src isa String
                src = Base._uncompressed_ir(ci, src)
            end
            if src isa CodeInfo
                record_coverage(ci.def::MethodInstance, src)
            end
        end
    end

    resize!(method_instances, length(code_instances))
    for (i, ci′) in enumerate(code_instances)
        method_instances[i] = ci′.def::MethodInstance
    end

    # process all compiled method instances
    sources = IdDict{CodeInstance,CodeInfo}()
    if codeinfo_pairs !== nothing && job.config.validate
        for (ci′, src) in codeinfo_pairs
            sources[ci′] = src
        end
    end
    compiled = Dict()
    function compiled_entry(ci′::CodeInstance; required::Bool=true)
        llvm_func_idx = Ref{Int32}(-1)
        llvm_specfunc_idx = Ref{Int32}(-1)
        ccall(:jl_get_function_id, Nothing,
              (Ptr{Cvoid}, Any, Ptr{Int32}, Ptr{Int32}),
              native_code, ci′, llvm_func_idx, llvm_specfunc_idx)
        if llvm_func_idx[] == -1 && llvm_specfunc_idx[] == -1
            required && error("Static compilation failed")
            return nothing
        end

        # get the function
        llvm_func = if llvm_func_idx[] >= 1
            llvm_func_ref = ccall(:jl_get_llvm_function, LLVM.API.LLVMValueRef,
                                  (Ptr{Cvoid}, UInt32), native_code, llvm_func_idx[]-1)
            @assert llvm_func_ref != C_NULL
            LLVM.Function(llvm_func_ref).name
        else
            nothing
        end

        llvm_specfunc = if llvm_specfunc_idx[] >= 1
            llvm_specfunc_ref = ccall(:jl_get_llvm_function, LLVM.API.LLVMValueRef,
                                      (Ptr{Cvoid}, UInt32), native_code, llvm_specfunc_idx[]-1)
            @assert llvm_specfunc_ref != C_NULL
            LLVM.Function(llvm_specfunc_ref).name
        else
            nothing
        end

        # the Julia IR it was compiled from, if we provided it, to explain errors in the IR
        # (see `compiled_source`)
        src = get(sources, ci′, nothing)

        (; ci=ci′, func=llvm_func, specfunc=llvm_specfunc, src)
    end

    # Several CIs may have been emitted for one MI: package images each carry their own CI
    # for a callee they cached code for, and the callers invoke those CIs directly (see #1056).
    # Valid in the same world for the same owner, they can usually substitute for each other,
    # so keep one (the root CI for the entry point) and redirect calls to the others to it.
    for (ci′, mi) in zip(code_instances, method_instances)
        # NOTE: it's not safe to store raw LLVM functions here, since those may get
        #       removed or renamed during optimization, so we store their name instead.
        entry = compiled_entry(ci′)
        if haskey(compiled, mi)
            kept = compiled[mi]
            if ci′ === root_ci
                kept, entry = entry, kept
            end
            merge_functions!(llvm_mod, kept, entry)
            entry = kept
        end
        compiled[mi] = entry
    end

    if !haskey(compiled, job.source) && root_ci !== nothing
        # On Julia 1.14-dev, `jl_get_llvm_cis` may omit the root CI. That root
        # can also be less-specific than `job.source` when Julia deliberately
        # reuses unspecialized code, so recover the entry that codegen actually
        # emitted and expose it under the requested source.
        entry = compiled_entry(root_ci; required=false)
        entry !== nothing && (compiled[job.source] = entry)
    end

    # ensure that the requested method instance was compiled
    @assert haskey(compiled, job.source)

    # free the native code, and with it its reference to the LLVM context, so that the
    # context is freed when `JuliaContext` returns. that also frees the module we borrowed
    # on Julia 1.10, so hand out a copy instead. from Julia 1.14, the native code refers to
    # `ts_mod`, so only dispose of it afterwards.
    @static if LLVM.version() < v"16"
        llvm_mod = copy(llvm_mod)
    end
    free_native_code(native_code)
    dispose(ts_mod)

    return llvm_mod, compiled, gv_to_value
end


# partially revert JuliaLang/julia#49391 — see #527
@static if v"1.11.0-DEV.1603" <= VERSION < v"1.12.0-DEV.347" && # reverted on master
           !(v"1.11-beta2" <= VERSION < v"1.12")                # reverted on 1.11-beta2
function CC.typeinf(interp::GPUInterpreter, frame::CC.InferenceState)
    if CC.__measure_typeinf__[]
        CC.Timings.enter_new_timer(frame)
        v = CC._typeinf(interp, frame)
        CC.Timings.exit_current_timer(frame)
        return v
    else
        return CC._typeinf(interp, frame)
    end
end
end
