# Legacy and deprecated functionality.
#
# This file houses code paths that are kept for Julia 1.10 (which lacks the integrated
# CodeInstance cache and `analysis_results`) plus older interfaces retained for the 2.0
# breaking release. Everything here is expected to go away once 1.10 falls off the LTS
# line and downstream packages have migrated.

# `WorldView` is used by the integrated-cache JIT lookup callback (1.11–1.13) and by the
# legacy `CodeCache` interface (1.10). Moved out of `Core.Compiler` on 1.14+.
@static if VERSION < v"1.14-"
    using Core.Compiler: WorldView
end


## Julia 1.10: in-process `CodeCache` + WorldView

@static if !HAS_INTEGRATED_CACHE

"""
    CodeCache

Per-job CodeInstance store used on Julia 1.10, where there's no integrated cache and no
`cache_owner` partition on `CodeInstance`. Inference deposits CIs via a `WorldView` over
this store; invalidation callbacks attached to each `MethodInstance` clip `max_world` on
stale CIs when methods are redefined.
"""
struct CodeCache
    dict::IdDict{MethodInstance, Vector{CodeInstance}}

    CodeCache() = new(IdDict{MethodInstance, Vector{CodeInstance}}())
end

function Base.show(io::IO, ::MIME"text/plain", cc::CodeCache)
    print(io, "CodeCache with $(mapreduce(length, +, values(cc.dict); init=0)) entries")
    if !isempty(cc.dict)
        print(io, ": ")
        for (mi, cis) in cc.dict
            println(io)
            print(io, "  ")
            show(io, mi)
            for ci in cis
                println(io)
                worldstr = if ci.min_world == typemax(UInt)
                    "empty world range"
                elseif ci.max_world == typemax(UInt)
                    "worlds $(Int(ci.min_world))+"
                else
                    "worlds $(Int(ci.min_world)) to $(Int(ci.max_world))"
                end
                print(io, "    CodeInstance for ", worldstr)
            end
        end
    end
end

Base.empty!(cc::CodeCache) = empty!(cc.dict)

# Session-local registry of `CodeCache`s, keyed by the configuration that produced them.
# 1.10 has no per-CI partitioning, so we partition by `cache_owner(job)` ourselves.
const GLOBAL_CI_CACHES = Dict{Any, CodeCache}()
const GLOBAL_CI_CACHES_LOCK = ReentrantLock()

function get_code_cache(@nospecialize(job::CompilerJob))
    key = cache_owner(job)
    Base.@lock GLOBAL_CI_CACHES_LOCK get!(GLOBAL_CI_CACHES, key) do
        CodeCache()
    end
end

# Invalidation: keep `max_world` honest when callees in a CI's edge graph change.

# the caches to invalidate (see `CodeCacheCallback` on Julia 1.10)
mutable struct CodeCacheRegistry
    # replaced when adding a cache, so that the callback can iterate without taking a lock
    @atomic caches::Vector{CodeCache}
end
const INVALIDATED_CODE_CACHES = CodeCacheRegistry(CodeCache[])
const INVALIDATED_CODE_CACHES_LOCK = ReentrantLock()

function CC.setindex!(cache::CodeCache, ci::CodeInstance, mi::MethodInstance)
    add_codecache_callback!(cache, mi)
    cis = get!(cache.dict, mi, CodeInstance[])
    push!(cis, ci)
end

@static if VERSION ≥ v"1.11.0-DEV.798"

struct CodeCacheCallback
    cache::CodeCache
end

function add_codecache_callback!(cache::CodeCache, mi::MethodInstance)
    callback = CodeCacheCallback(cache)
    CC.add_invalidation_callback!(callback, mi)
end
function (callback::CodeCacheCallback)(replaced::MethodInstance, max_world::UInt32)
    cis = get(callback.cache.dict, replaced, nothing)
    cis === nothing && return
    for ci in cis
        if ci.max_world == ~0 % Csize_t
            @assert ci.min_world - 1 <= max_world "attempting to set illogical constraints"
@static if VERSION >= v"1.11.0-DEV.1390"
            @atomic ci.max_world = max_world
else
            ci.max_world = max_world
end
        end
        @assert ci.max_world <= max_world
    end
end

else

# Julia 1.10 serializes the `callbacks` of the method instances a package owns into its
# image, with everything they reference, and on loading that image inserts every
# CodeInstance it contains into the native cache. A callback that references a `CodeCache`
# would thus make the device code a package compiled while precompiling run on the host
# (JuliaGPU/KernelAbstractions.jl#1008). So the callback is a singleton, and finds the
# caches to invalidate in a registry that only exists in this session.
struct CodeCacheCallback end

function add_codecache_callback!(cache::CodeCache, mi::MethodInstance)
    if !any(registered -> registered === cache, @atomic INVALIDATED_CODE_CACHES.caches)
        Base.@lock INVALIDATED_CODE_CACHES_LOCK begin
            caches = @atomic INVALIDATED_CODE_CACHES.caches
            if !any(registered -> registered === cache, caches)
                @atomic INVALIDATED_CODE_CACHES.caches = push!(copy(caches), cache)
            end
        end
    end

    callback = CodeCacheCallback()
    if !isdefined(mi, :callbacks)
        mi.callbacks = Any[callback]
    elseif !in(callback, mi.callbacks)
        push!(mi.callbacks, callback)
    end
end
function (callback::CodeCacheCallback)(replaced::MethodInstance, max_world::UInt32,
                                       seen::Set{MethodInstance}=Set{MethodInstance}())
    push!(seen, replaced)

    for cache in @atomic INVALIDATED_CODE_CACHES.caches
        cis = get(cache.dict, replaced, nothing)
        cis === nothing && continue
        for ci in cis
            if ci.max_world == ~0 % Csize_t
                @assert ci.min_world - 1 <= max_world "attempting to set illogical constraints"
                ci.max_world = max_world
            end
            @assert ci.max_world <= max_world
        end
    end

    # recurse into backedges to update their valid range too
    if isdefined(replaced, :backedges)
        backedges = filter(replaced.backedges) do @nospecialize(mi)
            if mi isa MethodInstance
                mi ∉ seen
            elseif mi isa Type
                # an `invoke` call, which is a `(sig, MethodInstance)` pair.
                # let's ignore the `sig` and process the `MethodInstance` next.
                false
            else
                error("invalid backedge")
            end
        end

        # Don't touch/empty backedges — `invalidate_method_instance` in C does that later.

        for mi in backedges
            callback(mi::MethodInstance, max_world, seen)
        end
    end
end

end

# Forget the device code of this session, and what refers to it. Globals of GPUCompiler end
# up in its own package image, so this is also needed after its precompilation workload.
function reset_code_caches!()
    Base.@lock GLOBAL_CI_CACHES_LOCK empty!(GLOBAL_CI_CACHES)
    Base.@lock INVALIDATED_CODE_CACHES_LOCK begin
        @atomic INVALIDATED_CODE_CACHES.caches = CodeCache[]
    end
    Base.@lock session_results_lock empty!(session_results_cache)
    return
end


## 1.10 inference tracking

# While precompiling a package, Julia 1.10 records every CodeInstance that inference caches
# (`Core.Compiler.newly_inferred`), whichever interpreter it is for, and saves the ones
# for methods of other packages that the precompiled package calls. Loading the image
# inserts those in the native cache, so device code, inferred with a back-end's method
# overlays, would replace the host's (JuliaGPU/KernelAbstractions.jl#1008).
#
# So forget what `f`, which infers device code, has recorded, except for host code: the
# compiler itself may be compiled for the first time here, and should be precompiled.
# Host code is what the native cache knows, which doesn't depend on the interpreter and its
# cache, so this also works for the interpreters of back-ends.
#
# NOTE: Julia appends to that list under a lock we cannot take. Other tasks rarely infer
#       code while a package is being precompiled, though.
function untracked_inference(f)
    CC.track_newly_inferred.x || return f()
    recorded = length(CC.newly_inferred)
    try
        return f()
    finally
        for i in length(CC.newly_inferred):-1:(recorded + 1)
            in_native_cache(CC.newly_inferred[i]) || deleteat!(CC.newly_inferred, i)
        end
    end
end

function in_native_cache(ci::CodeInstance)
    mi = ci.def
    cached = isdefined(mi, :cache) ? mi.cache : nothing
    while cached !== nothing
        cached === ci && return true
        cached = isdefined(cached, :next) ? cached.next : nothing
    end
    return false
end


## 1.10 cache view interface

function CC.haskey(wvc::WorldView{CodeCache}, mi::MethodInstance)
    CC.get(wvc, mi, nothing) !== nothing
end

function CC.get(wvc::WorldView{CodeCache}, mi::MethodInstance, default)
    for ci in get!(wvc.cache.dict, mi, CodeInstance[])
        if ci.min_world <= wvc.worlds.min_world && wvc.worlds.max_world <= ci.max_world
            return ci
        end
    end
    return default
end

function CC.getindex(wvc::WorldView{CodeCache}, mi::MethodInstance)
    r = CC.get(wvc, mi, nothing)
    r === nothing && throw(KeyError(mi))
    return r::CodeInstance
end

function CC.setindex!(wvc::WorldView{CodeCache}, ci::CodeInstance, mi::MethodInstance)
    CC.setindex!(wvc.cache, ci, mi)
end


## 1.10 StackedMethodTable
#
# Priority-lookup method table. The 1.11+ version lives in CompilerCaching; here we keep
# the 1.10 copy, which has to produce the older `MethodMatchResult` shape from
# `CC.findall` / `CC.findsup`.
struct StackedMethodTable{MTV<:CC.MethodTableView} <: CC.MethodTableView
    world::UInt
    mt::Core.MethodTable
    parent::MTV
end
StackedMethodTable(world::UInt, mt::Core.MethodTable) =
    StackedMethodTable(world, mt, CC.InternalMethodTable(world))
StackedMethodTable(world::UInt, mt::Core.MethodTable, parent::Core.MethodTable) =
    StackedMethodTable(world, mt, StackedMethodTable(world, parent))

CC.isoverlayed(::StackedMethodTable) = true

function CC.findall(@nospecialize(sig::Type), table::StackedMethodTable; limit::Int=-1)
    result = CC._findall(sig, table.mt, table.world, limit)
    result === nothing && return nothing # too many matches
    nr = CC.length(result)
    if nr ≥ 1 && CC.getindex(result, nr).fully_covers
        return CC.MethodMatchResult(result, true)
    end

    parent_result = CC.findall(sig, table.parent; limit)::Union{Nothing, CC.MethodMatchResult}
    parent_result === nothing && return nothing # too many matches

    overlayed = parent_result.overlayed | !CC.isempty(result)
    parent_result = parent_result.matches::CC.MethodLookupResult

    return CC.MethodMatchResult(
        CC.MethodLookupResult(
            CC.vcat(result.matches, parent_result.matches),
            CC.WorldRange(
                CC.max(result.valid_worlds.min_world, parent_result.valid_worlds.min_world),
                CC.min(result.valid_worlds.max_world, parent_result.valid_worlds.max_world)),
            result.ambig | parent_result.ambig),
        overlayed)
end

function CC.findsup(@nospecialize(sig::Type), table::StackedMethodTable)
    match, valid_worlds = CC._findsup(sig, table.mt, table.world)
    match !== nothing && return match, valid_worlds, true
    parent_match, parent_valid_worlds, overlayed = CC.findsup(sig, table.parent)
    return (
        parent_match,
        CC.WorldRange(
            max(valid_worlds.min_world, parent_valid_worlds.min_world),
            min(valid_worlds.max_world, parent_valid_worlds.max_world)),
        overlayed)
end


function job_code_instance(@nospecialize(job::CompilerJob))
    cache = WorldView(get_code_cache(job), job.world, job.world)
    CC.get(cache, job.source, nothing)
end

# Deliberately lookup-only, matching the integrated-cache implementation. Codegen drives
# inference on a miss, after which a second lookup finds the newly-created CodeInstance.
function cached_results(::Type{V}, job::CompilerJob) where {V}
    ci = job_code_instance(job)
    ci === nothing && return nothing
    return session_results(V, ci, job.config)
end

else

@inline untracked_inference(f) = f()

end # !HAS_INTEGRATED_CACHE


## Legacy `cached_compilation` (1.10+)

# A session-local, MI-keyed kernel cache modeled after the pre-CompilerCaching API. Kept
# only for back-ends that have not migrated to `cached_results`; migrated back-ends use
# that API on every Julia version, including its lightweight 1.10 implementation above.

"""
    cached_compilation(cache::AbstractDict, src::MethodInstance, cfg::CompilerConfig,
                       compiler, linker)

Compile a method instance `src` with configuration `cfg`, by invoking `compiler` and
`linker` and storing the result in `cache`.

The `cache` argument should be a dictionary that can be indexed using any value and store
whatever the `linker` function returns. The `compiler` function should take a
`CompilerJob` and return data that the `linker` function then turns into a session-local
artifact (e.g. a `CuModule`).

This is the legacy caching API used before GPUCompiler 2.0. New code should use
[`cached_results`](@ref) and keep portable artifacts separate from session-local handles.
"""
function cached_compilation(cache::AbstractDict{<:Any,V},
                            src::MethodInstance, cfg::CompilerConfig,
                            compiler::Function, linker::Function) where {V}
    world = tls_world_age()
    key = (objectid(src), world, cfg)
    # NOTE: store the MethodInstance's objectid (not the MI) to avoid an expensive boxing
    # allocation. Base does this with a multi-level lookup; we use a single-level dict.

    Base.@lock cached_compilation_lock begin
        obj = get(cache, key, nothing)
    end

    # only construct a job when there is a hook to report it to
    if active_compile_hook[] !== nothing
        run_compile_hook(CompilerJob(src, cfg, world))
    end

    if obj === nothing
        obj = actual_compilation(cache, src, world, cfg, compiler, linker)::V
        Base.@lock cached_compilation_lock begin
            cache[key] = obj
        end
    end
    obj::V
end

const cached_compilation_lock = ReentrantLock()

@noinline function actual_compilation(cache::AbstractDict, src::MethodInstance, world::UInt,
                                      cfg::CompilerConfig, compiler::Function,
                                      linker::Function)
    job = CompilerJob(src, cfg, world)
    asm = compiler(job)
    obj = linker(job, asm)
    obj
end

@public cached_compilation


## `compile_hook`

# The hook used to be accessed directly: installed with `with(compile_hook => hook)`,
# and checked by back-ends to bypass their caches. That still works, but back-ends
# should report lookups with `run_compile_hook`, and tools install hooks with
# `with_compile_hook`.
Base.@deprecate_binding compile_hook active_compile_hook false ", use `run_compile_hook` or `with_compile_hook` instead."

@public compile_hook


## `deferred_codegen_jobs`

# Deferred compilation used to be requested by registering a job (or a function and
# argument types) in this dictionary, under the id passed to the `deferred_codegen` marker,
# and looking it up by that id when linking. Choosing ids that way races with concurrent
# compilations, so back-ends should use `deferred_codegen!`, and device code
# `deferred_codegen(::Val, ::Val)`. Released versions of CUDA.jl, Metal.jl, OpenCL.jl and
# KernelAbstractions.jl (POCL) still write here, as does Enzyme.jl from a generated
# function, which has no replacement yet (EnzymeAD/Enzyme.jl#3511). It is therefore not
# marked with `@deprecate_binding`, which would warn those users. Remove in the next
# breaking release, together with `legacy_deferred_spec`, its use in `deferred_spec` and
# the remark about these ids next to `DeferredRequest`.
const deferred_codegen_jobs = Dict{Int, Any}()

# the job registered under a marker's id, if any
legacy_deferred_spec(id::Int) = get(deferred_codegen_jobs, id, nothing)


## launch macro helpers

export split_kwargs, assign_args!

# Deprecated in favor of GPUToolbox's `parse_launch_macro` and `partition_kwargs`, which
# support splatted keyword arguments. Released back-ends still use these, so they don't
# warn, and keep working until the next breaking release.

# split keyword arguments expressions into groups. returns vectors of keyword argument
# values, one more than the number of groups (unmatched keywords in the last vector).
# intended for use in macros; the resulting groups can be used in expressions.
# can be used at run time, but not in performance critical code.
function split_kwargs(kwargs, kw_groups...)
    # called by launch macros with differently shaped arguments, so don't compile it for each
    @nospecialize
    kwarg_groups = ntuple(_->[], length(kw_groups) + 1)
    for kwarg in kwargs
        # decode
        if Meta.isexpr(kwarg, :(=))
            # use in macros
            key, val = kwarg.args
        elseif kwarg isa Pair{Symbol,<:Any}
            # use in functions
            key, val = kwarg
        else
            throw(ArgumentError("non-keyword argument like option '$kwarg'"))
        end
        isa(key, Symbol) || throw(ArgumentError("non-symbolic keyword '$key'"))

        # find a matching group
        group = length(kwarg_groups)
        for (i, kws) in enumerate(kw_groups)
            if key in kws
                group = i
                break
            end
        end
        push!(kwarg_groups[group], kwarg)
    end

    return kwarg_groups
end

# assign arguments to variables, handle splatting
function assign_args!(code, _args)
    nargs = length(_args)

    # handle splatting
    splats = Vector{Bool}(undef, nargs)
    args = Vector{Any}(undef, nargs)
    for i in 1:nargs
        splats[i] = Meta.isexpr(_args[i], :(...))
        args[i] = splats[i] ? _args[i].args[1] : _args[i]
    end

    # assign arguments to variables
    vars = Vector{Symbol}(undef, nargs)
    for i in 1:nargs
        vars[i] = gensym()
        push!(code.args, :($(vars[i]) = $(args[i])))
    end

    # convert the arguments, compile the function and call the kernel
    # while keeping the original arguments alive
    var_exprs = Vector{Any}(undef, nargs)
    for i in 1:nargs
        var_exprs[i] = splats[i] ? Expr(:(...), vars[i]) : vars[i]
    end

    return vars, var_exprs
end
