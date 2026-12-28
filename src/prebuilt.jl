# ahead-of-time compilation of the kernels of `juliac --trim` programs
#
# such a program doesn't include a compiler, so kernels are compiled while building it. every
# launch goes through `cached_lookup`, which the build replaces by a version that takes the
# kernel from a `PrebuiltSlot`: a mutable constant in the code of the program. once that code
# is final, we know which slots it uses, and fill them. the code of back-ends and of normal
# sessions isn't affected.
#
# kernels are compiled by another process, which gets the program's methods by loading it too.
# that rules out scripts, so programs have to be packages.

# this is experimental: JuliaC only calls the hooks on Julia 1.14+

"""
    prebuilt_type(L::Type)

The type of the values that [`prebuild`](@ref) returns for the lookup function type `L`, which
has to be concrete. By default, this is `Nothing`, and programs that launch kernels can't be
built by `juliac --trim`.

!!! warning

    This interface is experimental, and only used with Julia 1.14 or later. Its signatures
    and semantics may change in a minor release.
"""
prebuilt_type(::Type) = Nothing

"""
    prebuild(L::Type, ft::Type, tt::Type, K::Type)

Compile a kernel for a program built by `juliac --trim`. Return a value of the type given by
[`prebuilt_type(L)`](@ref prebuilt_type), without pointers or other references to the session.

The arguments are the types of the lookup function, the kernel, its argument tuple and the
key passed to [`cached_lookup`](@ref). Back-ends implement this method by dispatching on
`L`. The result must cover every value of `K`, or `load_prebuilt` must throw for unsupported
values. Errors during compilation fail the build.

GPUCompiler loads the application package in a separate process to call `prebuild`. This
process runs package initializers that the image build defers until the program starts.
Kernel compilation must be independent of methods or globals changed by `__init__`, of
non-reproducible top-level state, and of globals modified during the build. Violating this
requirement can silently give different results on the host and device.

!!! warning

    This interface is experimental, and only used with Julia 1.14 or later. Its signatures
    and semantics may change in a minor release.
"""
function prebuild end

"""
    load_prebuilt(image, key)

Load a kernel that was compiled by [`prebuild`](@ref), returning what the `lookup` function
passed to [`cached_lookup`](@ref) would for this `key`. This is part of the trimmed program,
so it can't make dynamic calls. Like `lookup`, it can be called concurrently, and again for
the same key, as only a few results are cached. Several launches can share an `image`.

!!! warning

    This interface is experimental, and only used with Julia 1.14 or later. Its signatures
    and semantics may change in a minor release.
"""
function load_prebuilt end

@public prebuilt_type, prebuild, load_prebuilt

mutable struct PrebuiltSlot{K,V,I}
    const lookup::Type
    const ft::Type
    const tt::Type
    const cache::LookupCache{K,V}
    image::Union{Nothing,I}     # set by `__juliac_finalize__`
    PrebuiltSlot{K,V,I}(lookup, ft, tt) where {K,V,I} =
        new{K,V,I}(lookup, ft, tt, LookupCache{K,V}(), nothing)
end

# like `lookup_cache`, this can create several slots for the same signature. (the image type is
# an argument because generators run in an old world, without the methods of back-ends)
@generated function prebuilt_slot(::Type{L}, ::Type{F}, ::Type{TT}, ::Type{K}, ::Type{V},
                                  ::Type{I}) where {L,F,TT,K,V,I}
    slot = PrebuiltSlot{K,V,I}(L, F, TT)
    return :($slot)
end

# `cached_lookup` for a prebuilt kernel. there is only one world, and no compile hook.
@noinline function prebuilt_lookup(slot::PrebuiltSlot{K,V,I}, key::K) where {K,V,I}
    entry = @atomic :acquire slot.cache.head
    while entry !== nothing
        isequal(entry.key, key) && return entry.value
        entry = entry.next
    end
    image = slot.image
    image === nothing && error("this kernel was not compiled when building the program")
    value = load_prebuilt(image, key)::V
    store_result!(slot.cache, UInt(0), key, value)
    return value
end

# Called by JuliaC after loading the program.
function __juliac_prepare__(usermod::Module)
    build_environment[] = capture_environment()
    @eval @inline function cached_lookup(lookup::L, ::Type{V}, ::Type{F}, ::Type{TT},
                                         key::K) where {L,V,F,TT,K}
        I = prebuilt_type(L)
        # (`__juliac_finalize__` reports this)
        I === Nothing && return cached_lookup_slow(lookup_cache(L, F, TT, K, V), lookup, key)
        return prebuilt_lookup(prebuilt_slot(L, F, TT, K, V, I), key)
    end
    return
end

# What is needed to start a process that is like this one. JuliaC resets this state before
# calling `__juliac_finalize__`, which also can't load packages.
function capture_environment()
    project = Base.active_project()
    project_arg = project === nothing ? `` : `--project=$(abspath(project))`
    pathsep = Sys.iswindows() ? ';' : ':'
    load_path = map(path -> startswith(path, '@') ? path : abspath(path), LOAD_PATH)
    # the build's `--cpu-target` can be a multi-target list, which a regular session rejects
    cmd = `$(Base.julia_cmd(; cpu_target="native")) --startup-file=no $project_arg`
    cmd = addenv(cmd, "JULIA_LOAD_PATH" => join(load_path, pathsep),
                      "JULIA_DEPOT_PATH" => join(map(abspath, DEPOT_PATH), pathsep))
    return (; cmd=Cmd(cmd; dir=pwd()), tmpdir=abspath(tempdir()), serialization=serialization())
end

const build_environment = Ref{Any}(nothing)

# Called by JuliaC with the `(CodeInstance, CodeInfo)` pairs that make up the program, and the
# program's module.
function __juliac_finalize__(code, usermod::Module)
    launches, unsupported = find_launches(code)
    isempty(unsupported) ||
        error("this program launches kernels of a back-end that doesn't support compiling them ",
              "during the build, from:\n\n", join(unsupported, "\n\n"))
    if !isempty(launches)
        usermod === Main &&
            error("kernels can only be compiled for programs that are a package, not for a script. ",
                  "This script launches kernels from:\n\n", join(values(launches), "\n\n"))
        fill_slots!(launches, usermod)
    end
    build_environment[] = nothing
    return
end

# find the slots that the program uses, and where. also returns where it calls the regular
# lookup. lookups of a kernel whose types aren't inferred are dynamic calls, which Julia
# rejects under `--trim=safe`.
function find_launches(code)
    launches = IdDict{PrebuiltSlot,String}()
    callers = String[]
    compiled = String[]
    slow = only(methods(cached_lookup_slow))
    for (ci, src) in code
        mi = CC.get_ci_mi(ci)
        mi.def === slow && push!(compiled, "`$mi`")
        for (pc, stmt) in enumerate(src.code)
            foreach_operand(stmt) do @nospecialize(x)
                x isa CodeInstance && (x = CC.get_ci_mi(x))
                if x isa PrebuiltSlot
                    haskey(launches, x) || (launches[x] = launch_site(mi, src, pc))
                elseif x isa MethodInstance && x.def === slow
                    push!(callers, launch_site(mi, src, pc))
                end
            end
        end
    end
    return launches, isempty(callers) ? compiled : callers
end

# call `f` on every value that a statement refers to
function foreach_operand(f, @nospecialize(x))
    if x isa QuoteNode
        f(x.value)
    elseif x isa Expr
        foreach(arg -> foreach_operand(f, arg), x.args)
    elseif x isa Union{Core.PhiNode,Core.PhiCNode}
        foreach(i -> isassigned(x.values, i) && foreach_operand(f, x.values[i]),
                eachindex(x.values))
    elseif x isa Core.GotoIfNot
        foreach_operand(f, x.cond)
    elseif x isa Union{Core.ReturnNode,Core.PiNode,Core.UpsilonNode}
        isdefined(x, :val) && foreach_operand(f, x.val)
    else
        f(x)
    end
    return
end

function launch_site(mi::MethodInstance, src::CodeInfo, pc::Int)
    frames = Base.IRShow.buildLineInfoNode(src.debuginfo, mi, pc)
    return "`$mi`" * join("\n  at $(frame.file):$(frame.line)" for frame in reverse(frames))
end

image_type(::PrebuiltSlot{K,V,I}) where {K,V,I} = I

function fill_slots!(launches, usermod::Module)
    kernels = Dict{Any,Vector{PrebuiltSlot}}()
    for slot in keys(launches)
        I = image_type(slot)
        isconcretetype(I) && I !== Nothing ||
            error("`prebuilt_type(::Type{$(slot.lookup)})` should be a concrete type, not `$I`")
        push!(get!(Vector{PrebuiltSlot}, kernels, request(slot)), slot)
    end
    images = prebuild_kernels(collect(keys(kernels)), usermod)
    length(images) == length(kernels) ||
        error("the process that compiles kernels returned $(length(images)) results for $(length(kernels)) kernels")
    problems = String[]
    for (slots, result) in zip(values(kernels), images)
        slot = first(slots)
        I = image_type(slot)
        if result isa Some && something(result) isa I
            foreach(slot -> slot.image = something(result), slots)
        else
            problem = result isa Some ?
                "`prebuild` returned a `$(typeof(something(result)))`, not a `$I`" : result
            push!(problems, "kernel `$(slot.ft)` for arguments `$(slot.tt)`, launched " *
                            "from $(launches[slot]):\n$problem")
        end
    end
    isempty(problems) ||
        error("could not compile the kernels of this program:\n\n" * join(problems, "\n\n"))
    @assert all(slot -> slot.image !== nothing, keys(launches))
    return
end

request(slot::PrebuiltSlot{K}) where {K} = (slot.lookup, slot.ft, slot.tt, K)

# Compile kernels in another process, as code can't be generated during the build. Loading the
# program there also loads its dependencies and their extensions, like JuliaC did. Returns
# `Some(image)` or an error message for each kernel.
function prebuild_kernels(requests::Vector, usermod::Module)
    (; cmd, tmpdir, serialization) = build_environment[]
    program = """
        Base.require($(repr(Base.PkgId(usermod))))
        GPUCompiler = Base.require($(repr(Base.PkgId(@__MODULE__))))
        GPUCompiler.prebuild_worker(ARGS...)
        """
    # (the `atexit` hook that would clean this up has already run)
    dir = mktempdir(tmpdir; cleanup=false)
    try
        input, output, log = joinpath(dir, "input"), joinpath(dir, "output"), joinpath(dir, "log")
        open(io -> serialization.serialize(io, requests), input, "w")
        # (use a file, as our own `stderr` can't be passed to a process at this point)
        ok = open(log, "w") do io
            success(pipeline(`$cmd -e $program $input $output`; stdin=devnull, stdout=io, stderr=io))
        end
        filesize(log) == 0 || print(stderr, read(log, String))
        ok || error("the process that compiles kernels failed; see its output above")
        return open(serialization.deserialize, output)
    finally
        rm(dir; recursive=true)
    end
end

function prebuild_worker(input, output)
    (; serialize, deserialize) = serialization()
    requests = Base.invokelatest(open, deserialize, input)
    images = map(requests) do request
        try
            Some(Base.invokelatest(prebuild, request...))
        catch err
            sprint(showerror, err)
        end
    end
    Base.invokelatest(open, io -> serialize(io, images), output, "w")
    return
end

# Serialization is only needed during the build, so don't make it a dependency
serialization() =
    Base.require(Base.PkgId(Base.UUID("9e88b42a-f829-5b0c-bbe9-9e923198166b"), "Serialization"))
