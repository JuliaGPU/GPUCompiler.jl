# ahead-of-time compilation of the kernels of `juliac --trim` programs
#
# such a program doesn't include a compiler, so `cached_lookup` requests its kernels as
# artifacts from CompilerCaching, which computes them while the program is built. this file
# connects those to the back-end that compiles and loads the kernels.

"""
    prebuilt_type(L::Type)

The concrete type of the values that [`prebuild`](@ref) returns for the lookup function type
`L`. By default, this is `Nothing`, and programs that launch kernels can't be built by
`juliac --trim`: the build fails with the location of the launch. As always with
`--trim=unsafe`, that doesn't include launches in code that is only reachable through a dynamic
call that Julia can't resolve, which isn't part of the program.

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

This is called by a separate process that has loaded the program (see
`CompilerCaching.materialize`). It runs package initializers that the image build defers until
the program starts. Kernel compilation must be independent of methods or globals changed by
`__init__`, of non-reproducible top-level state, and of globals modified during the build.
Violating this requirement can silently give different results on the host and device.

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
the same key, as only a few results are cached. Several launches can share an `image`. Its type
has to be owned by the back-end, as methods are selected by that type and not by the lookup.

!!! warning

    This interface is experimental, and only used with Julia 1.14 or later. Its signatures
    and semantics may change in a minor release.
"""
function load_prebuilt end

@public prebuilt_type, prebuild, load_prebuilt

# (CompilerCaching is empty on Julia 1.10)
@static if HAS_INTEGRATED_CACHE

struct PrebuildRequest{L,F,TT,K} end

function CompilerCaching.materialize(::Type{PrebuildRequest{L,F,TT,K}}) where {L,F,TT,K}
    prebuilt_type(L) === Nothing &&
        error("this back-end doesn't support compiling kernels while building a program ",
              "(`GPUCompiler.prebuilt_type` isn't implemented for `$L`)")
    return prebuild(L, F, TT, K)
end

# The kernel that launches of an unsupported back-end refer to, although it's never created:
# requesting it fails the build. Inference shouldn't know that such a launch throws, or Julia
# may not compile the code that contains it, and the launch wouldn't be reported.
mutable struct UnsupportedKernel
    result::Any
end
load_prebuilt(image::UnsupportedKernel, key) = image.result

# `cached_lookup` for a trimmed program. this is inlined, so that errors point to the launch
@inline function prebuilt_lookup(cache::LookupCache{K}, ::Type{L}, ::Type{F}, ::Type{TT},
                                 key::K) where {L,F,TT,K}
    I = prebuilt_type(L)
    image = CompilerCaching.artifact(PrebuildRequest{L,F,TT,K},
                                     I === Nothing ? UnsupportedKernel : I)
    return cached_load(cache, image, key)
end

# there is only one world, and no compile hook
@noinline function cached_load(cache::LookupCache{K,V}, image, key::K) where {K,V}
    entry = @atomic :acquire cache.head
    while entry !== nothing
        isequal(entry.key, key) && return entry.value
        entry = entry.next
    end
    value = load_prebuilt(image, key)::V
    store_result!(cache, UInt(0), key, value)
    return value
end

end
