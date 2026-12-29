# interfaces for defining new compilers

# the definition of a new GPU compiler is typically split in two:
# - a target, i.e., a subtype of AbstractCompilerTarget, describes the code to generate (e.g.,
#   PTX, SPIR-V, etc). most live in GPUCompiler.jl, but other packages can define their own.
# - a back-end package targets an environment (e.g. CUDA, ROCm, etc), and customizes the
#   functions that take a CompilerJob for its own subtype of AbstractCompilerParams.
#
# the functions that are meant to be extended are `@public`, and have a docstring. see the
# README for an overview. they also need an entry in the `Dynamic` module below, which is how
# the compiler calls them.


## target

export AbstractCompilerTarget

"""
    AbstractCompilerTarget

Supertype of the targets that code can be generated for. A target holds the properties of the
hardware or platform that the generated code depends on.

A new target has to implement [`llvm_triple`](@ref). If the active LLVM library doesn't
support that triple, or not with the right settings, it should also implement
[`llvm_machine`](@ref) and [`llvm_datalayout`](@ref). Because targets are part of the key that
results are cached by, they should be immutable, and comparable with `===` (see
[`cache_owner`](@ref)).
"""
abstract type AbstractCompilerTarget end

"""
    source_code(target::AbstractCompilerTarget)::String

The language of the assembly code for `target`, which reflection uses for syntax highlighting.
"""
source_code(@nospecialize(target::AbstractCompilerTarget)) = "text"
@public source_code

"""
    llvm_triple(target::AbstractCompilerTarget)::String

The LLVM target triple of `target`.
"""
llvm_triple(@nospecialize(target::AbstractCompilerTarget)) = error("Not implemented")
@public llvm_triple

"""
    llvm_machine(target::AbstractCompilerTarget)::Union{LLVM.TargetMachine,Nothing}

A new target machine for `target`, or `nothing` if there is none, e.g., because the active LLVM
library does not support the target. The caller disposes of the target machine.
"""
function llvm_machine(@nospecialize(target::AbstractCompilerTarget))
    triple = Dynamic.llvm_triple(target)

    t = lookup_target(triple)
    t === nothing && return nothing

    tm = LLVM.TargetMachine(t, triple)
    LLVM.asm_verbosity!(tm, true)

    return tm
end
@public llvm_machine

# the active LLVM library's target for `triple`, or `nothing` if it lacks one
function lookup_target(triple::AbstractString)
    t = Ref{LLVM.API.LLVMTargetRef}()
    message = Ref{Cstring}(C_NULL)
    if LLVM.API.LLVMGetTargetFromTriple(triple, t, message) |> Bool
        message[] == C_NULL || LLVM.API.LLVMDisposeMessage(message[])
        return nothing
    end
    return LLVM.Target(t[])
end

# call `f` with a target machine for `target`, or with `nothing` if there is none, and dispose
# of the target machine afterwards
function with_llvm_machine(f, @nospecialize(target::AbstractCompilerTarget))
    tm = Dynamic.llvm_machine(target)
    tm === nothing && return f(nothing)
    @dispose tm=tm begin
        f(tm)
    end
end

"""
    llvm_library(target::AbstractCompilerTarget)::LLVM.Library

The LLVM library that optimizes the code of top-level jobs for `target`. Julia's code
generator emits IR into Julia's LLVM, from where the module moves to this library after
linking.

This is Julia's LLVM by default. GPUCompiler's own GPU targets return
[`GPUCompiler.toolchain_library()`](@ref toolchain_library), and other targets can do the
same; other libraries are not supported. A target that forwards `llvm_datalayout` or
`llvm_machine` to another target should forward this function as well.
"""
llvm_library(@nospecialize(target::AbstractCompilerTarget)) = julia_library
@public llvm_library

"""
    toolchain_library()::LLVM.Library

The LLVM library that the selected toolchain optimizes GPU code with: libLLVMGPU with the
`llvmgpu` toolchain, and Julia's LLVM otherwise. See [`llvm_library`](@ref).
"""
toolchain_library() = TOOLCHAIN === :llvmgpu ? llvmgpu_library() : julia_library
@public toolchain_library

"""
    backend_llvm_version(target::AbstractCompilerTarget)::Union{VersionNumber,Nothing}

The version of the LLVM that generates machine code for `target`, or `nothing` if another
code generator does (e.g. libNVVM, or Apple's Metal compiler). It can differ from the version
of the LLVM that optimizes the code, see [`llvm_library`](@ref).
"""
backend_llvm_version(@nospecialize(target::AbstractCompilerTarget)) =
    LLVM.version(Dynamic.llvm_library(target))
@public backend_llvm_version

"""
    llvm_datalayout(target::AbstractCompilerTarget)::Union{String,Nothing}

The LLVM data layout of `target`, or `nothing` if it is not known. This defaults to the layout
of the [`llvm_machine`](@ref), so targets without one should implement it.
"""
function llvm_datalayout(target::AbstractCompilerTarget)
    # always ask the library that optimizes the code, as Julia's code generator already needs
    # the layout the module will have there.
    LLVM.library!(Dynamic.llvm_library(target)) do
        with_llvm_machine(target) do tm
            tm === nothing && return nothing
            LLVM.DataLayout(tm) do dl
                string(dl)
            end
        end
    end
end

@public llvm_datalayout

"""
    llvm_targetinfo(target::AbstractCompilerTarget)::Union{LLVM.AbstractTargetTransformInfo,Nothing}

A custom `TargetTransformInfo` for targets that don't have, or can't rely on, one that is
supplied by the [`llvm_machine`](@ref). Return `nothing` to use the target machine's.
"""
llvm_targetinfo(@nospecialize(target::AbstractCompilerTarget)) = nothing
@public llvm_targetinfo

# the target's datalayout, with Julia's non-integral address spaces added to it, as a
# `DataLayout` the caller owns (or `nothing`). they come before the target's own
# non-integral address spaces (e.g. AMDGPU's), as `RemoveNIPass` removes the first set.
function julia_datalayout(@nospecialize(target::AbstractCompilerTarget))
    dl = Dynamic.llvm_datalayout(target)::Union{Nothing,String}
    dl === nothing && return nothing
    components = split(dl, '-')
    i = something(findfirst(startswith("ni:"), components), length(components) + 1)
    insert!(components, i, "ni:10:11:12:13")
    LLVM.DataLayout(join(components, '-'))
end

"""
    have_fma(target::AbstractCompilerTarget, T::Type)::Bool

Whether `target` has a fused multiply-add instruction for values of type `T`, which is `Float32`
or `Float64`. This determines the result of `Core.Intrinsics.have_fma(T)` in device code.
"""
have_fma(@nospecialize(target::AbstractCompilerTarget), T::Type) = false
@public have_fma

"""
    llvm_syncscope(target::AbstractCompilerTarget, name::String)::String

The name that the LLVM back-end for `target` uses for the synchronization scope `name` of an
atomic instruction.

Front-ends spell scopes like Clang's `__MEMORY_SCOPE_*` and LLVM's SPIR-V back-end do:
`singlethread`, `subgroup`, `workgroup`, `device`, and `system` (LLVM's default). Other names
should be returned as is, for scopes that are specific to a target.
"""
llvm_syncscope(@nospecialize(target::AbstractCompilerTarget), name::String) = name
@public llvm_syncscope

# whether the target restricts ordered atomics and fences to the memory their synchronization
# scope names (see `split_syncscope`). other targets order all memory, which LLVM does anyway,
# so the memory is dropped from the scope before `llvm_syncscope` renames it.
syncscope_memory(@nospecialize(target::AbstractCompilerTarget)) = false

"""
    dwarf_version(target::AbstractCompilerTarget)::Int32

The version of DWARF to use for the debug information of code for `target`.
"""
dwarf_version(target::AbstractCompilerTarget) = Int32(4) # It seems every target supports v4 bar cuda
@public dwarf_version

"""
    nest_target(target::AbstractCompilerTarget, parent::AbstractCompilerTarget)

The target to use when a job for `target` is compiled as part of a job for `parent` (see
[`deferred_codegen`](@ref)). Targets that wrap another one, like Enzyme.jl's, use this to wrap
the `parent`. See also [`nest_params`](@ref).
"""
nest_target(target::AbstractCompilerTarget, parent::AbstractCompilerTarget) = target
@public nest_target

## params

export AbstractCompilerParams

"""
    AbstractCompilerParams

Supertype of the parameters of a back-end. Back-ends define a subtype to customize the
functions that take a [`CompilerJob`](@ref), and store the options in it that the generated
code depends on. As with an [`AbstractCompilerTarget`](@ref), parameters should be immutable,
and comparable with `===`.
"""
abstract type AbstractCompilerParams end

"""
    nest_params(params::AbstractCompilerParams, parent::AbstractCompilerParams)

The parameters to use when a job with `params` is compiled as part of a job with the parameters
`parent`. See [`nest_target`](@ref).
"""
nest_params(params::AbstractCompilerParams, parent::AbstractCompilerParams) = params
@public nest_params


## cache owner

# Inference results are shared by jobs with the same target, params, and inlining policy.
# On 1.11+, store this token on the CompilerConfig (as `Any`) so the immutable value is
# boxed once when the config is created, instead of on every integrated-cache lookup.
"""
    GPUCompilerCacheToken

The default token that [`cache_owner`](@ref) returns.
"""
struct GPUCompilerCacheToken{T<:AbstractCompilerTarget, P<:AbstractCompilerParams}
    target::T
    params::P
    always_inline::Bool
end

"""
    cache_owner(target, params, always_inline)

Construct the immutable token that partitions inference for a compiler configuration. On
Julia 1.11+, the job-level `cache_owner(job)` returns the pre-boxed token stored on its
`CompilerConfig`.

The default token covers the full `target` and `params` instances plus `always_inline`.
That is sufficient because the inference inputs derived from a job — `method_table`,
`method_tables`, `method_table_view`, `inference_params`, `optimization_params` and
`julia_ir_passes` — must be pure functions of those values, so back-ends normally leave this
untouched.

When overriding, the returned value must match under `===`/`jl_egal` after package-image
deserialization: use immutable containers, and only reference mutable objects (like method
tables) that are module-level singletons.
"""
cache_owner(target::AbstractCompilerTarget, params::AbstractCompilerParams,
            always_inline::Bool) =
    GPUCompilerCacheToken(target, params, always_inline)


## config

export CompilerConfig

# the configuration of the compiler

# Keep the 1.10 layout concrete: an `Any` field makes otherwise-inline configs escape when
# used in the legacy results key. Integrated caching needs the pre-boxed owner on 1.11+.
const CompilerConfigCacheOwner = @static if HAS_INTEGRATED_CACHE
    Any
else
    Nothing
end

const CONFIG_KWARGS = [:kernel, :name, :entry_abi, :always_inline, :opt_level,
                       :debug_level, :libraries, :optimize, :cleanup, :validate, :strip,
                       :kernel_param_budget]

"""
    CompilerConfig(target, params; kernel=true, entry_abi=:specfunc, name=nothing,
                                   always_inline=false)

Construct a `CompilerConfig` that will be used to drive compilation for the given `target`
and `params`.

Several keyword arguments can be used to customize the compilation process:

- `kernel`: specifies if the function should be compiled as a kernel (the default) or as a
   plain function. This toggles certain optimizations, rewrites and validations.
- `name`: the name that will be used for the entrypoint function. If `nothing` (the
   default), the name will be generated automatically.
- `entry_abi`: can be either `:specfunc` (the default), or `:func`.
   - `:specfunc` expects the arguments to be passed in registers, simple return values are
     returned in registers as well, and complex return values are returned on the stack
     using `sret`, the calling convention is `fastcc`.
   - The `:func` abi is simpler with a calling convention of the first argument being the
     function itself (to support closures), the second argument being a pointer to a vector
     of boxed Julia values and the third argument being the number of values, the return
     value will also be boxed. The `:func` abi will internally call the `:specfunc` abi, but
     is generally easier to invoke directly.
- `always_inline` specifies if the Julia front-end should inline all functions into one if
   possible.
- `opt_level`: the optimization level to use (default: 2)
- `debug_level`: the amount of debug information to emit and the verbosity of device-side
   exception reporting (0, 1 or 2; default: the running session's `-g` level).
- `libraries`: link the GPU runtime and `libdevice` libraries (default: true)
- `optimize`: optimize the code (default: true)
- `cleanup`: run cleanup passes on the code (default: true)
- `validate`: enable optional validation of input and outputs (default: true)
- `strip`: strip non-functional metadata and debug information (default: false)
- `kernel_param_budget`: the number of bytes a kernel's parameters may take when launched
   (default: `nothing`, for no limit). Large aggregate arguments that don't fit are passed
   through memory instead, if the target supports that, see [`ParamSpillPlan`](@ref).
   Requires the `:specfunc` entry ABI.
"""
struct CompilerConfig{T,P}
    target::T
    params::P

    kernel::Bool
    name::Union{Nothing,String}
    entry_abi::Symbol
    always_inline::Bool
    opt_level::Int
    debug_level::Int
    libraries::Bool
    optimize::Bool
    cleanup::Bool
    validate::Bool
    strip::Bool
    kernel_param_budget::Union{Nothing,Int}

    # internal
    toplevel::Bool
    only_entry::Bool

    # Boxed once so calls into Julia's Any-typed integrated cache don't allocate on every hit.
    cache_owner::CompilerConfigCacheOwner

    function CompilerConfig(target::AbstractCompilerTarget, params::AbstractCompilerParams;
                            kernel=true, name=nothing, entry_abi=:specfunc, toplevel=true,
                            always_inline=false, opt_level=2,
                            debug_level=Base.JLOptions().debug_level, optimize=toplevel,
                            libraries=toplevel, cleanup=toplevel, validate=toplevel,
                            strip=false, kernel_param_budget=nothing, only_entry=false)
        if entry_abi ∉ (:specfunc, :func)
            error("Unknown entry_abi=$entry_abi")
        end
        if kernel_param_budget !== nothing
            kernel_param_budget >= 0 ||
                error("Invalid kernel_param_budget=$kernel_param_budget")
            kernel && entry_abi !== :specfunc &&
                error("A kernel_param_budget requires entry_abi=:specfunc")
        end
        owner = @static if HAS_INTEGRATED_CACHE
            cache_owner(target, params, always_inline)
        else
            nothing
        end
        new{typeof(target), typeof(params)}(target, params, kernel, name, entry_abi,
                                            always_inline, opt_level, debug_level, libraries,
                                            optimize, cleanup, validate, strip,
                                            kernel_param_budget, toplevel, only_entry, owner)
    end
end

# copy constructor
function CompilerConfig(cfg::CompilerConfig; target=cfg.target, params=cfg.params,
                        kernel=cfg.kernel, name=cfg.name, entry_abi=cfg.entry_abi,
                        always_inline=cfg.always_inline, opt_level=cfg.opt_level,
                        debug_level=cfg.debug_level, libraries=cfg.libraries,
                        optimize=cfg.optimize, cleanup=cfg.cleanup,
                        validate=cfg.validate, strip=cfg.strip,
                        kernel_param_budget=cfg.kernel_param_budget, toplevel=cfg.toplevel,
                        only_entry=cfg.only_entry)
    # deriving a non-toplevel job disables certain features
    # XXX: should we keep track if any of these were set explicitly in the first place?
    #      see how PkgEval does that.
    if !toplevel
        optimize = false
        libraries = false
        cleanup = false
        validate = false
    end
    CompilerConfig(target, params; kernel, entry_abi, name, always_inline, opt_level,
                   debug_level, libraries, optimize, cleanup, validate, strip,
                   kernel_param_budget, toplevel, only_entry)
end

function Base.show(io::IO, @nospecialize(cfg::CompilerConfig{T})) where {T}
    print(io, "CompilerConfig for ", T)
end

function Base.hash(cfg::CompilerConfig, h::UInt)
    h = hash(cfg.target, h)
    h = hash(cfg.params, h)

    h = hash(cfg.kernel, h)
    h = hash(cfg.name, h)
    h = hash(cfg.entry_abi, h)
    h = hash(cfg.always_inline, h)
    h = hash(cfg.opt_level, h)
    h = hash(cfg.debug_level, h)
    h = hash(cfg.libraries, h)
    h = hash(cfg.optimize, h)
    h = hash(cfg.cleanup, h)
    h = hash(cfg.validate, h)
    h = hash(cfg.strip, h)
    h = hash(cfg.kernel_param_budget, h)
    h = hash(cfg.toplevel, h)
    h = hash(cfg.only_entry, h)
    # `cache_owner` deliberately is not hashed: its target/params/inlining components were
    # already included above, and a method-table-only difference may safely collide. Hashing
    # the full token here would duplicate the most expensive parts of every config hash.
    return h
end


## job

export CompilerJob

using Core: MethodInstance

# a specific invocation of the compiler, bundling everything needed to generate code

"""
    CompilerJob(source::MethodInstance, config::CompilerConfig, [world=tls_world_age()])

Construct a `CompilerJob` that will be used to drive compilation for the given `source` and
`config` in a given `world`.
"""
struct CompilerJob{T,P}
    source::MethodInstance
    config::CompilerConfig{T,P}
    world::UInt

    CompilerJob(source::MethodInstance, config::CompilerConfig{T,P},
                world=tls_world_age()) where {T,P} =
        new{T,P}(source, config, world)
end

# copy constructor
CompilerJob(job::CompilerJob; source=job.source, config=job.config, world=job.world) =
    CompilerJob(source, config, world)

function Base.hash(job::CompilerJob, h::UInt)
    h = hash(job.source, h)
    h = hash(job.config, h)
    h = hash(job.world, h)

    return h
end


## compiler world

"""
    FrozenWorld()

A world age for running a compiler in, so that it keeps using the code that was compiled for
it, e.g. by precompilation, when methods added later invalidate that code for newer worlds. Capture it with [`freeze!`](@ref), typically at the end
of the back-end's `__init__`, and call into the compiler with [`invoke_frozen`](@ref). Back-
ends whose jobs are a `CompilerJob` return it from [`compiler_world`](@ref) instead, which
GPUCompiler's entry points and [`invoke_compiler`](@ref) honor.

```julia
const initialization_world = GPUCompiler.FrozenWorld()

function __init__()
    # ...
    GPUCompiler.freeze!(initialization_world)
end
```

Until it is frozen, e.g. while precompiling the back-end, and after
[`unfreeze_compiler!`](@ref), code is invoked in the world of its caller.
"""
mutable struct FrozenWorld
    @atomic world::UInt     # 0 until frozen

    FrozenWorld() = new(0)
end

"""
    freeze!(world::FrozenWorld) -> FrozenWorld

Capture the current world age in `world`, so that [`invoke_frozen`](@ref) runs code in it.
Calling it again captures a later world, for the invocations that start afterwards.
"""
function freeze!(w::FrozenWorld)
    @atomic :release w.world = Base.get_world_counter()
    return w
end

# cleared by `unfreeze_compiler!`, and consulted at every invocation
const compiler_frozen = Threads.Atomic{Bool}(true)

"""
    unfreeze_compiler!()

Stop running compilers in the world they were frozen in, for the rest of the session: every
[`FrozenWorld`](@ref), including those of back-ends loaded later, then runs code in the
world of its caller. This is meant for developing a compiler with Revise.jl, whose changes
would otherwise be ignored. It can be called before or after loading the back-ends, and
can't be undone: restart Julia to freeze the compiler again. It is checked every time a
compiler is entered, so invocations that already started keep running in the frozen world.

```julia
using Revise
using CUDA
import GPUCompiler
GPUCompiler.unfreeze_compiler!()
```

Changes to the compiler then apply to the compilations that start after them, in the
latest world. Results that were compiled or cached before a change are still used, though:
kernels that back-ends look up through [`cached_lookup`](@ref), code stored with
[`cached_results`](@ref), inferred code and the runtime library. Use new kernels to observe
a change, or a new session to validate it. Without the frozen world, compilation is also
slower in sessions that load packages which invalidate the compiler.
"""
function unfreeze_compiler!()
    compiler_frozen[] = false
    return
end

"""
    invoke_frozen(f, world::FrozenWorld, args...; kwargs...)

Call `f(args...; kwargs...)` in `world`, or in the caller's world if it isn't frozen or
after [`unfreeze_compiler!`](@ref).

Everything that `f` calls must be defined in that world, including the methods called on
the arguments. So pass functions of the back-end, or closures created in them, and not
functions or values whose types might have been defined later, like a callback or an `IO`
of the caller. Return plain data, and print it (or call such a callback) after
`invoke_frozen` returns.

`f` is always called dynamically, also in the caller's world, so that code calling
`invoke_frozen` doesn't depend on the compiler and isn't invalidated with it. Its result
isn't inferred either: assert its type to keep the caller's code inferred.
"""
function invoke_frozen(f, w::FrozenWorld, args...; kwargs...)
    world = @atomic :acquire w.world
    if world == 0 || !compiler_frozen[]
        world = tls_world_age()
    end
    Base.invoke_in_world(world, f, args...; kwargs...)
end

"""
    compiler_world(job::CompilerJob) -> Union{Nothing,FrozenWorld}

Return the world to run the compiler for `job` in: the world in which the methods that
implement the compiler (GPUCompiler's own, and the back-end's implementation of this
interface) are looked up. This is unrelated to `job.world`, the world in which the code
being compiled is looked up and inferred, so kernels and overlays defined after the world
returned here are still compiled.

The default, `nothing`, runs the compiler in the world of its caller. A back-end can return
a [`FrozenWorld`](@ref) instead, frozen at the end of its `__init__`, so that the compiler
keeps using the code it precompiled for that world when methods added later invalidate it
for newer worlds, rather than having to compile it again at the first compilation. Methods added to the
compiler after that world, by packages loaded later or by editing the compiler with
Revise.jl, are ignored when compiling the job (see [`unfreeze_compiler!`](@ref)).

GPUCompiler runs the compiler in this world for [`compile`](@ref), `precompile(job)` and
the reflection functions (`code_typed`, `code_warntype`, `code_llvm` and `code_native`, and
through them the `@device_code_*` macros), and compiles each deferred job in its own
`compiler_world`. Back-ends enter it with [`invoke_compiler`](@ref) for the rest of their
compiler, e.g. what their launch path does after calling `compile`. Create the job before
that, in the caller's world: its `world`, the method instance it compiles, and the world
that [`cached_lookup`](@ref) caches results for are those of the caller.

The world can't be changed in code that runs in a generated function's generator, where
Julia ignores `Base.invoke_in_world`, so the compiler runs in the generator's world there.

Define it for the concrete job type of the back-end's own compiler, e.g.
`CompilerJob{PTXCompilerTarget,CUDACompilerParams}`, and not for an abstract supertype of
parameters that other packages subtype: those packages implement part of the interface for
their own parameters, possibly after the back-end initialized, and their methods would be
ignored. They can define `compiler_world` for their own job type.

```julia
const initialization_world = GPUCompiler.FrozenWorld()
function __init__()
    # ...
    GPUCompiler.freeze!(initialization_world)
end
GPUCompiler.compiler_world(::CompilerJob{MyTarget,MyParams}) = initialization_world
```

The function is called in the world of the caller, every time the compiler is entered.
"""
compiler_world(@nospecialize(job::CompilerJob)) = nothing

"""
    invoke_compiler(f, job::CompilerJob, args...; kwargs...)

Call `f(job, args...; kwargs...)` in the world that [`compiler_world`](@ref) returns for
`job`, or in the caller's world if it returns `nothing`. As with [`invoke_frozen`](@ref),
`f` is always called dynamically, so the caller doesn't depend on the compiler through
inference.

Back-ends use this to run the parts of their compiler that GPUCompiler doesn't run itself,
like the compilation on a kernel launch or the compiler stages of their own reflection
functions. The restrictions of [`invoke_frozen`](@ref) apply to `f` and its result.

```julia
function compile_kernel(@nospecialize(job::CompilerJob))
    GPUCompiler.invoke_compiler(job) do job
        GPUCompiler.compile(:asm, job) do asm, meta
            (; asm, entry=LLVM.name(meta.entry))
        end
    end::@NamedTuple{asm::String, entry::String}
end
```
"""
function invoke_compiler(f, @nospecialize(job::CompilerJob), args...; kwargs...)
    world = Dynamic.compiler_world(job)
    if world === nothing
        Base.invoke_in_world(tls_world_age(), f, job, args...; kwargs...)
    else
        invoke_frozen(f, world::FrozenWorld, job, args...; kwargs...)
    end
end

@public FrozenWorld, freeze!, unfreeze_compiler!, invoke_frozen, compiler_world,
        invoke_compiler


## default definitions that can be overridden to influence GPUCompiler's behavior

"""
    uses_julia_runtime(job::CompilerJob)::Bool

Whether the code runs on the host with Julia's own runtime available, so that calls to it do
not need to be replaced.
"""
uses_julia_runtime(@nospecialize(job::CompilerJob)) = false
@public uses_julia_runtime

"""
    optimization_options(job::CompilerJob)::NamedTuple
    optimization_options(target::AbstractCompilerTarget)::NamedTuple

Options for the optimization pipeline, with any of the following keys (and their defaults):

- `instcombine::Bool = true`: when `false`, the pipeline substitutes `InstSimplifyPass`
  for `InstCombinePass`, retaining only the simplification subset of the peephole
  transforms (useful e.g. for downstream rewriters like Enzyme that get confused by
  InstCombine's more aggressive rewrites).
- `aggressiveinstcombine::Bool = true`: the same, for `AggressiveInstCombinePass`.
- `switch_to_lookup::Bool = true`: when `false`, SimplifyCFG does not turn switches into
  lookup tables or bitmaps, which can introduce integer types of arbitrary width.

Targets implement the second method, e.g., because their back-end can't handle what a pass
produces. Options that are returned for the job take precedence.
"""
optimization_options(@nospecialize(job::CompilerJob)) = (;)

# a separate method, so that front-ends that override the one for jobs keep the target's
# defaults, and are not ambiguous with it when they dispatch only on their params.
optimization_options(@nospecialize(target::AbstractCompilerTarget)) = (;)
@public optimization_options

# The value of optimization option `key` for `job`, or `default` if neither the job nor its
# target sets it.
function optimization_option(@nospecialize(job::CompilerJob), key::Symbol, default)
    options = Dynamic.optimization_options(job)::NamedTuple
    defaults = Dynamic.optimization_options(job.config.target)::NamedTuple
    return get(options, key, get(defaults, key, default))
end

"""
    can_vectorize(job::CompilerJob)::Bool

Whether to run LLVM's loop, SLP and vector-combine passes. This only happens at optimization
level 2 and up.
"""
can_vectorize(@nospecialize(job::CompilerJob)) = false
@public can_vectorize

# Should emit PTLS lookup that can be relocated
dump_native(@nospecialize(job::CompilerJob)) = false

"""
    relocation_lowering(job) -> Symbol

Select how a back-end lowers relocations. There is one strategy per class of platform
capability, distinguished by what the platform lets you do to code *after* compiling it:

- `:bake` (the default): the compiler resolves every record during `emit_llvm`, embedding
  session-local addresses. Nothing is left for the loader, but the result cannot persist
  across sessions.
- `:patch`: the platform has a symbol table and writable data after load. The compiler
  emits each slot as a named global *definition* (interior records stay `extinit`
  definitions); the loader looks up each record's `name`, adds its `offset`, and writes the
  resolved word ([`resolved_relocations`](@ref)). Fits CUDA (`cuModuleGetGlobal` +
  `cuMemcpyHtoD`) and equally an ORC consumer caching objects rather than IR.
- `:table`: the platform gives the loader no access to loaded code at all. The compiler
  rewrites every record into an indexed load from a table of words supplied as run-time
  data, obtained through [`relocation_table_pointer`](@ref); the loader materializes
  [`resolved_relocation_table`](@ref) and hands over its base address at dispatch. Fits
  Metal (the table travels in the kernel state).

Both relocatable strategies produce session-portable results, enabling persistent caching
(`can_persist_results`); they require [`supports_relocatable_ir`](@ref). Resolving
relocations permanently roots the referenced Julia values in the process (mirroring Julia's
own codegen), so loaders need no GC bookkeeping of their own.

The strategy is queried both before and after the module moves to the library that optimizes
it (see [`llvm_library`](@ref)), so it must not depend on the active library.

When [`supports_relocatable_ir`](@ref) is false, Julia may still embed unrecorded addresses.
A back-end may lower the records it does receive with any strategy, but the result remains
session-local regardless.

Record names are unique within one object, but not across objects: a relocation-carrying
runtime-library function keeps its names in every kernel it is linked into, and unrelated
jobs can end up with the same name for different values. Loading every object into a symbol
namespace of its own avoids the question. A loader that instead holds several objects in one
namespace (e.g. an ORC `JITDylib`) can rely on `:patch` defining records weakly, so that the
definitions of a name coalesce and patching the survivor serves every object. That is only
correct when those definitions refer to the same value, which the linker does not check: such
a loader must keep one `Relocations` per namespace and `add_relocation!` each object's
records to it, which throws when a name is already taken by another value. This only covers
slots: the record of a relocatable box describes its header and not its payload, so objects
containing boxes (device code) need a namespace of their own. Record globals
have protected visibility: they stay visible to the loader by name, yet are never
preemptible, matching the `dso_local` references Julia emits.

The manifest is frozen once lowered: it then describes emitted code, so adding, dropping or
reordering a record errors. Take a [`copy`](@ref) to work on one afterwards, as
[`apply_relocations!`](@ref) does.
"""
relocation_lowering(@nospecialize(job::CompilerJob)) = :bake

"""
    relocation_table_pointer(job, builder, fun) -> LLVM.Value

Emit, at `builder`'s current position inside `fun`, a pointer to the base of this job's
relocation table: an array of host words the loader fills from
[`resolved_relocation_table`](@ref). Required by back-ends selecting the `:table`
[`relocation_lowering`](@ref) strategy.

The pointer must dominate the whole function, so it has to derive from something available
on entry — a kernel-state argument, typically.
"""
relocation_table_pointer(@nospecialize(job::CompilerJob), builder::IRBuilder,
                         fun::LLVM.Function) =
    error("The `:table` relocation lowering requires " *
          "$(nameof(typeof(job.config.target))) to implement `relocation_table_pointer`")

"""
    runtime_module(job::CompilerJob)::Module

The module with the back-end's implementation of the GPU runtime library, i.e., of functions
like `malloc` and `exception_site`. Every back-end has to implement this, unless it
[`uses_julia_runtime`](@ref) or implements [`device_libraries`](@ref).
"""
runtime_module(@nospecialize(job::CompilerJob)) = error("Not implemented")
@public runtime_module

"""
    is_opaque_constant(job, value) -> Bool

Whether device code may pass the constant `value` along without reading it.

Device code refers to a Julia value that is not isbits by its host address, which is why
validation rejects such constants (except Symbols and types). A back-end that returns `true`
here declares that it has a use for the address itself, for example handing it back to the
host. Validation then accepts device code that only passes the value along (as an argument
or return value of compiled functions, through a `phi` or `select`, in a comparison, or
stored somewhere), and reports code that reads it. This is a diagnostic for ordinary code,
not a guarantee: a value that is stored and loaded again, or converted to an integer and
back, is not followed.

The check applies to relocations that are still symbolic when the IR is validated, so not
with the `:bake` [`relocation_lowering`](@ref) strategy and not on Julia 1.10. The word
device code holds is what [`resolved_relocations`](@ref) returns for the record whose
target is `JuliaValueRef(value)`; resolving it roots the value for the life of the process.
"""
is_opaque_constant(@nospecialize(job::CompilerJob), @nospecialize(value)) = false
@public is_opaque_constant

"""
    isintrinsic(job::CompilerJob, fn::String)::Bool

Whether the function named `fn` is always available to device code, so that validation accepts
calls to it even though the module does not define it.

Targets implement this as well, so back-ends should include the functions of their target:

```julia
GPUCompiler.isintrinsic(@nospecialize(job::MyJob), fn::String) =
    invoke(GPUCompiler.isintrinsic, Tuple{CompilerJob{MyTarget},String}, job, fn) ||
    startswith(fn, "my_")
```
"""
isintrinsic(@nospecialize(job::CompilerJob), fn::String) = false
@public isintrinsic

"""
    runtime_cstring_type(job::CompilerJob)::Type

The Julia type of the string pointers passed to runtime methods declared with the
`Runtime.StringPointer` placeholder (`report_exception` & co). The strings are emitted
as globals in the target's global address space, so targets where that is not the default
should return an `LLVMPtr` in the matching address space.
"""
runtime_cstring_type(@nospecialize(job::CompilerJob)) = Ptr{Cchar}
@public runtime_cstring_type

"""
    get_interpreter(job::CompilerJob)::Core.Compiler.AbstractInterpreter

The interpreter that infers the code of `job`. A custom interpreter must infer in `job.world`
and store its results where GPUCompiler looks them up: on Julia 1.11 and later, under
`Core.Compiler.cache_owner(interp) === cache_owner(job)`; on Julia 1.10, in the `CodeCache`
behind `Core.Compiler.code_cache(interp)`.

Prefer the functions that customize the default interpreter: [`method_tables`](@ref),
[`inference_params`](@ref), [`optimization_params`](@ref) and [`julia_ir_passes`](@ref). Like
those, this depends on internals of Julia's compiler that change between versions.
"""
function get_interpreter end
@public get_interpreter

@static if HAS_INTEGRATED_CACHE
function get_interpreter(@nospecialize(job::CompilerJob))
    GPUInterpreter(job.world;
                   method_table_view=maybe_cached(Dynamic.method_table_view(job)),
                   owner=Dynamic.cache_owner(job),
                   inf_params=Dynamic.inference_params(job),
                   opt_params=Dynamic.optimization_params(job),
                   always_inline=job.config.always_inline,
                   julia_ir_passes=Dynamic.julia_ir_passes(job))
end
else
function get_interpreter(@nospecialize(job::CompilerJob))
    GPUInterpreter(job.world;
                   method_table_view=maybe_cached(Dynamic.method_table_view(job)),
                   code_cache=get_code_cache(job),
                   inf_params=Dynamic.inference_params(job),
                   opt_params=Dynamic.optimization_params(job),
                   always_inline=job.config.always_inline,
                   julia_ir_passes=Dynamic.julia_ir_passes(job))
end
end

"""
    can_throw(job::CompilerJob)::Bool

Whether the code can throw Julia exceptions, using `jl_throw`. If not, calls to `throw` are
replaced with calls to the GPU runtime. Those report the exception without looking at the
thrown value, so code that computes it is removed if Julia can prove that it has no effects.
"""
can_throw(@nospecialize(job::CompilerJob)) = Dynamic.uses_julia_runtime(job)
@public can_throw

"""
    uses_exception_sites(job::CompilerJob)

Whether device code reports exceptions by calling the runtime function
`exception_site(id::Int32)`, instead of `report_exception`, `report_exception_name`,
`report_exception_frame` and `signal_exception`. The id identifies the throw site in the
table that compilation returns as `meta.exception_sites` (see [`ExceptionSite`](@ref)), or
is 0 at debug level 0. Back-ends opt in by returning `true`; the next breaking release will
drop the other runtime functions.

`exception_site` must not throw, and must accept being called by several work-items at
once. Execution doesn't continue after it returns.
"""
uses_exception_sites(@nospecialize(job::CompilerJob)) = false
@public uses_exception_sites

"""
    can_safepoint(job::CompilerJob)::Bool

Whether the code can load from Julia's safepoints. If not, functions are generated without a
safepoint on entry.
"""
can_safepoint(@nospecialize(job::CompilerJob)) = Dynamic.uses_julia_runtime(job)
@public can_safepoint

"""
    kernel_state_type(job::CompilerJob)::Type

The type of the kernel state object, or `Nothing` if this back-end doesn't need one.

An object of this type becomes the first argument of each kernel, and is passed to every
function that, possibly indirectly, accesses it with [`kernel_state_value`](@ref).
"""
kernel_state_type(@nospecialize(job::CompilerJob)) = Nothing
@public kernel_state_type

"""
    pass_by_value(job::CompilerJob)::Bool

Whether to pass aggregates to kernels by value, with LLVM's `byval` attribute, or `byref` if
[`pass_by_ref`](@ref). If not, kernels take pointers to aggregates, like other Julia functions.
"""
pass_by_value(@nospecialize(job::CompilerJob)) = true
@public pass_by_value

"""
    pass_by_ref(job::CompilerJob)::Bool

Whether to use LLVM's `byref` attribute instead of `byval` for the aggregates that kernels take
by value (see [`pass_by_value`](@ref)). This lets the target load fields directly from the
memory that holds the arguments (e.g. the kernarg segment on AMD GPUs), instead of
materializing the entire struct.
"""
pass_by_ref(@nospecialize(job::CompilerJob)) = false
@public pass_by_ref

"""
    valid_function_pointer(job::CompilerJob, ptr::Ptr{Cvoid})::Bool

Whether validation accepts calls to the constant address `ptr`, e.g., because it is the number
of a BPF helper function. The target has to support such calls.
"""
valid_function_pointer(@nospecialize(job::CompilerJob), ptr::Ptr{Cvoid}) = false
@public valid_function_pointer

# Cache partitioning. On Julia 1.11+, the owner is stored on every `CodeInstance` and
# compared via `jl_egal`; custom `target` / `params` containers must be immutable so
# equivalent values can match across package-image deserialization.
#
# On Julia 1.10, where there's no per-CI owner field, this token only identifies the
# session-local `GLOBAL_CI_CACHES` partition in `deprecated.jl`; the immutability
# requirement is still useful for stable hashing.
#
# The token is created and boxed by the CompilerConfig constructor. Returning the boxed field
# is important: passing a freshly-constructed immutable token to the Any-typed C cache API
# allocates on every kernel-cache hit.
@static if HAS_INTEGRATED_CACHE
    cache_owner(job::CompilerJob) = job.config.cache_owner
else
    # Preserve the allocation-free 1.10 path: constructing this specialized immutable token
    # is cheaper than storing an Any-typed box on every CompilerConfig.
    cache_owner(job::CompilerJob) =
        cache_owner(job.config.target, job.config.params, job.config.always_inline)
end

struct SessionResultEntry
    config::CompilerConfig
    value::Any
end

# Not an `IdDict`: on Julia 1.10 and 1.11, storing into one depends on `convert(V, ::Any)`,
# because its `setindex!` doesn't specialize on the value, so packages that add
# `convert(::Type{Vector{T}}, ...)` methods would invalidate the code doing so. Package
# images there can also attach the stores into one `IdDict` to the `setindex!` of another,
# spreading those invalidations to unrelated code.
const session_results_cache = Dict{CodeInstance,Vector{SessionResultEntry}}()
const session_results_lock = ReentrantLock()

function session_results(::Type{V}, ci::CodeInstance, config::CompilerConfig) where {V}
    Base.@lock session_results_lock begin
        entries = get!(session_results_cache, ci) do
            SessionResultEntry[]
        end
        for entry in entries
            entry.config === config && entry.value isa V && return entry.value::V
        end
        value = V()
        push!(entries, SessionResultEntry(config, value))
        return value
    end
end

function can_persist_results(@nospecialize(job::CompilerJob))
    supports_relocatable_ir() && relocation_lowering(job) in (:patch, :table)
end

"""
    cached_results(::Type{V}, job::CompilerJob) -> Union{Nothing,V}

Retrieve the compilation-results struct of type `V` for `job`. Returns `nothing` when no
code has been compiled (or inferred) for the job yet; once code exists, an empty `V` is
created on first access and the same struct is returned ever after. `V` must be a
`mutable struct` with a zero-arg constructor; back-ends define one such struct holding
the artifacts of each compilation stage, check whether the relevant fields are
populated, and fill them in (running the compiler) when not:

```julia
mutable struct MetalResults
    metallib::Union{Nothing,Vector{UInt8}}
    entry::Union{Nothing,String}
    pipelines::Vector{Tuple{MTLDevice,MTLComputePipelineState}}  # session-local
    MetalResults() = new(nothing, nothing, [])
end

GPUCompiler.run_compile_hook(job)
res = GPUCompiler.cached_results(MetalResults, job)
if res === nothing || res.metallib === nothing
    artifacts = ...compile...
    res = @something res GPUCompiler.cached_results(MetalResults, job)
    ...populate res from artifacts...
end
```

Reporting every lookup with [`run_compile_hook`](@ref) lets the `@device_code_*` macros
observe cached kernels without recompiling them.

Compiling the job (through `GPUCompiler.compile`) populates Julia's code cache, so the
post-compile lookup in the example is guaranteed to succeed. To attach results without
generating code — e.g. from an inference-only precompilation workload — run
`precompile(job)` first.

Results are keyed by the method instance, world age, and full `CompilerConfig`. On Julia
1.11+, results persist with the `CodeInstance` only when the back-end selects `:patch` or
`:table` and [`supports_relocatable_ir`](@ref) is true. Other results use a session-local
store. Julia 1.10 always uses the session-local store.

Persistent result structs may contain session-local handles, but back-ends must leave those
fields empty during precompilation.

Thread safety: concurrent calls for the same job return the same struct, but
GPUCompiler does not serialize back-end *compilation*; take a back-end lock around
the check-and-compile sequence (all back-ends already do, e.g. `mtlfunction_lock`).
"""
function cached_results end

@static if HAS_INTEGRATED_CACHE

"""
    PersistentJobResults

Per-CodeInstance container mapping a `CompilerConfig` to the back-end's results struct.

A `CodeInstance` is shared by every job whose [`cache_owner`](@ref) matches — the owner
token only covers what affects *inference* (target, params, `always_inline`). The
remaining `CompilerConfig` fields (`kernel`, `name`, `entry_abi`,
`opt_level`, …) do affect *codegen*, so artifacts must not be shared across them.
Entries are matched by `===` (`jl_egal`): `CompilerConfig` is an immutable struct, so
structurally identical configs compare equal, including against configs deserialized
from package images.
"""
# `CompilerConfig` is an abstract UnionAll here. Keeping it in a tuple stored inline in a
# Vector boxes the config again on every iteration. A non-isbits entry object is stored by
# reference, so both fields are boxed once and hot-path scans allocate nothing.
struct PersistentResultEntry
    config::CompilerConfig
    value::Any
end

mutable struct PersistentJobResults
    entries::Vector{PersistentResultEntry}
    PersistentJobResults() = new(PersistentResultEntry[])
end

const persistent_results_lock = ReentrantLock()

# NOTE: like `cache_owner`, specialized for the launch hot path (bounded number of
#       instantiations: one per back-end and results type).
function persistent_results(::Type{V}, ci::CodeInstance, config::CompilerConfig) where {V}
    results = CompilerCaching.results(PersistentJobResults, ci)
    Base.@lock persistent_results_lock begin
        for entry in results.entries
            entry.config === config && entry.value isa V && return entry.value::V
        end
        v = V()
        push!(results.entries, PersistentResultEntry(config, v))
        return v
    end
end

function cache_view(@nospecialize(job::CompilerJob))
    # `cache_owner` is deliberately stored as Any on CompilerConfig: preserve that box in the
    # CacheView instead of re-specializing and re-boxing the immutable token for the ccall.
    CompilerCaching.CacheView{Any,PersistentJobResults}(cache_owner(job), job.world)
end

# Fetch the CodeInstance backing `job` from the integrated cache. On 1.14+, inference
# caches vararg methods under their compilable (vararg-widened) MethodInstance, which
# for such methods differs from the fully-specialized `job.source`: retry there.
function job_code_instance(@nospecialize(job::CompilerJob))
    cache = cache_view(job)
    ci = get(cache, job.source, nothing)
    @static if VERSION >= v"1.14.0-DEV.2337"
        if ci === nothing
            mi = ccall(:jl_normalize_to_compilable_mi, Any, (Any,),
                       job.source)::MethodInstance
            mi === job.source || (ci = get(cache, mi, nothing))
        end
    end
    return ci
end

# Deliberately lookup-only: when no CI exists, back-ends run codegen (which drives
# inference itself) and re-fetch, instead of us running a standalone inference walk here
# that the compiler's own walk would immediately repeat.
function cached_results(::Type{V}, job::CompilerJob) where {V}
    ci = job_code_instance(job)
    ci === nothing && return nothing
    if can_persist_results(job)
        return persistent_results(V, ci, job.config)
    else
        return session_results(V, ci, job.config)
    end
end

end # HAS_INTEGRATED_CACHE

# Public relocation interface.
@public Relocation, RelocationSiteKind, SlotSite, InteriorSite, Relocations
@public relocation_lowering, relocation_table_pointer
@public apply_relocations!, resolved_relocations, resolved_relocation_table
@public supports_relocatable_ir, JuliaValueRef
@public GPUCompilerCacheToken, cache_owner, cached_results

## method tables
#
# NOTE: these (like `inference_params`, `optimization_params` and `julia_ir_passes` below)
#       may only depend on the world and the config's `target`/`params` values
#       (+ `always_inline`); [`cache_owner`](@ref) relies on that to partition inference
#       results correctly.

# deprecate method_table on next-breaking release
"""
    method_table(config::CompilerConfig)::Core.MethodTable
    method_table(job::CompilerJob)::Core.MethodTable

The method table with overlays for code compiled with `config`, for back-ends that only have
one. New back-ends should implement [`method_tables`](@ref) instead.
"""
method_table(@nospecialize(config::CompilerConfig)) = GLOBAL_METHOD_TABLE
method_table(@nospecialize(job::CompilerJob)) = Dynamic.method_table(job.config)
@public method_table

"""
    method_tables(config::CompilerConfig)::Tuple{Vararg{Core.MethodTable}}
    method_tables(job::CompilerJob)::Tuple{Vararg{Core.MethodTable}}

The method tables with overlays for code compiled with `config`, ordered from most to least
specific: a method in an earlier table wins over one in a later table, even when the latter
is more specific. The default is the [`method_table`](@ref).

Back-ends that combine several tables, e.g., their own overlays with the ones from a package
of device intrinsics, should return all of them here rather than override
[`method_table_view`](@ref). GPUCompiler then adds [`SHARED_METHOD_TABLE`](@ref) at the
bottom of the stack.

The tables also hold the job's binding overlays, declared with
`GPUToolbox.Overlays.@binding_overlay`: host globals that read as a constant in the code
that is compiled for the job, such as `Base.stdout` as the device's output stream. They are
looked up like method overlays, and declaring, replacing or deleting one invalidates the
code that depends on it. See the macro's documentation for which bindings and reads this
applies to, and what isn't tracked.

!!! warning

    Binding overlays are experimental. Their semantics may change in a minor release.

The tables may only depend on the `target` and `params` of the config (see
[`cache_owner`](@ref)), so they are known before there is a job, which is what makes it
possible to look up the function to compile in them (see [`method_table_view`](@ref)).
Back-ends define the method for their config type, and have the one for jobs, which the
compiler uses, forward to it:

```julia
GPUCompiler.method_tables(config::MyCompilerConfig) = (method_table, other_table)
GPUCompiler.method_tables(job::MyCompilerJob) = GPUCompiler.method_tables(job.config)
```

A back-end that only defines the method for jobs keeps compiling what it did:
`method_table_view(config, world)` doesn't know about its tables, so a function that is
looked up through it is the one Julia would call. (What a job compiles deferred is looked up
through the view of that job, which does.)
"""
method_tables(@nospecialize(config::CompilerConfig)) = (Dynamic.method_table(config),)
method_tables(@nospecialize(job::CompilerJob)) = (Dynamic.method_table(job),)
@public method_tables

"""
    method_table_view(config::CompilerConfig, world::UInt)::Core.Compiler.MethodTableView
    method_table_view(job::CompilerJob)::Core.Compiler.MethodTableView

The view through which methods are looked up for code that is compiled with `config` in
`world`, or by `job`: the tables from [`method_tables`](@ref), then
[`SHARED_METHOD_TABLE`](@ref), over Base's method table. Inference uses it for the calls
that the code makes. Use it with [`methodinstance`](@ref) to look up what to compile, so
that the two agree, and an overlay of the function itself is found:

```julia
world = GPUCompiler.tls_world_age()
source = methodinstance(typeof(f), tt, GPUCompiler.method_table_view(config, world))
job = CompilerJob(source, config, world)
```

Back-ends should not need to override this. Ones that do are responsible for the whole stack,
including `SHARED_METHOD_TABLE`, e.g., by wrapping the default view. They should define both
methods, like for `method_tables` (the one for a config as
`method_table_view(config::MyCompilerConfig, world::UInt)`). Returning a view of another type
also gives inference a different interpreter type, so the back-end doesn't share the
inference code that GPUCompiler precompiles.
"""
method_table_view(@nospecialize(config::CompilerConfig), world::UInt) =
    stack_method_tables(world, Dynamic.method_tables(config)..., SHARED_METHOD_TABLE)
method_table_view(@nospecialize(job::CompilerJob)) =
    stack_method_tables(job.world, Dynamic.method_tables(job)..., SHARED_METHOD_TABLE)
@public method_table_view

"""
    inference_params(job::CompilerJob)::Core.Compiler.InferenceParams

The inference parameters of the default interpreter (see [`get_interpreter`](@ref)). These may
only depend on the job's target and parameters. The type is internal to Julia's compiler.
"""
function inference_params(@nospecialize(job::CompilerJob))
    if VERSION >= v"1.12.0-DEV.1017"
        CC.InferenceParams()
    else
        CC.InferenceParams(; unoptimize_throw_blocks=false)
    end
end

@public inference_params

"""
    optimization_params(job::CompilerJob)::Core.Compiler.OptimizationParams

The parameters of Julia's optimizer for the default interpreter (see
[`get_interpreter`](@ref)). These may only depend on the job's target and parameters. The type
is internal to Julia's compiler.
"""
optimization_params(@nospecialize(job::CompilerJob)) =
    # Keep invokes specialized to the inferred argument types. Widening to compilation
    # signatures can lose type information or target code absent from our cache.
    # `infer_compilation_signature` would infer those wider signatures too; it does not
    # preserve specialization.
    CC.OptimizationParams(; compilesig_invokes=false)
@public optimization_params

"""
    julia_ir_passes(job::CompilerJob)::Tuple

The passes to run over the Julia IR of the functions inferred for this job (experimental).

Each pass is called as `pass(interp, opt, ir)` with the interpreter, the function's
`Core.Compiler.OptimizationState` and its `Core.Compiler.IRCode`, after Julia's optimizer
(including its IPO analysis) and before Julia determines the function's inlineability and
stores the IR for inlining into callers, caching and code generation. It returns the new IR,
compacted. Passes run on optimized bodies, not once per compilation: cached results are
reused, and re-inference runs them again. They see internal data structures of Julia's
compiler, so they have to follow its changes across versions, and they must preserve what
Julia already derived from the IR (return type, effects, escapes), e.g. by only removing code
that is dead.

Like the inference parameters, the passes and their behavior may only depend on the job's
target and params (see [`cache_owner`](@ref)). Back-ends can add passes after GPUCompiler's
own:

    GPUCompiler.julia_ir_passes(job::CompilerJob{MyTarget}) =
        (@invoke(GPUCompiler.julia_ir_passes(job::CompilerJob))..., my_pass!)
"""
function julia_ir_passes(@nospecialize(job::CompilerJob))
    passes = ()
    if !Dynamic.can_throw(job)
        passes = (passes..., drop_throw_arguments!)
    end
    return passes
end
@public julia_ir_passes

"""
    llvm_debug_info(job::CompilerJob)::LLVM.DebugEmissionKind.T

How much debug information to emit. This defaults to what the debug level of the job asks for.
"""
function llvm_debug_info(@nospecialize(job::CompilerJob))
    if job.config.debug_level == 0
        LLVM.DebugEmissionKind.NoDebug
    elseif job.config.debug_level == 1
        LLVM.DebugEmissionKind.LineTablesOnly
    elseif job.config.debug_level >= 2
        LLVM.DebugEmissionKind.FullDebug
    end
end
@public llvm_debug_info


## extension points at important stages of compilation
#
# roughly in the order in which they run. some run several times, or only with certain options
# (see the README). they modify the module in place, and should not dispose of it.

"""
    prepare_job!(job::CompilerJob)

Prepare the environment for the compilation of `job`, e.g., by priming the cache with entries
that cannot be easily inferred. This also runs for the functions of the GPU runtime, and for
jobs that are compiled as part of another one.
"""
prepare_job!(@nospecialize(job::CompilerJob)) = return
@public prepare_job!

"""
    finish_module!(job::CompilerJob, mod::LLVM.Module, entry::LLVM.Function)::LLVM.Function

Process the module that Julia generated for `job`, and return its entry point. `mod` is not
linked or optimized yet. This runs for every job, including those that are compiled as part of
another one, and is the last chance to request such jobs (see [`deferred_codegen!`](@ref)). A
function that replaces the entry point has to take over its name.

Targets implement this as well, so back-ends should call the method of their target. `MyJob`
has to include the target, as methods that only dispatch on the parameters are ambiguous:

```julia
function GPUCompiler.finish_module!(@nospecialize(job::MyJob), mod::LLVM.Module,
                                    entry::LLVM.Function)
    entry = invoke(GPUCompiler.finish_module!,
                   Tuple{CompilerJob{MyTarget},LLVM.Module,LLVM.Function}, job, mod, entry)
    # ...
    return entry
end
```
"""
finish_module!(@nospecialize(job::CompilerJob), mod::LLVM.Module, entry::LLVM.Function) =
    entry
@public finish_module!

"""
    link_libraries!(job::CompilerJob, mod::LLVM.Module)

Link the back-end's own bitcode libraries into `mod`. This runs before GPUCompiler first links
[`device_libraries`](@ref). When optimizing code that doesn't use Julia's runtime, it runs again
after lowering allocations. It doesn't run with `libraries=false`.

This is for back-ends that need to link bitcode themselves. Prefer
[`device_libraries`](@ref).
"""
link_libraries!(@nospecialize(job::CompilerJob), mod::LLVM.Module) = return
@public link_libraries!

"""
    prepare_device_ir!(job, mod)

Set target attributes or fold queries about the target before optimization. For example,
the PTX back-end folds libdevice's `__nvvm_reflect` calls and sets fast-math flags.

GPUCompiler calls this on the whole module after linking and again if legalization imports
more code. It must be safe to repeat. Use `finish_linked_module!` for work that runs once,
such as changing kernel arguments.

This hook also runs on individual Julia library functions before GPUCompiler optimizes and
caches them for late import. Only use the job's target and compiler parameters to decide
how to prepare the IR.
"""
prepare_device_ir!(@nospecialize(job::CompilerJob), mod::LLVM.Module) = return

"""
    legalize_device_ir!(job, mod)

Rewrite operations the target can't select. GPUCompiler resolves any new calls against
[`device_libraries`](@ref). For example, on NVPTX a back-end can replace scalar
`llvm.sin.f32` calls with libdevice's `__nv_sinf`.

    function GPUCompiler.legalize_device_ir!(job::MyJob, mod::LLVM.Module)
        for f in mod.functions
            GPUCompiler.lower_intrinsic_calls!(f) do builder, call, intrinsic
                intrinsic == LLVM.Intrinsic("llvm.sin") || return nothing
                call.value_type == LLVM.FloatType() || return nothing
                GPUCompiler.call_declared!(builder, "__nv_sinf", call.value_type,
                                           collect(call.arguments))
            end
        end
    end

This hook runs after optimization and before GC lowering. With `optimize=false` it runs
directly on the linked module. Compiling a kernel with `libraries=false` skips this hook.

GPUCompiler also runs this hook on each late import from a [`JuliaLibrary`](@ref), after
optimizing it separately if requested. This lets you change signatures consistently, e.g.
to pass `Float64` values as `i64`. Preserve function names and base target decisions only
on the job's target and compiler parameters. Late imports from a [`BitcodeLibrary`](@ref)
must already be legal.
"""
legalize_device_ir!(@nospecialize(job::CompilerJob), mod::LLVM.Module) = return

@public prepare_device_ir!, legalize_device_ir!

"""
    finish_linked_module!(job::CompilerJob, mod::LLVM.Module)

Process the module before optimization, after compiling the jobs that it requests and linking
libraries. This only runs for top-level jobs, and once, so not on library functions that
GPUCompiler links later (see [`prepare_device_ir!`](@ref)).
"""
finish_linked_module!(@nospecialize(job::CompilerJob), mod::LLVM.Module) = return
@public finish_linked_module!

"""
    julia_reference_addrspace(job::CompilerJob)::Int

The address space that Julia's references (pointers in its address spaces for the objects
it manages) are lowered to. These pointers can point to any memory a kernel uses (the stack,
global memory, ...), so this should be the generic address space.
"""
julia_reference_addrspace(@nospecialize(job::CompilerJob)) = 0
@public julia_reference_addrspace

# post-runtime-intrinsic-lowering processing of the module
finish_runtime_intrinsics!(@nospecialize(job::CompilerJob), mod::LLVM.Module) = false

"""
    optimize_module!(job::CompilerJob, mod::LLVM.Module)

Run additional optimizations, after GPUCompiler's optimization pipeline. This does not run with
`optimize=false`.
"""
optimize_module!(@nospecialize(job::CompilerJob), mod::LLVM.Module) = return
@public optimize_module!

"""
    finish_ir!(job::CompilerJob, mod::LLVM.Module, entry::LLVM.Function)::LLVM.Function

Process the final IR, right before validation and machine-code generation, and return the entry
point. This only runs as part of top-level jobs, also with `optimize=false`: once for the job
itself, and once for every other kernel in the module, with the job and entry point of that
kernel. The function returned for those other kernels is not used.

Targets implement this as well, so back-ends should call the method of their target, like for
[`finish_module!`](@ref).
"""
finish_ir!(@nospecialize(job::CompilerJob), mod::LLVM.Module, entry::LLVM.Function) =
    entry
@public finish_ir!

"""
    validate_ir(job::CompilerJob, mod::LLVM.Module, callers)::Vector{IRError}

The errors that make a module invalid for this back-end, as [`IRError`](@ref)s. Create those with
[`backtrace`](@ref), and use [`record_callers!`](@ref) to add the calls that reach an error to
`callers`.

Targets implement this as well, so back-ends should include the errors of their target:

```julia
function GPUCompiler.validate_ir(job::MyJob, mod::LLVM.Module, callers)
    errors = invoke(GPUCompiler.validate_ir,
                    Tuple{CompilerJob{MyTarget},LLVM.Module,Any}, job, mod, callers)
    # ...
    return errors
end
```

There is also a method without `callers`, but it is only called if neither the back-end nor the
target implements this one.
"""
validate_ir(@nospecialize(job::CompilerJob), mod::LLVM.Module) = IRError[]
validate_ir(@nospecialize(job::CompilerJob), mod::LLVM.Module, callers) = Dynamic.validate_ir(job, mod)
@public validate_ir


## calling the interface

# back-ends extend `GPUCompiler.f`, but we call `Dynamic.f`, which hides the call from inference.
# otherwise, adding a method, i.e., loading a back-end, could invalidate the precompiled code of
# every caller, all the way up to `compile`. that includes the code of back-ends that are loaded
# later, even if they freeze the world their compiler runs in.
#
# this applies to every function that back-ends are meant to extend, regardless of whether
# calling it directly would cause invalidations today, as that depends on which methods there
# are. only code that looks up a compiled kernel calls them directly, as this would allocate.
module Dynamic
    using ..GPUCompiler: GPUCompiler, FrozenWorld, CompilerCaching, AbstractCompilerTarget,
                         AbstractCompilerParams, CC, LLVM
    using Core: CodeInstance, CodeInfo

    for (f, T) in [
            # targets
            :source_code              => String,
            :llvm_triple              => String,
            :llvm_machine             => Union{Nothing,LLVM.TargetMachine},
            :llvm_library             => LLVM.Library,
            :llvm_datalayout          => Union{Nothing,String},
            :llvm_targetinfo          => Union{Nothing,LLVM.AbstractTargetTransformInfo},
            :llvm_syncscope           => String,
            :have_fma                 => Bool,
            :dwarf_version            => Int32,
            :nest_target              => AbstractCompilerTarget,
            # properties of the back-end
            :nest_params              => AbstractCompilerParams,
            :compiler_world           => Union{Nothing,FrozenWorld},
            :runtime_module           => Module,
            :runtime_cstring_type     => Type,
            :device_libraries         => Any,
            :uses_julia_runtime       => Bool,
            :isintrinsic              => Bool,
            :is_opaque_constant       => Bool,
            :valid_function_pointer   => Bool,
            :can_throw                => Bool,
            :can_safepoint            => Bool,
            :can_vectorize            => Bool,
            :optimization_options     => NamedTuple,
            :uses_exception_sites     => Bool,
            :kernel_state_type        => Type,
            :pass_by_value            => Bool,
            :pass_by_ref              => Bool,
            :param_spill_address_space => Union{Nothing,Int},
            :julia_reference_addrspace => Int,
            :metal_global_constant_addrspace => Int,
            :llvm_debug_info          => LLVM.DebugEmissionKind.T,
            :relocation_lowering      => Symbol,
            :relocation_namespace     => String,
            :relocation_table_pointer => LLVM.Value,
            # inference
            :method_table             => Any,
            :method_tables            => Tuple{Vararg{Core.MethodTable}},
            :method_table_view        => CC.MethodTableView,
            :inference_params         => CC.InferenceParams,
            :optimization_params      => CC.OptimizationParams,
            :julia_ir_passes          => Tuple,
            :get_interpreter          => CC.AbstractInterpreter,
            :cache_owner              => Any,
            # processing code
            :prepare_job!             => Any,
            :finish_module!           => LLVM.Function,
            :link_libraries!          => Any,
            :prepare_device_ir!       => Any,
            :finish_linked_module!    => Any,
            :legalize_device_ir!      => Any,
            :optimize_module!         => Any,
            :finish_ir!               => LLVM.Function,
            :validate_ir              => Any,
            # internal, but these depend on methods that packages define for their interpreter
            :drive_inference!         => Any,
            :method_table_view_world  => UInt,
            :typeinf_type             => Any,
            :job_code_instance        => Union{Nothing,CodeInstance}]
        @eval @inline $f(args...) = Base.inferencebarrier(GPUCompiler.$f)(args...)::$T
    end
    @inline get_codeinfos(args...) =
        Base.inferencebarrier(CompilerCaching.get_codeinfos)(args...)::Vector{Pair{CodeInstance,CodeInfo}}
end
