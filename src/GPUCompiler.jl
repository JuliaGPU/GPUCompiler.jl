module GPUCompiler

using LLVM, LLVM.IR, LLVM.Build, LLVM.Passes, LLVM.ORC
using LLVM.Interop


using ExprTools: splitdef, combinedef

using Libdl

using Preferences

"""
    RUNTIME_CODEGEN::Bool

Whether GPUCompiler may generate code, including during precompilation and image builds.
Back-ends should skip compiler workloads when this compile-time preference is false.
The `runtime_codegen` preference defaults to `true`; changes require restarting Julia.
"""
const RUNTIME_CODEGEN = let value = @load_preference("runtime_codegen", true)
    value isa Bool || throw(ArgumentError("GPUCompiler preference runtime_codegen must be true or false (Boolean), got $(repr(value))."))
    value
end

const ENABLE_TRACY = parse(Bool, @load_preference("tracy", "false"))

"""
    enable_tracy!(state::Bool=true)

Activate tracy in the current environment.
You will need to restart your Julia environment for it to take effect.
"""
function enable_tracy!(state::Bool=true)
    @set_preferences!("tracy"=>string(state))
end

if ENABLE_TRACY
    using Tracy
else
    macro tracepoint(name, expr)
        return esc(expr)
    end
end

const CC = Core.Compiler
using Core: MethodInstance, CodeInstance, CodeInfo
using Base: allocatedinline

# `HAS_INTEGRATED_CACHE` distinguishes 1.11+ (owner-keyed `Core.Compiler.InternalCodeCache`)
# from 1.10 (per-interpreter `CodeCache` dict + invalidation callbacks). The two have
# disjoint shapes; everything cache-related fans on this flag.
const HAS_INTEGRATED_CACHE = VERSION >= v"1.11.0-DEV.1552"

# Loads as an empty shell on 1.10; on 1.11+ provides `CacheView`, `typeinf!`,
# `get_codeinfos`, `lookup`, `results`, etc. We `import` the module name (not its
# exports) to avoid clashing with `LLVM.lookup`; internal call sites qualify with
# `CompilerCaching.`.
import CompilerCaching

import ScopedValues
using ScopedValues: ScopedValue, with

# The hook installed by `with_compile_hook` and the `@device_code_*` macros. Declared
# here so that files included earlier (notably `deprecated.jl`) can reference it.
const active_compile_hook = ScopedValue{Any}(nothing)

# Called as `hook(job, err)` when compiling `job` throws `err`, for the `only_failed` mode
# of the `@device_code_*` macros. Only `compile` reports to it, so back-ends need not.
const compile_failure_hook = ScopedValue{Any}(nothing)

include("utils.jl")
@public RUNTIME_CODEGEN
@public run_compile_hook, with_compile_hook, emit_hooked_compilation
include("mangling.jl")

# compiler interface and implementations
include("interface.jl")
include("relocation.jl")
include("atomics.jl")
include("error.jl")
include("native.jl")
include("ptx.jl")
include("gcn.jl")
include("spirv.jl")
include("bpf.jl")
include("metal.jl")

include("runtime.jl")

# compiler implementation
include("deprecated.jl")
include("jlgen.jl")
include("bindings.jl")
include("external.jl")
@public external_call, external_libraries
include("irgen.jl")
include("param_spill.jl")
include("exception_sites.jl")
include("determinism.jl")
include("addrspaces.jl")
include("optim.jl")
include("validation.jl")
include("rtlib.jl")
include("mcgen.jl")
include("debug.jl")
include("driver.jl")

# other reusable functionality
include("execution.jl")
include("static_assert.jl")
include("reflection.jl")

if RUNTIME_CODEGEN
    include("precompile.jl")
end

function __init__()
    if RUNTIME_CODEGEN
        # The trim verifier rejects the dynamically dispatched stderr color lookup.
        STDERR_HAS_COLOR[] = get(stderr, :color, false)
    end
    empty!(session_results_cache)

    @static if !HAS_INTEGRATED_CACHE
        # CodeInstances created by GPUCompiler's precompile workload are process-local.
        empty!(GLOBAL_CI_CACHES)
    end

    @static if ENABLE_TRACY
        Tracy.@register_tracepoints()
    end
    if RUNTIME_CODEGEN
        register_deferred_codegen()
        initialize_llvm()
        mark_llvm_initialized()
    end
end

end # module
