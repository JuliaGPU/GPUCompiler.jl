# Interactive reflection (`interactive=true`) with Cthulhu.jl.
module CthulhuExt

using GPUCompiler: GPUCompiler, GPUInterpreter
import Cthulhu

# Cthulhu 3 needs a provider for every interpreter it descends with; the default one
# wraps the interpreter like Cthulhu 2 did implicitly
if isdefined(Cthulhu, :AbstractProvider)
    Cthulhu.AbstractProvider(interp::GPUInterpreter) = Cthulhu.DefaultProvider(interp)
end

# Cthulhu infers with an interpreter of its own that wraps ours, and that creates the frames.
# Their reads of overlaid bindings have to be redirected like in the frames we create (see
# bindings.jl), or the code shown is not the code that is compiled.
const CC = GPUCompiler.CC
function CC.InferenceState(result::CC.InferenceResult, cache_mode::GPUCompiler.CacheMode,
                           interp::Cthulhu.CthulhuInterpreter)
    sv = @invoke CC.InferenceState(result::CC.InferenceResult,
                                   cache_mode::GPUCompiler.CacheMode,
                                   interp::CC.AbstractInterpreter)
    sv === nothing && return nothing
    native = interp.native
    native isa GPUInterpreter && GPUCompiler.redirect_binding_reads!(native, sv)
    return sv
end

descend(mi::Core.MethodInstance; warntype::Bool, kwargs...) =
    warntype ? Cthulhu.descend_code_warntype(mi; kwargs...) :
               Cthulhu.descend_code_typed(mi; kwargs...)

function __init__()
    GPUCompiler.descender[] = descend
end

end
