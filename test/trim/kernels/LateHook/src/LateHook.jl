# A library with another collection hook, which evaluates a method that a kernel uses again
# after GPUCompiler compiled it, at the same place but with other code (GPUCompiler's hook
# runs first, as GPUCompiler is loaded first). Its build must fail.
module LateHook

import Values

Base.@ccallable late()::Cint = sizeof(Values.values_image().code) % Cint

const calls = Ref(0)
function __collect_hook__(code)
    (calls[] += 1) == 1 || return false
    m = only(methods(Values.value))
    Core.eval(Values, Expr(:(=), :(value(x)),
                           Expr(:block, LineNumberNode(Int(m.line), m.file), 777777)))
    return true
end

end
