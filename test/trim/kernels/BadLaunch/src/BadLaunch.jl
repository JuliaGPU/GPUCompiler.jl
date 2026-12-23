# A library whose kernels can't be compiled while building it, which must fail the build.
module BadLaunch

using GPUCompiler
using TestBackends: PTXOptions, kernel, launch

store(p, x) = (unsafe_store!(p, x); return)

# the argument types are only known when the program runs. The launch is in a function that
# isn't inlined, like one of a back-end can be.
const signatures = (Tuple{Ptr{Int}, Int}, Tuple{Ptr{Float64}, Float64})
@noinline launch_any(i) = sizeof(kernel(PTXOptions{70}, store, signatures[i]).code)
Base.@ccallable unresolved(i::Cint)::Cint = launch_any(i) % Cint

# no back-end handles these options
struct UnknownOptions end
Base.@ccallable unhandled()::Cint = sizeof(launch(UnknownOptions, store, Int[0], 1).code) % Cint

# kernels can't return values
returns_value(p) = unsafe_load(p)
Base.@ccallable failing()::Cint = sizeof(launch(PTXOptions{70}, returns_value, Int[0]).code) % Cint

# a back-end whose compiler dies, launched only by `crash.jl`
struct DyingOptions end
GPUCompiler.prebuilt_image(::Type{DyingOptions}, ft, tt) = ccall(:_exit, Cvoid, (Cint,), 1)
dying_image() = launch(DyingOptions, store, Int[0], 1)

# and one whose process fails when it is done with the kernels
struct DyingLaterOptions end
GPUCompiler.prebuilt_image(::Type{DyingLaterOptions}, ft, tt) =
    atexit(() -> ccall(:_exit, Cvoid, (Cint,), 1))

end
