# Kernels whose code depends on methods that other packages add: `Extra` adds a method to
# `value`, and `Values`' extension for `Extra` one to `ext_value`. A prebuilt kernel must be
# compiled with them, like in a session.
module Values

using TestBackends: PTXOptions, launch

value(x) = 111
ext_value(x) = 333
value_kernel(p) = (unsafe_store!(p, value(1)); return)
ext_kernel(p) = (unsafe_store!(p, ext_value(1)); return)
values_image() = launch(PTXOptions{70}, value_kernel, Int[0])
ext_image() = launch(PTXOptions{70}, ext_kernel, Int[0])

# a launch in this package's precompiled code
const_kernel(p) = (unsafe_store!(p, 555555); return)
precompiled_image() = launch(PTXOptions{70}, const_kernel, Int[0])
precompile(precompiled_image, ())

# a kernel and an argument type for `KernelProgram/script.jl`, which uses them by name; the
# kernel calls a parametric constructor
export Box, box_kernel
struct Box{T}
    x::T
end
box_kernel(p, b) = (unsafe_store!(p, Box{Int}(b.x).x); return)

# a kernel that launches another one from the device, whose function this package overrides
# for device code; the override calls `helper`, which `BadLaunch/script.jl` changes
using GPUCompiler: SHARED_METHOD_TABLE, deferred_codegen
helper(x) = 666
child_entry(p) = (unsafe_store!(p, 0); return)
Base.Experimental.@overlay SHARED_METHOD_TABLE child_entry(p::Ptr{Int}) =
    (unsafe_store!(p, helper(1)); return)
launcher_kernel(p) = (unsafe_store!(Ptr{Ptr{Cvoid}}(p),
    deferred_codegen(Val(typeof(child_entry)), Val(Tuple{Ptr{Int}}))); return)
launcher_image() = launch(PTXOptions{70}, launcher_kernel, Int[0])

end
