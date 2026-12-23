# The C library that `run.jl` builds: its `@ccallable` functions (it has no `@main`) launch
# kernels with two back-ends. Each returns the name of a kernel's entry point and stores its
# code, which `check.c` verifies. The kernels are found and compiled while `juliac --trim`
# builds the library.
module KernelProgram

using GPUCompiler: deferred_codegen
using TestBackends: Image, PTXOptions, NativeOptions, launch, last_setup
import Values

# changes what two kernels of `Values` compute, which don't depend on it otherwise
import Extra

function saxpy(a, x, y)
    unsafe_store!(y, a * unsafe_load(x) + unsafe_load(y))
    return
end

fill_kernel(p, v) = (unsafe_store!(p, v); return)

# a kernel that launches another one, from the device
child_kernel(p) = (unsafe_store!(p, 42); return)
function parent_kernel(p)
    unsafe_store!(Ptr{Ptr{Cvoid}}(p), deferred_codegen(Val(typeof(child_kernel)),
                                                       Val(Tuple{Ptr{Int}})))
    return
end

# keep what C is given, in case it was compiled in this session
const images = Image[]
function give(image::Image, code::Ptr{Ptr{UInt8}}, len::Ptr{Csize_t})
    push!(images, image)
    unsafe_store!(code, pointer(image.code))
    unsafe_store!(len, sizeof(image.code))
    return pointer(image.entry)
end

const Code = Ptr{Ptr{UInt8}}
const Len = Ptr{Csize_t}

# one kernel, for two argument types, and with other options
Base.@ccallable saxpy_f32(c::Code, l::Len)::Ptr{UInt8} =
    give(launch(PTXOptions{70}, saxpy, 2f0, Float32[1], Float32[2]), c, l)
Base.@ccallable saxpy_f64(c::Code, l::Len)::Ptr{UInt8} =
    give(launch(PTXOptions{70}, saxpy, 2.0, Float64[1], Float64[2]), c, l)
Base.@ccallable saxpy_sm80(c::Code, l::Len)::Ptr{UInt8} =
    give(launch(PTXOptions{80}, saxpy, 2f0, Float32[1], Float32[2]), c, l)
Base.@ccallable parent_ptx(c::Code, l::Len)::Ptr{UInt8} =
    give(launch(PTXOptions{70}, parent_kernel, Int[0]), c, l)

# another kernel, with the other back-end, which also launches its setup kernel
Base.@ccallable fill_native(c::Code, l::Len)::Ptr{UInt8} =
    give(launch(NativeOptions, fill_kernel, Int[0], 1), c, l)
Base.@ccallable setup_entry()::Ptr{UInt8} = pointer(last_setup[])

# closures, without and with an (isbits) capture, and a kernel with a type argument; the two
# closures of `adder` have the same type, so they share one image
const no_capture = p -> (unsafe_store!(p, 1); return)
adder(a) = p -> (unsafe_store!(p, unsafe_load(p) + a); return)
typed_kernel(p, ::Type{T}) where {T} = (unsafe_store!(p, T(1)); return)
Base.@ccallable closure_ptx(c::Code, l::Len)::Ptr{UInt8} =
    give(launch(PTXOptions{70}, no_capture, Int[0]), c, l)
Base.@ccallable capture_ptx(c::Code, l::Len)::Ptr{UInt8} =
    give(launch(PTXOptions{70}, adder(2), Int[0]), c, l)
Base.@ccallable capture3_ptx(c::Code, l::Len)::Ptr{UInt8} =
    give(launch(PTXOptions{70}, adder(3), Int[0]), c, l)
Base.@ccallable type_ptx(c::Code, l::Len)::Ptr{UInt8} =
    give(launch(PTXOptions{70}, typed_kernel, Float32[0], Float32), c, l)

# kernels of another package, which call methods that `Extra` and an extension add, and one
# that is launched from that package's precompiled code
Base.@ccallable values_ptx(c::Code, l::Len)::Ptr{UInt8} = give(Values.values_image(), c, l)
Base.@ccallable ext_ptx(c::Code, l::Len)::Ptr{UInt8} = give(Values.ext_image(), c, l)
Base.@ccallable precompiled_ptx(c::Code, l::Len)::Ptr{UInt8} =
    give(Values.precompiled_image(), c, l)

end
