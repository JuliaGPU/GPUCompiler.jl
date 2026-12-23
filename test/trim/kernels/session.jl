# Run KernelProgram in a session, without trimming, where it compiles its kernels as usual, and
# write each kernel's image to `$(ARGS[1])/<function>.{entry,code}` for `check.c`.
using KernelProgram, KernelLib, Values
import GPUCompiler
println("toolchain: ", GPUCompiler.TOOLCHAIN)

# the launch in `Values.precompiled_image` comes from its package image
mi = only(Base.specializations(only(methods(Values.precompiled_image))))
isdefined(mi, :cache) || error("Values.precompiled_image wasn't precompiled")

dir = mkpath(ARGS[1])
for name in (:saxpy_f32, :saxpy_f64, :saxpy_sm80, :parent_ptx, :fill_native, :closure_ptx,
             :capture_ptx, :capture3_ptx, :type_ptx, :values_ptx, :ext_ptx, :precompiled_ptx)
    code = Ref{Ptr{UInt8}}()
    len = Ref{Csize_t}()
    entry = GC.@preserve code len unsafe_string(getfield(KernelLib, name)(
        Base.unsafe_convert(Ptr{Ptr{UInt8}}, code), Base.unsafe_convert(Ptr{Csize_t}, len)))
    write(joinpath(dir, "$name.entry"), entry)
    write(joinpath(dir, "$name.code"), unsafe_wrap(Array, code[], len[]))
    println("$name: $entry, $(len[]) bytes")
end
# the setup kernel only runs for prebuilt kernels
println("setup_entry: \"", unsafe_string(KernelLib.setup_entry()), "\"")
