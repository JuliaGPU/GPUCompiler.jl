# Device library for targets without double precision

"""
    softfloat_library()

Return the Julia library that implements the calls emitted by [`legalize!`](@ref).
Include it in `GPUCompiler.device_libraries(job)` for the same targets that call
`legalize!` from `GPUCompiler.legalize_device_ir!`.

The library implements IEEE 754 binary64 arithmetic, rounding to nearest with ties to even. It
supports subnormals, signed zeros and infinities. It doesn't track
floating-point exception flags or implement atomic arithmetic.
"""
softfloat_library() = LIBRARY

# Base's `sin` can call `add64` and `mul64` over a hundred times each. Share the large
# routines, from 79 instructions for narrowing conversions to 444 for `fma64`. Force the
# others inline so constant arguments can simplify them further.
const OUTLINED = (:add64, :mul64, :div64, :sqrt64, :fma64, :f64_to_f32, :f64_to_f16,
                  :f64_to_bf16)

helper_name(name::Symbol) = "gpu_softfloat_$name"

# Pass floating-point values as their bits, including the narrower formats. Julia returns
# `Bool` as `i8`, so the caller converts comparison results to `i1`.
rint(x::SoftFloat64) = round(x, RoundNearest)
round_ties_away(x::SoftFloat64) = round(x, RoundNearestTiesAway)
i64_to_f64(x::Int64) = SoftFloat64(x)
u64_to_f64(x::UInt64) = SoftFloat64(x)
f64_to_i64(x::SoftFloat64) = unsafe_trunc(Int64, x)
f64_to_u64(x::SoftFloat64) = unsafe_trunc(UInt64, x)
f16_to_f64(x::UInt16) = SoftFloat64(reinterpret(Float16, x))
bf16_to_f64(x::UInt16) = SoftFloat64(reinterpret(SoftBFloat16, x))
f32_to_f64(x::UInt32) = SoftFloat64(reinterpret(Float32, x))
f64_to_f32(x::SoftFloat64) = reinterpret(UInt32, Float32(x))
f64_to_f16(x::SoftFloat64) = reinterpret(UInt16, Float16(x))
f64_to_bf16(x::SoftFloat64) = reinterpret(UInt16, SoftBFloat16(x))

const METHODS = map([
        # arithmetic
        (:add64, +, SoftFloat64, (SoftFloat64, SoftFloat64)),
        (:mul64, *, SoftFloat64, (SoftFloat64, SoftFloat64)),
        (:div64, /, SoftFloat64, (SoftFloat64, SoftFloat64)),
        (:sqrt64, sqrt, SoftFloat64, (SoftFloat64,)),
        (:fma64, fma, SoftFloat64, (SoftFloat64, SoftFloat64, SoftFloat64)),
        (:neg64, -, SoftFloat64, (SoftFloat64,)),
        (:abs64, abs, SoftFloat64, (SoftFloat64,)),
        (:copysign64, copysign, SoftFloat64, (SoftFloat64, SoftFloat64)),
        # comparisons
        (:eq64, ==, Bool, (SoftFloat64, SoftFloat64)),
        (:lt64, <, Bool, (SoftFloat64, SoftFloat64)),
        (:le64, <=, Bool, (SoftFloat64, SoftFloat64)),
        (:unordered64, unordered, Bool, (SoftFloat64, SoftFloat64)),
        (:minimum64, min, SoftFloat64, (SoftFloat64, SoftFloat64)),
        (:maximum64, max, SoftFloat64, (SoftFloat64, SoftFloat64)),
        (:minnum64, minnum, SoftFloat64, (SoftFloat64, SoftFloat64)),
        (:maxnum64, maxnum, SoftFloat64, (SoftFloat64, SoftFloat64)),
        # rounding to integral values
        (:trunc64, trunc, SoftFloat64, (SoftFloat64,)),
        (:rint64, rint, SoftFloat64, (SoftFloat64,)),
        (:round64, round_ties_away, SoftFloat64, (SoftFloat64,)),
        (:floor64, floor, SoftFloat64, (SoftFloat64,)),
        (:ceil64, ceil, SoftFloat64, (SoftFloat64,)),
        # conversions
        (:i64_to_f64, i64_to_f64, SoftFloat64, (Int64,)),
        (:u64_to_f64, u64_to_f64, SoftFloat64, (UInt64,)),
        (:f64_to_i64, f64_to_i64, Int64, (SoftFloat64,)),
        (:f64_to_u64, f64_to_u64, UInt64, (SoftFloat64,)),
        (:f16_to_f64, f16_to_f64, SoftFloat64, (UInt16,)),
        (:bf16_to_f64, bf16_to_f64, SoftFloat64, (UInt16,)),
        (:f32_to_f64, f32_to_f64, SoftFloat64, (UInt32,)),
        (:f64_to_f32, f64_to_f32, UInt32, (SoftFloat64,)),
        (:f64_to_f16, f64_to_f16, UInt16, (SoftFloat64,)),
        (:f64_to_bf16, f64_to_bf16, UInt16, (SoftFloat64,)),
    ]) do (name, f, return_type, argument_types)
    GPUCompiler.DeviceLibraryMethod(f, return_type, argument_types;
                                    name, llvm_name=helper_name(name),
                                    always_inline=!(name in OUTLINED))
end

const LIBRARY = GPUCompiler.JuliaLibrary(:softfloat64, METHODS)
