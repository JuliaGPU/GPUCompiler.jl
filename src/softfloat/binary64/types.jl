## binary64 representation

"""
    SoftFloat64 <: AbstractFloat

An IEEE 754 binary64 value with the same bits as `Float64`. Arithmetic uses integer
operations up to 64 bits wide. `SoftFloat64(x::Float64)` and `Float64(x::SoftFloat64)`
reinterpret the bits.

Arithmetic, `sqrt`, `fma`, `round` and conversions from integers or to narrower floats
accept a trailing `RoundingMode`, e.g. `+(a, b, RoundUp)`. The default is round to nearest,
ties to even.

Arithmetic and rounding canonicalize NaN results to `0x7ff8000000000000`. Negation,
`abs` and `copysign` preserve NaN payloads. There are no floating-point exception flags.
"""
primitive type SoftFloat64 <: AbstractFloat 64 end

SoftFloat64(x::Float64) = reinterpret(SoftFloat64, x)
Base.Float64(x::SoftFloat64) = reinterpret(Float64, x)
Base.show(io::IO, x::SoftFloat64) = print(io, "SoftFloat64(", Float64(x), ")")

# Reuse the format of Float64.
for f in (:sign_mask, :exponent_mask, :significand_mask, :exponent_one, :exponent_half,
          :significand_bits, :exponent_bits, :exponent_bias, :exponent_max, :exponent_raw_max)
    @eval Base.$f(::Type{SoftFloat64}) = Base.$f(Float64)
end
Base.uinttype(::Type{SoftFloat64}) = UInt64
Base.precision(::Type{SoftFloat64}; base::Integer=2) = precision(Float64; base)
Base.eps(::Type{SoftFloat64}) = SoftFloat64(eps(Float64))
Base.eps(x::SoftFloat64) = abs(x - reinterpret(SoftFloat64, bits(x) ⊻ UInt64(1)))

# Keep mixed arithmetic in software for the types we can convert.
Base.promote_rule(::Type{SoftFloat64}, ::Type{T}) where
    {T<:Union{Bool,Int8,UInt8,Int16,UInt16,Int32,UInt32,Int64,UInt64,Float16,Float32,Float64}} = SoftFloat64

# Conversions also use these helpers for Float16 and Float32.

bits(x::T) where {T} = reinterpret(uinttype(T), x)

Base.signbit(x::SoftFloat64) = reinterpret(Int64, x) < 0
Base.isnan(x::SoftFloat64) = bits(x) & ~sign_mask(SoftFloat64) > exponent_mask(SoftFloat64)
Base.isinf(x::SoftFloat64) = bits(x) & ~sign_mask(SoftFloat64) == exponent_mask(SoftFloat64)
Base.isfinite(x::SoftFloat64) = bits(x) & exponent_mask(SoftFloat64) != exponent_mask(SoftFloat64)
Base.iszero(x::SoftFloat64) = bits(x) & ~sign_mask(SoftFloat64) == 0
Base.issubnormal(x::SoftFloat64) = (bits(x) & exponent_mask(SoftFloat64) == 0) & !iszero(x)

## special values
signed_zero(::Type{T}, sign::Bool) where {T} =
    reinterpret(T, uinttype(T)(sign) << (8sizeof(T) - 1))
infinity(::Type{T}, sign::Bool) where {T} =
    reinterpret(T, bits(signed_zero(T, sign)) | exponent_mask(T))
largest_finite(::Type{T}, sign::Bool) where {T} =
    reinterpret(T, bits(infinity(T, sign)) - one(uinttype(T)))
quiet_nan(::Type{T}) where {T} =
    reinterpret(T, exponent_mask(T) | (one(uinttype(T)) << (significand_bits(T) - 1)))

Base.zero(::Type{SoftFloat64}) = signed_zero(SoftFloat64, false)
Base.one(::Type{SoftFloat64}) = reinterpret(SoftFloat64, exponent_one(SoftFloat64))
Base.typemin(::Type{SoftFloat64}) = infinity(SoftFloat64, true)
Base.typemax(::Type{SoftFloat64}) = infinity(SoftFloat64, false)
Base.floatmax(::Type{SoftFloat64}) = largest_finite(SoftFloat64, false)
Base.floatmin(::Type{SoftFloat64}) = reinterpret(SoftFloat64, significand_mask(SoftFloat64) + 1)

"""
    unpack(x) -> (sign, exp, sig)

Return the sign bit, unbiased exponent and integer significand of a finite, nonzero
`x::T`. Include the leading one even for subnormals, adjusting the exponent so that
`abs(x) == sig * 2^(exp - significand_bits(T))`.
"""
@inline function unpack(x::T) where {T}
    u = bits(x)
    sign = u & sign_mask(T) != 0
    exp = ((u & exponent_mask(T)) >> significand_bits(T)) % Int
    sig = u & significand_mask(T)
    if exp == 0  # subnormal
        shift = leading_zeros(sig) - exponent_bits(T)
        return sign, 1 - exponent_bias(T) - shift, sig << shift
    end
    return sign, exp - exponent_bias(T), sig | (significand_mask(T) + one(u))
end

# Base uses this exact decomposition to hash equal numbers of different types alike.
function Base.decompose(x::SoftFloat64)
    isnan(x) && return Int64(0), 0, 0
    isinf(x) && return Int64(signbit(x) ? -1 : 1), 0, 0
    iszero(x) && return Int64(0), 0, signbit(x) ? -1 : 1
    sign, exp, sig = unpack(x)
    return Int64(sig), exp - significand_bits(SoftFloat64), sign ? -1 : 1
end
