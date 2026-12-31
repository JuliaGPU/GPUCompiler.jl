## binary64 conversions


## integers

@inline SoftFloat64(x::Int64, mode::RoundingMode=RoundNearest) =
    # abs(typemin(Int64)) wraps, but its bits still give the unsigned magnitude.
    iszero(x) ? zero(SoftFloat64) :
    norm_round_pack(SoftFloat64, x < 0, 0, reinterpret(UInt64, abs(x)), mode)
@inline SoftFloat64(x::UInt64, mode::RoundingMode=RoundNearest) =
    iszero(x) ? zero(SoftFloat64) : norm_round_pack(SoftFloat64, false, 0, x, mode)
SoftFloat64(x::Integer, mode::RoundingMode=RoundNearest) =
    SoftFloat64((x isa Unsigned ? UInt64 : Int64)(x), mode)

# LLVM's fptosi and fptoui only require a result when the truncated integer fits.
function Base.unsafe_trunc(::Type{Int64}, x::SoftFloat64)
    (isnan(x) | iszero(x)) && return Int64(0)
    isinf(x) && return signbit(x) ? typemin(Int64) : typemax(Int64)
    sign, exp, sig = unpack(x)
    exp < 0 && return Int64(0)
    exp >= 63 && return sign ? typemin(Int64) : typemax(Int64)
    magnitude = sig << (exp - significand_bits(SoftFloat64))  # a negative shift is to the right
    sign ? -(magnitude % Int64) : magnitude % Int64
end
function Base.unsafe_trunc(::Type{UInt64}, x::SoftFloat64)
    (isnan(x) | iszero(x) | signbit(x)) && return UInt64(0)
    isinf(x) && return typemax(UInt64)
    _, exp, sig = unpack(x)
    exp < 0 && return UInt64(0)
    exp >= 64 && return typemax(UInt64)
    sig << (exp - significand_bits(SoftFloat64))
end


## rounding to an integral value

# Dispatch on each mode to avoid ambiguities with Base's methods for AbstractFloat.
for mode in (:Nearest, :NearestTiesAway, :NearestTiesUp, :ToZero, :Up, :Down, :FromZero)
    @eval Base.round(x::SoftFloat64, mode::RoundingMode{$(QuoteNode(mode))}) =
        round_integral(x, mode)
end
Base.round(x::SoftFloat64) = round(x, RoundNearest)

function round_integral(x::SoftFloat64, mode::RoundingMode)
    isnan(x) && return quiet_nan(SoftFloat64)
    iszero(x) && return x
    u = bits(x)
    sign = signbit(x)
    exp = ((u & exponent_mask(SoftFloat64)) >> significand_bits(SoftFloat64)) % Int -
          exponent_bias(SoftFloat64)
    exp >= significand_bits(SoftFloat64) && return x  # integral already, or infinite
    if exp < 0
        # Below one, only an exponent of -1 puts the leading bit in the half position.
        up = round_up(mode, sign, false, exp == -1,
                      (exp < -1) | (u & significand_mask(SoftFloat64) != 0))
        return up ? copysign(one(SoftFloat64), x) : signed_zero(SoftFloat64, sign)
    end
    # Adding one unit to the truncated bits can carry into the exponent.
    unit = one(UInt64) << (significand_bits(SoftFloat64) - exp)
    fraction = u & (unit - 1)
    iszero(fraction) && return x
    up = round_up(mode, sign, u & unit != 0, fraction & (unit >> 1) != 0,
                  fraction & ((unit >> 1) - 1) != 0)
    reinterpret(SoftFloat64, (u - fraction) + up * unit)
end


## narrower floating-point formats

@inline function SoftFloat64(x::T) where {T<:Union{Float16,SoftBFloat16,Float32}}
    # Read the bits directly. Even a native comparison can flush a subnormal to zero.
    magnitude = bits(x) & ~sign_mask(T)
    sign = bits(x) & sign_mask(T) != 0
    magnitude > exponent_mask(T) && return quiet_nan(SoftFloat64)
    magnitude == exponent_mask(T) && return infinity(SoftFloat64, sign)
    iszero(magnitude) && return signed_zero(SoftFloat64, sign)
    _, exp, sig = unpack(x)
    # Widening is exact, so all rounding bits are zero.
    round_pack(SoftFloat64, sign, exp, UInt64(sig) << (62 - significand_bits(T)),
               RoundNearest)
end

@inline function narrow(::Type{T}, x::SoftFloat64, mode::RoundingMode) where {T<:Union{Float16,SoftBFloat16,Float32}}
    isnan(x) && return quiet_nan(T)
    isinf(x) && return infinity(T, signbit(x))
    iszero(x) && return signed_zero(T, signbit(x))
    sign, exp, sig = unpack(x)
    # Align the leading bit for round_pack and keep a sticky bit for rounding.
    shift = significand_bits(SoftFloat64) - (8sizeof(T) - 2)
    round_pack(T, sign, exp, shift_right_jam(sig, shift) % uinttype(T), mode)
end
@inline Base.Float32(x::SoftFloat64, mode::RoundingMode=RoundNearest) = narrow(Float32, x, mode)
# Converting through Float32 could round twice.
@inline Base.Float16(x::SoftFloat64, mode::RoundingMode=RoundNearest) = narrow(Float16, x, mode)
@inline SoftBFloat16(x::SoftFloat64, mode::RoundingMode=RoundNearest) = narrow(SoftBFloat16, x, mode)
