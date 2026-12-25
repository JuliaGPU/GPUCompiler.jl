# Payne-Hanek reduction for targets that can't lower UInt128. Back-ends can use
# this in place of Base.Math.paynehanek for large arguments to sin, cos and tan.
#
# Adapted from Julia's base/special/rem_pio2.jl (MIT, see LICENSES/julia-MIT.txt).

# Julia 1.15 changed the units and the return type (JuliaLang/julia#63544).
const REDUCES_TO_QUADRANT = isdefined(Base.Math, :DoubleFloat64)

# Word `i` of 1/(2π). Base's table starts with word 1, or with a zero word since Julia 1.15.
@static if REDUCES_TO_QUADRANT
    inv_2pi(i::Int) = i < 1 ? zero(UInt64) : @inbounds Base.Math.INV_2PI[i]
else
    inv_2pi(i::Int) = @inbounds Base.Math.INV_2PI[i + 1]
end

# The fractional part of |x|/(2π), in units of 2^-128. See Base.Math.paynehanek for the
# derivation.
@inline function turn_fraction(x::Float64)
    # Write |x| as X * 2^k with a 53-bit integer X.
    u = reinterpret(UInt64, x)
    X = (u & significand_mask(Float64)) | (one(UInt64) << significand_bits(Float64))
    raw_exponent = ((u & exponent_mask(Float64)) >> significand_bits(Float64)) % Int
    k = raw_exponent - exponent_bias(Float64) - significand_bits(Float64)

    # Select 192 bits of 1/(2π) starting at the offset given by k.
    # Base only calls this for large arguments, so the table indices are in bounds.
    idx = k >> 6
    shift = k - (idx << 6)
    bits(i) = shift == 0 ? inv_2pi(i) : (inv_2pi(i) << shift) | (inv_2pi(i + 1) >> (64 - shift))

    w1 = U128(X * bits(idx + 1), 0)  # overflow becomes integer
    w2 = widemul(X, bits(idx + 2))
    w3 = widemul(X, bits(idx + 3)) >> 64
    return w1 + w2 + w3
end

@static if REDUCES_TO_QUADRANT

# Split a signed fraction in units of 2^-128 into two Float64s.
function fromfraction(f::U128)
    iszero(f) && return (0.0, 0.0)

    s = f.hi & sign_mask(Float64)  # sign bit
    x = s == 0 ? f : -f            # magnitude

    # Keep 26 bits so the product with the high part of π/2 is exact.
    n1 = 128 - leading_zeros(x)
    m1 = (x >> (n1 - 26)).lo << 27
    d1 = ((n1 - 128 + 1021) % UInt64) << 52
    z1 = reinterpret(Float64, s | (d1 + m1))

    # Take up to 53 more bits from the remainder.
    x2 = x - (U128(m1) << (n1 - 53))
    iszero(x2) && return (z1, 0.0)
    n2 = 128 - leading_zeros(x2)
    m2 = (x2 >> (n2 - 53)).lo
    d2 = ((n2 - 128 + 1021) % UInt64) << 52
    z2 = reinterpret(Float64, s | (d2 + m2))
    return (z1, z2)
end

function paynehanek(x::Float64)
    w = turn_fraction(x)
    signbit(x) && (w = -w)

    # The top three bits select the nearest quadrant. The signed remainder is in units of π/2.
    q = ((w >> 125).lo % Int + 1) >> 1
    f = w << 2

    z_hi, z_lo = fromfraction(f)

    # Use the split value of π/2 to recover the rounding error in y_hi.
    pio2 = 1.5707963267948966
    pio2_hi = 1.5707963407039642
    pio2_lo = -1.3909067614167116e-8
    y_hi = (z_hi + z_lo) * pio2
    y_lo = (((z_hi * pio2_hi - y_hi) + z_hi * pio2_lo) + z_lo * pio2_hi) + z_lo * pio2_lo
    return q, Base.Math.DoubleFloat64(y_hi, y_lo)
end

else

# Split a signed fraction in units of 2^-128 into its leading 53 bits and the next 53.
function fromfraction(f::U128)
    s = f.hi & sign_mask(Float64)
    x = s == 0 ? f : -f
    lz = leading_zeros(x)
    y = x << (lz & 127)  # lz == 128 only for zero
    scale = reinterpret(Float64, s | ((970 - lz) % UInt64) << 52)  # ±2^(-53 - lz)
    return Float64((y >> 75).lo % Int64) * scale,
           Float64(((y << 53) >> 75).lo % Int64) * (scale * 0x1p-53)
end

function paynehanek(x::Float64)
    w = turn_fraction(x)

    # Round to the nearest multiple of π/16. The signed remainder is in the same units.
    n = ((w >> 122).lo % Int64 + 1) >> 1
    return n, fromfraction(w << 5)...
end

end
