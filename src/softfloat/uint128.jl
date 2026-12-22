# A product of two binary64 significands needs up to 106 bits. Use two UInt64s
# on targets that can't lower UInt128. As with UInt128, negative shifts reverse
# direction and shifts by 128 bits or more give zero.

struct U128
    hi::UInt64
    lo::UInt64
end
U128(x::UInt64) = U128(0, x)

Base.zero(::Type{U128}) = U128(0, 0)
Base.iszero(a::U128) = (a.hi | a.lo) == 0
Base.:(==)(a::U128, b::U128) = (a.hi == b.hi) & (a.lo == b.lo)
Base.:<(a::U128, b::U128) = (a.hi < b.hi) | ((a.hi == b.hi) & (a.lo < b.lo))
Base.:<=(a::U128, b::U128) = !(b < a)

function Base.:+(a::U128, b::U128)
    lo = a.lo + b.lo
    U128(a.hi + b.hi + (lo < a.lo), lo)
end
function Base.:-(a::U128, b::U128)
    lo = a.lo - b.lo
    U128(a.hi - b.hi - (a.lo < b.lo), lo)
end
Base.:-(a::U128) = zero(U128) - a

# Calling << from >> and vice versa for negative shifts would prevent inlining.
shift_left(a::U128, n::Int) =
    n < 64 ? U128((a.hi << n) | (a.lo >> (64 - n)), a.lo << n) : U128(a.lo << (n - 64), 0)
shift_right(a::U128, n::Int) =
    n < 64 ? U128(a.hi >> n, (a.lo >> n) | (a.hi << (64 - n))) : U128(0, a.hi >> (n - 64))
Base.:<<(a::U128, n::Int) = n >= 0 ? shift_left(a, n) : shift_right(a, -n)
Base.:>>(a::U128, n::Int) = n >= 0 ? shift_right(a, n) : shift_left(a, -n)

Base.leading_zeros(a::U128) = a.hi == 0 ? 64 + leading_zeros(a.lo) : leading_zeros(a.hi)

"""
    widemul(a, b)

Return the full product as a `UInt64` for two `UInt32` inputs or a `U128` for two
`UInt64` inputs.
"""
widemul(a::UInt32, b::UInt32) = UInt64(a) * UInt64(b)
function widemul(a::UInt64, b::UInt64)
    # Split each operand into 32-bit halves so each partial product fits in a UInt64.
    a0, a1 = a & 0xffff_ffff, a >> 32
    b0, b1 = b & 0xffff_ffff, b >> 32
    p00 = a0 * b0
    mid = a1 * b0 + (p00 >> 32)
    p01 = a0 * b1 + (mid & 0xffff_ffff)
    U128(a1 * b1 + (mid >> 32) + (p01 >> 32), (p01 << 32) | (p00 & 0xffff_ffff))
end

"""
    shift_right_jam(a, n)

Shift `a` right by `n` bits. Set the low bit if any discarded bit was set, so rounding
can distinguish a tie from a value just above it. For shifts of at least the width of
`a`, the result is 0 for zero and 1 otherwise.
"""
@inline shift_right_jam(a::T, n::Int) where {T<:Unsigned} =
    n < 8sizeof(T) ? (a >> n) | T((a << (8sizeof(T) - n)) != 0) : T(a != 0)
@inline function shift_right_jam(a::U128, n::Int)
    n >= 128 && return U128(UInt64(!iszero(a)))
    shifted = a >> n
    U128(shifted.hi, shifted.lo | !iszero(a << (128 - n)))
end

# Keep the low word's contribution to rounding in the sticky bit.
sticky_high(a::U128) = a.hi | (a.lo != 0)
