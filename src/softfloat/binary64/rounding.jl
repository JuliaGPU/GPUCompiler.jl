## rounding and packing

# Base.Rounding only provides similar predicates from Julia 1.11 on.
rounds_to_nearest(::RoundingMode) = false
rounds_to_nearest(::RoundingMode{:Nearest}) = true
rounds_to_nearest(::RoundingMode{:NearestTiesAway}) = true
rounds_to_nearest(::RoundingMode{:NearestTiesUp}) = true
round_tie(::RoundingMode{:Nearest}, sign::Bool, odd::Bool) = odd
round_tie(::RoundingMode{:NearestTiesAway}, sign::Bool, odd::Bool) = true
round_tie(::RoundingMode{:NearestTiesUp}, sign::Bool, odd::Bool) = !sign
rounds_away_from_zero(::RoundingMode{:ToZero}, sign::Bool) = false
rounds_away_from_zero(::RoundingMode{:FromZero}, sign::Bool) = true
rounds_away_from_zero(::RoundingMode{:Up}, sign::Bool) = !sign
rounds_away_from_zero(::RoundingMode{:Down}, sign::Bool) = sign
overflows_to_infinity(mode::RoundingMode, sign::Bool) =
    rounds_to_nearest(mode) || rounds_away_from_zero(mode, sign)

# Exact cancellation gives -0 only when rounding down.
cancellation_zero(::RoundingMode) = signed_zero(SoftFloat64, false)
cancellation_zero(::RoundingMode{:Down}) = signed_zero(SoftFloat64, true)

"""
    round_up(mode, sign, odd, half, rest) -> Bool

Return whether to increment the truncated magnitude. `odd` is the last retained bit,
`half` the first discarded bit and `rest` the OR of all remaining bits. An exact tie
has `half && !rest`.
"""
@inline function round_up(mode::RoundingMode, sign::Bool, odd::Bool, half::Bool, rest::Bool)
    if rounds_to_nearest(mode)
        half & (rest | round_tie(mode, sign, odd))
    else
        rounds_away_from_zero(mode, sign) & (half | rest)
    end
end

"""
    round_pack(T, sign, exp, sig, mode) -> T

Round a signed significand to format `T`. The leading bit of `sig::uinttype(T)` must
be at position `8sizeof(T) - 2` and has weight `2^exp`. For binary64 this leaves ten
rounding bits below the 53-bit significand. Set bit 0 if any lower bits were lost.
"""
@inline function round_pack(::Type{T}, sign::Bool, exp::Int, sig::U,
                            mode::RoundingMode) where {T, U<:Unsigned}
    nbits = 8sizeof(U)
    nround = nbits - 2 - significand_bits(T)
    biased = exp + exponent_bias(T)
    if biased < 1
        # Shift to subnormal precision before rounding to avoid rounding twice.
        sig = shift_right_jam(sig, 1 - biased)
        biased = 1
    end
    odd = sig & (one(U) << nround) != 0
    half = sig & (one(U) << (nround - 1)) != 0
    rest = sig & ((one(U) << (nround - 1)) - one(U)) != 0
    sig = (sig >> nround) + round_up(mode, sign, odd, half, rest)

    # Pack with biased - 1 because the leading bit adds one to the exponent field.
    # A subnormal adds zero and a carry from rounding adds two.
    field = biased - 1 + (sig >> significand_bits(T)) % Int
    if field >= exponent_raw_max(T)
        return overflows_to_infinity(mode, sign) ? infinity(T, sign) : largest_finite(T, sign)
    end
    reinterpret(T, (U(sign) << (nbits - 1)) + (((biased - 1) % U) << significand_bits(T)) + sig)
end

"""
    norm_round_pack(T, sign, exp, sig, mode) -> T

Normalize a nonzero `UInt64` or `U128` before calling `round_pack`. Here `2^exp` is the
weight of the lowest bit of `sig`, wherever the leading one falls.
"""
@inline function norm_round_pack(::Type{T}, sign::Bool, exp::Int, sig,
                                 mode::RoundingMode) where {T}
    shift = leading_zeros(sig) - 1
    sig = shift >= 0 ? sig << shift : shift_right_jam(sig, -shift)
    round_pack(T, sign, exp + 8sizeof(sig) - 2 - shift, narrow(sig), mode)
end
@inline narrow(sig::UInt64) = sig
@inline narrow(sig::U128) = sticky_high(sig)
