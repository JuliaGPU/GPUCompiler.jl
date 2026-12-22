## binary64 comparisons and extrema

Base.:(==)(a::SoftFloat64, b::SoftFloat64) =
    !(isnan(a) | isnan(b)) & ((bits(a) == bits(b)) | (iszero(a) & iszero(b)))

function Base.:<(a::SoftFloat64, b::SoftFloat64)
    (isnan(a) | isnan(b)) && return false
    sign_a, sign_b = signbit(a), signbit(b)
    if sign_a != sign_b
        sign_a & !(iszero(a) & iszero(b))
    else
        # Magnitude increases with the bit pattern, so reverse the order for negatives.
        (bits(a) != bits(b)) & (sign_a ⊻ (bits(a) < bits(b)))
    end
end

function Base.:<=(a::SoftFloat64, b::SoftFloat64)
    (isnan(a) | isnan(b)) && return false
    sign_a, sign_b = signbit(a), signbit(b)
    if sign_a != sign_b
        sign_a | (iszero(a) & iszero(b))
    else
        (bits(a) == bits(b)) | (sign_a ⊻ (bits(a) < bits(b)))
    end
end

unordered(a::SoftFloat64, b::SoftFloat64) = isnan(a) | isnan(b)

# Like LLVM's minimum and maximum, propagate NaNs and order -0.0 below +0.0.
function Base.min(a::SoftFloat64, b::SoftFloat64)
    unordered(a, b) && return quiet_nan(SoftFloat64)
    (iszero(a) & iszero(b)) && return reinterpret(SoftFloat64, bits(a) | bits(b))
    a < b ? a : b
end
function Base.max(a::SoftFloat64, b::SoftFloat64)
    unordered(a, b) && return quiet_nan(SoftFloat64)
    (iszero(a) & iszero(b)) && return reinterpret(SoftFloat64, bits(a) & bits(b))
    a < b ? b : a
end

# LLVM's minnum and maxnum prefer the number when exactly one operand is NaN.
minnum(a::SoftFloat64, b::SoftFloat64) = isnan(a) ? (isnan(b) ? quiet_nan(SoftFloat64) : b) :
                                         isnan(b) ? a : min(a, b)
maxnum(a::SoftFloat64, b::SoftFloat64) = isnan(a) ? (isnan(b) ? quiet_nan(SoftFloat64) : b) :
                                         isnan(b) ? a : max(a, b)
