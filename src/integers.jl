# Legalization of odd-width integers
#
# The AGX back-end cannot handle integers wider than a byte whose width is not a power of two
# (Metal.jl#1125). Arithmetic on them crashes the compiler, except for a `zext` that it folds
# into a naturally-aligned load; underaligned loads of them crash too, and naturally-aligned
# stores are widened to the next power of two, overwriting the bytes after the value. LLVM's
# SROA introduces such integers when it splits or widens an aggregate, e.g. copying the 3
# padding bytes of `{i32, i8}` as one `i24`, or assembling a 7-byte alloca in an `i56`.
#
# SPIR-V only has 8, 16, 32 and 64-bit integers without an extension. LLVM's back-end rounds
# the types up, but doesn't adapt every operation: stores overwrite the bytes after the value,
# and arithmetic leaves bits set above it. The Khronos translator crashes.
#
# Legalize them like SelectionDAG's type legalizer does for other back-ends: promote every
# odd-width value to the next power of two (and at least a byte), leaving its upper bits
# unspecified, and split loads and stores into power-of-two pieces, even volatile ones.
# Operations whose result depends on the upper bits (right shifts, division, comparisons and
# extensions) first clear or sign-fill them. Uses that are not legalized (e.g., calls) get the
# value truncated back, and odd-width values that are not legalized (e.g., call results) are
# extended where they are defined.
#
# InstCombine forms odd-width reversals too: it recognizes the shifts and masks of Julia's
# `bitreverse`, or of a hand-written byte swap, and replaces them with an intrinsic on only the
# bits that may be set, so `bitreverse(x << 1)` reverses an `i63`. Reverse the promoted value
# instead, and shift the result down.
#
# This has to run after the last InstCombine, which narrows promoted operations back. Integers
# whose promoted type would be wider than `max_width` bits are left alone.

is_odd_width(T::LLVMType) =
    T isa LLVM.IntegerType && LLVM.width(T) != 1 &&
    (LLVM.width(T) < 8 || !ispow2(LLVM.width(T)))
promoted_type(T::LLVM.IntegerType) = LLVM.IntType(max(8, nextpow(2, LLVM.width(T))))

# the name of the bit or byte reversal that `inst` calls, without its type suffix
function called_reversal(inst::LLVM.Instruction)
    inst isa LLVM.CallInst || return nothing
    callee = inst.called_function
    callee === nothing && return nothing
    # `lower_llvm_intrinsics!` has already renamed bit reversals for Metal
    m = match(r"^(llvm\.bitreverse|llvm\.bswap|air\.reverse_bits)\.i\d+$", callee.name)
    return m === nothing ? nothing : String(m[1])
end

function legalize_odd_width_integers!(mod::LLVM.Module; max_width::Int=typemax(Int))
    changed = false
    for f in mod.functions
        isdeclaration(f) && continue
        changed |= legalize_odd_width_integers!(f, max_width)
    end
    return changed
end

# the blocks in reverse post-order, so that values are visited before their uses (except by
# phis), and then the unreachable ones
function reverse_post_order(f::LLVM.Function)
    order = LLVM.BasicBlock[]
    visited = Set{LLVM.BasicBlock}([LLVM.entry(f)])
    stack = [(LLVM.entry(f), 1)]
    while !isempty(stack)
        bb, i = stack[end]
        succs = LLVM.successors(LLVM.terminator(bb))
        if i <= length(succs)
            stack[end] = (bb, i + 1)
            succ = succs[i]
            if !(succ in visited)
                push!(visited, succ)
                push!(stack, (succ, 1))
            end
        else
            pop!(stack)
            push!(order, bb)
        end
    end
    reverse!(order)
    append!(order, Iterators.filter(bb -> !(bb in visited), LLVM.blocks(f)))
    return order
end

function legalize_odd_width_integers!(f::LLVM.Function, max_width::Int)
    odd(v) = is_odd_width(v.value_type) && LLVM.width(v.value_type) <= max_width
    any(LLVM.blocks(f)) do bb
        any(inst -> odd(inst) || any(odd, LLVM.operands(inst)), LLVM.instructions(bb))
    end || return false

    order = reverse_post_order(f)
    typed_ptrs = supports_typed_pointers(context())
    T_i8 = LLVM.Int8Type()
    aa_kinds = (MD_tbaa, MD_alias_scope, MD_noalias)

    wide = Dict{LLVM.Value,LLVM.Value}()    # odd-width value => its promoted value
    producers = LLVM.Instruction[]          # legalized odd-width instructions
    consumers = LLVM.Instruction[]          # legalized instructions using odd-width values
    phis = LLVM.PHIInst[]

    function position_before_non_phi!(builder, inst)
        while inst isa LLVM.PHIInst
            inst = LLVM.next(inst)
        end
        position!(builder, LLVM.before(inst))
    end
    position_after!(builder, inst) = position_before_non_phi!(builder, LLVM.next(inst))

    # the promoted value of an odd-width `v`
    function promote(v)
        haskey(wide, v) && return wide[v]
        @dispose builder=IRBuilder() begin
            if v isa LLVM.Instruction
                position_after!(builder, v)
            else
                position_before_non_phi!(builder, first(LLVM.instructions(LLVM.entry(f))))
            end
            return wide[v] = zext!(builder, v, promoted_type(v.value_type))
        end
    end

    @dispose builder=IRBuilder() begin
        # the promoted value of `v` with the bits above `T` cleared, or filled with its sign
        function zext_in_reg(v, T)
            W = promoted_type(T)
            return and!(builder, promote(v), ConstantInt(W, (big(1) << LLVM.width(T)) - 1))
        end
        function sext_in_reg(v, T)
            W = promoted_type(T)
            amount = ConstantInt(W, LLVM.width(W) - LLVM.width(T))
            return ashr!(builder, shl!(builder, promote(v), amount), amount)
        end
        resize(v, T, extend) =
            LLVM.width(T) > LLVM.width(v.value_type) ? extend(builder, v, T) :
            LLVM.width(T) < LLVM.width(v.value_type) ? trunc!(builder, v, T) : v

        # little-endian (offset, size) pieces of an access of `T`, in bytes
        function pieces(T)
            nbytes = cld(LLVM.width(T), 8)
            ps = Tuple{Int,Int}[]
            offset = 0
            while offset < nbytes
                size = prevpow(2, nbytes - offset)
                push!(ps, (offset, size))
                offset += size
            end
            return ps
        end
        function piece_pointer(inst, offset, T_piece)
            ptr = inst.pointer_operand
            as = ptr.value_type.addrspace
            typed_ptrs && (ptr = bitcast!(builder, ptr, LLVM.PointerType(T_i8, as)))
            offset > 0 &&
                (ptr = inbounds_gep!(builder, T_i8, ptr, [ConstantInt(Int64(offset))]))
            typed_ptrs && (ptr = bitcast!(builder, ptr, LLVM.PointerType(T_piece, as)))
            align = offset == 0 ? inst.alignment :
                    min(inst.alignment, 1 << trailing_zeros(offset))
            return ptr, align
        end
        function copy_metadata!(dst, src)
            md = src.metadata
            for kind in aa_kinds
                haskey(md, kind) && (dst.metadata[kind] = md[kind])
            end
        end

        # `op` of `src` to `T`, where either is an odd-width integer
        function legalize_conversion(op, src, T)
            extend = op == LLVM.API.LLVMSExt ? sext! : zext!
            if odd(src)
                src = op == LLVM.API.LLVMZExt ? zext_in_reg(src, src.value_type) :
                      op == LLVM.API.LLVMSExt ? sext_in_reg(src, src.value_type) :
                      promote(src)
            end
            return resize(src, T, extend)
        end

        # the promoted version of an odd-width instruction, or `nothing`
        function legalize_producer(inst)
            T = inst.value_type
            W = promoted_type(T)
            op = LLVM.opcode(inst)
            ops = LLVM.operands(inst)
            if inst isa LLVM.LoadInst
                # AIR atomics are lowered separately, and Julia only emits power-of-two ones
                isatomic(inst) && return nothing
                val = nothing
                for (offset, size) in pieces(T)
                    T_piece = LLVM.IntType(8 * size)
                    ptr, align = piece_pointer(inst, offset, T_piece)
                    part = load!(builder, T_piece, ptr; align, volatile=inst.volatile)
                    copy_metadata!(part, inst)
                    part = zext!(builder, part, W)
                    offset > 0 && (part = shl!(builder, part, ConstantInt(W, 8 * offset)))
                    val = val === nothing ? part : or!(builder, val, part)
                end
                return val
            elseif op in (LLVM.API.LLVMAdd, LLVM.API.LLVMSub, LLVM.API.LLVMMul,
                          LLVM.API.LLVMAnd, LLVM.API.LLVMOr, LLVM.API.LLVMXor)
                build = op == LLVM.API.LLVMAdd ? add! : op == LLVM.API.LLVMSub ? sub! :
                        op == LLVM.API.LLVMMul ? mul! : op == LLVM.API.LLVMAnd ? and! :
                        op == LLVM.API.LLVMOr ? or! : xor!
                return build(builder, promote(ops[1]), promote(ops[2]))
            elseif op == LLVM.API.LLVMShl
                return shl!(builder, promote(ops[1]), zext_in_reg(ops[2], T))
            elseif op == LLVM.API.LLVMLShr
                return lshr!(builder, zext_in_reg(ops[1], T), zext_in_reg(ops[2], T))
            elseif op == LLVM.API.LLVMAShr
                return ashr!(builder, sext_in_reg(ops[1], T), zext_in_reg(ops[2], T))
            elseif op in (LLVM.API.LLVMUDiv, LLVM.API.LLVMURem)
                build = op == LLVM.API.LLVMUDiv ? udiv! : urem!
                return build(builder, zext_in_reg(ops[1], T), zext_in_reg(ops[2], T))
            elseif op in (LLVM.API.LLVMSDiv, LLVM.API.LLVMSRem)
                build = op == LLVM.API.LLVMSDiv ? sdiv! : srem!
                return build(builder, sext_in_reg(ops[1], T), sext_in_reg(ops[2], T))
            elseif op == LLVM.API.LLVMSelect && !(ops[1].value_type isa LLVM.VectorType)
                return select!(builder, ops[1], promote(ops[2]), promote(ops[3]))
            elseif op == LLVM.API.LLVMFreeze
                return LLVM.freeze!(builder, promote(ops[1]))
            elseif op in (LLVM.API.LLVMZExt, LLVM.API.LLVMSExt, LLVM.API.LLVMTrunc)
                return legalize_conversion(op, ops[1], W)
            end
            reversal = called_reversal(inst)
            if reversal !== nothing
                # (this shifts out the undefined upper bits, which are now the lower ones)
                val = call_declared!(builder, "$reversal.$(type_suffix(W))", W,
                                     LLVM.Value[promote(ops[1])])
                return lshr!(builder, val, ConstantInt(W, LLVM.width(W) - LLVM.width(T)))
            end
            return nothing
        end

        # the legalized version of an instruction using odd-width values, or `nothing`
        function legalize_consumer(inst)
            op = LLVM.opcode(inst)
            ops = LLVM.operands(inst)
            if inst isa LLVM.StoreInst && odd(inst.value_operand) && !isatomic(inst)
                T = inst.value_operand.value_type
                W = promoted_type(T)
                val = promote(inst.value_operand)
                local part
                for (offset, size) in pieces(T)
                    T_piece = LLVM.IntType(8 * size)
                    ptr, align = piece_pointer(inst, offset, T_piece)
                    part = offset == 0 ? val :
                           lshr!(builder, val, ConstantInt(W, 8 * offset))
                    part = store!(builder, trunc!(builder, part, T_piece), ptr; align,
                                  volatile=inst.volatile)
                    copy_metadata!(part, inst)
                end
                return part
            elseif inst isa LLVM.ICmpInst && odd(ops[1])
                pred = LLVM.predicate(inst)
                T = ops[1].value_type
                ext = LLVM.is_signed_predicate(pred) ? sext_in_reg : zext_in_reg
                return icmp!(builder, pred, ext(ops[1], T), ext(ops[2], T))
            elseif op in (LLVM.API.LLVMZExt, LLVM.API.LLVMSExt, LLVM.API.LLVMTrunc) &&
                   odd(ops[1])
                return legalize_conversion(op, ops[1], inst.value_type)
            end
            return nothing
        end

        for bb in order, inst in collect(LLVM.instructions(bb))
            if inst isa LLVM.PHIInst
                odd(inst) || continue
                position!(builder, LLVM.before(inst))
                wide[inst] = phi!(builder, promoted_type(inst.value_type))
                push!(phis, inst)
                push!(producers, inst)
                continue
            end
            # (positioning the builder gives new instructions the original's debug location)
            position!(builder, LLVM.before(inst))
            if odd(inst)
                new = legalize_producer(inst)
                new === nothing && continue
                wide[inst] = new
                push!(producers, inst)
            elseif any(odd, LLVM.operands(inst))
                new = legalize_consumer(inst)
                new === nothing && continue
                inst isa LLVM.StoreInst || replace_uses!(inst, new)
                push!(consumers, inst)
            end
        end
    end

    for phi in phis
        append!(LLVM.incoming(wide[phi]),
                [(promote(val), bb) for (val, bb) in LLVM.incoming(phi)])
    end

    # remaining (not legalized) uses of legalized values get them truncated back
    truncs = LLVM.Instruction[]
    @dispose builder=IRBuilder() begin
        for inst in producers
            isempty(LLVM.uses(inst)) && continue
            w = wide[inst]
            if w isa LLVM.Instruction
                position_after!(builder, w)
            else
                position!(builder, LLVM.before(inst))
            end
            narrow = trunc!(builder, w, inst.value_type)
            narrow isa LLVM.Instruction && push!(truncs, narrow)
            replace_uses!(inst, narrow)
        end
    end
    foreach(erase!, consumers)
    foreach(erase!, producers)
    for narrow in truncs
        isempty(LLVM.uses(narrow)) && erase!(narrow)
    end
    return true
end

# Expansion of integers wider than 64 bits
#
# LLVM computes some 64-bit values in wider types. For example, IndVarSimplify replaces a loop
# that sums `1:n` by `n*(n+1)/2`, which ScalarEvolution computes in an `i65`, as the product
# may need another bit before dividing it; higher powers need a few bits more. Julia's
# `widemul` uses an `i128`. Neither Metal nor SPIR-V supports arithmetic on such integers.
#
# Expand integers of up to 128 bits like SelectionDAG's type legalizer does, representing them
# by two 64-bit halves. As above, the bits above the original width can have any value. Functions
# that also use such integers in other ways, e.g. loading or dividing them, are not expanded.
#
# `mul_hi!(builder, x, y)` should emit the high half of an unsigned 64-bit multiplication.

is_wide_integer(T::LLVMType) = T isa LLVM.IntegerType && 64 < LLVM.width(T) <= 128

const EXPANDABLE_OPCODES = (
    LLVM.API.LLVMZExt, LLVM.API.LLVMSExt, LLVM.API.LLVMTrunc, LLVM.API.LLVMAdd,
    LLVM.API.LLVMSub, LLVM.API.LLVMMul, LLVM.API.LLVMAnd, LLVM.API.LLVMOr, LLVM.API.LLVMXor,
    LLVM.API.LLVMShl, LLVM.API.LLVMLShr, LLVM.API.LLVMAShr, LLVM.API.LLVMSelect,
    LLVM.API.LLVMFreeze, LLVM.API.LLVMICmp, LLVM.API.LLVMPHI)

function expand_wide_integers!(mul_hi!, mod::LLVM.Module)
    changed = false
    for f in collect(mod.functions)
        isdeclaration(f) && continue
        changed |= expand_wide_integers!(mul_hi!, f)
    end
    return changed
end

function expand_wide_integers!(mul_hi!, f::LLVM.Function)
    wide(v) = is_wide_integer(v.value_type)
    uses_wide(inst) = wide(inst) || any(wide, inst.operands)
    any(bb -> any(uses_wide, bb.instructions), f.blocks) || return false

    insts = LLVM.Instruction[]
    for bb in reverse_post_order(f), inst in bb.instructions
        uses_wide(inst) && push!(insts, inst)
    end
    supported_type(v) = v.value_type isa LLVM.IntegerType && LLVM.width(v.value_type) <= 128
    supported_operand(v) = supported_type(v) &&
        (!wide(v) || v isa LLVM.Instruction || v isa ConstantInt ||
         v isa LLVM.UndefValue || v isa LLVM.PoisonValue)
    all(insts) do inst
        LLVM.opcode(inst) in EXPANDABLE_OPCODES && supported_type(inst) &&
            all(supported_operand, inst.operands)
    end || return false

    T = LLVM.Int64Type()
    const64(x) = ConstantInt(T, x)
    zero = const64(0)
    halves = Dict{LLVM.Value,NTuple{2,LLVM.Value}}()

    @dispose builder=IRBuilder() begin
        # most values are zero-extended, so avoid operations on zero
        add(x, y) = x == zero ? y : y == zero ? x : add!(builder, x, y)
        mul(x, y) = x == zero || y == zero ? zero : mul!(builder, x, y)
        or(x, y) = x == zero ? y : y == zero ? x : or!(builder, x, y)
        shl(x, n) = x == zero ? zero : shl!(builder, x, const64(n))
        icmp(pred, x, y) = icmp!(builder, pred, x, y)

        # the low and high half of a wide value
        function split(v)
            haskey(halves, v) && return halves[v]
            v isa ConstantInt || return (zero, zero)    # undef or poison
            high = lshr!(builder, v, ConstantInt(v.value_type, 64))
            return (trunc!(builder, v, T), trunc!(builder, high, T))
        end
        # ... with the bits above its width cleared, or filled with its sign
        function split_zext(v)
            lo, hi = split(v)
            width = LLVM.width(v.value_type) - 64
            (width == 64 || hi == zero) && return (lo, hi)
            return (lo, and!(builder, hi, const64((UInt64(1) << width) - 1)))
        end
        function split_sext(v)
            lo, hi = split(v)
            amount = 128 - LLVM.width(v.value_type)
            amount == 0 && return (lo, hi)
            return (lo, ashr!(builder, shl(hi, amount), const64(amount)))
        end

        # (shifting by the width or more gives poison, so any amount does)
        constant_amount(amount) = Int(mod(convert(BigInt, amount), 128))
        # the amount to shift the halves by, 63 minus that, and whether to also swap them
        function split_amount(amount)
            lo, _ = split(amount)
            n = and!(builder, lo, const64(63))
            large = icmp(LLVM.IntPredicate.NE, and!(builder, lo, const64(64)), zero)
            return n, xor!(builder, n, const64(63)), large
        end

        function expand_shl(v, amount)
            lo, hi = split(v)
            if amount isa ConstantInt
                n = constant_amount(amount)
                n == 0 && return (lo, hi)
                n >= 64 && return (zero, shl(lo, n - 64))
                return (shl(lo, n), or(shl(hi, n), lshr!(builder, lo, const64(64 - n))))
            end
            n, inv, large = split_amount(amount)
            # (shift in two steps, as shifting by 64 is undefined)
            carry = lshr!(builder, lshr!(builder, lo, const64(1)), inv)
            lo′ = shl!(builder, lo, n)
            hi′ = or!(builder, shl!(builder, hi, n), carry)
            return (select!(builder, large, zero, lo′), select!(builder, large, lo′, hi′))
        end
        function expand_shr(v, amount, signed)
            shr! = signed ? ashr! : lshr!
            lo, hi = signed ? split_sext(v) : split_zext(v)
            fill = signed ? ashr!(builder, hi, const64(63)) : zero
            if amount isa ConstantInt
                n = constant_amount(amount)
                n == 0 && return (lo, hi)
                n >= 64 && return (shr!(builder, hi, const64(n - 64)), fill)
                return (or(lshr!(builder, lo, const64(n)), shl(hi, 64 - n)),
                        shr!(builder, hi, const64(n)))
            end
            n, inv, large = split_amount(amount)
            carry = shl!(builder, shl!(builder, hi, const64(1)), inv)
            lo′ = or!(builder, lshr!(builder, lo, n), carry)
            hi′ = shr!(builder, hi, n)
            return (select!(builder, large, hi′, lo′), select!(builder, large, fill, hi′))
        end

        # the halves of a wide instruction
        function expand_producer(inst)
            op = LLVM.opcode(inst)
            ops = inst.operands
            if op in (LLVM.API.LLVMZExt, LLVM.API.LLVMSExt)
                signed = op == LLVM.API.LLVMSExt
                wide(ops[1]) && return signed ? split_sext(ops[1]) : split_zext(ops[1])
                x = ops[1]
                if LLVM.width(x.value_type) < 64
                    x = signed ? sext!(builder, x, T) : zext!(builder, x, T)
                end
                # the halves have to agree on the value of an undefined operand
                lo = LLVM.freeze!(builder, x)
                return (lo, signed ? ashr!(builder, lo, const64(63)) : zero)
            elseif op in (LLVM.API.LLVMTrunc, LLVM.API.LLVMFreeze)
                # (the halves are never undefined)
                return split(ops[1])
            elseif op == LLVM.API.LLVMAdd
                (xl, xh), (yl, yh) = split(ops[1]), split(ops[2])
                lo = add!(builder, xl, yl)
                carry = zext!(builder, icmp(LLVM.IntPredicate.ULT, lo, xl), T)
                return (lo, add(add(xh, yh), carry))
            elseif op == LLVM.API.LLVMSub
                (xl, xh), (yl, yh) = split(ops[1]), split(ops[2])
                borrow = zext!(builder, icmp(LLVM.IntPredicate.ULT, xl, yl), T)
                hi = sub!(builder, sub!(builder, xh, yh), borrow)
                return (sub!(builder, xl, yl), hi)
            elseif op == LLVM.API.LLVMMul
                (xl, xh), (yl, yh) = split(ops[1]), split(ops[2])
                hi = add(mul_hi!(builder, xl, yl), add(mul(xl, yh), mul(xh, yl)))
                return (mul!(builder, xl, yl), hi)
            elseif op in (LLVM.API.LLVMAnd, LLVM.API.LLVMOr, LLVM.API.LLVMXor)
                build! = op == LLVM.API.LLVMAnd ? and! : op == LLVM.API.LLVMOr ? or! : xor!
                return map((x, y) -> build!(builder, x, y), split(ops[1]), split(ops[2]))
            elseif op == LLVM.API.LLVMShl
                return expand_shl(ops[1], ops[2])
            elseif op in (LLVM.API.LLVMLShr, LLVM.API.LLVMAShr)
                return expand_shr(ops[1], ops[2], op == LLVM.API.LLVMAShr)
            else
                @assert op == LLVM.API.LLVMSelect
                # (choosing the same value for both halves)
                cond = LLVM.freeze!(builder, ops[1])
                return map((x, y) -> select!(builder, cond, x, y),
                           split(ops[2]), split(ops[3]))
            end
        end

        # the replacement of an instruction that only uses wide values
        function expand_consumer(inst)
            if LLVM.opcode(inst) == LLVM.API.LLVMTrunc
                lo, _ = split(inst.operands[1])
                T_inst = inst.value_type
                return LLVM.width(T_inst) == 64 ? lo : trunc!(builder, lo, T_inst)
            end
            @assert inst isa LLVM.ICmpInst
            pred = LLVM.predicate(inst)
            extend = LLVM.is_signed_predicate(pred) ? split_sext : split_zext
            (xl, xh), (yl, yh) = extend(inst.operands[1]), extend(inst.operands[2])
            pred == LLVM.IntPredicate.EQ &&
                return and!(builder, icmp(pred, xl, yl), icmp(pred, xh, yh))
            pred == LLVM.IntPredicate.NE &&
                return or!(builder, icmp(pred, xl, yl), icmp(pred, xh, yh))
            # the low halves are unsigned
            low_pred = pred == LLVM.IntPredicate.SGT ? LLVM.IntPredicate.UGT :
                       pred == LLVM.IntPredicate.SGE ? LLVM.IntPredicate.UGE :
                       pred == LLVM.IntPredicate.SLT ? LLVM.IntPredicate.ULT :
                       pred == LLVM.IntPredicate.SLE ? LLVM.IntPredicate.ULE : pred
            return select!(builder, icmp(LLVM.IntPredicate.EQ, xh, yh),
                           icmp(low_pred, xl, yl), icmp(pred, xh, yh))
        end

        for inst in insts
            position!(builder, LLVM.before(inst))
            if inst isa LLVM.PHIInst
                halves[inst] = (phi!(builder, T), phi!(builder, T))
            elseif wide(inst)
                halves[inst] = expand_producer(inst)
            else
                replace_uses!(inst, expand_consumer(inst))
            end
        end

        for inst in insts
            inst isa LLVM.PHIInst || continue
            for (val, bb) in LLVM.incoming(inst)
                for (phi, half) in zip(halves[inst], split(val))
                    append!(LLVM.incoming(phi), [(half, bb)])
                end
            end
        end
    end

    # (these can use each other in a cycle)
    for inst in insts
        wide(inst) && replace_uses!(inst, PoisonValue(inst.value_type))
    end
    foreach(erase!, insts)
    return true
end
