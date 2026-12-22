# Legalize binary64 in two steps. First replace arithmetic with calls that still use
# `double`, so each replacement has the type its users expect. Then clone the code with
# `i64` in place of `double`. This changes the calls and their declarations together,
# giving them the integer signatures exported by `softfloat_library()`.

# An operation on `Float64` in user code that we can't emulate. `legalize!` reports where it
# comes from.
struct UnsupportedOperation <: Exception
    inst::LLVM.Instruction
    operation::String
end
Base.showerror(io::IO, err::UnsupportedOperation) =
    print(io, "unsupported ", err.operation, ": ", string(err.inst))
unsupported(inst, operation) = throw(UnsupportedOperation(inst, operation))

struct Float64TypeRemapper
    types::Dict{LLVM.LLVMType,LLVM.LLVMType}
    # whether a type contains `double`
    doubles::Dict{LLVM.LLVMType,Bool}
end
Float64TypeRemapper() =
    Float64TypeRemapper(Dict{LLVM.LLVMType,LLVM.LLVMType}(), Dict{LLVM.LLVMType,Bool}())

function contains_double(remapper::Float64TypeRemapper, typ::LLVM.LLVMType)
    get(remapper.doubles, typ) do
        seen = Set{LLVM.LLVMType}()
        found = search_double(remapper, typ, seen)
        # Finding a `double` stops the search, so it says nothing about the other types.
        found ? (remapper.doubles[typ] = true) : foreach(t -> remapper.doubles[t] = false, seen)
        found
    end
end

function search_double(remapper::Float64TypeRemapper, typ::LLVM.LLVMType, seen)
    typ == LLVM.DoubleType() && return true
    haskey(remapper.doubles, typ) && return remapper.doubles[typ]
    typ in seen && return false
    push!(seen, typ)
    if typ isa LLVM.ScalableVectorType
        typ.element_type == LLVM.DoubleType() &&
            error("binary64 legalization does not support scalable vectors")
        return search_double(remapper, typ.element_type, seen)
    elseif typ isa Union{LLVM.ArrayType,LLVM.VectorType}
        return search_double(remapper, typ.element_type, seen)
    elseif typ isa LLVM.FunctionType
        return search_double(remapper, LLVM.return_type(typ), seen) ||
               any(t -> search_double(remapper, t, seen), LLVM.parameters(typ))
    elseif typ isa LLVM.PointerType
        return !LLVM.isopaque(typ) && search_double(remapper, typ.element_type, seen)
    elseif typ isa LLVM.StructType && !LLVM.isopaque(typ)
        return any(t -> search_double(remapper, t, seen), LLVM.elements(typ))
    end
    false
end

# Return types without `double` as they are, so that named structures keep their identity.
function remap_type(remapper::Float64TypeRemapper, typ::LLVM.LLVMType)
    contains_double(remapper, typ) || return typ
    haskey(remapper.types, typ) && return remapper.types[typ]
    map_types(types) = LLVM.LLVMType[remap_type(remapper, t) for t in types]
    mapped = if typ == LLVM.DoubleType()
        LLVM.Int64Type()
    elseif typ isa LLVM.ArrayType
        LLVM.ArrayType(remap_type(remapper, typ.element_type), typ.length)
    elseif typ isa LLVM.VectorType
        LLVM.VectorType(remap_type(remapper, typ.element_type), typ.length)
    elseif typ isa LLVM.FunctionType
        LLVM.FunctionType(remap_type(remapper, LLVM.return_type(typ)),
                          map_types(LLVM.parameters(typ)); vararg=LLVM.isvararg(typ))
    elseif typ isa LLVM.PointerType
        LLVM.PointerType(remap_type(remapper, typ.element_type), LLVM.addrspace(typ))
    elseif LLVM.name(typ) === nothing
        LLVM.StructType(map_types(LLVM.elements(typ)); packed=LLVM.ispacked(typ))
    else
        # With typed pointers, a structure can refer to itself.
        struct_type = LLVM.StructType(LLVM.name(typ) * ".softfloat64")
        remapper.types[typ] = struct_type
        LLVM.elements!(struct_type, map_types(LLVM.elements(typ)); packed=LLVM.ispacked(typ))
        struct_type
    end
    remapper.types[typ] = mapped
end

function placeholder!(mod::LLVM.Module, symbol::String, return_type::LLVM.LLVMType,
                      argument_types::Vector{<:LLVM.LLVMType})
    ft = LLVM.FunctionType(return_type, argument_types)
    GPUCompiler.declare!(mod, symbol, ft) do
        fun = LLVM.Function(mod, symbol, ft)
        fun.memory_effects = LLVM.MemoryEffects()
        push!(fun.function_attributes, LLVM.EnumAttribute("nounwind"))
        push!(fun.function_attributes, LLVM.EnumAttribute("willreturn"))
        # Callers freeze the arguments, so chained calls don't need to freeze the result.
        push!(fun.return_attributes, LLVM.EnumAttribute("noundef"))
        fun
    end
end

function outlined_call!(builder::LLVM.IRBuilder, inst::LLVM.Instruction, symbol::String,
                        args::Vector{<:LLVM.Value}, return_type::LLVM.LLVMType)
    mod = LLVM.parent(LLVM.parent(LLVM.parent(inst)))
    fn = placeholder!(mod, symbol, return_type, LLVM.LLVMType[LLVM.value_type(x) for x in args])
    LLVM.position!(builder, LLVM.before(inst))
    builder.debug_location = GPUCompiler.call_location(inst)
    call = LLVM.call!(builder, LLVM.function_type(fn), fn, args, LLVM.name(inst))
    # The accuracy bound of `fpmath` doesn't apply to the integer result.
    for (kind, md) in LLVM.metadata(inst)
        kind in (LLVM.MD_dbg, LLVM.MD_fpmath) || (LLVM.metadata(call)[kind] = md)
    end
    call
end

# Each lane uses the same scalar operands.
function scalarize!(f, builder, result_type, args...)
    result_type isa LLVM.VectorType || return f(args...)
    result = LLVM.UndefValue(result_type)
    for lane in 0:result_type.length-1
        index = LLVM.ConstantInt(Int32(lane))
        lane_args = map(args) do arg
            LLVM.value_type(arg) isa LLVM.VectorType ?
                LLVM.extract_element!(builder, arg, index) : arg
        end
        result = LLVM.insert_element!(builder, result, f(lane_args...), index)
    end
    result
end

scalar_type(typ) = typ isa LLVM.VectorType ? typ.element_type : typ
is_binary64_type(typ) = scalar_type(typ) == LLVM.DoubleType()

function comparison_call!(builder, inst, f, a, b)
    # Julia returns `Bool` as `i8`, but `fcmp` produces `i1`. Calling the helper through
    # an `i1` declaration can pass verification with opaque pointers and give the wrong
    # predicate on Metal.
    raw = outlined_call!(builder, inst, helper_name(f), LLVM.Value[a, b], LLVM.Int8Type())
    LLVM.icmp!(builder, LLVM.IntPredicate.NE, raw, LLVM.ConstantInt(UInt8(0)))
end

# Build every `fcmp` predicate from four comparisons, including the unordered case.
function comparison_value!(builder, inst, pred, a, b)
    P = LLVM.RealPredicate
    eq() = comparison_call!(builder, inst, :eq64, a, b)
    lt() = comparison_call!(builder, inst, :lt64, a, b)
    le() = comparison_call!(builder, inst, :le64, a, b)
    gt() = comparison_call!(builder, inst, :lt64, b, a)
    ge() = comparison_call!(builder, inst, :le64, b, a)
    uno() = comparison_call!(builder, inst, :unordered64, a, b)
    if pred == P.False
        LLVM.ConstantInt(false)
    elseif pred == P.True
        LLVM.ConstantInt(true)
    elseif pred == P.OEQ
        eq()
    elseif pred == P.OGT
        gt()
    elseif pred == P.OGE
        ge()
    elseif pred == P.OLT
        lt()
    elseif pred == P.OLE
        le()
    elseif pred == P.ONE
        LLVM.and!(builder, LLVM.not!(builder, eq()), LLVM.not!(builder, uno()))
    elseif pred == P.ORD
        LLVM.not!(builder, uno())
    elseif pred == P.UNO
        uno()
    elseif pred == P.UEQ
        LLVM.or!(builder, eq(), uno())
    elseif pred == P.UGT
        LLVM.or!(builder, gt(), uno())
    elseif pred == P.UGE
        LLVM.or!(builder, ge(), uno())
    elseif pred == P.ULT
        LLVM.or!(builder, lt(), uno())
    elseif pred == P.ULE
        LLVM.or!(builder, le(), uno())
    elseif pred == P.UNE
        LLVM.not!(builder, eq())
    else
        error("unsupported binary64 fcmp predicate $pred")
    end
end

function extend_integer!(builder, inst, value::LLVM.Value, signed::Bool)
    width = LLVM.width(LLVM.value_type(value))
    width > 64 && unsupported(inst, "conversion from a $width-bit integer to Float64")
    width == 64 && return value
    signed ? LLVM.sext!(builder, value, LLVM.Int64Type()) :
             LLVM.zext!(builder, value, LLVM.Int64Type())
end

# `fadd` ignores an undefined operand when its result isn't used. The integer routines branch
# on their arguments, which is undefined behavior for such a value.
freeze_operand!(builder, value::LLVM.Value) =
    LLVM.is_guaranteed_not_to_be_undef_or_poison(value) ? value : LLVM.freeze!(builder, value)

# `muladd` is a multiplication and an addition that both allow contraction. One `fma` is
# cheaper than two routines, unless something else needs the product too.
function fuse_multiply_add!(builder, inst::LLVM.Instruction)
    typ = LLVM.value_type(inst)
    is_binary64_type(typ) && inst.fast_math.contract || return
    fusible(x) = x isa LLVM.FMulInst && x.fast_math.contract &&
                 length(collect(LLVM.uses(x))) == 1
    a, b = LLVM.operands(inst)
    product, addend = fusible(a) ? (a, b) : fusible(b) ? (b, a) : return
    x, y = LLVM.operands(product)
    LLVM.position!(builder, LLVM.before(inst))
    builder.debug_location = inst.debug_location
    if inst isa LLVM.FSubInst
        product == a ? (addend = LLVM.fneg!(builder, addend)) : (x = LLVM.fneg!(builder, x))
    end
    mod = LLVM.parent(LLVM.parent(LLVM.parent(inst)))
    fma = LLVM.Function(mod, LLVM.Intrinsic("llvm.fma"), [typ])
    call = LLVM.call!(builder, LLVM.function_type(fma), fma, LLVM.Value[x, y, addend],
                      LLVM.name(inst))
    LLVM.replace_uses!(inst, call)
    LLVM.erase!(inst)
    LLVM.erase!(product)
    return
end

# The prefix covers both scalar and vector overloads.
const INTRINSICS = [
    "llvm.sqrt." => :sqrt64,
    "llvm.fma." => :fma64,
    "llvm.fmuladd." => :fma64,
    "llvm.fabs." => :abs64,
    "llvm.copysign." => :copysign64,
    "llvm.trunc." => :trunc64,
    "llvm.rint." => :rint64,
    "llvm.nearbyint." => :rint64,
    "llvm.roundeven." => :rint64,
    "llvm.round." => :round64,
    "llvm.floor." => :floor64,
    "llvm.ceil." => :ceil64,
    "llvm.minimum." => :minimum64,
    "llvm.maximum." => :maximum64,
    "llvm.minnum." => :minnum64,
    "llvm.maxnum." => :maxnum64,
]

# Leave unsupported intrinsics for `check_float64_calls` to diagnose.
function outline_instruction!(builder, inst::LLVM.Instruction)
    double = LLVM.DoubleType()
    result_type = LLVM.value_type(inst)
    operands = LLVM.Value[LLVM.operands(inst)...]
    input_type = isempty(operands) ? nothing : LLVM.value_type(first(operands))
    LLVM.position!(builder, LLVM.before(inst))
    builder.debug_location = inst.debug_location
    freeze(xs) = LLVM.Value[freeze_operand!(builder, x) for x in xs]
    call(f, args...) = outlined_call!(builder, inst, helper_name(f), LLVM.Value[args...], double)

    replacement = if inst isa LLVM.FAddInst && is_binary64_type(result_type)
        scalarize!((a, b) -> call(:add64, a, b), builder, result_type, freeze(operands)...)
    elseif inst isa LLVM.FSubInst && is_binary64_type(result_type)
        # After inlining, negation just flips the sign bit.
        scalarize!((a, b) -> call(:add64, a, call(:neg64, b)), builder, result_type, freeze(operands)...)
    elseif inst isa LLVM.FMulInst && is_binary64_type(result_type)
        scalarize!((a, b) -> call(:mul64, a, b), builder, result_type, freeze(operands)...)
    elseif inst isa LLVM.FDivInst && is_binary64_type(result_type)
        scalarize!((a, b) -> call(:div64, a, b), builder, result_type, freeze(operands)...)
    elseif inst isa LLVM.FNegInst && is_binary64_type(result_type)
        scalarize!(a -> call(:neg64, a), builder, result_type, freeze(operands)...)
    elseif inst isa LLVM.FRemInst && is_binary64_type(result_type)
        unsupported(inst, "remainder of Float64 values using `frem`")
    elseif inst isa LLVM.AtomicRMWInst && is_binary64_type(result_type) &&
           LLVM.binop(inst) != LLVM.AtomicRMWBinOp.Xchg
        unsupported(inst, "atomic arithmetic on Float64 values")
    elseif inst isa LLVM.FCmpInst && is_binary64_type(input_type)
        pred = LLVM.predicate(inst)
        scalarize!((a, b) -> comparison_value!(builder, inst, pred, a, b),
                   builder, result_type, freeze(operands)...)
    elseif inst isa Union{LLVM.SIToFPInst,LLVM.UIToFPInst} && is_binary64_type(result_type)
        signed = inst isa LLVM.SIToFPInst
        scalarize!(builder, result_type, freeze(operands)...) do x
            call(signed ? :i64_to_f64 : :u64_to_f64, extend_integer!(builder, inst, x, signed))
        end
    elseif inst isa Union{LLVM.FPToSIInst,LLVM.FPToUIInst} && is_binary64_type(input_type)
        T_int = scalar_type(result_type)
        T_int isa LLVM.IntegerType && LLVM.width(T_int) <= 64 ||
            unsupported(inst, "conversion from Float64 to `$(string(T_int))`")
        to_int = inst isa LLVM.FPToSIInst ? :f64_to_i64 : :f64_to_u64
        scalarize!(builder, result_type, freeze(operands)...) do x
            wide = outlined_call!(builder, inst, helper_name(to_int), LLVM.Value[x],
                                  LLVM.Int64Type())
            LLVM.width(T_int) == 64 ? wide : LLVM.trunc!(builder, wide, T_int)
        end
    elseif inst isa LLVM.FPExtInst && is_binary64_type(result_type)
        T_narrow = scalar_type(input_type)
        # A native `fpext` can flush a subnormal to zero.
        widen, T_bits = T_narrow == LLVM.HalfType()   ? (:f16_to_f64, LLVM.Int16Type()) :
                        T_narrow == LLVM.BFloatType() ? (:bf16_to_f64, LLVM.Int16Type()) :
                        T_narrow == LLVM.FloatType()  ? (:f32_to_f64, LLVM.Int32Type()) :
                        unsupported(inst, "conversion from `$(string(T_narrow))` to Float64")
        scalarize!(builder, result_type, freeze(operands)...) do x
            call(widen, LLVM.bitcast!(builder, x, T_bits))
        end
    elseif inst isa LLVM.FPTruncInst && is_binary64_type(input_type)
        T_result = scalar_type(result_type)
        narrow, T_result_bits =
            T_result == LLVM.HalfType()   ? (:f64_to_f16, LLVM.Int16Type()) :
            T_result == LLVM.BFloatType() ? (:f64_to_bf16, LLVM.Int16Type()) :
            T_result == LLVM.FloatType()  ? (:f64_to_f32, LLVM.Int32Type()) :
            unsupported(inst, "conversion from Float64 to `$(string(T_result))`")
        scalarize!(builder, result_type, freeze(operands)...) do x
            bits = outlined_call!(builder, inst, helper_name(narrow), LLVM.Value[x],
                                  T_result_bits)
            LLVM.bitcast!(builder, bits, T_result)
        end
    elseif inst isa Union{LLVM.FPExtInst,LLVM.FPTruncInst} &&
           (is_binary64_type(input_type) || is_binary64_type(result_type))
        unsupported(inst, "conversion of Float64 values")
    elseif inst isa LLVM.CallInst && LLVM.called_operand(inst) isa LLVM.Function &&
           is_binary64_type(result_type)
        callee = LLVM.name(LLVM.called_operand(inst))
        i = findfirst(((prefix, _),) -> startswith(callee, prefix), INTRINSICS)
        i === nothing && return false
        helper = INTRINSICS[i][2]
        scalarize!((args...) -> call(helper, args...), builder, result_type,
                   freeze(LLVM.arguments(inst))...)
    else
        return false
    end
    LLVM.replace_uses!(inst, replacement)
    LLVM.erase!(inst)
    true
end

function outline_float64!(mod::LLVM.Module)
    fpclass = tryparse(LLVM.Intrinsic, "llvm.is.fpclass")
    powi = tryparse(LLVM.Intrinsic, "llvm.powi")
    has_binary64(call) = is_binary64_type(last(collect(LLVM.arguments(call))).value_type) ||
                         is_binary64_type(first(LLVM.arguments(call)).value_type)
    for fun in collect(mod.functions)
        GPUCompiler.expand_vector_reductions!(fun; select=has_binary64)
        GPUCompiler.scalarize_vector_calls!(fun) do call, intrinsic
            intrinsic == fpclass && has_binary64(call)
        end
        GPUCompiler.lower_intrinsic_calls!(fun) do builder, call, intrinsic
            intrinsic == fpclass || return nothing
            first(call.arguments).value_type == LLVM.DoubleType() || return nothing
            GPUCompiler.lower_is_fpclass!(builder, call)
        end
        # Julia emits this for `@fastmath x^n`. Expand it to multiplications.
        GPUCompiler.lower_intrinsic_calls!(fun) do builder, call, intrinsic
            intrinsic == powi && has_binary64(call) || return nothing
            GPUCompiler.lower_powi!(builder, call)
        end
    end
    @dispose builder=LLVM.IRBuilder() begin
        instructions(T) = [inst for fn in LLVM.functions(mod) for bb in LLVM.blocks(fn)
                           for inst in LLVM.instructions(bb) if inst isa T]
        for inst in instructions(Union{LLVM.FAddInst,LLVM.FSubInst})
            fuse_multiply_add!(builder, inst)
        end
        for inst in instructions(LLVM.Instruction)
            outline_instruction!(builder, inst)
        end
    end
    mod
end

# Reject what we would otherwise silently mishandle.
function check_module(mod::LLVM.Module, remapper::Float64TypeRemapper)
    has_double(value) = contains_double(remapper, LLVM.value_type(value))
    reject(what) = error("binary64 legalization does not support $what")

    isempty(mod.aliases) || reject("global aliases")
    isempty(mod.ifuncs) || reject("indirect functions")
    layout = LLVM.datalayout(mod)
    LLVM.abi_alignment(layout, LLVM.DoubleType()) == LLVM.abi_alignment(layout, LLVM.Int64Type()) ||
        reject("targets that align double and i64 differently")
    for fn in LLVM.functions(mod)
        name = LLVM.name(fn)
        any(requests_flushing, collect(LLVM.function_attributes(fn))) &&
            reject("flushing subnormals to zero, as function $name requests")
        # The operands are the personality function, prefix and prologue data, or null.
        any(op -> !(op isa LLVM.PointerNull), collect(LLVM.operands(fn))[2:end]) &&
            reject("prefix or prologue data, as in function $name")
        for bb in LLVM.blocks(fn)
            LLVM.address_taken(bb) &&
                reject("block addresses, as in function $name")
            for inst in LLVM.instructions(bb)
                inst isa LLVM.CallBase && !isempty(inst.operand_bundles) || continue
                # We replace intrinsics by calls without the bundle. Other calls keep it.
                callee = LLVM.called_operand(inst)
                intrinsic = callee isa LLVM.Function && LLVM.isintrinsic(callee)
                if any(bundle -> any(has_double, LLVM.inputs(bundle)), inst.operand_bundles) ||
                   intrinsic && (has_double(inst) || any(has_double, LLVM.arguments(inst)))
                    reject("operand bundles with double, as in $inst")
                end
            end
        end
    end
end

# The routines treat subnormals as IEEE 754 does, including in conversions from `float`.
function requests_flushing(attr)
    if attr isa LLVM.StringAttribute
        startswith(LLVM.kind(attr), "denormal-fp-math") && !(LLVM.value(attr) in ("ieee", "ieee,ieee"))
    else
        # LLVM 23 has an attribute with the modes of all types, which is zero for IEEE 754.
        attr isa LLVM.EnumAttribute && LLVM.kind(attr) == :denormal_fpenv && LLVM.value(attr) != 0
    end
end

isfloating(typ::LLVM.LLVMType) =
    typ isa LLVM.FloatingPointType ? true :
    typ isa Union{LLVM.ArrayType,LLVM.VectorType} ? isfloating(typ.element_type) :
    typ isa LLVM.StructType ? !LLVM.isopaque(typ) && any(isfloating, LLVM.elements(typ)) :
    false

# Map the types in the attributes of a value whose new type is `typ`.
function remap_attributes!(attrs, source, map_type, typ=nothing)
    GPUCompiler.copy_mapped_attributes!(attrs, source, map_type)
    # `nofpclass` is only valid on floating-point values.
    typ === nothing || isfloating(typ) || !haskey(attrs, :nofpclass) || delete!(attrs, :nofpclass)
end

# LLVM maps most constants by mapping their type and operands. Handle those that hold the
# bits of a `double` or only refer to its type, and reject the ones without an integer version.
struct ConstantMaterializer
    vmap::LLVM.ValueMap
    remapper::Float64TypeRemapper
end
function (self::ConstantMaterializer)(value)
    has_double(x) = contains_double(self.remapper, LLVM.value_type(x))
    if value isa LLVM.ConstantFP && has_double(value)
        LLVM.value_type(value) == LLVM.DoubleType() ||
            error("unsupported binary64 constant: $value")
        return LLVM.const_bitcast(value, LLVM.Int64Type())
    elseif value isa Union{LLVM.ConstantDataArray,LLVM.ConstantDataVector} && has_double(value)
        elements = LLVM.Constant[LLVM.const_bitcast(x, LLVM.Int64Type()) for x in value.elements]
        return value isa LLVM.ConstantDataVector ? LLVM.ConstantVector(elements) :
               LLVM.ConstantArray(LLVM.Int64Type(), elements)
    elseif value isa LLVM.ConstantExpr && LLVM.opcode(value) == LLVM.Opcode.GetElementPtr
        # LLVM keeps the expression if only this type changes.
        source_type = LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(value))
        contains_double(self.remapper, source_type) || return nothing
        ops = LLVM.Constant[LLVM.map_value(x, self.vmap; materializer=self,
                                           type_mapper=Base.Fix1(remap_type, self.remapper))
                            for x in LLVM.operands(value)]
        gep = value.inbounds ? LLVM.const_inbounds_gep : LLVM.const_gep
        return gep(remap_type(self.remapper, source_type), ops[1], ops[2:end])
    elseif value isa LLVM.ConstantExpr && (has_double(value) || any(has_double, LLVM.operands(value)))
        # LLVM versions before 19 have constant expressions for arithmetic and comparisons.
        LLVM.opcode(value) in (LLVM.Opcode.BitCast, LLVM.Opcode.PtrToInt, LLVM.Opcode.IntToPtr,
                               LLVM.Opcode.AddrSpaceCast) ||
            error("unsupported binary64 constant expression: $value")
    end
    nothing
end

function rebuild_module!(mod::LLVM.Module, remapper::Float64TypeRemapper)
    # Recreating intrinsic declarations is unsafe with typed pointers. Keep unchanged
    # declarations and discard unused `double` intrinsics. Any remaining use means we
    # missed an operation during outlining.
    for fn in collect(LLVM.functions(mod))
        if LLVM.isdeclaration(fn) && startswith(LLVM.name(fn), "llvm.") &&
           contains_double(remapper, LLVM.function_type(fn))
            isempty(LLVM.uses(fn)) || error("unsupported binary64 intrinsic: $(LLVM.name(fn))")
            LLVM.erase!(fn)
        end
    end
    @dispose vmap=LLVM.ValueMap() begin
        rebuild_module!(mod, remapper, vmap)
    end
end

function rebuild_module!(mod::LLVM.Module, remapper::Float64TypeRemapper, vmap::LLVM.ValueMap)
    map_type(typ) = remap_type(remapper, typ)
    has_double(typ) = contains_double(remapper, typ)
    materializer = ConstantMaterializer(vmap, remapper)

    # Declare all replacements before mapping any code or initializers that refer to them.
    globals = Pair{LLVM.GlobalVariable,LLVM.GlobalVariable}[]
    kept_globals = LLVM.GlobalVariable[]
    for old in collect(LLVM.globals(mod))
        if !has_double(LLVM.global_value_type(old))
            push!(kept_globals, old)
            continue
        end
        new = LLVM.GlobalVariable(mod, map_type(LLVM.global_value_type(old)), "",
                                  LLVM.addrspace(LLVM.value_type(old)))
        copy_global_properties!(new, old)
        new.constant = old.constant
        vmap[old] = new
        push!(globals, old => new)
    end
    functions = Pair{LLVM.Function,LLVM.Function}[]
    kept_functions = LLVM.Function[]
    for old in collect(LLVM.functions(mod))
        if LLVM.isdeclaration(old) && !has_double(LLVM.function_type(old)) &&
           !any(has_double, attribute_types(old))
            push!(kept_functions, old)
            continue
        end
        new = LLVM.Function(mod, "", map_type(LLVM.function_type(old));
                            addrspace=LLVM.addrspace(LLVM.value_type(old)))
        copy_global_properties!(new, old)
        vmap[old] = new
        for (old_arg, new_arg) in zip(LLVM.parameters(old), LLVM.parameters(new))
            LLVM.name!(new_arg, LLVM.name(old_arg))
            vmap[old_arg] = new_arg
        end
        push!(functions, old => new)
    end

    # Cloning debug info within a module would duplicate the compile units.
    if haskey(LLVM.metadata(mod), "llvm.dbg.cu")
        for unit in LLVM.operands(LLVM.metadata(mod)["llvm.dbg.cu"])
            LLVM.metadata(vmap)[unit] = unit
        end
    end

    for (old, new) in functions
        LLVM.isdeclaration(old) && continue
        LLVM.clone_into!(new, old; value_map=vmap,
            changes=LLVM.CloneFunctionChangeType.GlobalChanges,
            type_mapper=map_type, materializer)
    end
    for (old, new) in Iterators.flatten((globals, (gv => gv for gv in kept_globals)))
        init = LLVM.initializer(old)
        init === nothing && continue
        new_init = LLVM.map_value(init, vmap; type_mapper=map_type, materializer)
        new == old && new_init == init || LLVM.initializer!(new, new_init)
    end
    # Metadata can refer to the old values, e.g. to annotate kernels. Cloning already mapped
    # what's attached to definitions.
    map_metadata(md) = LLVM.map_metadata(md, vmap; type_mapper=map_type, materializer)
    declarations = Iterators.filter(((old, _),) -> LLVM.isdeclaration(old), functions)
    kept = (value => value for value in Iterators.flatten((kept_globals, kept_functions)))
    for (old, new) in Iterators.flatten((globals, declarations, kept))
        attachments = [kind => map_metadata(md) for (kind, md) in LLVM.metadata(old)]
        empty!(LLVM.metadata(new))
        for (kind, md) in attachments
            LLVM.add_metadata!(new, kind, md)
        end
    end
    for (_, named) in LLVM.metadata(mod)
        nodes = LLVM.operands(named)
        for (i, node) in enumerate(collect(nodes))
            nodes[i] = map_metadata(node)
        end
    end

    # `clone_into!` doesn't map the types in attributes, or drop what's invalid on integers.
    for (old, new) in functions
        remap_attributes!(LLVM.function_attributes(new), LLVM.function_attributes(old), map_type)
        remap_attributes!(LLVM.return_attributes(new), LLVM.return_attributes(old), map_type,
                          LLVM.return_type(LLVM.function_type(new)))
        for (i, arg) in enumerate(LLVM.parameters(new))
            remap_attributes!(new.parameter_attributes[i], old.parameter_attributes[i], map_type,
                              LLVM.value_type(arg))
        end
        for bb in LLVM.blocks(new), inst in LLVM.instructions(bb)
            isfloating(LLVM.value_type(inst)) || !haskey(LLVM.metadata(inst), LLVM.MD_fpmath) ||
                delete!(LLVM.metadata(inst), LLVM.MD_fpmath)
            inst isa LLVM.CallBase || continue
            attrs = LLVM.function_attributes(inst)
            remap_attributes!(attrs, collect(attrs), map_type)
            attrs = LLVM.return_attributes(inst)
            remap_attributes!(attrs, collect(attrs), map_type, LLVM.value_type(inst))
            for (i, arg) in enumerate(LLVM.arguments(inst))
                attrs = inst.argument_attributes[i]
                remap_attributes!(attrs, collect(attrs), map_type, LLVM.value_type(arg))
            end
        end
    end

    # Break cycles between the old definitions, then hand over their names.
    for (old, new) in functions
        LLVM.isdeclaration(old) || empty!(old)
    end
    for (old, new) in globals
        LLVM.initializer!(old, nothing)
    end
    for (old, new) in Iterators.flatten((functions, globals))
        LLVM.take_name!(new, old)
        LLVM.erase!(old)
    end
    return
end

function copy_global_properties!(new::LLVM.GlobalValue, old::LLVM.GlobalValue)
    new.linkage = old.linkage
    LLVM.copy_attributes!(new, old)
    LLVM.comdat(old) === nothing || LLVM.comdat!(new, LLVM.comdat(old))
    new
end

function attribute_types(value::Union{LLVM.Function,LLVM.CallBase})
    parameters = value isa LLVM.Function ? value.parameter_attributes : value.argument_attributes
    LLVM.LLVMType[LLVM.value(attr)
                  for attrs in (LLVM.function_attributes(value), LLVM.return_attributes(value),
                                parameters...)
                  for attr in collect(attrs) if attr isa LLVM.TypeAttribute]
end

# With opaque pointers, a type can be hidden in an address computed by a constant.
function any_constant_type(f, value, describe, seen)
    value isa LLVM.Constant && !(value isa LLVM.GlobalValue) && !(value in seen) || return false
    push!(seen, value)
    value isa LLVM.ConstantExpr && LLVM.opcode(value) == LLVM.Opcode.GetElementPtr &&
        f(LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(value)), describe) && return true
    any(op -> any_constant_type(f, op, describe, seen), LLVM.operands(value))
end

# Check whether `f` returns true for any type that `mod` uses, other than in metadata. Also
# pass a function that describes where the type is used, to format only in a diagnostic.
function any_type(f, mod::LLVM.Module)
    seen = Set{LLVM.Value}()
    for gv in LLVM.globals(mod)
        describe() = "global $(LLVM.name(gv))"
        f(LLVM.global_value_type(gv), describe) && return true
        init = LLVM.initializer(gv)
        init !== nothing && any_constant_type(f, init, describe, seen) && return true
    end
    for fn in LLVM.functions(mod)
        describe() = "function $(LLVM.name(fn))"
        f(LLVM.function_type(fn), describe) && return true
        any(typ -> f(typ, describe), attribute_types(fn)) && return true
        for bb in LLVM.blocks(fn), inst in LLVM.instructions(bb)
            describe_inst() = "instruction in $(LLVM.name(fn)): $inst"
            f(LLVM.value_type(inst), describe_inst) && return true
            embedded = inst isa LLVM.AllocaInst        ? inst.allocated_type :
                       inst isa LLVM.GetElementPtrInst ? inst.source_element_type :
                       inst isa LLVM.CallBase          ? LLVM.called_type(inst) : nothing
            embedded !== nothing && f(embedded, describe_inst) && return true
            for op in LLVM.operands(inst)
                f(LLVM.value_type(op), describe_inst) && return true
                any_constant_type(f, op, describe_inst, seen) && return true
            end
            inst isa LLVM.CallBase && any(typ -> f(typ, describe_inst), attribute_types(inst)) &&
                return true
        end
    end
    false
end

# Collect all remaining uses of binary64 for a single diagnostic.
function validate_module(mod::LLVM.Module)
    remapper = Float64TypeRemapper()
    problems = String[]
    any_type(mod) do typ, describe
        contains_double(remapper, typ) && push!(problems, describe() * " retains double")
        false
    end
    problems
end

# Changing one side of a call from `double` to `i64` can change its calling convention.
function check_float64_calls(mod::LLVM.Module, remapper, imports)
    has_double(typ) = contains_double(remapper, typ)
    for fn in LLVM.functions(mod), bb in LLVM.blocks(fn), inst in LLVM.instructions(bb)
        inst isa LLVM.CallBase || continue
        callee = LLVM.called_operand(inst)
        # An opaque pointer can hide a `double` in a `byval` or `sret` attribute.
        # The declaration may carry the attribute even if the call omits it. The type of
        # the function doesn't include variadic arguments, e.g. a value to `printf`.
        (has_double(LLVM.called_type(inst)) ||
         any(arg -> has_double(LLVM.value_type(arg)), LLVM.arguments(inst)) ||
         any(has_double, attribute_types(inst)) ||
         (callee isa LLVM.Function && any(has_double, attribute_types(callee)))) || continue
        # We can rewrite both sides only for known definitions and Julia imports.
        if callee isa LLVM.Function
            !LLVM.isdeclaration(callee) && continue
            name = LLVM.name(callee)
            any(m -> m.llvm_name == name, METHODS) && continue
            name in imports && continue
        end
        target = callee isa LLVM.Function ? "`$(LLVM.name(callee))`" : "a function pointer"
        unsupported(inst, "call to $target with Float64 values")
    end
end

# The rebuild preserves names but replaces function objects. Look them up again by name.
function legalize_module!(mod::LLVM.Module; imports=Set{String}())
    remapper = Float64TypeRemapper()
    any_type((typ, _) -> contains_double(remapper, typ), mod) || return
    check_module(mod, remapper)
    outline_float64!(mod)
    check_float64_calls(mod, remapper, imports)
    rebuild_module!(mod, remapper)
    LLVM.verify(mod)
    problems = validate_module(mod)
    isempty(problems) || error("incomplete binary64 legalization:\n" * join(problems, "\n"))
    return
end

"""
    legalize!(job, mod)

Rewrite binary64 operations in `mod` as calls to [`softfloat_library`](@ref) and replace
`double` values with their `i64` bit patterns. Call this from
`GPUCompiler.legalize_device_ir!`.

Calls that pass or return binary64 values require the same rewrite on both sides. The
callee must be defined in `mod` or supplied by a Julia library. A bitcode library imported
after legalization must already use the integer ABI.
"""
function legalize!(job, mod::LLVM.Module)
    imports = Set(method.llvm_name for library in GPUCompiler.all_device_libraries(job)
                  if library isa GPUCompiler.JuliaLibrary for method in library.methods)
    try
        legalize_module!(mod; imports)
    catch err
        err isa UnsupportedOperation || rethrow()
        throw(GPUCompiler.InvalidIRError(job,
            GPUCompiler.IRError[(err.operation, GPUCompiler.backtrace(err.inst), nothing)]))
    end
    return
end
