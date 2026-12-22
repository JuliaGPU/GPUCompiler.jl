# Legalize binary64 in two steps. First replace arithmetic with calls that still use
# `double`, so each replacement has the type its users expect. Then clone the code with
# `i64` in place of `double`. This changes the calls and their declarations together,
# giving them the integer signatures exported by `softfloat_library()`.

mutable struct Float64TypeRemapper
    cache::Dict{LLVM.LLVMType,LLVM.LLVMType}
    suffix::String
end
Float64TypeRemapper(; suffix=".softfloat64") =
    Float64TypeRemapper(Dict{LLVM.LLVMType,LLVM.LLVMType}(), suffix)

function remap_type(remapper::Float64TypeRemapper, typ::LLVM.LLVMType)
    haskey(remapper.cache, typ) && return remapper.cache[typ]
    if typ == LLVM.DoubleType()
        mapped = LLVM.Int64Type()
    elseif typ isa LLVM.ArrayType
        mapped = LLVM.ArrayType(remap_type(remapper, typ.element_type), typ.length)
    elseif typ isa LLVM.VectorType
        mapped = LLVM.VectorType(remap_type(remapper, typ.element_type), typ.length)
    elseif typ isa LLVM.FunctionType
        mapped = LLVM.FunctionType(remap_type(remapper, LLVM.return_type(typ)),
            LLVM.LLVMType[remap_type(remapper, t) for t in LLVM.parameters(typ)];
            vararg=LLVM.isvararg(typ))
    elseif typ isa LLVM.PointerType
        mapped = LLVM.isopaque(typ) ? typ :
            LLVM.PointerType(remap_type(remapper, typ.element_type), LLVM.addrspace(typ))
    elseif typ isa LLVM.StructType
        if LLVM.isopaque(typ)
            mapped = typ
        elseif LLVM.name(typ) === nothing
            mapped = LLVM.StructType(
                LLVM.LLVMType[remap_type(remapper, t) for t in LLVM.elements(typ)];
                packed=LLVM.ispacked(typ))
        else
            mapped = LLVM.StructType(LLVM.name(typ) * remapper.suffix)
            remapper.cache[typ] = mapped
            LLVM.elements!(mapped,
                LLVM.LLVMType[remap_type(remapper, t) for t in LLVM.elements(typ)];
                packed=LLVM.ispacked(typ))
        end
    else
        mapped = typ
    end
    remapper.cache[typ] = mapped
    mapped
end

function contains_double(typ::LLVM.LLVMType, seen=Set{LLVM.LLVMType}())
    typ == LLVM.DoubleType() && return true
    typ in seen && return false
    push!(seen, typ)
    if typ isa Union{LLVM.ArrayType,LLVM.VectorType}
        return contains_double(typ.element_type, seen)
    elseif typ isa LLVM.FunctionType
        return contains_double(LLVM.return_type(typ), seen) ||
               any(t -> contains_double(t, seen), LLVM.parameters(typ))
    elseif typ isa LLVM.PointerType
        return !LLVM.isopaque(typ) && contains_double(typ.element_type, seen)
    elseif typ isa LLVM.StructType && !LLVM.isopaque(typ)
        return any(t -> contains_double(t, seen), LLVM.elements(typ))
    end
    false
end

function placeholder!(mod::LLVM.Module, symbol::String, return_type::LLVM.LLVMType,
                      argument_types::Vector{<:LLVM.LLVMType})
    ft = LLVM.FunctionType(return_type, argument_types)
    GPUCompiler.declare!(mod, symbol, ft) do
        fun = LLVM.Function(mod, symbol, ft)
        fun.memory_effects = LLVM.MemoryEffects()
        push!(fun.function_attributes, LLVM.EnumAttribute("nounwind"))
        push!(fun.function_attributes, LLVM.EnumAttribute("willreturn"))
        fun
    end
end

function copy_semantic_metadata!(new::LLVM.Instruction, old::LLVM.Instruction)
    # LLVM.jl can't enumerate instruction metadata keys. Copy the relevant kinds explicitly.
    # The builder sets the debug location. Drop `fpmath` because its accuracy bound doesn't
    # apply to the integer result.
    for key in ("prof", "range", "tbaa", "tbaa.struct", "alias.scope",
                "noalias", "nontemporal", "invariant.group")
        kind = LLVM.MDKind(key)
        haskey(LLVM.metadata(old), kind) || continue
        LLVM.metadata(new)[kind] = LLVM.metadata(old)[kind]
    end
    new
end

function outlined_call!(builder::LLVM.IRBuilder, inst::LLVM.Instruction, symbol::String,
                        args::Vector{<:LLVM.Value}, return_type::LLVM.LLVMType)
    mod = LLVM.parent(LLVM.parent(LLVM.parent(inst)))
    fn = placeholder!(mod, symbol, return_type, LLVM.LLVMType[LLVM.value_type(x) for x in args])
    LLVM.position!(builder, LLVM.before(inst))
    builder.debug_location = GPUCompiler.call_location(inst)
    call = LLVM.call!(builder, LLVM.function_type(fn), fn, args, LLVM.name(inst))
    copy_semantic_metadata!(call, inst)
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

function extend_integer!(builder, value::LLVM.Value, signed::Bool)
    typ = LLVM.value_type(value)
    typ isa LLVM.IntegerType || error("binary64 conversion from non-integer $typ")
    width = LLVM.width(typ)
    width > 64 && error("binary64 conversion from i$width is unsupported")
    width == 64 && return value
    signed ? LLVM.sext!(builder, value, LLVM.Int64Type()) :
             LLVM.zext!(builder, value, LLVM.Int64Type())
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
    operands = collect(LLVM.operands(inst))
    input_type = isempty(operands) ? nothing : LLVM.value_type(first(operands))
    LLVM.position!(builder, LLVM.before(inst))
    builder.debug_location = inst.debug_location
    call(f, args...) = outlined_call!(builder, inst, helper_name(f), LLVM.Value[args...], double)

    replacement = if inst isa LLVM.FAddInst && is_binary64_type(result_type)
        scalarize!((a, b) -> call(:add64, a, b), builder, result_type, operands...)
    elseif inst isa LLVM.FSubInst && is_binary64_type(result_type)
        # After inlining, negation just flips the sign bit.
        scalarize!((a, b) -> call(:add64, a, call(:neg64, b)), builder, result_type, operands...)
    elseif inst isa LLVM.FMulInst && is_binary64_type(result_type)
        scalarize!((a, b) -> call(:mul64, a, b), builder, result_type, operands...)
    elseif inst isa LLVM.FDivInst && is_binary64_type(result_type)
        scalarize!((a, b) -> call(:div64, a, b), builder, result_type, operands...)
    elseif inst isa LLVM.FNegInst && is_binary64_type(result_type)
        scalarize!(a -> call(:neg64, a), builder, result_type, operands...)
    elseif inst isa LLVM.FRemInst && is_binary64_type(result_type)
        error("binary64 remainder (frem) is not supported")
    elseif inst isa LLVM.AtomicRMWInst && is_binary64_type(result_type) &&
           LLVM.binop(inst) != LLVM.AtomicRMWBinOp.Xchg
        error("binary64 atomic arithmetic is not supported: $inst")
    elseif inst isa LLVM.FCmpInst && is_binary64_type(input_type)
        pred = LLVM.predicate(inst)
        scalarize!((a, b) -> comparison_value!(builder, inst, pred, a, b),
                   builder, result_type, operands...)
    elseif inst isa Union{LLVM.SIToFPInst,LLVM.UIToFPInst} && is_binary64_type(result_type)
        signed = inst isa LLVM.SIToFPInst
        scalarize!(builder, result_type, operands...) do x
            call(signed ? :i64_to_f64 : :u64_to_f64, extend_integer!(builder, x, signed))
        end
    elseif inst isa Union{LLVM.FPToSIInst,LLVM.FPToUIInst} && is_binary64_type(input_type)
        T_int = scalar_type(result_type)
        T_int isa LLVM.IntegerType && LLVM.width(T_int) <= 64 ||
            error("unsupported conversion from Float64 to $T_int")
        to_int = inst isa LLVM.FPToSIInst ? :f64_to_i64 : :f64_to_u64
        scalarize!(builder, result_type, operands...) do x
            wide = outlined_call!(builder, inst, helper_name(to_int), LLVM.Value[x],
                                  LLVM.Int64Type())
            LLVM.width(T_int) == 64 ? wide : LLVM.trunc!(builder, wide, T_int)
        end
    elseif inst isa LLVM.FPExtInst && is_binary64_type(result_type)
        T_narrow = scalar_type(input_type)
        T_narrow in (LLVM.HalfType(), LLVM.FloatType()) ||
            error("unsupported conversion from $T_narrow to Float64")
        # A native `fpext` can flush a half-precision subnormal to zero.
        widen, T_bits = T_narrow == LLVM.HalfType() ? (:f16_to_f64, LLVM.Int16Type()) :
                                                      (:f32_to_f64, LLVM.Int32Type())
        scalarize!(builder, result_type, operands...) do x
            call(widen, LLVM.bitcast!(builder, x, T_bits))
        end
    elseif inst isa LLVM.FPTruncInst && is_binary64_type(input_type)
        T_result = scalar_type(result_type)
        T_result in (LLVM.HalfType(), LLVM.FloatType()) ||
            error("unsupported conversion from Float64 to $T_result")
        narrow, T_result_bits =
            T_result == LLVM.HalfType() ? (:f64_to_f16, LLVM.Int16Type()) :
                                          (:f64_to_f32, LLVM.Int32Type())
        scalarize!(builder, result_type, operands...) do x
            bits = outlined_call!(builder, inst, helper_name(narrow), LLVM.Value[x],
                                  T_result_bits)
            LLVM.bitcast!(builder, bits, T_result)
        end
    elseif inst isa LLVM.CallInst && LLVM.called_operand(inst) isa LLVM.Function &&
           is_binary64_type(result_type)
        callee = LLVM.name(LLVM.called_operand(inst))
        i = findfirst(((prefix, _),) -> startswith(callee, prefix), INTRINSICS)
        i === nothing && return false
        helper = INTRINSICS[i][2]
        scalarize!((args...) -> call(helper, args...), builder, result_type,
                   collect(LLVM.arguments(inst))...)
    else
        return false
    end
    LLVM.replace_uses!(inst, replacement)
    LLVM.erase!(inst)
    true
end

function outline_float64!(mod::LLVM.Module)
    fpclass = tryparse(LLVM.Intrinsic, "llvm.is.fpclass")
    for fun in collect(mod.functions)
        GPUCompiler.expand_vector_reductions!(fun)
        GPUCompiler.scalarize_vector_calls!((call, intrinsic) -> intrinsic == fpclass, fun)
        GPUCompiler.lower_intrinsic_calls!(fun) do builder, call, intrinsic
            intrinsic == fpclass || return nothing
            first(call.arguments).value_type == LLVM.DoubleType() || return nothing
            GPUCompiler.lower_is_fpclass!(builder, call)
        end
    end
    @dispose builder=LLVM.IRBuilder() begin
        worklist = LLVM.Instruction[]
        for fn in LLVM.functions(mod), bb in LLVM.blocks(fn), inst in LLVM.instructions(bb)
            push!(worklist, inst)
        end
        for inst in worklist
            outline_instruction!(builder, inst)
        end
    end
    mod
end

function remap_attribute(remapper, attr::LLVM.Attribute)
    attr isa LLVM.TypeAttribute || return attr
    LLVM.TypeAttribute(attr.kind, remap_type(remapper, attr.value))
end

function copy_global_properties!(new::LLVM.GlobalValue, old::LLVM.GlobalValue)
    new.linkage = old.linkage
    LLVM.copy_attributes!(new, old)
    new
end

function copy_function_properties!(new::LLVM.Function, old::LLVM.Function)
    copy_global_properties!(new, old)
    LLVM.callconv!(new, LLVM.callconv(old))
    isempty(LLVM.gc(old)) || LLVM.gc!(new, LLVM.gc(old))
    for (old_arg, new_arg) in zip(LLVM.parameters(old), LLVM.parameters(new))
        LLVM.name!(new_arg, LLVM.name(old_arg))
    end
    new
end

# `nofpclass` is invalid on arguments and results remapped to integers.
function copy_attributes!(dest, source, remapper, typ=nothing)
    attrs = collect(source)  # source and destination may be the same call-site set
    for attr in collect(dest)
        delete!(dest, attr)
    end
    for attr in attrs
        if typ !== nothing && scalar_type(typ) isa LLVM.IntegerType &&
           attr isa LLVM.EnumAttribute &&
           attr.kind === :nofpclass
            continue
        end
        push!(dest, remap_attribute(remapper, attr))
    end
end

function copy_function_attributes!(new::LLVM.Function, old::LLVM.Function, remapper)
    # `CloneFunctionInto` copies attributes without remapping embedded types.
    copy_attributes!(LLVM.function_attributes(new), LLVM.function_attributes(old), remapper)
    copy_attributes!(LLVM.return_attributes(new), LLVM.return_attributes(old), remapper,
                     LLVM.return_type(LLVM.function_type(new)))
    for (i, arg) in enumerate(LLVM.parameters(new))
        copy_attributes!(new.parameter_attributes[i], old.parameter_attributes[i],
                         remapper, LLVM.value_type(arg))
    end
    new
end

function map_constant(remapper, value_map::Dict{LLVM.Value,LLVM.Value}, value::LLVM.Value)
    haskey(value_map, value) && return value_map[value]
    value isa LLVM.Constant || error("cannot materialize non-constant LLVM value $value")
    typ = remap_type(remapper, LLVM.value_type(value))
    if value isa LLVM.ConstantFP && LLVM.value_type(value) == LLVM.DoubleType()
        return LLVM.const_bitcast(value, LLVM.Int64Type())
    elseif value isa LLVM.BlockAddress
        error("binary64 legalization does not support block addresses")
    elseif value isa LLVM.ConstantAggregateZero
        return LLVM.null(typ)
    elseif value isa LLVM.PointerNull
        return LLVM.PointerNull(typ)
    elseif value isa LLVM.UndefValue
        return LLVM.UndefValue(typ)
    elseif value isa LLVM.PoisonValue
        return LLVM.PoisonValue(typ)
    elseif value isa LLVM.ConstantArray
        # LLVM.jl's array interface flattens nested arrays. Walk operands to preserve
        # subarrays represented by a single `zeroinitializer` or `undef`.
        vals = LLVM.Constant[map_constant(remapper, value_map, x) for x in LLVM.operands(value)]
        return LLVM.ConstantArray(typ.element_type, vals)
    elseif value isa LLVM.ConstantDataArray
        vals = LLVM.Constant[map_constant(remapper, value_map, x) for x in value.elements]
        return LLVM.ConstantArray(typ.element_type, vals)
    elseif value isa Union{LLVM.ConstantVector,LLVM.ConstantDataVector}
        vals = LLVM.Constant[map_constant(remapper, value_map, x) for x in value.elements]
        return LLVM.ConstantVector(vals)
    elseif value isa LLVM.ConstantStruct
        vals = LLVM.Constant[map_constant(remapper, value_map, x) for x in LLVM.operands(value)]
        return LLVM.name(typ) === nothing ? LLVM.ConstantStruct(vals; packed=LLVM.ispacked(typ)) :
                                           LLVM.ConstantStruct(typ, vals)
    elseif value isa LLVM.ConstantExpr
        ops = LLVM.Constant[map_constant(remapper, value_map, x) for x in LLVM.operands(value)]
        opcode = LLVM.opcode(value)
        if opcode == LLVM.Opcode.BitCast
            return LLVM.value_type(first(ops)) == typ ? first(ops) : LLVM.const_bitcast(first(ops), typ)
        elseif opcode == LLVM.Opcode.AddrSpaceCast
            return LLVM.const_addrspacecast(first(ops), typ)
        elseif opcode == LLVM.Opcode.PtrToInt
            return LLVM.const_ptrtoint(first(ops), typ)
        elseif opcode == LLVM.Opcode.IntToPtr
            return LLVM.const_inttoptr(first(ops), typ)
        elseif opcode == LLVM.Opcode.GetElementPtr
            source_type = remap_type(remapper,
                LLVM.LLVMType(LLVM.API.LLVMGetGEPSourceElementType(value)))
            return LLVM.const_gep(source_type, first(ops), ops[2:end])
        end
        # LLVM versions before 19 can emit `icmp` here, e.g. in Base's `sin`.
        typ == LLVM.value_type(value) && ops == collect(LLVM.operands(value)) && return value
        error("unsupported constant expression during binary64 legalization: opcode $opcode")
    elseif remap_type(remapper, LLVM.value_type(value)) != LLVM.value_type(value)
        error("unsupported changed constant $(typeof(value)) during binary64 legalization")
    end
    value
end

function rebuild_module!(mod::LLVM.Module)
    isempty(mod.aliases) ||
        error("binary64 legalization does not yet support LLVM global aliases")
    isempty(mod.ifuncs) ||
        error("binary64 legalization does not yet support LLVM ifuncs")
    remapper = Float64TypeRemapper()
    value_map = Dict{LLVM.Value,LLVM.Value}()

    # Recreating intrinsic declarations is unsafe with typed pointers. Keep unchanged
    # declarations and discard unused `double` intrinsics. Any remaining use means we
    # missed an operation during outlining.
    for fn in collect(LLVM.functions(mod))
        if LLVM.isdeclaration(fn) && startswith(LLVM.name(fn), "llvm.") &&
           contains_double(LLVM.function_type(fn))
            isempty(LLVM.uses(fn)) || error("unsupported binary64 intrinsic: $(LLVM.name(fn))")
            LLVM.erase!(fn)
        end
    end
    old_functions = LLVM.Function[]
    for fn in LLVM.functions(mod)
        if LLVM.isdeclaration(fn) && !contains_double(LLVM.function_type(fn)) &&
           !any(contains_double, attribute_types(fn))
            value_map[fn] = fn
        else
            push!(old_functions, fn)
        end
    end
    old_globals = LLVM.GlobalVariable[]
    kept_globals = LLVM.GlobalVariable[]
    for gv in LLVM.globals(mod)
        if contains_double(LLVM.global_value_type(gv))
            push!(old_globals, gv)
        else
            value_map[gv] = gv
            push!(kept_globals, gv)
        end
    end

    for old in old_functions
        LLVM.name!(old, LLVM.name(old) * ".softfloat64.old")
    end
    for old in old_globals
        LLVM.name!(old, LLVM.name(old) * ".softfloat64.old")
    end

    for old in old_globals
        final_name = replace(LLVM.name(old), r"\.softfloat64\.old$" => "")
        typ = remap_type(remapper, LLVM.global_value_type(old))
        new = LLVM.GlobalVariable(mod, typ, final_name, LLVM.addrspace(LLVM.value_type(old)))
        copy_global_properties!(new, old)
        new.constant = old.constant
        value_map[old] = new
    end
    for old in old_functions
        final_name = replace(LLVM.name(old), r"\.softfloat64\.old$" => "")
        new = LLVM.Function(mod, final_name, remap_type(remapper, LLVM.function_type(old)))
        copy_function_properties!(new, old)
        value_map[old] = new
        for (old_arg, new_arg) in zip(LLVM.parameters(old), LLVM.parameters(new))
            value_map[old_arg] = new_arg
        end
    end

    materializer(value) = map_constant(remapper, value_map, value)
    for old in old_functions
        LLVM.isdeclaration(old) && continue
        LLVM.clone_into!(value_map[old], old; value_map,
            changes=LLVM.CloneFunctionChangeType.GlobalChanges,
            type_mapper=t -> remap_type(remapper, t), materializer)
    end
    for old in old_functions
        copy_function_attributes!(value_map[old], old, remapper)
        for bb in LLVM.blocks(value_map[old]), inst in LLVM.instructions(bb)
            inst isa LLVM.CallBase || continue
            attrs = LLVM.function_attributes(inst)
            copy_attributes!(attrs, attrs, remapper)
            attrs = LLVM.return_attributes(inst)
            copy_attributes!(attrs, attrs, remapper, LLVM.value_type(inst))
            for (i, arg) in enumerate(LLVM.arguments(inst))
                attrs = inst.argument_attributes[i]
                copy_attributes!(attrs, attrs, remapper, LLVM.value_type(arg))
            end
        end
    end
    for old in old_globals
        init = LLVM.initializer(old)
        init === nothing || LLVM.initializer!(value_map[old], materializer(init))
    end
    # An unchanged global can still point to a function or global we replaced.
    for gv in kept_globals
        init = LLVM.initializer(gv)
        init === nothing && continue
        new_init = materializer(init)
        new_init == init || LLVM.initializer!(gv, new_init)
    end

    # Update kernel annotations and other named metadata before erasing the old values.
    for old in old_functions
        LLVM.replace_metadata_uses!(old, value_map[old])
    end
    for old in old_globals
        LLVM.replace_metadata_uses!(old, value_map[old])
    end

    # Break cycles between old definitions before erasing any of them.
    for old in old_functions
        LLVM.isdeclaration(old) || empty!(old)
    end
    for old in old_globals
        LLVM.initializer!(old, nothing)
    end
    foreach(LLVM.erase!, old_functions)
    foreach(LLVM.erase!, old_globals)
    return
end

# With opaque pointers, operand types alone can hide a `double` in an allocation,
# a GEP source type or a call signature.
function embedded_type(inst::LLVM.Instruction)
    if inst isa LLVM.AllocaInst
        inst.allocated_type
    elseif inst isa LLVM.GetElementPtrInst
        inst.source_element_type
    elseif inst isa LLVM.CallBase
        LLVM.called_type(inst)
    else
        nothing
    end
end

typed_attributes(attrs) = [LLVM.value(attr) for attr in collect(attrs) if attr isa LLVM.TypeAttribute]

function attribute_types(value::Union{LLVM.Function,LLVM.CallBase})
    types = LLVM.LLVMType[]
    append!(types, typed_attributes(LLVM.function_attributes(value)))
    append!(types, typed_attributes(LLVM.return_attributes(value)))
    if value isa LLVM.Function
        for i in eachindex(LLVM.parameters(value))
            append!(types, typed_attributes(value.parameter_attributes[i]))
        end
    else
        for i in eachindex(LLVM.arguments(value))
            append!(types, typed_attributes(value.argument_attributes[i]))
        end
    end
    types
end

# Defer formatting the location of each type until we need a diagnostic.
function foreach_type(f, mod::LLVM.Module)
    for gv in LLVM.globals(mod)
        f(LLVM.global_value_type(gv), () -> "global $(LLVM.name(gv))")
    end
    for fn in LLVM.functions(mod)
        f(LLVM.function_type(fn), () -> "function $(LLVM.name(fn))")
        for typ in attribute_types(fn)
            f(typ, () -> "attribute of function $(LLVM.name(fn))")
        end
        for bb in LLVM.blocks(fn), inst in LLVM.instructions(bb)
            describe() = "instruction in $(LLVM.name(fn)): $inst"
            f(LLVM.value_type(inst), describe)
            typ = embedded_type(inst)
            typ === nothing || f(typ, describe)
            for op in LLVM.operands(inst)
                f(LLVM.value_type(op), describe)
            end
            inst isa LLVM.CallBase || continue
            for typ in attribute_types(inst)
                f(typ, describe)
            end
        end
    end
end

function uses_float64(mod::LLVM.Module)
    found = Ref(false)
    foreach_type(mod) do typ, _
        found[] |= contains_double(typ)
    end
    found[]
end

# Collect all remaining uses of binary64 for a single diagnostic.
function validate_module(mod::LLVM.Module)
    problems = String[]
    foreach_type(mod) do typ, describe
        contains_double(typ) && push!(problems, describe() * " retains double")
    end
    for fn in LLVM.functions(mod)
        if LLVM.isdeclaration(fn) && startswith(LLVM.name(fn), "llvm.") &&
           occursin(".f64", LLVM.name(fn)) && !isempty(LLVM.uses(fn))
            push!(problems, "f64 intrinsic survived: $(LLVM.name(fn))")
        end
    end
    problems
end

# Changing one side of a call from `double` to `i64` can change its calling convention.
function check_float64_calls(mod::LLVM.Module, imports)
    for fn in LLVM.functions(mod), bb in LLVM.blocks(fn), inst in LLVM.instructions(bb)
        inst isa LLVM.CallBase || continue
        callee = LLVM.called_operand(inst)
        # An opaque pointer can hide a `double` in a `byval` or `sret` attribute.
        # The declaration may carry the attribute even if the call omits it. The type of
        # the function doesn't include variadic arguments, e.g. a value to `printf`.
        (contains_double(LLVM.called_type(inst)) ||
         any(arg -> contains_double(LLVM.value_type(arg)), LLVM.arguments(inst)) ||
         any(contains_double, attribute_types(inst)) ||
         (callee isa LLVM.Function && any(contains_double, attribute_types(callee)))) || continue
        # We can rewrite both sides only for known definitions and Julia imports.
        if callee isa LLVM.Function
            !LLVM.isdeclaration(callee) && continue
            name = LLVM.name(callee)
            any(m -> m.llvm_name == name, METHODS) && continue
            name in imports && continue
        end
        error("unsupported binary64 call during software legalization: $inst")
    end
end

# The rebuild preserves names but replaces function objects. Look them up again by name.
function legalize_module!(mod::LLVM.Module; imports=Set{String}())
    uses_float64(mod) || return
    outline_float64!(mod)
    check_float64_calls(mod, imports)
    rebuild_module!(mod)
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
    legalize_module!(mod; imports)
end
