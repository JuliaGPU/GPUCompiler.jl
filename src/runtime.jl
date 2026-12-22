# GPU runtime library
#
# This module defines method instances that will be compiled into a target-specific image
# and will be available to the GPU compiler to call after Julia has generated code.
#
# Most functions implement, or are used to support Julia runtime functions that are expected
# by the Julia compiler to be available at run time, e.g., to dynamically allocate memory,
# box values, etc.

module Runtime

using ..GPUCompiler
using LLVM, LLVM.IR, LLVM.Build
using LLVM.Interop

# imported explicitly, so that the binding exists before the generated functions below
# first use it. Julia 1.13 reports edges to a binding that a downstream package's
# precompilation created as invalidations (JuliaLang/julia#59135).
import Base: |


## representation of a library function

# Sentinel for NUL-terminated string arguments whose pointer type depends on the target.
struct StringPointer end

"""
    DeviceLibraryMethod(f, return_type, argument_types; llvm_name, always_inline=false,
                        llvm_return_type=nothing, llvm_types=nothing)

Describe one method of a [`JuliaLibrary`](@ref GPUCompiler.JuliaLibrary). GPUCompiler
specializes `f` on the Julia types in `argument_types` and exports it as `llvm_name`.

    DeviceLibraryMethod(exp, Float16, (Float16,); llvm_name="my_exp_f16")

GPUCompiler checks the compiled signature against the LLVM types it derives from
`return_type` and `argument_types`. To specify those types explicitly, pass zero-argument
functions as `llvm_return_type` and `llvm_types`. They must return an LLVM type and a
vector of LLVM types, respectively, in the current context.

Set `always_inline=true` to mark the imported definition `alwaysinline` in LLVM.
"""
struct DeviceLibraryMethod
    # A symbol names a runtime function supplied by the back-end.
    def::Union{Function,Symbol}

    return_type::Type
    types::Tuple
    name::Symbol

    # LLVM types belong to a context, so store their constructors.
    llvm_return_type::Union{Nothing, Function}
    llvm_types::Union{Nothing, Function}
    llvm_name::String

    always_inline::Bool
end

DeviceLibraryMethod(f::Function, return_type::Type, types::Tuple; llvm_name::String,
                    name::Symbol=nameof(f), always_inline::Bool=false,
                    llvm_return_type=nothing, llvm_types=nothing) =
    DeviceLibraryMethod(f, return_type, types, name, llvm_return_type, llvm_types,
                        llvm_name, always_inline)

# Bind a runtime signature to its back-end implementation.
DeviceLibraryMethod(method::DeviceLibraryMethod, f::Function) =
    DeviceLibraryMethod(f, method.return_type, method.types, method.name,
                        method.llvm_return_type, method.llvm_types, method.llvm_name,
                        method.always_inline)

resolve_types(types::Tuple, string_type::Type) =
    map(typ -> typ === StringPointer ? string_type : typ, types)

function llvm_function_type(rt::DeviceLibraryMethod, types::Tuple)
    types = if rt.llvm_types === nothing
        LLVMType[convert(LLVMType, typ; allow_boxed=true) for typ in types]
    else
        rt.llvm_types()
    end

    return_type = if rt.llvm_return_type === nothing
        convert(LLVMType, rt.return_type; allow_boxed=true)
    else
        rt.llvm_return_type()
    end

    LLVM.FunctionType(return_type, types)
end

Base.convert(::Type{LLVM.FunctionType}, rt::DeviceLibraryMethod) =
    llvm_function_type(rt, resolve_types(rt.types, Ptr{Cchar}))

const methods = Dict{Symbol,DeviceLibraryMethod}()
function get(name::Symbol)
    methods[name]
end

# Register a Julia function `def` as a runtime library function identified by `name`. The
# function will be compiled upon first use for argument types `types` and should return
# `return_type`. Use `Runtime.get(name)` to get a reference to this method instance.
#
# The corresponding LLVM types `llvm_types` and `llvm_return_type` will be deduced from
# their Julia counterparts. To influence that conversion, pass a callable object instead;
# this object will be evaluated at run-time and the returned value will be used instead.
#
# When generating multiple runtime functions from a single definition, make sure to specify
# different values for `name`. The LLVM function name will be deduced from that name, but
# you can always specify `llvm_name` to influence that. Never use an LLVM name that starts
# with `julia_` or the function might clash with other compiled functions.
function compile(def, return_type, types, llvm_return_type=nothing, llvm_types=nothing;
                 name=isa(def,Symbol) ? def : nameof(def), llvm_name="gpu_$name")
    meth = DeviceLibraryMethod(def, return_type, types, name,
                               llvm_return_type, llvm_types, llvm_name, false)
    if haskey(methods, name)
        error("Runtime function $name has already been registered!")
    end
    methods[name] = meth

    # Symbolic `def` means the runtime symbol is provided by the back-end. Emit
    # an `llvmcall` whose IR declares `gpu_<name>` as a *weak* definition with
    # a CPU-safe no-op body, and calls it. The weak body satisfies the JIT's
    # symbol resolution on CPU (so AOT pipelines — juliac, sysimage
    # `compile=all`, PrecompileTools — don't fail trying to link an undefined
    # `gpu_<name>`). The GPU runtime library, when linked in, provides the
    # real strong definition; LLVM's linker semantics replace the weak with
    # the strong.
    if def isa Symbol
        args = [gensym() for typ in types]
        # The stub only satisfies host-side symbol resolution.
        stub_types = resolve_types(types, Ptr{Cchar})
        stub = build_runtime_stub(llvm_name, return_type, stub_types, args)
        @eval @inline $def($(args...)) = $stub
    end

    return
end

# Build an `llvmcall` expression for a back-end-provided runtime symbol:
#
#   define weak <rt> @gpu_<name>(<args>) { ret <fake> }
#   define <rt> @entry(<args>) { %r = call <rt> @gpu_<name>(<args>); ret <rt> %r }
#
# Returns the `Base.llvmcall(...)`-shaped quote produced by `LLVM.Interop.generate_llvmcall`,
# suitable for splicing as the stub's body.
function build_runtime_stub(llvm_name::String, @nospecialize(return_type::Type),
                            @nospecialize(types::Tuple), args::Vector)
    generate_llvmcall(return_type, Tuple{types...}, args...) do builder, params...
        entry = current_function(builder)
        ft = entry.function_type

        # weak definition of `gpu_<name>` that returns a harmless placeholder on CPU
        extern = LLVM.Function(current_module(builder), llvm_name, ft)
        extern.linkage = LLVM.Linkage.WeakAny
        @dispose extern_builder=IRBuilder() begin
            position!(extern_builder, LLVM.at_end(BasicBlock(extern, "entry")))
            emit_fake_return!(extern_builder, ft.return_type)
        end

        # entry: call the weak symbol, return its result
        result = call!(builder, ft, extern, collect(Value, params))
        ft.return_type isa LLVM.VoidType ? nothing : result
    end
end

# Emit a placeholder return of the given LLVM type — a sentinel value that
# never escapes (the stub is never meant to actually run on CPU; this only
# satisfies materialization).
function emit_fake_return!(builder::IRBuilder, rt::LLVMType)
    if rt isa LLVM.VoidType
        ret!(builder)
    elseif rt isa LLVM.PointerType
        # Use Int64(1), not 0, so `Ptr(Int64(...))` doesn't get lowered to C_NULL.
        i64 = LLVM.IntType(64)
        ret!(builder, const_inttoptr(ConstantInt(i64, 1), rt))
    elseif rt isa LLVM.IntegerType
        ret!(builder, ConstantInt(rt, 0))
    elseif rt isa LLVM.FloatType || rt isa LLVM.DoubleType
        ret!(builder, ConstantFP(rt, 0.0))
    else
        error("Unsupported runtime stub return type: $rt")
    end
end


## exception handling

# expected functions for exception signalling
compile(:signal_exception, Nothing, ())

# expected functions for simple exception handling
compile(:report_exception, Nothing, (StringPointer,))
compile(:report_oom, Nothing, (Csize_t,))

# expected functions for verbose exception handling
compile(:report_exception_frame, Nothing, (Cint, StringPointer, StringPointer, Cint))
compile(:report_exception_name, Nothing, (StringPointer,))

# replaces the functions above, except `report_oom`, for back-ends that opt into
# `uses_exception_sites`
compile(:exception_site, Nothing, (Int32,))

# NOTE: no throw functions are provided here, but replaced by an LLVM pass instead
#       in order to provide some debug information without stack unwinding.


## GC

# FIXME: get rid of this and allow boxed types
T_prjlvalue() = convert(LLVMType, Any; allow_boxed=true)

function gc_pool_alloc(sz::Csize_t)
    ptr = malloc(sz)
    if ptr == C_NULL
        report_oom(sz)
        throw(OutOfMemoryError())
    end
    return unsafe_pointer_to_objref(ptr)
end

compile(gc_pool_alloc, Any, (Csize_t,), T_prjlvalue)

# expected functions for GC support
compile(:malloc, Ptr{Nothing}, (Csize_t,))


## boxing and unboxing

const tag_type = UInt
const tag_size = sizeof(tag_type)

const gc_bits = 0x3 # FIXME

# the type tag of a boxed `T`, as Julia writes it: types in `jl_small_typeof` are tagged with
# a small constant, fixed for a given build of Julia, and other types with the address of
# their type object, which is only known at run time. returns an expression for the latter.
function type_tag(@nospecialize(T::Type))
    obj = Ref{Any}(zero(T))
    tag = GC.@preserve obj begin
        ptr = unsafe_load(convert(Ptr{Ptr{tag_type}}, pointer_from_objref(obj)))
        unsafe_load(ptr - tag_size) & ~tag_type(15)
    end
    if tag >= tag_type(64 << 4)     # jl_max_tags << 4
        return :(reinterpret(tag_type, pointer_from_objref($T)))
    else
        return tag
    end
end

# we use `jl_value_ptr`, a Julia pseudo-intrinsic that can be used to box and unbox values

@inline @generated function box(val, ::Val{type_name}) where type_name
    sz = sizeof(val)
    allocsz = sz + tag_size

    tag = type_tag(val)

    quote
        ptr = malloc($(Csize_t(allocsz)))

        if ptr == C_NULL
            report_oom($(Csize_t(allocsz)))
            throw(OutOfMemoryError())
        end

        # store the type tag
        ptr = convert(Ptr{tag_type}, ptr)
        Core.Intrinsics.pointerset(ptr, $tag | $gc_bits, #=index=# 1, #=align=# $tag_size)

        # store the value
        ptr = convert(Ptr{$val}, ptr+tag_size)
        Core.Intrinsics.pointerset(ptr, val, #=index=# 1, #=align=# $sz)

        unsafe_pointer_to_objref(ptr)
    end
end

@inline function unbox(obj, ::Type{T}) where T
    ptr = ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), obj)

    # load the value
    ptr = convert(Ptr{T}, ptr)
    Core.Intrinsics.pointerref(ptr, #=index=# 1, #=align=# sizeof(T))
end

# generate functions functions that exist in the Julia runtime (see julia/src/datatype.c)
for (T, t) in [Int8   => :int8,  Int16  => :int16,  Int32  => :int32,  Int64  => :int64,
               UInt8  => :uint8, UInt16 => :uint16, UInt32 => :uint32, UInt64 => :uint64,
               Bool => :bool, Float32 => :float32, Float64 => :float64]
    box_fn   = Symbol("box_$t")
    unbox_fn = Symbol("unbox_$t")
    @eval begin
        $box_fn(val)   = box($T(val), Val($(QuoteNode(t))))
        $unbox_fn(obj) = unbox(obj, $T)

        compile($box_fn, Any, ($T,), T_prjlvalue; llvm_name=$"ijl_$box_fn")
        compile($unbox_fn, $T, (Any,); llvm_name=$"ijl_$unbox_fn")
    end
end


end
