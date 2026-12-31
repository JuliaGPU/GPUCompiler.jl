# calls to functions defined outside of Julia, in libraries of device code that back-ends
# link into the code they generate

"""
    external_call(lib, ::Val{name}, rettype, argtypes, args...)

Call the function `name` from the library of device code `lib`, with `llvmcall`'s calling
convention: `rettype` and the tuple type `argtypes` are the return and argument types of the
function, as with `ccall`. The arguments are converted with `cconvert` and `unsafe_convert`.
Only for device code: on the host, the function is undefined.

`lib` is the instance of a singleton type, which identifies the library: back-ends find the
libraries a module calls into with [`external_libraries`](@ref), after generating its IR,
and link the code each provides. Because the library is part of the specialization of this
call, that also works when the code calling it was inferred in another session, e.g. when
it comes from a package image, without registering the library first.
"""
@inline external_call(lib, name::Val, ::Type{R}, ::Type{A}, args::Vararg{Any,N}) where {R,A,N} =
    # (identified by its specialization, the request must stay a call until `irgen`, also
    # when this is inlined)
    Base.@noinline external_call_request(lib, name, R, A, args...)

# (`external_libraries` rejects a library that isn't a singleton when compiling)
@generated function external_call_request(lib, ::Val{name}, ::Type{rettype},
                                          ::Type{argtypes}, args...) where {name,rettype,argtypes}
    name isa Symbol ||
        return :(throw(ArgumentError($("the name of a function must be a Symbol, not $(repr(name))"))))
    types = argtypes.parameters
    length(types) == length(args) ||
        return :(throw(ArgumentError($("$name takes $(length(types)) arguments, but $(length(args)) were given"))))
    quote
        $(Expr(:meta, :noinline))
        ccall($("extern $name"), llvmcall, $rettype, ($(types...),),
              $((:(args[$i]) for i in 1:length(args))...))
    end
end
const external_call_request_method = only(methods(external_call_request))

# the library and function an external call is specialized for, or `nothing`
function external_call_target(mi::Core.MethodInstance)
    mi.def === external_call_request_method || return nothing
    _, lib, name = Base.unwrap_unionall(mi.specTypes).parameters
    Base.issingletontype(lib) ||
        error("A library of device code must be the instance of a singleton type, not a $lib")
    return lib.instance, String(name.parameters[1]::Symbol)
end

# names that the compiler gives a meaning to
is_reserved_name(name) = startswith(name, "llvm.") || startswith(name, "julia.") ||
                         name == "deferred_codegen"

function lower_external_calls!(mod::LLVM.Module, compiled)
    for (mi, entry) in compiled
        target = external_call_target(mi)
        target === nothing && continue
        # (before the compiler interprets calls to these functions)
        _, name = target
        is_reserved_name(name) &&
            error("The name $name of a function from a library of device code is reserved by the compiler")
        for f in emitted_definitions(mod, entry)
            # when the module already declares the function with another type, Julia 1.14+
            # replaces the call with an error at run time, instead of calling the existing
            # declaration with the wrong type (which `check_external_functions` rejects)
            for bb in f.blocks, inst in bb.instructions
                inst isa LLVM.CallInst && is_unknown_intrinsic_error(inst) &&
                    signature_mismatch(mod, name)
            end
            inline_request!(f)
        end
        # the library's code can contain barriers and other convergent operations
        push!(mod.functions[name].function_attributes, EnumAttribute("convergent"))
    end
    return
end

function signature_mismatch(mod, name, types...)
    f = get(mod.functions, name, nothing)
    types = f === nothing ? types : (LLVM.function_type(f), types...)
    error("The device function $name from a library of device code is called with different signatures" *
          (isempty(types) ? "" : ": " * join(types, " and ")))
end

# the functions that external calls in `compiled` call
external_functions(compiled) =
    Set{String}(last(target) for target in (external_call_target(mi) for mi in keys(compiled))
                if target !== nothing)

# before optimization can inline them, check that the functions that external calls call
# are only declared, e.g. not defined by libraries like libdevice, and called with the same
# signature everywhere
function check_external_functions(mod::LLVM.Module, compiled)
    for name in external_functions(compiled)
        f = get(mod.functions, name, nothing)
        f === nothing && continue
        isdeclaration(f) ||
            error("The device function $name, which is called from a library of device code, is also defined by the code it is linked with")
        for use in LLVM.uses(f)
            call = LLVM.user(use)
            call isa LLVM.CallBase && call.called_operand == f || continue
            call.called_type == LLVM.function_type(f) ||
                signature_mismatch(mod, name, call.called_type)
        end
    end
end

"""
    external_libraries(mod::LLVM.Module, compiled) -> Dict{String,Any}

The libraries of device code that provide the functions that external calls (see
[`external_call`](@ref)) in `mod` call, by function name. `compiled` is the dictionary of
the same name in the metadata that `compile` and `emit_llvm` return with `mod`. Only the
functions that are still called are included, e.g. after optimization.

Throws an error if two libraries provide one of the functions.
"""
function external_libraries(mod::LLVM.Module, compiled)
    libs = Dict{String,Any}()
    for mi in keys(compiled)
        target = external_call_target(mi)
        target === nothing && continue
        lib, name = target
        f = get(mod.functions, name, nothing)
        (f !== nothing && isdeclaration(f) && !isempty(LLVM.uses(f))) || continue
        other = get!(libs, name, lib)
        other === lib ||
            error("The device function $name is called from both library $other and $lib")
    end
    return libs
end
