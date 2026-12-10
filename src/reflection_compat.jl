# The content of this file should be upstreamed to Julia proper

using InteractiveUtils: highlighting
using Base: hasgenerator

# like `Base.code_lowered`, but for a specific method instance
function code_lowered_by_mi(mi::MethodInstance; world::UInt=Base.get_world_counter(),
                            generated::Bool=true, debuginfo::Symbol=:default)
    ccall(:jl_is_in_pure_context, Bool, ()) &&
        error("code reflection cannot be used from generated functions")
    debuginfo = Base.IRShow.debuginfo(debuginfo)
    if debuginfo !== :source && debuginfo !== :none
        throw(ArgumentError("'debuginfo' must be either :source or :none"))
    end
    if generated && hasgenerator(mi)
        if Base.may_invoke_generator(mi)
            code = @static if VERSION >= v"1.12.0-DEV.435"
                ccall(:jl_code_for_staged, Ref{CodeInfo}, (Any, UInt, Ptr{Cvoid}),
                      mi, world, C_NULL)
            else
                ccall(:jl_code_for_staged, Any, (Any, UInt), mi, world)::CodeInfo
            end
            return Any[code]
        else
            error("Could not expand generator for `@generated` method ", mi, ". ",
                  "This can happen if the provided argument types (", mi.specTypes, ") are ",
                  "not leaf types, but the `generated` argument is `true`.")
        end
    end
    code = Base.uncompressed_ir(mi.def::Method)
    debuginfo === :none && Base.remove_linenums!(code)
    return Any[code]
end

# like `Base.code_typed_by_type`, but for a specific method instance. The interpreter
# determines the world; `world` is only accepted to say the same.
function code_typed_by_mi(mi::MethodInstance; interp::CC.AbstractInterpreter,
                          world::UInt=get_inference_world(interp),
                          optimize::Bool=true, debuginfo::Symbol=:default)
    world == get_inference_world(interp) ||
        throw(ArgumentError("cannot reflect in world $world on code that is compiled in world $(get_inference_world(interp))"))
    ccall(:jl_is_in_pure_context, Bool, ()) &&
        error("code reflection cannot be used from generated functions")
    debuginfo = Base.IRShow.debuginfo(debuginfo)
    if debuginfo !== :source && debuginfo !== :none
        throw(ArgumentError("'debuginfo' must be either :source or :none"))
    end
    ret = @static if hasmethod(CC.typeinf_code, Tuple{CC.AbstractInterpreter,MethodInstance,Bool})
        CC.typeinf_code(interp, mi, optimize)
    else
        CC.typeinf_code(interp, mi.def::Method, mi.specTypes, mi.sparam_vals, optimize)
    end
    # 1.10/1.11 return the code and its return type, later versions only the code
    code, rt = ret isa Tuple ? ret : (ret, ret === nothing ? Any : ret.rettype)
    code === nothing && return Any[mi.def => Any]
    debuginfo === :none && Base.remove_linenums!(code)
    return Any[code => rt]
end

function code_warntype_by_mi(io::IO, mi::MethodInstance;
                             debuginfo::Symbol=:default, optimize::Bool=false, kwargs...)
    for (src, rettype) in code_typed_by_mi(mi; optimize, kwargs...)
        if src isa Core.CodeInfo
            code_warntype(io, src, rettype; debuginfo)
        else
            println(io, src)
            println(io, "  failed to infer")
        end
    end
    nothing
end

"""
    code_warntype(io::IO, src::Core.CodeInfo, rettype; debuginfo=:default)

Print already-inferred code with type-instability highlighting. Back-ends can use
this method to display a particular specialization without running inference again.
"""
function code_warntype(io::IO, src::Core.CodeInfo, @nospecialize(rettype);
                       debuginfo::Symbol=:default)
    debuginfo = Base.IRShow.debuginfo(debuginfo)
    lineprinter = Base.IRShow.__debuginfo[debuginfo]
    lambda_io::IOContext = io
    p = src.parent
    nargs::Int = 0
    if p isa Core.MethodInstance
        println(io, p)
        print(io, "  from ")
        println(io, p.def)
        p.def isa Method && (nargs = p.def.nargs)
        if !isempty(p.sparam_vals)
            println(io, "Static Parameters")
            sig = p.def.sig
            warn_color = Base.warn_color() # more mild user notification
            for i = 1:length(p.sparam_vals)
                sig = sig::UnionAll
                name = sig.var.name
                val = p.sparam_vals[i]
                print_highlighted(io::IO, v::String, color::Symbol) =
                    if highlighting[:warntype]
                        Base.printstyled(io, v; color)
                    else
                        Base.print(io, v)
                    end
                if val isa TypeVar
                    if val.lb === Union{}
                        print(io, "  ", name, " <: ")
                        print_highlighted(io, "$(val.ub)", warn_color)
                    elseif val.ub === Any
                        print(io, "  ", sig.var.name, " >: ")
                        print_highlighted(io, "$(val.lb)", warn_color)
                    else
                        print(io, "  ")
                        print_highlighted(io, "$(val.lb)", warn_color)
                        print(io, " <: ", sig.var.name, " <: ")
                        print_highlighted(io, "$(val.ub)", warn_color)
                    end
                elseif val isa typeof(Vararg)
                    print(io, "  ", name, "::")
                    print_highlighted(io, "Int", warn_color)
                else
                    print(io, "  ", sig.var.name, " = ")
                    print_highlighted(io, "$(val)", :cyan) # show the "good" type
                end
                println(io)
                sig = sig.body
            end
        end
    end
    if src.slotnames !== nothing
        slotnames = Base.sourceinfo_slotnames(src)
        lambda_io = IOContext(lambda_io, :SOURCE_SLOTNAMES => slotnames)
        slottypes = src.slottypes
        nargs > 0 && println(io, "Arguments")
        for i = 1:length(slotnames)
            if i == nargs + 1
                println(io, "Locals")
            end
            print(io, "  ", slotnames[i])
            if isa(slottypes, Vector{Any})
                InteractiveUtils.warntype_type_printer(io; type=slottypes[i], used=true)
            end
            println(io)
        end
    end
    print(io, "Body")
    InteractiveUtils.warntype_type_printer(io; type=rettype, used=true)
    println(io)

    irshow_config = Base.IRShow.IRShowConfig(lineprinter(src), InteractiveUtils.warntype_type_printer)
    Base.IRShow.show_ir(lambda_io, src, irshow_config)
    println(io)
    nothing
end
