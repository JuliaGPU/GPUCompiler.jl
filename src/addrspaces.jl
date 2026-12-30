# lowering of Julia's address spaces
#
# Julia gives pointers to the objects it manages (references, e.g. to an aggregate passed to
# a function that isn't inlined) address spaces of their own: tracked, derived, callee-rooted
# and loaded. Once garbage-collection lowering doesn't need them anymore, Julia's
# `RemoveJuliaAddrspacesPass` moves those pointers to address space 0, which is generic
# memory on most targets. Where it isn't, as on SPIR-V, `remap_julia_addrspaces!` moves them
# to another address space (see `julia_reference_addrspace`).

const julia_reference_addrspaces = 10:13

# the type `T` with pointers in Julia's address spaces in address space `as` (opaque
# pointers only)
function remap_julia_addrspaces(@nospecialize(T::LLVMType), as::Int)
    if T isa LLVM.PointerType
        return LLVM.addrspace(T) in julia_reference_addrspaces ? LLVM.PointerType(as) : T
    elseif T isa LLVM.FunctionType
        return LLVM.FunctionType(remap_julia_addrspaces(LLVM.return_type(T), as),
                                 LLVMType[remap_julia_addrspaces(P, as)
                                          for P in LLVM.parameters(T)];
                                 vararg=LLVM.isvararg(T))
    elseif T isa LLVM.StructType
        if something(LLVM.name(T), "") != ""
            # Julia's aggregates are literal structs. remapping a named one would mean
            # renaming it, so leave it alone if it doesn't need to change.
            LLVM.isopaque(T) && return T
            any(E -> remap_julia_addrspaces(E, as) != E, LLVM.elements(T)) &&
                error("Cannot change the address space of pointers in $T")
            return T
        end
        return LLVM.StructType(LLVMType[remap_julia_addrspaces(E, as)
                                        for E in LLVM.elements(T)];
                               packed=LLVM.ispacked(T))
    elseif T isa LLVM.ArrayType
        return LLVM.ArrayType(remap_julia_addrspaces(T.element_type, as),
                              LLVM.array_length(T))
    elseif T isa LLVM.VectorType
        return LLVM.VectorType(remap_julia_addrspaces(T.element_type, as),
                               LLVM.vector_length(T))
    else
        return T
    end
end

# set the attributes in `dest` to those in `src`, mapping the types that attributes like
# `byval` hold with `map_type`
function copy_mapped_attributes!(dest, src, map_type)
    for attr in collect(dest)
        attr isa StringAttribute ? delete!(dest, LLVM.kind(attr)) : delete!(dest, attr)
    end
    for attr in collect(src)
        if attr isa TypeAttribute
            attr = TypeAttribute(Symbol(LLVM.kind(attr)), map_type(LLVM.value(attr)))
        end
        push!(dest, attr)
    end
end

# whether the types that the attributes of `f` hold change with `map_type`
function changes_attributes(f::LLVM.Function, map_type)
    sets = [LLVM.return_attributes(f); collect(f.parameter_attributes)]
    return any(sets) do attrs
        any(attr -> attr isa TypeAttribute && map_type(LLVM.value(attr)) != LLVM.value(attr),
            collect(attrs))
    end
end

# an `addrspacecast` between two of Julia's address spaces becomes a no-op, which LLVM
# can't create. map the operand, and use it if it's in the address space of the result.
struct AddrspaceCastMaterializer{F}
    vmap::LLVM.ValueMap
    map_type::F
end
function (self::AddrspaceCastMaterializer)(val)
    (val isa LLVM.ConstantExpr && LLVM.opcode(val) == LLVM.API.LLVMAddrSpaceCast) ||
        return nothing
    src = LLVM.map_value(LLVM.operands(val)[1], self.vmap; type_mapper=self.map_type,
                         materializer=self)
    src === nothing && return nothing
    LLVM.value_type(src) == self.map_type(LLVM.value_type(val)) || return nothing
    return src
end

"""
    remap_julia_addrspaces!(mod::LLVM.Module, as::Integer)

Move the pointers in Julia's address spaces in `mod` to address space `as`, like Julia's
`RemoveJuliaAddrspacesPass` does to address space 0 (of which this is a port). `byval`
parameters, the callee's copy of an argument, stay in the alloca address space and are cast
to `as` on entry. Requires opaque pointers.
"""
function remap_julia_addrspaces!(mod::LLVM.Module, as::Integer)
    supports_typed_pointers(context()) &&
        error("Remapping Julia's address spaces requires opaque pointers")
    map_type = Base.Fix2(remap_julia_addrspaces, Int(as))

    # memory can't be put in the address space of a pointer
    for gv in Iterators.flatten((mod.globals, mod.aliases))
        LLVM.addrspace(LLVM.value_type(gv)) in julia_reference_addrspaces &&
            error("Cannot remap $(LLVM.name(gv)), which is in one of Julia's address spaces")
    end

    @dispose vmap=LLVM.ValueMap() begin
        remap_julia_addrspaces!(mod, vmap, Int(as), map_type)
    end
end

function remap_julia_addrspaces!(mod::LLVM.Module, vmap::LLVM.ValueMap, as::Int, map_type)
    changes(T) = map_type(T) != T
    alloca_as = LLVM.alloca_addrspace(LLVM.datalayout(mod))

    materializer = AddrspaceCastMaterializer(vmap, map_type)
    map_constant(c) = LLVM.map_value(c, vmap; type_mapper=map_type, materializer)

    # global variables whose contents change. LLVM doesn't change the type of a global, so
    # replace them (their own type, a pointer, doesn't change).
    for gv in collect(mod.globals)
        T = LLVM.global_value_type(gv)
        init = LLVM.initializer(gv)
        new_init = init === nothing ? nothing : map_constant(init)
        changes(T) || new_init != init || continue
        new_gv = GlobalVariable(mod, map_type(T), "", LLVM.addrspace(LLVM.value_type(gv)))
        copy_attributes!(new_gv, gv)
        LLVM.linkage!(new_gv, LLVM.linkage(gv))
        LLVM.constant!(new_gv, LLVM.constant(gv))
        LLVM.comdat(gv) === nothing || LLVM.comdat!(new_gv, LLVM.comdat(gv))
        for (kind, md) in LLVM.metadata(gv)
            LLVM.metadata(new_gv)[kind] = md
        end
        LLVM.initializer!(new_gv, new_init)
        replace_uses!(gv, new_gv)
        take_name!(new_gv, gv)
        erase!(gv)
    end
    for ga in mod.aliases
        changes(LLVM.global_value_type(ga)) &&
            error("Cannot remap the alias $(LLVM.name(ga))")
        aliasee = LLVM.aliasee(ga)
        aliasee === nothing || (ga.aliasee = map_constant(aliasee))
    end

    # functions whose signature changes, and all definitions (as their body may: a type in
    # Julia's address spaces can also hide in, e.g., the type of a call's attribute)
    replaced = Tuple{LLVM.Function,LLVM.Function,Vector{Bool}}[]
    for f in collect(mod.functions)
        ft = f.function_type
        new_ft = map_type(ft)
        isdeclaration(f) && new_ft == ft && !changes_attributes(f, map_type) && continue

        byval = Bool[!isdeclaration(f) && haskey(f.parameter_attributes[i], :byval) &&
                     LLVM.parameters(new_ft)[i] != LLVM.parameters(ft)[i]
                     for i in 1:length(LLVM.parameters(ft))]
        if any(byval)
            # a caller would pass a pointer in the other address space. that's fine for
            # kernels, which aren't called from device code.
            isempty(LLVM.uses(f)) ||
                error("Cannot remap $(LLVM.name(f)), which takes a `byval` argument in one of Julia's address spaces, as it is used")
            new_ft = LLVM.FunctionType(LLVM.return_type(new_ft),
                                       LLVMType[byval[i] ? LLVM.PointerType(alloca_as) : T
                                                for (i, T) in enumerate(LLVM.parameters(new_ft))];
                                       vararg=LLVM.isvararg(new_ft))
        end
        new_f = LLVM.Function(mod, "", new_ft)
        new_f.linkage = f.linkage
        LLVM.comdat(f) === nothing || LLVM.comdat!(new_f, LLVM.comdat(f))
        for (i, (arg, new_arg)) in enumerate(zip(f.parameters, new_f.parameters))
            new_arg.name = LLVM.name(arg)
            byval[i] || (vmap[arg] = new_arg)
        end
        if any(byval)
            @dispose builder=IRBuilder() begin
                position!(builder, LLVM.at_end(BasicBlock(new_f, "conversion")))
                for (i, arg) in enumerate(f.parameters)
                    byval[i] || continue
                    vmap[arg] = addrspacecast!(builder, new_f.parameters[i],
                                               LLVM.PointerType(as))
                end
            end
        end
        vmap[f] = new_f
        push!(replaced, (f, new_f, byval))
    end

    # LLVM's workaround for cloning debug info within a module: keep the compile units
    if haskey(LLVM.metadata(mod), "llvm.dbg.cu")
        for cu in LLVM.operands(LLVM.metadata(mod)["llvm.dbg.cu"])
            LLVM.metadata(vmap)[cu] = cu
        end
    end

    for (f, new_f, byval) in replaced
        if isdeclaration(f)
            copy_attributes!(new_f, f)
        else
            clone_into!(new_f, f; value_map=vmap,
                        changes=LLVM.CloneFunctionChangeType.GlobalChanges,
                        type_mapper=map_type, materializer)

            # the entry casts of `byval` arguments go into the cloned entry block, which
            # keeps its allocas static
            if any(byval)
                conversion, entry = collect(new_f.blocks)[1:2]
                @dispose builder=IRBuilder() begin
                    position!(builder, LLVM.before(first(entry.instructions)))
                    for (i, arg) in enumerate(f.parameters)
                        byval[i] || continue
                        cast = vmap[arg]
                        new_cast = addrspacecast!(builder, LLVM.operands(cast)[1],
                                                  LLVM.value_type(cast))
                        replace_uses!(cast, new_cast)
                        vmap[arg] = new_cast
                        erase!(cast)
                    end
                end
                erase!(conversion)
            end

            # remove the casts that became no-ops
            for bb in new_f.blocks, inst in collect(bb.instructions)
                inst isa LLVM.AddrSpaceCastInst || continue
                src = LLVM.operands(inst)[1]
                LLVM.value_type(src) == LLVM.value_type(inst) || continue
                replace_uses!(inst, src)
                erase!(inst)
            end
        end

        # `CloneFunctionInto` copies the attributes as they are, and only those of
        # arguments that map to arguments
        copy_mapped_attributes!(LLVM.return_attributes(new_f), LLVM.return_attributes(f),
                                map_type)
        for i in 1:length(f.parameters)
            copy_mapped_attributes!(new_f.parameter_attributes[i], f.parameter_attributes[i],
                                    map_type)
        end
    end

    for (f, new_f, _) in replaced
        replace_metadata_uses!(f, new_f)
        # e.g. in `llvm.used` (with opaque pointers, the types match)
        isempty(LLVM.uses(f)) || replace_uses!(f, new_f)
        take_name!(new_f, f)
        erase!(f)
    end

    # intrinsics are named after their signature
    for f in collect(mod.functions)
        remangled = LLVM.remangle_intrinsic(f)
        remangled === nothing && continue
        replace_uses!(f, remangled)
        erase!(f)
    end

    return !isempty(replaced)
end

# InferAddressSpaces only needs to know the address space that is generic
struct FlatAddrspaceTTI <: LLVM.AbstractTargetTransformInfo
    as::Int
end
LLVM.flat_address_space(tti::FlatAddrspaceTTI) = UInt(tti.as)

# rewrite accesses through pointers in address space `as`, the generic one, to the address
# space the pointer is known to point to
function infer_address_spaces!(mod::LLVM.Module, as::Integer)
    @dispose pb=PassBuilder() begin
        LLVM.target_transform_info!(pb, FlatAddrspaceTTI(as))
        add!(pb, FunctionPassManager()) do fpm
            add!(fpm, InferAddressSpacesPass())
        end
        run!(pb, mod)
    end
end

# the pass that lowers Julia's address spaces to `julia_reference_addrspace(job)`
struct LowerJuliaAddrspaces
    job::CompilerJob
end
function (self::LowerJuliaAddrspaces)(mod::LLVM.Module)
    as = Dynamic.julia_reference_addrspace(self.job)
    remap_julia_addrspaces!(mod, as)
    infer_address_spaces!(mod, as)
    return true
end
GPULowerJuliaAddrspacesPass(job) =
    ModulePass("GPULowerJuliaAddrspaces", LowerJuliaAddrspaces(job))
