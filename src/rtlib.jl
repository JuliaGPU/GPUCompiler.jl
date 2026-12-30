# compiler support for working with run-time libraries

#
# GPU run-time library
#


## higher-level functionality to work with runtime functions

# the Julia argument types of a runtime method for a specific job, resolving
# target-dependent placeholders (see `Runtime.StringPointer`)
function runtime_types(@nospecialize(job::CompilerJob), rt::DeviceLibraryMethod)
    Runtime.resolve_types(rt.types, Dynamic.runtime_cstring_type(job))
end

function runtime_function_type(@nospecialize(job::CompilerJob),
                               rt::DeviceLibraryMethod)
    Runtime.llvm_function_type(rt, runtime_types(job, rt))
end

# `job` is required for runtime methods with target-dependent argument types
function LLVM.call!(builder, rt::DeviceLibraryMethod, args=LLVM.Value[];
                    job::Union{Nothing,CompilerJob}=nothing)
    if job === nothing && Runtime.StringPointer in rt.types
        error("A compiler job is required to call runtime method '$(rt.name)'")
    end

    bb = builder.insert_block
    f = bb.parent
    mod = f.parent

    # get or create a function prototype
    f = get!(mod.functions, rt.llvm_name) do
        local ft = if job === nothing
            convert(LLVM.FunctionType, rt)
        else
            runtime_function_type(job, rt)
        end
        LLVM.Function(mod, rt.llvm_name, ft)
    end::LLVM.Function
    ft = f.function_type
    if !isdeclaration(f) && !(rt.name in (:gc_pool_alloc, :report_exception, :exception_site))
        # NOTE: GC lowering calls gc_pool_alloc, which was linked before optimization
        #       (see `late_runtime_functions`).
        # XXX: report_exception and exception_site can also be used after the runtime is
        #      linked during CUDA/Enzyme nested compilation
        error("Calling an intrinsic function that clashes with an existing definition: ",
               string(ft), " ", rt.name)
    end

    # runtime functions are written in Julia, while we're calling from LLVM,
    # this often results in argument type mismatches. try to fix some here.
    args = collect(LLVM.Value, args)::Vector{LLVM.Value}
    if length(args) != length(ft.parameters)
        error("Incorrect number of arguments for runtime function: ",
              "passing ", length(args), " argument(s) to '", string(ft), " ", rt.name, "'")
    end
    for (i,arg) in enumerate(args)
        if arg.value_type != ft.parameters[i]
            args[i] = if (arg.value_type isa LLVM.PointerType) &&
               (ft.parameters[i] isa LLVM.IntegerType)
                # pointers are passed as integers on Julia 1.11 and earlier
                ptrtoint!(builder, args[i], ft.parameters[i])
            elseif arg.value_type isa LLVM.PointerType &&
                   ft.parameters[i] isa LLVM.PointerType &&
                   arg.value_type.addrspace != ft.parameters[i].addrspace
                # arguments may come from globals in other address spaces than the
                # one the runtime function expects (see `runtime_cstring_type`).
                addrspacecast!(builder, args[i], ft.parameters[i])
            else
                error("Don't know how to convert ", arg, " argument to ", ft.parameters[i])
            end
        end
    end

    call = call!(builder, ft, f, args)
    # LLVM may have changed the calling convention of a definition already in the module.
    call.callconv = f.callconv
    return call
end


## runtime libraries

# Keep the link order independent of dictionary iteration order.
runtime_methods() = sort!(collect(values(Runtime.methods)); by = method -> method.name)

# GPUCompiler implements these in terms of the back-end's runtime, e.g. `gc_pool_alloc`
# calls `malloc`.
core_runtime_library() =
    JuliaLibrary(:GPUCompiler, [method for method in runtime_methods()
                                if !(method.def isa Symbol)])

# Kernels with different names, entry ABIs or optimization levels can share the same
# unoptimized library function. Late imports cache the optimized version separately.
function runtime_config(@nospecialize(job::CompilerJob))
    CompilerConfig(job.config; kernel=false, entry_abi=:specfunc, opt_level=0,
                   toplevel=false, only_entry=false, strip=false, name=nothing,
                   kernel_param_budget=nothing)
end

# Reactant.jl links the entire runtime itself. Assemble it from the same cached functions
# that `link_device_libraries!` imports on demand.
@locked function load_runtime(@nospecialize(job::CompilerJob))
    mod = LLVM.Module("GPUCompiler run-time library")
    relocs = Relocations()
    for lib in (core_runtime_library(), runtime_library(Dynamic.runtime_module(job))),
        method in lib.methods
        bitcode, f_relocs = library_function(job, method; legalized=false)
        link_relocatable!(mod, relocs, parse(LLVM.Module, MemoryBuffer(bitcode)), f_relocs)
    end
    return mod, relocs
end
