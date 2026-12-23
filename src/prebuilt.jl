# ahead-of-time compilation of the kernels of `juliac --trim` programs

"""
    prebuilt_kernel(ft::Type, tt::Type, opts::Type)

Return the image of a kernel that was compiled ahead of time, or `nothing`. Back-ends call
this before compiling a kernel with function type `ft` and (converted) argument types `tt`.
The types have to be inferrable.

This only returns an image in programs built by `juliac --trim`, where GPUCompiler compiles
the kernels that are looked up like this using [`prebuilt_image`](@ref).
"""
@noinline function prebuilt_kernel(::Type{F}, ::Type{TT}, ::Type{O}) where {F,TT,O}
    Base.donotdelete(F, TT, O)
    return nothing
end

"""
    prebuilt_image(opts::Type, ft::Type, tt::Type)

Compile a kernel for [`prebuilt_kernel`](@ref), and return its image as plain data, without
pointers or other references to the session. Back-ends implement this for their own type
`opts`, which has to encode all options that affect the code.

This is called in a separate process that has loaded the program's packages, but not its
script. Methods that the script or another package's collection hook changes aren't seen.
"""
function prebuilt_image end

@public prebuilt_kernel, prebuilt_image

const prebuilt_fallback = only(methods(prebuilt_kernel))

struct KernelRequest
    ft::Type
    tt::Type
    opts::Type
end

Base.show(io::IO, (; ft, tt, opts)::KernelRequest) =
    print(io, "kernel `$ft` for arguments `$tt` with options `$opts`")

# Called by JuliaC with the code of the program. Returns whether to collect the code again,
# which is needed after adding images, as those may reveal additional launches.
function __collect_hook__(code)
    requests, unresolved = find_launches(code.codeinfos)
    problems = String[]
    images = compile_kernels(collect(keys(requests)))
    for ((request, site), image) in zip(requests, images)
        if image isa Some
            (; ft, tt, opts) = request
            @eval prebuilt_kernel(::Type{$ft}, ::Type{$tt}, ::Type{$opts}) =
                $(QuoteNode(something(image)))
        else
            push!(problems, "$request, launched from $site:\n$image")
        end
    end

    # types may only become known once other kernels have an image
    if isempty(requests) || !isempty(problems)
        for site in unresolved
            push!(problems, "a kernel whose types aren't inferrable, launched from $site")
        end
    end

    isempty(problems) ||
        error("could not compile the kernels of this program:\n\n" * join(problems, "\n\n"))
    return !isempty(requests)
end

# find calls to `prebuilt_kernel` that don't have an image yet, and where they are
function find_launches(codeinfos::Vector{Any})
    requests = Dict{KernelRequest,String}()
    unresolved = Set{String}()
    for i in 1:length(codeinfos)-1
        # every code instance is followed by its source
        ci, src = codeinfos[i], codeinfos[i+1]
        ci isa CodeInstance && src isa CodeInfo || continue
        for (pc, stmt) in enumerate(src.code)
            if Meta.isexpr(stmt, :invoke)
                callee = stmt.args[1]
                mi = callee isa CodeInstance ? CC.get_ci_mi(callee) : callee
                mi isa MethodInstance && mi.def === prebuilt_fallback || continue
                request = kernel_request(mi)
            elseif Meta.isexpr(stmt, :call) &&
                   stmt.args[1] in (GlobalRef(@__MODULE__, :prebuilt_kernel), prebuilt_kernel)
                request = nothing
            else
                continue
            end
            site = launch_site(CC.get_ci_mi(ci), src, pc)
            if request === nothing
                push!(unresolved, site)
            else
                get!(requests, request, site)
            end
        end
    end
    return requests, unresolved
end

function kernel_request(mi::MethodInstance)
    sig = mi.specTypes
    sig isa DataType && all(Base.isType, sig.parameters[2:end]) || return nothing
    ft, tt, opts = map(type_parameter, sig.parameters[2:end])
    ft isa Type && tt isa Type && opts isa Type && tt <: Tuple || return nothing
    Base.isdispatchtuple(signature_type_by_tt(ft, tt)) || return nothing
    return KernelRequest(ft, tt, opts)
end

# `Type{T}` isn't a `DataType` on Julia 1.14
type_parameter(@nospecialize(T)) =
    @static isdefined(Base, :type_parameter) ? Base.type_parameter(T) : T.parameters[1]

function launch_site(mi::MethodInstance, src::CodeInfo, pc::Int)
    frames = Base.IRShow.buildLineInfoNode(src.debuginfo, mi, pc)
    return "`$mi`" * join("\n  at $(frame.file):$(frame.line)" for frame in reverse(frames))
end

# Compile kernels in another process, as code can't be generated during the build. Returns
# `Some(image)` or an error message for each kernel.
function compile_kernels(requests::Vector{KernelRequest})
    results = Vector{Any}(map(unsupported, requests))
    todo = findall(isnothing, results)
    isempty(todo) && return results

    packages = filter!(pkg -> pkg.uuid !== nothing,
                       map(Base.PkgId, Base.loaded_modules_array()))
    program = """
        GPUCompiler = Base.require($(repr(Base.PkgId(@__MODULE__))))
        GPUCompiler.prebuilt_worker(ARGS...)
        """
    mktempdir() do dir
        input, output = joinpath(dir, "input"), joinpath(dir, "output")
        open(input, "w") do io
            serialize(io, packages)
            serialize(io, requests[todo])
        end

        # the build uses the CPU target of the program, which packages aren't precompiled for
        cmd = `$(Base.julia_cmd()) -C native --startup-file=no
               --project=$(Base.active_project()) -e $program $input $output`
        pathsep = Sys.iswindows() ? ';' : ':'
        cmd = addenv(cmd, "JULIA_LOAD_PATH" => join(LOAD_PATH, pathsep),
                          "JULIA_DEPOT_PATH" => join(DEPOT_PATH, pathsep))
        success(pipeline(cmd; stdout=stderr, stderr)) ||
            error("the process that compiles kernels failed; see its output above")
        results[todo] = open(deserialize, output)
    end
    return results
end

# why the other process can't compile a kernel, or `nothing`
function unsupported(request::KernelRequest)
    (; ft, tt, opts) = request
    if !applicable(prebuilt_image, opts, ft, tt)
        return "no back-end supports these options"
    elseif !all(from_packages, (ft, tt, opts))
        return "kernels and their argument types have to be defined in a package"
    end
    return nothing
end

function from_packages(@nospecialize(T))
    T isa Union && return from_packages(T.a) && from_packages(T.b)
    T isa UnionAll && return from_packages(Base.unwrap_unionall(T))
    Base.isType(T) && return from_packages(type_parameter(T))
    T isa DataType || return true
    Base.moduleroot(parentmodule(T)) === Main && return false
    return all(p -> from_packages(p isa Union{Type,TypeVar} ? p : typeof(p)), T.parameters)
end

function prebuilt_worker(input, output)
    requests = open(input) do io
        foreach(Base.require, deserialize(io))
        deserialize(io)
    end
    results = map(requests) do (; ft, tt, opts)
        try
            image = Base.invokelatest(prebuilt_image, opts, ft, tt)
            image === nothing ? "the back-end returned no image" : Some(image)
        catch err
            sprint(showerror, err)
        end
    end
    open(io -> serialize(io, results), output, "w")
    return
end

# Serialization is only needed during the build, so don't make it a dependency
serialization() =
    Base.require(Base.PkgId(Base.UUID("9e88b42a-f829-5b0c-bbe9-9e923198166b"), "Serialization"))
serialize(io::IO, x) = Base.invokelatest(serialization().serialize, io, x)
deserialize(io::IO) = Base.invokelatest(serialization().deserialize, io)
