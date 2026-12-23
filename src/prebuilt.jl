# kernels compiled ahead of time, for programs that `juliac --trim` builds without a compiler
#
# A back-end looks up every kernel that it launches with `prebuilt_kernel`, which returns
# `nothing` in a session. While JuliaC builds a trimmed program, it calls `__collect_hook__`
# with the code that it collected for the program, which then:
#
# 1. finds the calls of `prebuilt_kernel` in that code (`find_launches`);
# 2. compiles their kernels with the back-end's `prebuilt_image` (`compile_kernels`). The
#    build itself can't generate code, so that happens in a worker: a process that loads
#    the program's packages;
# 3. defines a method of `prebuilt_kernel` for each kernel, which returns its image, and
#    has JuliaC collect the code again: with an image, a launch continues differently, and
#    may launch more kernels;
# 4. checks that the methods that each kernel calls are the same in the build as they were
#    in the worker (`changed_method!`): the worker runs neither the program's script nor
#    the hooks of other packages. Every round checks all kernels, as methods can change
#    later.
#
# The problems of all kernels are collected, and fail the build with one error.

## interface

"""
    prebuilt_kernel(ft::Type, tt::Type, opts::Type)

Return the image of the kernel with function type `ft` and argument types `tt` (after the
back-end converted the arguments), compiled ahead of time with the back-end options `opts`,
or `nothing`. Back-ends call it where they look up a kernel to launch, with arguments known
when the caller is inferred, and compile as usual if it returns `nothing`.

It always returns `nothing`, except in programs that `juliac --trim` builds: GPUCompiler
finds these calls in the program's code, compiles the kernels with
[`prebuilt_image`](@ref), and adds methods that return their images (only GPUCompiler adds
methods to this function). The normal path then is dead code, and the compiler isn't part
of the program.
"""
@noinline function prebuilt_kernel(::Type{F}, ::Type{TT}, ::Type{O}) where {F,TT,O}
    Base.donotdelete(F, TT, O)  # keep this call, so that the build finds it
    return nothing
end

"""
    prebuilt_image(opts::Type, ft::Type, tt::Type)

Compile the kernel that `prebuilt_kernel(ft, tt, opts)` looks up, like the back-end's normal
path does, and return its image: plain data that doesn't refer to the session, like a
`String` with the code and the name of the entry point. Back-ends define it for their own
type of `opts`, which encodes every option that changes the code. It runs while building
the program, possibly without a device, in a process that loads the packages that the
program loaded, but not code from its script (in `Main`).

GPUCompiler has to be told which job compiles the kernel, to know which methods it calls.
[`compile`](@ref) does that; a back-end that returns an image from a cache of its own has
to report the job with [`run_compile_hook`](@ref), like when it looks up any kernel. The
build fails if those methods change once the kernel is compiled, looked up through the
method tables of a job like that one. Only methods are compared: a constant or global of a
package that the program's script redefines isn't noticed. The packages must be unmodified
from the start of the build: a package method that is evaluated again at the same place
before the kernels are compiled isn't noticed.
"""
function prebuilt_image end

@public prebuilt_kernel, prebuilt_image

# the method that is called for kernels without an image
const prebuilt_fallback = only(methods(prebuilt_kernel))


## types

# A kernel that the program launches: the arguments of a call of `prebuilt_kernel`.
struct KernelRequest
    ft::Type
    tt::Type
    opts::Type
end

function Base.show(io::IO, request::KernelRequest)
    ft = request.ft
    name = if Base.issingletontype(ft) && ft.instance isa Function
        "$(parentmodule(ft)).$(nameof(ft.instance))"
    else
        string(ft)
    end
    print(io, "kernel `", name, "` for arguments `", request.tt, "` with options `",
          request.opts, "`")
end

# A method, as something that can be compared between processes. Its signature is printed
# (with all names qualified), since Serialization doesn't preserve some signatures.
struct MethodID
    mod::Module
    file::Symbol
    line::Int32
    sig::String
end
MethodID(m::Method) =
    MethodID(m.module, m.file, m.line, sprint(show, m.sig; context=:module => nothing))

# The methods that match the signature of a call in a kernel's code, for a compiler with
# `config`. The worker records them as `MethodID`s. Once the build has found the same
# methods, it replaces the lookup by one with its own `Method`s (see `changed_method!`).
struct MethodLookup{M}
    config::CompilerConfig
    sig::Any
    methods::Vector{M}
end

# What the worker returns for a kernel: its image and what its code depends on, or why it
# couldn't be compiled.
struct CompiledKernel
    image::Any
    lookups::Vector{MethodLookup{MethodID}}
end
struct CompileFailure
    message::String
end

# A kernel that was compiled for the program: where it is launched, the method that returns
# its image, and what its code depends on. The lookups come from the worker, and change to
# ones with this process's methods when they are first checked.
struct PrebuiltKernel
    site::String
    method::Method
    lookups::Vector{MethodLookup}
end

const prebuilt_kernels = Dict{KernelRequest,PrebuiltKernel}()


## the build

# Called by JuliaC (on Julia 1.14+, when trimming) with the code it collected for the
# program. Returns whether the code has to be collected again.
function __collect_hook__(code)
    problems = String[]
    report(request, site, problem) =
        push!(problems, "$request$site\n    " * replace(problem, "\n" => "\n    "))

    # an image from anywhere else wouldn't be checked
    ours = Set{Method}(kernel.method for kernel in values(prebuilt_kernels))
    for m in methods(prebuilt_kernel)
        if m !== prebuilt_fallback && m ∉ ours
            push!(problems,
                  "`$m` is a method of `prebuilt_kernel`, which only GPUCompiler adds")
        end
    end

    # 1. the launches of kernels that have no image yet
    requests, unresolved = find_launches(code.codeinfos)
    compilable = KernelRequest[]
    for (request, site) in requests
        problem = unsupported(request)
        if problem === nothing
            push!(compilable, request)
        else
            report(request, site, problem)
        end
    end

    # 2. and 3. their images
    results = compile_kernels(compilable)
    for (request, result) in zip(compilable, results)
        site = requests[request]
        if result isa CompiledKernel
            method = define_prebuilt_kernel(request, result.image)
            prebuilt_kernels[request] = PrebuiltKernel(site, method, result.lookups)
        else
            report(request, site, result.message)
        end
    end

    # 4. the methods of all kernels so far
    for (request, kernel) in prebuilt_kernels
        change = changed_method!(request, kernel)
        if change !== nothing
            report(request, kernel.site, change * "\nKernels can only call methods from " *
                   "packages, which must not change once the kernels are compiled.")
        end
    end

    # The types of a launch can be unknown only because they depend on a kernel that has no
    # image yet. So these launches only count once there is nothing left to compile, or when
    # the build fails anyway.
    if isempty(requests) || !isempty(problems)
        for site in unresolved
            push!(problems, "a kernel launch with types that are only known when the " *
                  "program runs$site\n    Launch kernels with arguments whose types are " *
                  "known where they are launched, not from untyped containers, fields or " *
                  "globals.")
        end
    end

    isempty(problems) ||
        error("GPUCompiler could not compile the kernels of this program:\n" *
              join("  - " .* problems, "\n"))
    return !isempty(compilable)
end

# why a kernel can't be compiled while building the program, or `nothing`
function unsupported(request::KernelRequest)
    (; ft, tt, opts) = request
    if !applicable(prebuilt_image, opts, ft, tt)
        return "no back-end compiles kernels with these options; is it loaded?"
    elseif !(from_packages(ft) && from_packages(tt) && from_packages(opts))
        return "a kernel or argument type is defined in the program's script, not in a package"
    end
    return nothing
end

# whether the worker knows a type: it has the program's packages, but not its script
function from_packages(@nospecialize(T))
    T isa Union && return from_packages(T.a) && from_packages(T.b)
    T isa UnionAll && return from_packages(Base.unwrap_unionall(T))
    Base.isType(T) && return from_packages(type_parameter(T))
    T isa DataType || return true
    Base.moduleroot(parentmodule(T)) === Main && return false
    return all(p -> from_packages(p isa Union{Type,TypeVar} ? p : typeof(p)), T.parameters)
end

# the `T` of a `Type{T}`, which isn't a `DataType` on Julia 1.14
type_parameter(@nospecialize(T)) =
    @static isdefined(Base, :type_parameter) ? Base.type_parameter(T) : T.parameters[1]

# make `prebuilt_kernel` return an image, and return the method that does so
function define_prebuilt_kernel(request::KernelRequest, image)
    (; ft, tt, opts) = request
    @eval prebuilt_kernel(::Type{$ft}, ::Type{$tt}, ::Type{$opts}) = $(QuoteNode(image))
    return which(prebuilt_kernel, Tuple{Type{ft},Type{tt},Type{opts}})
end


## finding launches

# a statement of the collected code: the code instance, its optimized code, and the index
const Statement = Tuple{CodeInstance,CodeInfo,Int}

# The launches in the collected code, which is a list of `CodeInstance`s that are each
# followed by their optimized code: the kernels that have no image yet, and the launches
# whose kernel isn't known. Both come with where they are, as text for the error.
function find_launches(codeinfos::Vector{Any})
    requests = Dict{KernelRequest,Statement}()
    unresolved = Statement[]
    callers = IdDict{MethodInstance,Statement}()  # the first call of each that is found
    for i in 1:length(codeinfos)-1
        ci, src = codeinfos[i], codeinfos[i+1]
        ci isa CodeInstance && src isa CodeInfo || continue
        for (pc, stmt) in enumerate(src.code)
            if Meta.isexpr(stmt, :invoke)
                callee = stmt.args[1]
                mi = callee isa CodeInstance ? CC.get_ci_mi(callee) : callee
                mi isa MethodInstance || continue
                mi === CC.get_ci_mi(ci) || get!(callers, mi, (ci, src, pc))
                mi.def === prebuilt_fallback || continue
                request = requested_kernel(mi)
                if request === nothing
                    push!(unresolved, (ci, src, pc))
                elseif !haskey(prebuilt_kernels, request)
                    get!(requests, request, (ci, src, pc))
                end
            elseif Meta.isexpr(stmt, :call) &&  # with dynamic dispatch
                   stmt.args[1] in (GlobalRef(@__MODULE__, :prebuilt_kernel), prebuilt_kernel)
                push!(unresolved, (ci, src, pc))
            end
        end
    end
    site(statement) = launch_site(callers, statement)
    return Dict{KernelRequest,String}(request => site(at) for (request, at) in requests),
           unique!(map(site, unresolved))
end

# the kernel that a specialization of `prebuilt_kernel` looks up, or `nothing` if its types
# aren't known well enough to compile it
function requested_kernel(mi::MethodInstance)
    sig = mi.specTypes
    sig isa DataType && all(Base.isType, sig.parameters[2:end]) || return nothing
    ft, tt, opts = map(type_parameter, sig.parameters[2:end])
    ft isa Type && tt isa Type && opts isa Type && tt <: Tuple || return nothing
    Base.isdispatchtuple(signature_type_by_tt(ft, tt)) || return nothing
    return KernelRequest(ft, tt, opts)
end

# Where a statement of the collected code is: its line and those of the calls that it was
# inlined into, then the same for a call of the function that it is in, and for a call of
# that one's function. That names the program's function when the launch is in a function
# of a back-end that isn't inlined.
function launch_site(callers, statement::Statement)
    lines = String[]
    functions = MethodInstance[]
    while length(functions) < 3
        ci, src, pc = statement
        mi = CC.get_ci_mi(ci)
        mi in functions && break  # recursion
        push!(functions, mi)
        frames = Base.IRShow.buildLineInfoNode(src.debuginfo, mi, pc)
        isempty(frames) && push!(lines, "`$mi`")
        for frame in Iterators.reverse(frames)
            def = frame.method isa MethodInstance ? frame.method.def : frame.method
            name = def isa Method ? def.name : def
            push!(lines, "`$name` at $(frame.file):$(frame.line)")
        end
        haskey(callers, mi) || break
        statement = callers[mi]
    end
    return join("\n      $(i == 1 ? "launched" : "called") from $line"
                for (i, line) in enumerate(lines))
end


## the worker

# Serialization is only needed by builds, so it is only loaded there. That is possible in a
# hook, as it has no `__init__` that would become part of the program.
serialization() =
    Base.require(Base.PkgId(Base.UUID("9e88b42a-f829-5b0c-bbe9-9e923198166b"), "Serialization"))
serialize(io::IO, x) = Base.invokelatest(serialization().serialize, io, x)
deserialize(io::IO) = Base.invokelatest(serialization().deserialize, io)

# Compile kernels in a new process: the build can't, as the LLVM back-ends are JLLs, which a
# hook can't load (they have an `__init__`). The process is given the load path, depot and
# project of the build (with its preferences), and loads the packages that the build loaded,
# so that it has the same methods.
#
# Returns a `CompiledKernel` or `CompileFailure` for each request, in their order. If the
# process fails while it compiles a kernel, that is the failure of that kernel, and there
# are no results for the ones after it.
function compile_kernels(requests::Vector{KernelRequest})
    results = Union{CompiledKernel,CompileFailure}[]
    isempty(requests) && return results
    packages = filter!(pkg -> pkg.uuid !== nothing,
                       map(Base.PkgId, Base.loaded_modules_array()))
    program = """
        GPUCompiler = Base.require($(repr(Base.PkgId(@__MODULE__))))
        GPUCompiler.prebuilt_worker(ARGS...)
        """
    mktempdir() do dir
        input, output = joinpath(dir, "requests"), joinpath(dir, "results")
        open(input, "w") do io
            serialize(io, packages)
            serialize(io, requests)
        end

        # `-C native`: the build runs with the program's CPU target, but the packages are
        # compiled for this machine
        cmd = `$(Base.julia_cmd()) -C native --startup-file=no
               --project=$(Base.active_project()) -e $program $input $output`
        pathsep = Sys.iswindows() ? ';' : ':'
        cmd = addenv(cmd, "JULIA_LOAD_PATH" => join(LOAD_PATH, pathsep),
                          "JULIA_DEPOT_PATH" => join(DEPOT_PATH, pathsep))
        succeeded = success(pipeline(cmd; stdout=stderr, stderr))

        for i in eachindex(requests)
            file = joinpath(output, string(i))
            isfile(file) || break
            push!(results, open(deserialize, file))
        end
        if !succeeded
            failed = "GPUCompiler: the process that compiles the program's kernels failed"
            isdir(output) || error("$failed before it compiled any; see its output above")
            length(results) == length(requests) &&
                error("$failed after it compiled them; see its output above")
            push!(results, CompileFailure("the process that compiles kernels failed while " *
                                          "it compiled this kernel; see its output above"))
        end
        return results
    end
end

# What the process that `compile_kernels` starts does. It makes the directory `output` when
# it starts on the kernels, and a file there for each result when it has it: `1`, `2`, and
# so on. A file gets its name once it is written, so a result is there as a whole or not at
# all, and the build knows how far a process got that failed.
function prebuilt_worker(input, output)
    requests = open(input) do io
        foreach(Base.require, deserialize(io))  # extensions load with their triggers
        deserialize(io)
    end
    mkdir(output)
    for (i, request) in enumerate(requests)
        result = Base.invokelatest(compile_kernel, request)  # in the world of the packages
        unfinished = joinpath(output, "unfinished")
        open(io -> serialize(io, result), unfinished, "w")
        mv(unfinished, joinpath(output, string(i)))
    end
    return
end

# compile a kernel like when it is launched, and find out what its code depends on
function compile_kernel(request::KernelRequest)
    (; ft, tt, opts) = request
    try
        jobs = CompilerJob[]
        image = with_compile_hook(job -> job isa CompilerJob && push!(jobs, job)) do
            prebuilt_image(opts, ft, tt)
        end
        image === nothing && error("the back-end returned no image")
        sig = signature_type_by_tt(ft, tt)
        any(job -> job.source.specTypes == sig, jobs) ||
            error("the back-end didn't compile the kernel with GPUCompiler")
        return CompiledKernel(image, mapreduce(method_lookups, vcat, unique!(jobs)))
    catch err
        return CompileFailure("compilation failed:\n" * sprint(showerror, err))
    end
end


## the methods that a kernel was compiled with

# An image is only right if the calls in the kernel's code dispatch to the same methods in
# the program as in the worker that compiled it. So the worker records which methods its
# compiler found for each call, and the build looks them up again.

function matching_methods(@nospecialize(job::CompilerJob), @nospecialize(sig))
    result = CC.findall(sig, method_table_view(job))
    result === nothing && return Method[]
    return Method[match.method for match in result.matches]
end

# what the code of a job depends on, in the worker
function method_lookups(@nospecialize(job::CompilerJob))
    return map(call_signatures(job)) do (caller, sig)
        MethodLookup(caller.config, sig, map(MethodID, matching_methods(caller, sig)))
    end
end

# The signatures of the calls that the code of a job depends on, each with the job whose
# compiler resolved it. Julia keeps them as the edges of the code, also for calls that were
# inlined or folded. A kernel that is launched from the device is compiled by a job of its
# own, and isn't an edge (see `deferred_codegen_request`).
function call_signatures(@nospecialize(root::CompilerJob))
    calls = Pair{CompilerJob,Any}[]
    seen = Base.IdSet{CodeInstance}()
    todo = Tuple{CompilerJob,CodeInstance}[(root, compiled_code(root))]
    while !isempty(todo)
        job, ci = pop!(todo)
        ci in seen && continue
        push!(seen, ci)

        mi = CC.get_ci_mi(ci)
        push!(calls, job => mi.specTypes)
        for edge in ci.edges
            if edge isa CodeInstance
                push!(todo, (job, edge))
            elseif edge isa MethodInstance
                # the compiler had no code for this callee when it compiled the caller,
                # which hasn't been seen to happen. If there still is none, what the
                # callee calls isn't known, and the kernel fails.
                push!(calls, job => edge.specTypes)
                push!(todo, (job, compiled_code(CompilerJob(job; source=edge))))
            elseif edge isa Type
                push!(calls, job => edge)
            end
        end

        if mi.def === deferred_codegen_request_method
            _, ft, tt = Base.unwrap_unionall(mi.specTypes).parameters
            child = deferred_job((ft.parameters[1], tt.parameters[1]), job)
            child = nest_deferred_job(child, job)
            push!(todo, (child, compiled_code(child)))
        end
    end
    return unique!(calls)
end

function compiled_code(@nospecialize(job::CompilerJob))
    ci = job_code_instance(job)
    ci === nothing && error("the code that was compiled for `$(job.source)` wasn't found")
    return ci
end

# Whether the calls in a kernel's code dispatch to other methods than those it was compiled
# with: returns what changed, or `nothing`. The methods are first compared with what the
# worker found, and then replaced by the ones of this process, so that from then on a method
# that is evaluated again at the same place is noticed too.
function changed_method!(request::KernelRequest, kernel::PrebuiltKernel)
    world = Base.get_world_counter()
    jobs = Dict{CompilerConfig,CompilerJob}()
    for (i, lookup) in enumerate(kernel.lookups)
        (; config, sig) = lookup
        # a job like the one that compiled the kernel, as back-ends define their method
        # tables for jobs
        job = get!(jobs, config) do
            source = methodinstance(request.ft, request.tt, method_table_view(config, world))
            CompilerJob(source, config, world)
        end
        now = matching_methods(job, sig)
        added = findfirst(m -> method_key(lookup, m) ∉ lookup.methods, now)
        added === nothing || return "was compiled without `$(now[added])`"
        length(now) == length(lookup.methods) ||
            return "was compiled with methods for `$sig` that the program doesn't have"
        kernel.lookups[i] = MethodLookup(config, sig, now)
    end
    return nothing
end

# a method of this process, as what a lookup holds
method_key(::MethodLookup{MethodID}, m::Method) = MethodID(m)
method_key(::MethodLookup{Method}, m::Method) = m
