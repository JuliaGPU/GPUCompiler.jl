# Kernels compiled ahead of time, while `juliac --trim` builds a program that has no compiler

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

The build fails if the methods that a kernel calls change once it is compiled, looked up
through the method tables of a job like the one that compiled it. The packages must be
unmodified from the start of the build: a package method that is evaluated again at the same
place before the kernels are compiled isn't noticed.
"""
function prebuilt_image end

@public prebuilt_kernel, prebuilt_image

const prebuilt_method = only(methods(prebuilt_kernel))

# the kernels of this build => (launch site, calls), and how many times JuliaC called the hook
const prebuilt_kernels = Dict{Any,Any}()
const prebuilt_rounds = Ref(0)

# Called by JuliaC (on Julia 1.14+, when trimming) after collecting the program's code: adds
# methods with the images of the kernels it launches, and asks JuliaC to collect again.
function __collect_hook__(code)
    round = prebuilt_rounds[] += 1
    errors = String[]
    for m in methods(prebuilt_kernel)
        m === prebuilt_method ||
            m.module === (@__MODULE__) && haskey(prebuilt_kernels, prebuilt_key(m.sig)) ||
            push!(errors, "`$m` is a method of `prebuilt_kernel`, which only GPUCompiler adds")
    end
    requests, unresolved = prebuilt_requests(code.codeinfos)
    report((ft, tt, opts), site, problem) =
        push!(errors, "kernel `$(kernel_name(ft))` for arguments `$tt` with options " *
                      "`$opts`$site\n    " * replace(problem, "\n" => "\n    "))
    todo = Tuple{Any,Any,Any}[]
    for (key, site) in requests
        problem = if round == 4  # JuliaC doesn't collect again, so its launches are missed
            "only found after 3 rounds of compiling kernels"
        elseif !applicable(prebuilt_image, key[3], key[1], key[2])
            "no back-end compiles kernels with these options; is it loaded?"
        elseif !all(in_package, key)
            "a kernel or argument type is defined in the program's script, not in a package"
        end
        problem === nothing ? push!(todo, key) : report(key, site, problem)
    end
    for (key, result) in zip(todo, isempty(todo) ? [] : compile_prebuilt_kernels(todo))
        result isa String && report(key, requests[key], result)
        result isa Tuple || continue
        ft, tt, opts = key
        @eval prebuilt_kernel(::Type{$ft}, ::Type{$tt}, ::Type{$opts}) = $(QuoteNode(result[1]))
        prebuilt_kernels[key] = (requests[key], result[2])
    end
    # the calls of every kernel so far must still dispatch to the methods it was compiled with
    for (key, (site, calls)) in prebuilt_kernels
        checked = check_methods(methodinstance(key[1], key[2]), calls)
        checked isa String || (prebuilt_kernels[key] = (site, checked); continue)
        report(key, site, checked * "\nKernels can only call methods from packages, which " *
                                    "must not change once the kernels are compiled.")
    end
    for site in unresolved  # which images may resolve, so only report them with other errors
        isempty(requests) || !isempty(errors) || break
        push!(errors, "a kernel launch with types that are only known when the program runs" *
            "$site\n    Launch kernels with arguments whose types are known where they are " *
            "launched, not from untyped containers, fields or globals.")
    end
    isempty(errors) || error("GPUCompiler could not compile the kernels of this program:\n" *
                             join(map(e -> "  - " * e, errors), "\n"))
    return !isempty(todo)
end

# the calls of `prebuilt_kernel` in the collected code for kernels that weren't compiled yet,
# with where they happen, and where those happen that aren't for concrete types
function prebuilt_requests(codeinfos::Vector{Any})
    requests, unresolved = Dict{Tuple{Any,Any,Any},Any}(), []
    callers = IdDict{MethodInstance,Any}()  # where each is called first, for launch sites
    for i in 1:length(codeinfos)-1
        ci, src = codeinfos[i], codeinfos[i+1]
        ci isa CodeInstance && src isa CodeInfo || continue
        for (pc, stmt) in enumerate(src.code)
            if Meta.isexpr(stmt, :invoke)  # of a code instance, or a constant's method instance
                mi = stmt.args[1] isa CodeInstance ? CC.get_ci_mi(stmt.args[1]) : stmt.args[1]
                mi isa MethodInstance || continue
                get!(callers, mi, (ci, src, pc))
                mi.def === prebuilt_method || continue
                key = prebuilt_key(mi.specTypes)
                key === nothing ? push!(unresolved, (ci, src, pc)) :
                    haskey(prebuilt_kernels, key) || get!(requests, key, (ci, src, pc))
            elseif Meta.isexpr(stmt, :call) &&  # with dynamic dispatch
                   stmt.args[1] in (GlobalRef(@__MODULE__, :prebuilt_kernel), prebuilt_kernel)
                push!(unresolved, (ci, src, pc))
            end
        end
    end
    site(location) = join(map(enumerate(launch_site(callers, location...))) do (i, frame)
        "\n      $(i == 1 ? "launched" : "called") from $frame"
    end)
    return Dict(key => site(loc) for (key, loc) in requests), unique!(map(site, unresolved))
end

# where a statement is, and where its caller is called (for a few levels), innermost first
function launch_site(callers, ci::CodeInstance, src::CodeInfo, pc::Int, depth::Int=3)
    mi = CC.get_ci_mi(ci)
    frames = reverse(Base.IRShow.buildLineInfoNode(src.debuginfo, mi, pc))
    site = isempty(frames) ? ["`$mi`"] : map(frames) do frame
        def = frame.method isa MethodInstance ? frame.method.def : frame.method
        "`$(def isa Method ? def.name : def)` at $(frame.file):$(frame.line)"
    end
    caller = get(callers, mi, nothing)
    caller === nothing || depth == 1 ? site : [site; launch_site(callers, caller..., depth - 1)]
end

# `(ft, tt, opts)` of a specialization of `prebuilt_kernel`, if its kernel can be compiled
function prebuilt_key(@nospecialize(sig))
    sig isa DataType && length(sig.parameters) == 4 && all(Base.isType, sig.parameters[2:4]) ||
        return nothing
    ft, tt, opts = map(type_parameter, sig.parameters[2:4])
    ft isa Type && tt isa Type && opts isa Type && tt <: Tuple &&
        Base.isdispatchtuple(signature_type_by_tt(ft, tt)) ? (ft, tt, opts) : nothing
end
type_parameter(@nospecialize(T)) =  # of `Type{T}`, which isn't a `DataType` on 1.14
    @static isdefined(Base, :type_parameter) ? Base.type_parameter(T) : T.parameters[1]

# whether a type is defined in packages (or Core and Base), which the compiling process has
in_package(@nospecialize(T)) =
    T isa Union ? in_package(T.a) && in_package(T.b) :
    T isa UnionAll ? in_package(Base.unwrap_unionall(T)) :
    Base.isType(T) ? in_package(type_parameter(T)) :
    !(T isa DataType) || Base.moduleroot(parentmodule(T)) !== Main &&
        all(p -> p isa TypeVar || in_package(p isa Type ? p : typeof(p)), T.parameters)

kernel_name(@nospecialize(ft)) = Base.issingletontype(ft) && ft.instance isa Function ?
    "$(parentmodule(ft)).$(nameof(ft.instance))" : string(ft)

# Compile kernels in a new process (the build can't load the LLVM back-ends that are JLLs),
# which loads the program's packages in the same order, so that it has the same methods.
# Returns `(image, calls)` or an error for each, or `nothing` if another one crashed it.
function compile_prebuilt_kernels(keys)
    serialization = Base.PkgId(Base.UUID("9e88b42a-f829-5b0c-bbe9-9e923198166b"), "Serialization")
    Serialization = Base.require(serialization)  # without `__init__`, so it isn't in the program
    packages = filter(pkg -> pkg.uuid !== nothing, map(Base.PkgId, Base.loaded_modules_array()))
    script = """
        (; serialize, deserialize) = Base.require($(repr(serialization)))
        input, status = open(ARGS[1]), ARGS[2]
        append!(empty!(LOAD_PATH), deserialize(input))
        append!(empty!(DEPOT_PATH), deserialize(input))
        write(status, "loading the program's packages")  # extensions load with their triggers
        foreach(pkg -> haskey(Base.loaded_modules, pkg) || Base.require(pkg), deserialize(input))
        GPUCompiler = Base.loaded_modules[$(repr(Base.PkgId(@__MODULE__)))]
        write(status, "reading the kernels")
        results = map(enumerate(deserialize(input))) do (i, key)
            write(status, "compiling kernel \$i")
            GPUCompiler.compile_prebuilt(key...)
        end
        write(status, "writing the images")
        serialize(ARGS[3], results)
        """
    mktempdir() do dir
        input, status, output = joinpath.(dir, ("kernels", "status", "images"))
        open(io -> foreach(x -> Base.invokelatest(Serialization.serialize, io, x),
                           (LOAD_PATH, DEPOT_PATH, packages, keys)), input, "w")
        cmd = `$(Base.julia_cmd()) -C native --startup-file=no
               --project=$(Base.active_project()) -e $script $input $status $output`
        success(pipeline(cmd; stdout=stderr, stderr)) &&
            return prebuilt_results(Base.invokelatest(Serialization.deserialize, output),
                                    length(keys))
        phase = isfile(status) ? read(status, String) : "starting"
        i = tryparse(Int, replace(phase, "compiling kernel " => ""))  # or all of them
        problem = "the process that compiles kernels failed while " *
                  (i === nothing ? phase : "compiling this kernel") * "; see its output above"
        return [i in (nothing, j) ? problem : nothing for j in eachindex(keys)]
    end
end

prebuilt_results(results, n) = results isa Vector && length(results) == n ? results :
    fill("the process that compiles kernels returned " *
         "$(results isa Vector ? length(results) : "no") results for $n kernels", n)

# compile a kernel, in the process that `compile_prebuilt_kernels` starts
function compile_prebuilt(@nospecialize(ft), @nospecialize(tt), @nospecialize(opts))
    try
        image = prebuilt_image(opts, ft, tt)
        image === nothing && return "the back-end returned no image"
        calls = kernel_calls(methodinstance(ft, tt))
        return calls isa String ? calls : (image, calls)
    catch err
        return "compilation failed:\n" * sprint(showerror, err)
    end
end

# `[owner => calls]` for each compiler that compiled a kernel (one, unless this process
# compiled it for several), or an error: the signatures of the calls that the compiler's code
# for the kernel (or for a kernel it launches from the device) depends on, with the methods
# that the compiler finds for them. The calls come from the edges of that code, which include
# inlined and constant-folded calls.
function kernel_calls(mi::MethodInstance)
    owners = unique!(Any[ci.owner for ci in code_instances(mi) if ci.owner !== nothing])
    isempty(owners) && return "the back-end didn't compile the kernel with GPUCompiler"
    calls = Any[kernel_calls(mi, owner) for owner in owners]
    i = findfirst(c -> c isa String, calls)
    return i === nothing ? calls : calls[i]
end
function kernel_calls(mi::MethodInstance, owner)
    view = method_view(owner, mi)
    view isa String && return view
    sigs, seen, todo = Any[], IdSet{Any}(), Any[mi]
    while !isempty(todo)
        x = pop!(todo)
        x in seen ? continue : push!(seen, x)
        if x isa MethodInstance
            push!(sigs, x.specTypes)
            foreach(ci -> ci.owner === owner && append!(todo, ci.edges), code_instances(x))
            x.def === deferred_codegen_request_method || continue
            child = methodinstance(map(T -> T.parameters[1], x.specTypes.parameters[2:3])...,
                                   view)  # like `deferred_job`
            any(ci -> ci.owner === owner, code_instances(child)) ||
                return "its code for the kernel `$child`, which it launches, wasn't found"
            push!(todo, child)
        elseif x isa CodeInstance
            push!(todo, CC.get_ci_mi(x))
        elseif x isa Type
            push!(sigs, x)
        end
    end
    return owner => [sig => map(method_id, matching_methods(sig, view)) for sig in unique!(sigs)]
end
function code_instances(mi::MethodInstance)
    cis, ci = CodeInstance[], isdefined(mi, :cache) ? mi.cache : nothing
    while ci !== nothing
        push!(cis, ci)
        ci = isdefined(ci, :next) ? ci.next : nothing
    end
    return cis
end

# The view through which a compiler looked methods up: that of a job like the one that
# compiled the code (back-ends define `method_tables` for their job types), or an error.
owner_job(owner::GPUCompilerCacheToken, mi) = CompilerJob(mi, CompilerConfig(owner.target,
    owner.params; owner.always_inline), Base.get_world_counter())
method_view(owner, mi) = owner isa GPUCompilerCacheToken ?
    method_table_view(owner_job(owner, mi)) :
    "its code is owned by `$(typeof(owner))`, which isn't GPUCompiler's, so the methods it " *
    "was compiled with can't be looked up"
function matching_methods(@nospecialize(sig), view)
    result = CC.findall(sig, view)
    return result === nothing ? Method[] : Method[match.method for match in result.matches]
end
# a method, in a way that compares across processes (Serialization changes some signatures)
method_id(m::Method) =
    (m.module, m.file, m.line, sprint(show, m.sig; context=:module => nothing))

# the calls of a kernel with the build's own methods for each, if they dispatch to the same
# methods as when the kernel was compiled (or as when they were checked last), or what changed
function check_methods(mi::MethodInstance, calls)
    checked = Any[]
    for (owner, owner_calls) in calls
        view, now_calls = method_view(owner, mi), Pair{Any,Vector{Method}}[]
        for (sig, compiled) in owner_calls
            now = matching_methods(sig, view)
            i = findfirst(m -> !any(c -> c isa Method ? c === m : c == method_id(m), compiled),
                          now)
            i === nothing || return "was compiled without `$(now[i])`"
            length(now) == length(compiled) ||
                return "was compiled with methods for `$sig` that the program doesn't have"
            push!(now_calls, sig => now)
        end
        push!(checked, owner => now_calls)
    end
    return checked
end
