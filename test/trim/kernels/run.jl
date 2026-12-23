# Builds the programs in this directory with JuliaC, and checks them:
#
#     julia run.jl <JuliaC project, with collection hooks> <work directory> [trim mode]
#
# 1. KernelProgram, in a session: compiles its kernels as usual, writing the reference images
# 2. KernelProgram, trimmed: its kernels are compiled while building it; `check.c` compares
#    them to the references
# 3. KernelProgram/script.jl, trimmed: a program whose `Main` uses the kernel by name
# 4. BadLaunch, the scripts in BadLaunch, and LateHook, trimmed: their builds must fail,
#    explaining which kernels and why
# 5. KernelProgram, untrimmed: compiles its kernels when they're launched, like in a session
#
# With `TOOLCHAIN=llvmgpu`, KernelProgram is compiled with that toolchain.
#
# This needs Linux (for `cc` and `check.c`), Julia 1.14+ and a JuliaC with collection hooks
# (which must not leave the `__init__` entry points of their passes behind) and
# JuliaLang/JuliaC.jl#228, which keeps the terminal color detection in GPUCompiler's
# `__init__` (and REPL's) out of trimmed programs. With both, `--trim=safe` builds verify
# without errors or warnings.
juliac_project, work = ARGS[1], mkpath(ARGS[2])
trim = get(ARGS, 3, "safe")
julia = `$(Base.julia_cmd()) --startup-file=no`
here(paths...) = joinpath(@__DIR__, paths...)

# GPUCompiler's toolchain for KernelProgram (e.g. `TOOLCHAIN=llvmgpu`): a preference in its
# project, which JuliaC copies, so that the session, the build and the process that compiles
# kernels all use it
prefs = here("KernelProgram", "LocalPreferences.toml")
rm(prefs; force=true)
haskey(ENV, "TOOLCHAIN") && write(prefs, "[GPUCompiler]\ntoolchain = \"$(ENV["TOOLCHAIN"])\"\n")

function juliac(name, args...; log, project=[])
    cmd = `$julia --project=$juliac_project -e 'using JuliaC; JuliaC.main(ARGS)' --
           $args $project --experimental --cpu-target native $(here(name))`
    t = @elapsed ok = success(pipeline(cmd; stdout=log, stderr=log))
    println("built $name with $(join(args, ' ')) in $(round(t; digits=1)) s: ",
            ok ? "ok" : "failed")
    return ok
end

# a build (of a library, or of an executable from a script) that must fail, with a log that
# contains each of `expected`
function bad_build(name, output, expected...; project=[])
    log, lib = joinpath(work, "$output.log"), !endswith(name, ".jl")
    juliac(name, "--output-$(lib ? "lib" : "exe")", output, "--bundle", joinpath(work, output),
           "--trim=$trim", (lib ? ["--compile-ccallable"] : [])...; log, project) &&
        error("$name must not build")
    text = read(log, String)
    for e in expected
        occursin(e, text) || error("$name's build log lacks: $e")
    end
    println("$name failed to build as expected:")
    println(text[findfirst("GPUCompiler could not", text)[1]:end][1:min(end, 3000)])
end

for app in ("KernelProgram", "BadLaunch", "LateHook")
    run(`$julia --project=$(here(app)) -e 'using Pkg; Pkg.instantiate()'`)
end
refs = joinpath(work, "refs")
run(`$julia --project=$(here("KernelProgram")) $(here("session.jl")) $refs`)
check = joinpath(work, "check")
run(`cc -o $check $(here("check.c")) -ldl`)

trimmed = joinpath(work, "trimmed")
juliac("KernelProgram", "--output-lib", "libkernels", "--bundle", trimmed, "--trim=$trim",
       "--compile-ccallable"; log=joinpath(work, "trimmed.log")) || error("build failed")
lib = joinpath(trimmed, "lib", "libkernels.$(Base.Libc.Libdl.dlext)")
println("size of libkernels: $(filesize(lib)) bytes")
run(Cmd(`$check $lib $refs setup_kernel`; dir=work))  # mismatches are written there

# a script whose `Main` sees the kernel and its argument type by name
juliac("KernelProgram/script.jl", "--output-exe", "boxes", "--bundle", joinpath(work, "boxes"),
       "--trim=$trim"; project=["--project", here("KernelProgram")],
       log=joinpath(work, "boxes.log")) || error("build failed")
entry = readchomp(`$(joinpath(work, "boxes", "bin", "boxes"))`)
occursin("box_kernel", entry) && occursin("launcher_kernel", entry) ||
    error("unexpected entry points: $entry")
println("KernelProgram/script.jl prints ", replace(entry, "\n" => ", "))

bad_build("BadLaunch", "libbad",
    "a kernel launch with types that are only known when the program runs",
    "called from `unresolved` at",
    "kernel `BadLaunch.store` for arguments `Tuple{Ptr{Int64}, Int64}` with options `BadLaunch.UnknownOptions`",
    "no back-end compiles kernels with these options",
    "called from `unhandled` at",
    "kernel `BadLaunch.returns_value` for arguments `Tuple{Ptr{Int64}}`",
    "kernel returns a value of type `Int64`", "called from `failing` at")
bad_build("BadLaunch/script.jl", "badscript",
    "kernel `Values.value_kernel` for arguments `Tuple{Ptr{Int64}}`",
    "was compiled without `value(::Int64) @ Main", "script.jl:5";
    project=["--project", here("BadLaunch")])
bad_build("BadLaunch/crash.jl", "crash",
    "kernel `BadLaunch.store` for arguments `Tuple{Ptr{Int64}, Int64}` with options `BadLaunch.DyingOptions`",
    "the process that compiles kernels failed while compiling this kernel";
    project=["--project", here("BadLaunch")])
bad_build("BadLaunch/overlay.jl", "overlay",
    "kernel `Values.value_kernel` for arguments `Tuple{Ptr{Int64}}`",
    "was compiled without `value(x::Int64) @ Main", "overlay.jl:5";
    project=["--project", here("BadLaunch")])
bad_build("BadLaunch/child.jl", "child",
    "kernel `Values.launcher_kernel` for arguments `Tuple{Ptr{Int64}}`",
    "was compiled without `helper(::Int64) @ Main", "child.jl:6";
    project=["--project", here("BadLaunch")])
bad_build("LateHook", "liblate",
    "kernel `Values.value_kernel` for arguments `Tuple{Ptr{Int64}}`",
    "was compiled without `value(x) @ Values")

if get(ENV, "UNTRIMMED", "true") == "true"
    untrimmed = joinpath(work, "untrimmed")
    juliac("KernelProgram", "--output-lib", "libkernels", "--bundle", untrimmed, "--trim=no",
           "--compile-ccallable"; log=joinpath(work, "untrimmed.log")) || error("build failed")
    run(Cmd(`$check $(joinpath(untrimmed, "lib", basename(lib))) $refs ""`; dir=work))
end
