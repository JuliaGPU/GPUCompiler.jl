import InteractiveUtils


#
# syntax highlighting
#

# the actual rendering lives in the HighlightsExt package extension: Highlights.jl's
# dependency tree (TreeSitter.jl, and through it JSON) invalidates enough Base code to
# noticeably slow down loading of downstream packages, and highlighting is only ever
# needed interactively. The extension publishes its renderer through this hook.
const highlighter = Ref{Union{Nothing,Function}}(nothing)

# the assembly formats we have tree-sitter grammars for, by the `source_code` of the
# compiler target. the grammars are dependencies of this package, so that they're installed
# along with it, but only the extension loads them.
const highlight_languages = ("llvm", "ptx", "spirv", "gcn")

# Set to a Highlights.jl theme, or `nothing` to detect the terminal background.
const highlight_theme = Ref{Any}(nothing)
const detected_background = Ref{Union{Nothing,NTuple{3,Float64}}}()
const terminal_background_lock = ReentrantLock()

"""
    environment_background([colorfgbg]) -> Union{NTuple{3,Float64},Nothing}

Read the terminal background color from its `COLORFGBG` environment variable.
`COLORFGBG` conventionally contains semicolon-separated foreground and
background color indices (for example, `"15;0"` for white on black). Some
terminals add more fields, so only the final, background field is used.

Decode the background as an xterm 256-color palette index and return its RGB
components, normalized to the range 0 to 1. Return `nothing` if the value is
missing, malformed, or outside the palette.
"""
function environment_background(colorfgbg = get(ENV, "COLORFGBG", ""))
    index = tryparse(Int, last(rsplit(colorfgbg, ';'; limit=2)))
    isnothing(index) && return
    if 0 <= index < 16
        # The 16 ANSI colors, represented as 0xRRGGBB.
        palette = (0x000000, 0x800000, 0x008000, 0x808000,
                   0x000080, 0x800080, 0x008080, 0xc0c0c0,
                   0x808080, 0xff0000, 0x00ff00, 0xffff00,
                   0x0000ff, 0xff00ff, 0x00ffff, 0xffffff)
        color = palette[index + 1]
        ((color >> 16) & 0xff, (color >> 8) & 0xff, color & 0xff) ./ 255
    elseif 16 <= index < 232
        # A 6×6×6 RGB cube, ordered with blue changing fastest.
        levels = (0, 95, 135, 175, 215, 255)
        color = index - 16
        (levels[color ÷ 36 + 1], levels[(color ÷ 6) % 6 + 1], levels[color % 6 + 1]) ./ 255
    elseif 232 <= index < 256
        # A 24-step grayscale ramp, from 8 to 238.
        level = (8 + 10 * (index - 232)) / 255
        (level, level, level)
    else
        return
    end
end

"""
    is_light_background(rgb) -> Bool

Classify a normalized RGB background color as light or dark. Brightness is
estimated using luma weights that account for human sensitivity to each color
channel; a value above 0.5 is considered light.
"""
is_light_background(rgb) =
    0.299 * rgb[1] + 0.587 * rgb[2] + 0.114 * rgb[3] > 0.5

function terminal_background(reply::AbstractString)
    match = Base.match(r"\e\]11;rgb:([0-9a-f]{1,4})/([0-9a-f]{1,4})/([0-9a-f]{1,4})(?:\a|\e\\)"i,
                       reply)
    isnothing(match) && return
    Tuple(map(match.captures) do component
        parse(Int, component; base=16) / (16^length(component) - 1)
    end)
end

function repl_terminal(io)
    repl = isdefined(Base, :active_repl) ? Base.active_repl : nothing
    hasproperty(repl, :t) || return
    terminal = repl.t
    terminal isa Base.Terminals.TTYTerminal || return
    only(Base.unwrapcontext(io)) === terminal.out_stream || return
    terminal.in_stream isa Base.TTY || return
    terminal
end

function query_terminal_background(terminal; timeout=0.1)
    input = terminal.in_stream
    Base.Terminals.raw!(terminal, true) || return
    try
        Base.start_reading(input)
        print(terminal.out_stream, "\e]11;?\a")
        flush(terminal.out_stream)

        reply = UInt8[]
        deadline = time() + timeout
        while time() < deadline
            timedwait(() -> bytesavailable(input) > 0, max(0, deadline - time()); pollint=0.005) ===
                :timed_out && break
            append!(reply, readavailable(input))
            background = terminal_background(String(reply))
            isnothing(background) || return background
        end
    finally
        Base.stop_reading(input)
        Base.Terminals.raw!(terminal, false)
    end
end

function terminal_background(io::IO)
    terminal = repl_terminal(io)
    isnothing(terminal) && return
    lock(terminal_background_lock) do
        if !isassigned(detected_background)
            detected_background[] = query_terminal_background(terminal)
        end
        detected_background[]
    end
end

"""
    selected_highlight_theme(io)

Select the Highlights.jl theme for output to `io`. An explicit
`highlight_theme[]` override takes priority, followed by the `COLORFGBG` hint.
For the active REPL terminal, query its current background color with OSC 11 as
a final detection step. If none of these provides a usable background, default
to the dark `"Monokai Pro"` theme.

Automatic detection distinguishes only light from dark backgrounds; it does not
try to recover the terminal's named theme.
"""
function selected_highlight_theme(io)
    theme = highlight_theme[]
    isnothing(theme) || return theme

    background = @something environment_background() terminal_background(io) (0.0, 0.0, 0.0)
    is_light_background(background) ? "Monokai Pro Light" : "Monokai Pro"
end

function highlight(io::IO, code, lexer)
    have_color = get(io, :color, false)
    if !have_color || !in(lexer, highlight_languages)
        print(io, code)
        return
    end

    render = highlighter[]
    if render === nothing
        isinteractive() &&
            @info("Load Highlights.jl (`using Highlights`) to enable syntax highlighting of this output.",
                  maxlog=1, _id=:gpucompiler_highlighting)
        print(io, code)
        return
    end

    # render to a buffer first so that highlighting failures don't result in
    # partial output
    buf = IOBuffer()
    try
        Base.invokelatest(render, buf, code, lexer, selected_highlight_theme(io))
        write(io, take!(buf))
    catch err
        @warn "Failed to highlight $lexer code" exception=(err, catch_backtrace()) maxlog=1
        print(io, code)
    end
    return
end

#
# Compat shims
#

include("reflection_compat.jl")

#
# code_* replacements
#

# interactive reflection lives in the CthulhuExt package extension, which publishes its
# entry point through this hook. Cthulhu is not loaded on demand: doing so would compile
# and initialize a large package in the middle of a debugging session.
const descender = Ref{Union{Nothing,Function}}(nothing)

function descend(mi::MethodInstance; kwargs...)
    f = descender[]
    f === nothing && error("""Interactive code reflection requires Cthulhu.jl.
                              Run `using Cthulhu` first; if it is not installed, install it with `import Pkg; Pkg.add("Cthulhu")`.""")
    Base.invokelatest(f, mi; kwargs...)
end

"""
    code_lowered(job; kwargs...)

The lowered Julia IR of the given compiler job. Supports the keyword arguments of
`InteractiveUtils.code_lowered`.
"""
function code_lowered(@nospecialize(job::CompilerJob); kwargs...)
    code_lowered_by_mi(job.source; job.world, kwargs...)
end

# The compiler runs in the job's `compiler_world`, and only the results are printed in the
# caller's world (where the `IO` and the methods to print to it are defined). Interactive
# reflection runs Cthulhu in the latest world, with the interpreter the job compiles with.

"""
    code_typed(job; interactive=false, kwargs...)

The typed Julia IR of the given compiler job, as inferred for the device. Supports the keyword
arguments of `InteractiveUtils.code_typed`. With `interactive`, Cthulhu.jl shows the code.
"""
function code_typed(@nospecialize(job::CompilerJob); interactive::Bool=false, kwargs...)
    if interactive
        interp = invoke_compiler(get_interpreter, job)
        descend(job.source; warntype=false, interp, kwargs...)
    else
        invoke_compiler(code_typed_unprinted, job; kwargs...)::Vector{Any}
    end
end

code_typed_unprinted(@nospecialize(job::CompilerJob); kwargs...) =
    code_typed_by_mi(job.source; interp=Dynamic.get_interpreter(job), kwargs...)

"""
    code_warntype([io], job; interactive=false, kwargs...)

Prints the typed Julia IR of the given compiler job to `io` (default `stdout`), highlighting
types that are not concrete. Supports the keyword arguments of
`InteractiveUtils.code_warntype`. With `interactive`, Cthulhu.jl shows the code.
"""
function code_warntype(io::IO, @nospecialize(job::CompilerJob); interactive::Bool=false,
                       kwargs...)
    if interactive
        @assert io == stdout
        interp = invoke_compiler(get_interpreter, job)
        descend(job.source; warntype=true, interp, kwargs...)
    else
        code_warntype_by_job(io, job; kwargs...)
    end
end

function code_warntype_by_job(io::IO, @nospecialize(job::CompilerJob);
                              debuginfo::Symbol=:default, optimize::Bool=false, kwargs...)
    code = invoke_compiler(code_typed_unprinted, job; optimize, kwargs...)::Vector{Any}
    for (src, rettype) in code
        if src isa Core.CodeInfo
            code_warntype(io, src, rettype; debuginfo)
        else
            println(io, src)
            println(io, "  failed to infer")
        end
    end
    nothing
end
code_warntype(@nospecialize(job::CompilerJob); kwargs...) = code_warntype(stdout, job; kwargs...)

InteractiveUtils.code_lowered(err::InvalidIRError; kwargs...) = code_lowered(err.job; kwargs...)
InteractiveUtils.code_typed(err::InvalidIRError; kwargs...) = code_typed(err.job; kwargs...)
InteractiveUtils.code_warntype(err::InvalidIRError; kwargs...) = code_warntype(err.job; kwargs...)

InteractiveUtils.code_lowered(err::KernelError; kwargs...) = code_lowered(err.job; kwargs...)
InteractiveUtils.code_typed(err::KernelError; kwargs...) = code_typed(err.job; kwargs...)
InteractiveUtils.code_warntype(err::KernelError; kwargs...) = code_warntype(err.job; kwargs...)

struct jl_llvmf_dump
    TSM::LLVM.API.LLVMOrcThreadSafeModuleRef
    F::LLVM.API.LLVMValueRef
@static if VERSION >= v"1.14.0-DEV.1823" # JuliaLang/julia#60698
    dump::Ptr{Nothing}
    jl_llvmf_dump(TSM::LLVM.API.LLVMOrcThreadSafeModuleRef, F::LLVM.API.LLVMValueRef) = new(TSM, F, C_NULL)
end
end

"""
    code_llvm([io], job; optimize=job.config.optimize, raw=false, dump_module=false)

Prints the device LLVM IR generated for the given compiler job to `io` (default `stdout`).

The following keyword arguments are supported:

- `optimize`: determines if the code is optimized, which includes kernel-specific
  optimizations if `kernel` is true
- `raw`: return the raw IR including all metadata, as always happens for IR that belongs to
  another LLVM library than Julia's (see [`llvm_library`](@ref))
- `dump_module`: display the entire module instead of just the function

See also: [`@device_code_llvm`](@ref), `InteractiveUtils.code_llvm`
"""
function code_llvm(io::IO, @nospecialize(job::CompilerJob); optimize::Bool=job.config.optimize, raw::Bool=false,
                   debuginfo::Symbol=:default, dump_module::Bool=false, kwargs...)
    str = invoke_compiler(code_llvm_string, job; optimize, raw, debuginfo,
                          dump_module)::String
    highlight(io, str, "llvm")
end

function code_llvm_string(@nospecialize(job::CompilerJob); optimize::Bool, raw::Bool,
                          debuginfo::Symbol, dump_module::Bool)
    # NOTE: jl_dump_function_ir supports stripping metadata, so don't do it in the driver
    config = CompilerConfig(job.config; validate=false, strip=false, optimize)
    JuliaContext() do ctx
        ir, meta = compile(:llvm, CompilerJob(job; config))
        if is_llvmgpu(ir.library)
            # Julia's printer only works with its own LLVM
            return context!(context(ir)) do
                debuginfo === :none && strip_debuginfo!(ir)
                dump_module ? string(ir) : string(meta.entry)
            end
        end
        ts_mod = ThreadSafeModule(ir)
        entry_fn = meta.entry
        GC.@preserve ts_mod entry_fn begin
            # `jl_dump_function_ir` takes ownership of the thread-safe module
            value = Ref(jl_llvmf_dump(LLVM.consume!(ts_mod), entry_fn.ref))
            ccall(:jl_dump_function_ir, Ref{String},
                    (Ptr{jl_llvmf_dump}, Bool, Bool, Ptr{UInt8}),
                    value, !raw, dump_module, debuginfo)
        end
    end
end
code_llvm(@nospecialize(job::CompilerJob); kwargs...) = code_llvm(stdout, job; kwargs...)
code_llvm(io::IO, @nospecialize(job); kwargs...) = throw(unsupported_reflection(:code_llvm, job))

"""
    code_native([io], job; raw=false, dump_module=false)

Prints the native assembly generated for the given compiler job to `io` (default `stdout`).

The following keyword arguments are supported:

- `raw`: include debug information
- `dump_module`: display the entire module instead of just the function

See also: [`@device_code_native`](@ref), `InteractiveUtils.code_llvm`
"""
function code_native(io::IO, @nospecialize(job::CompilerJob);
                     raw::Bool=false, dump_module::Bool=false)
    asm = invoke_compiler(code_native_string, job; raw, dump_module)::String
    highlight(io, asm, Dynamic.source_code(job.config.target))
end

function code_native_string(@nospecialize(job::CompilerJob); raw::Bool, dump_module::Bool)
    config = CompilerConfig(job.config; strip=!raw, only_entry=!dump_module, validate=false)
    JuliaContext() do ctx
        local asm, meta = compile(:asm, CompilerJob(job; config))
        dispose(meta.ir)
        String(asm)
    end
end
code_native(@nospecialize(job::CompilerJob); kwargs...) =
    code_native(stdout, job; kwargs...)
code_native(io::IO, @nospecialize(job); kwargs...) = throw(unsupported_reflection(:code_native, job))

unsupported_reflection(f::Symbol, @nospecialize(job)) =
    ArgumentError("$f is not supported for jobs of type $(latest_string(typeof(job)))")


#
# @device_code_* functions
#

"""
    emit_hooked_compilation(hook, ex...; job_filter=Returns(true)) -> Expr

Build the body of a `@device_code_*` macro: an expression that evaluates the user's
code (the last element of `ex`) with `hook` installed (see [`with_compile_hook`](@ref)),
calling `hook(job; kwargs...)` once per distinct job with the remaining elements of
`ex` as keyword arguments. Back-ends define stage-specific macros with it, e.g.

```julia
macro device_code_ptx(ex...)
    hook = (job; io::IO=stdout) -> code_ptx(io, job)
    GPUCompiler.emit_hooked_compilation(hook, ex...)
end
```

`job_filter(job)` selects which jobs to inspect. Jobs rejected by the filter do not
count toward the check that at least one kernel was observed.

The macros also accept `only_failed=true`, which only inspects the jobs that fail to
compile while evaluating the user code, including failures the code recovers from. Any
error then propagates as usual. This is meant for debugging a failing kernel without
inspecting every other kernel the code compiles.
"""
function emit_hooked_compilation(inner_hook, ex...; job_filter=Returns(true))
    user_code = ex[end]
    user_kwargs = Any[ex[1:end-1]...]
    i = findfirst(kw -> Meta.isexpr(kw, :(=)) && kw.args[1] === :only_failed, user_kwargs)
    only_failed = i === nothing ? false : esc(popat!(user_kwargs, i).args[2])
    quote
        run_user_code = () -> $(esc(user_code))

        if $only_failed
            # a failure is reported by every `compile` it propagates through; keep the
            # innermost one, which is reported first
            failures = []
            failures_lock = ReentrantLock()
            function record_failure(job, err)
                Base.@lock failures_lock begin
                    any(failure -> failure[2] === err, failures) || push!(failures, (job, err))
                end
            end
            try
                $with(run_user_code, $compile_failure_hook => record_failure)
            finally
                $inspect_failures(Base.@lock(failures_lock, copy(failures)), $job_filter) do job
                    $inner_hook(job; $(map(esc, user_kwargs)...))
                end
            end
        else
            # The job set and hook output are shared by child tasks, so update them together.
            jobs = Set()
            jobs_lock = ReentrantLock()
            function outer_hook(job)
                $job_filter(job) || return
                Base.@lock jobs_lock begin
                    job in jobs && return
                    push!(jobs, job)
                    # the user hook might invoke the compiler again, so disable the hook
                    $with_compile_hook(nothing) do
                        $inner_hook(job; $(map(esc, user_kwargs)...))
                    end
                end
            end

            # now invoke the user code with this hook in place
            $with_compile_hook(run_user_code, outer_hook)

            if isempty(jobs)
                error("no kernels executed while evaluating the given expression")
            end
        end

        nothing
    end
end

function inspect_failures(hook, failures, job_filter)
    for job in unique(first.(failures))
        # this runs while the user code's error propagates, which a failure to inspect
        # should not replace
        try
            with(active_compile_hook => nothing, compile_failure_hook => nothing) do
                job_filter(job) && hook(job)
            end
        catch inspect_err
            inspect_err isa InterruptException && rethrow()
            @error "Failed to inspect $job" exception=(inspect_err, catch_backtrace())
        end
    end
end

"""
    @device_code_lowered ex

Evaluates the expression `ex` and returns the result of
`InteractiveUtils.code_lowered` for every compiled GPU kernel.

See also: `InteractiveUtils.@code_lowered`
"""
macro device_code_lowered(ex...)
    quote
        buf = Any[]
        function hook(job)
            append!(buf, code_lowered(job))
        end
        $(emit_hooked_compilation(:hook, ex...))
        buf
    end
end

"""
    @device_code_typed ex

Evaluates the expression `ex` and returns the result of
`InteractiveUtils.code_typed` for every compiled GPU kernel.

To debug a kernel that fails to compile, use `only_failed=true interactive=true`, which
inspects only that kernel with Cthulhu.jl before rethrowing its error.

See also: `InteractiveUtils.@code_typed`
"""
macro device_code_typed(ex...)
    quote
        output = Dict{Any,Any}()
        function hook(job; kwargs...)
            output[job] = code_typed(job; kwargs...)
        end
        $(emit_hooked_compilation(:hook, ex...))
        output
    end
end

"""
    @device_code_warntype [io::IO=stdout] ex

Evaluates the expression `ex` and prints the result of
`InteractiveUtils.code_warntype` to `io` for every compiled GPU kernel.

See also: `InteractiveUtils.@code_warntype`
"""
macro device_code_warntype(ex...)
    function hook(@nospecialize(job); io::IO=stdout, kwargs...)
        println(io, "$job")
        println(io)
        code_warntype(io, job; kwargs...)
    end
    emit_hooked_compilation(hook, ex...)
end

"""
    @device_code_llvm [io::IO=stdout, ...] ex

Evaluates the expression `ex` and prints the result of `InteractiveUtils.code_llvm`
to `io` for every compiled GPU kernel. For other supported keywords, see
[`GPUCompiler.code_llvm`](@ref).

See also: InteractiveUtils.@code_llvm
"""
macro device_code_llvm(ex...)
    function hook(@nospecialize(job); io::IO=stdout, kwargs...)
        println(io, "; $job")
        code_llvm(io, job; kwargs...)
    end
    emit_hooked_compilation(hook, ex...)
end

"""
    @device_code_native [io::IO=stdout, ...] ex

Evaluates the expression `ex` and prints the result of [`GPUCompiler.code_native`](@ref) to `io`
for every compiled GPU kernel. For other supported keywords, see
[`GPUCompiler.code_native`](@ref).
"""
macro device_code_native(ex...)
    function hook(@nospecialize(job); io::IO=stdout, kwargs...)
        println(io, "// $job")
        println(io)
        code_native(io, job; kwargs...)
    end
    emit_hooked_compilation(hook, ex...)
end

"""
    @device_code dir::AbstractString=... [...] ex

Evaluates the expression `ex` and dumps all intermediate forms of code to the directory
`dir`. This dump requires a `CompilerJob` and includes LLVM IR; use the individual
`@device_code_*` macros for back-ends with other compilation stages.
"""
macro device_code(ex...)
    localUnique = Ref(1)
    function hook(@nospecialize(job); dir::AbstractString)
        job isa CompilerJob || throw(unsupported_reflection(:device_code, job))
        name = job.source.def.name
        fn = "$(name)_$(localUnique[])"
        mkpath(dir)

        open(joinpath(dir, "$fn.lowered.jl"), "w") do io
            code = only(code_lowered(job))
            println(io, code)
        end

        open(joinpath(dir, "$fn.typed.jl"), "w") do io
            code = only(code_typed(job; debuginfo=:source))
            println(io, code)
        end

        open(joinpath(dir, "$fn.unopt.ll"), "w") do io
            code_llvm(io, job; dump_module=true, raw=true, optimize=false)
        end

        open(joinpath(dir, "$fn.opt.ll"), "w") do io
            code_llvm(io, job; dump_module=true, raw=true, optimize=true)
        end

        open(joinpath(dir, "$fn.asm"), "w") do io
            code_native(io, job; dump_module=true, raw=true)
        end

        localUnique[] += 1
    end
    emit_hooked_compilation(hook, ex...)
end

@public code_lowered, code_typed, code_warntype, code_llvm, code_native
@public @device_code_lowered, @device_code_typed, @device_code_warntype
@public @device_code_llvm, @device_code_native, @device_code
