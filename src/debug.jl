# tools for dealing with compiler debug information

# generate a pseudo-backtrace from LLVM IR instruction debug information
#
# this works by looking up the debug information of the instruction, and inspecting the call
# sites of the containing function. if there's only one, repeat the process from that call.
# if there are several, the backtrace ends with a "multiple call sites" frame (`caller_chains`
# lists those calls). finally, the debug information is converted to a Julia stack trace.
function backtrace(inst::LLVM.Instruction, bt = StackTraces.StackFrame[])
    trace!(bt, inst)
    return bt
end

# the walk of `backtrace`, returning the function with several call sites it ended at, if any
function trace!(bt, inst::LLVM.Instruction)
    done = Set{LLVM.Instruction}()
    while true
        if in(inst, done)
            break
        end
        push!(done, inst)

        # look up the debug information from the current instruction
        push_frames!(bt, inst.debug_location)

        # move up the call chain
        f = inst.parent.parent
        ## functions can be used as a *value* in eg. constant expressions, so filter those out
        callers = filter(val -> isa(val.user, LLVM.CallInst), collect(f.uses))
        ## get rid of calls without debug info
        filter!(callers) do call
            call.user.debug_location !== nothing
        end
        if !isempty(callers)
            # figure out the call sites of this instruction
            call_sites = unique(callers) do call
                # there could be multiple calls, originating from the same source location
                # (typed, so that `unique` doesn't use an abstract `Set`, whose iteration
                # packages like DataStructures.jl invalidate)
                call.user.debug_location::LLVM.DILocation
            end

            if length(call_sites) > 1
                frame = StackTraces.StackFrame("multiple call sites", "unknown", 0)
                push!(bt, frame)
                return f
            elseif length(call_sites) == 1
                inst = first(call_sites).user::LLVM.CallInst
                continue
            end
        end
        break
    end

    return nothing
end

# the frames of a debug location, innermost (inlined) first
function push_frames!(bt, loc)
    while loc !== nothing
        scope = loc.scope
        if scope !== nothing
            name = replace(something(scope.name, ""), r";$"=>"")
            isempty(name) && (name = "unknown")
            file = scope.file
            path = file === nothing ? "unknown" :
                   joinpath(file.directory::Union{Nothing,String},
                            file.filename::Union{Nothing,String})
            line = loc.line
            push!(bt, StackTraces.StackFrame(name, path, line))
        end
        loc = loc.inlined_at
    end
    return bt
end

# The paths of direct calls into `f`: for each, the frames of the call, followed by those of a
# call into the function containing it, and so on, innermost first. A path ends at a function
# without calls that have debug information. Calls back into a function already on the path
# are left out, so recursion is not followed. Paths that show the same frames are listed once,
# and at most `limit` of them, in source order. Also returns whether the walk was completed;
# if not, there may be other paths.
function caller_chains(f::LLVM.Function, limit::Int; max_revisits::Int=MAX_CALLER_REVISITS)
    # the paths into a function are the same however it was reached, unless a call into
    # another function on the path was left out: those are not reused. that makes walking
    # mutually recursive functions exponential, so the number of times functions are walked
    # again is bounded, and paths that were not found by then are left out. every function is
    # still walked once, so at least one path is found if there is any.
    memo = Dict{LLVM.Function,Tuple{Vector{StackTraces.StackTrace},Bool}}()
    active = Set{LLVM.Function}()
    walked = Set{LLVM.Function}()
    revisits = Ref(max_revisits)
    chains, _, _ = caller_chains!(memo, active, walked, revisits, f, limit)
    return chains, revisits[] >= 0
end

# (walks that hit this take time proportional to it, for every error)
const MAX_CALLER_REVISITS = 1_000

# returns the paths, whether a recursive call was left out, and whether `f` is called at all
function caller_chains!(memo::Dict{LLVM.Function,Tuple{Vector{StackTraces.StackTrace},Bool}},
                        active::Set{LLVM.Function}, walked::Set{LLVM.Function},
                        revisits::Ref{Int}, f::LLVM.Function, limit::Int)
    if haskey(memo, f)
        result, called = memo[f]
        return result, false, called
    end
    if f in walked
        # (like a recursive call, a walk that is not made leaves paths out. the count then
        # goes negative, which `caller_chains` checks for)
        revisits[] < 0 || (revisits[] -= 1)
        revisits[] < 0 && return StackTraces.StackTrace[], true, true
    end
    push!(walked, f)
    push!(active, f)
    result = StackTraces.StackTrace[]
    cut = called = false
    for use in f.uses
        call = use.user
        call isa LLVM.CallInst && call.called_operand == f || continue
        loc = call.debug_location
        loc === nothing && continue
        called = true
        caller = call.parent.parent
        if caller in active
            # (a function calling itself is left out wherever it is reached from)
            cut |= caller != f
            continue
        end
        frames = push_frames!(StackTraces.StackFrame[], loc)
        outer, outer_cut, outer_called = caller_chains!(memo, active, walked, revisits,
                                                       caller, limit)
        cut |= outer_cut
        if !outer_called
            push!(result, frames)
        else
            # (nothing when every path into the caller is recursive)
            append!(result, vcat(frames, chain) for chain in outer)
        end
    end
    delete!(active, f)
    normalize_chains!(result, limit)
    cut || (memo[f] = (result, called))
    return result, cut, called
end

function normalize_chains!(chains::Vector{StackTraces.StackTrace}, limit::Int)
    key(chain) = [(String(frame.file), frame.line, String(frame.func)) for frame in chain]
    unique!(key, chains)
    sort!(chains; by=key)
    length(chains) > limit && resize!(chains, limit)
    return chains
end


# Julia records the source files of Base relative to its `base` directory (e.g. `int.jl`), and
# those of the standard libraries by their absolute path on the machine that built Julia, both
# with `.` as the directory. When JIT-compiling host code, Julia 1.14+ points these at the
# installed sources (JuliaLang/julia#63645, #63780), but `jl_emit_native`, which emits GPU
# code, does so for an image and keeps the recorded paths. Resolve them the same way here, so
# that profilers and debuggers can find the sources (JuliaGPU/CUDA.jl#2460).
#
# Julia only resolves relative names in Base and Core, as user code can pick arbitrary names
# (e.g. with `include_string`). That is no longer known here, so a relative name is resolved
# when Base has a file by that name, and user code with such a name is shown as that file.
#
# Only files used by function and instruction locations are resolved, which is what line
# tables and profilers need.
function resolve_source_paths!(mod::LLVM.Module)
    files = Set{LLVM.DIFile}()
    function record!(scope)
        scope === nothing && return
        file = LLVM.file(scope)
        file === nothing || push!(files, file)
        return
    end
    for f in mod.functions
        record!(LLVM.subprogram(f))
        for bb in f.blocks, inst in bb.instructions
            loc = LLVM.debug_location(inst)
            while loc !== nothing
                record!(LLVM.scope(loc))
                loc = LLVM.inlined_at(loc)
            end
        end
    end

    base = normpath(Sys.BINDIR, Base.DATAROOTDIR, "julia", "base")
    for file in files
        name = LLVM.filename(file)
        (name === nothing || LLVM.directory(file) != ".") && continue
        # the filename and directory are the first two operands. DIFiles are uniqued, so
        # this updates every scope that refers to the file.
        path = Base.fixup_stdlib_path(name)
        if path != name && isabspath(path)
            # standard libraries, and the Compiler on Julia 1.12+
            file.operands[1] = MDString(path)
            file.operands[2] = MDString(dirname(path))
        elseif !isabspath(name) && isfile(joinpath(base, name))
            # keep the name as recorded, which is what source annotations in `code_llvm`
            # and `code_native` print
            file.operands[2] = MDString(base)
        end
    end
    return
end
