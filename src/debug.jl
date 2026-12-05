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
                call.user.debug_location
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
# and at most `limit` of them, in source order.
function caller_chains(f::LLVM.Function, limit::Int)
    # the paths into a function are the same however it was reached, unless a call into
    # another function on the path was left out: those are not reused. that makes walking
    # mutually recursive functions exponential, but they are rare in device code.
    memo = Dict{LLVM.Function,Tuple{Vector{StackTraces.StackTrace},Bool}}()
    active = Set{LLVM.Function}()
    return first(caller_chains!(memo, active, f, limit))
end

# returns the paths, whether a recursive call was left out, and whether `f` is called at all
function caller_chains!(memo::Dict{LLVM.Function,Tuple{Vector{StackTraces.StackTrace},Bool}},
                        active::Set{LLVM.Function}, f::LLVM.Function, limit::Int)
    if haskey(memo, f)
        result, called = memo[f]
        return result, false, called
    end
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
        outer, outer_cut, outer_called = caller_chains!(memo, active, caller, limit)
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
