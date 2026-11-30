# tools for dealing with compiler debug information

# generate a pseudo-backtrace from LLVM IR instruction debug information
#
# this works by looking up the debug information of the instruction, and inspecting the call
# sites of the containing function. if there's only one, repeat the process from that call.
# if there are several, it ends with a "multiple call sites" frame and, with
# `call_site_frames`, the outermost frame of each call. those are off by default, as code
# that turns every frame into instructions would repeat them in each inlined copy. finally,
# the debug information is converted to a Julia stack trace.
function backtrace(inst::LLVM.Instruction, bt = StackTraces.StackFrame[];
                   call_site_frames::Bool=false)
    done = Set{LLVM.Instruction}()
    while true
        if in(inst, done)
            break
        end
        push!(done, inst)

        # look up the debug information from the current instruction
        loc = inst.debug_location
        while loc !== nothing
            frame = stack_frame(loc)
            frame === nothing || push!(bt, frame)
            loc = loc.inlined_at
        end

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

                if call_site_frames
                    frames = StackTraces.StackFrame[]
                    for call in call_sites
                        loc = call.user.debug_location
                        while loc.inlined_at !== nothing
                            loc = loc.inlined_at
                        end
                        frame = stack_frame(loc)
                        frame === nothing || push!(frames, frame)
                    end
                    # calls from inlined code can share the frame of the function they were
                    # inlined into
                    unique!(frames)
                    sort!(frames; by=frame -> (frame.file, frame.line, frame.func))
                    append!(bt, frames)
                end
            elseif length(call_sites) == 1
                inst = first(call_sites).user::LLVM.CallInst
                continue
            end
        end
        break
    end

    return bt
end

function stack_frame(loc)
    scope = loc.scope
    scope === nothing && return nothing
    name = replace(something(scope.name, ""), r";$"=>"")
    isempty(name) && (name = "unknown")
    file = scope.file
    path = file === nothing ? "unknown" :
           joinpath(file.directory::Union{Nothing,String},
                    file.filename::Union{Nothing,String})
    return StackTraces.StackFrame(name, path, loc.line)
end
