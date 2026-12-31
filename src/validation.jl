# validation of properties and code

export InvalidIRError

function typeinf_type(interp::CC.AbstractInterpreter, mi::MethodInstance)
    @static if hasmethod(Core.Compiler.typeinf_type, Tuple{CC.AbstractInterpreter, MethodInstance})
        rt = Core.Compiler.typeinf_type(interp, mi)
    else
        # Julia 1.10: only the 4-arg form exists; reconstruct it from the MI.
        method = mi.def::Method
        rt = Core.Compiler.typeinf_type(interp, method, mi.specTypes, mi.sparam_vals)
    end
    return something(rt, Any)
end

function check_method(@nospecialize(job::CompilerJob))
    ft = job.source.specTypes.parameters[1]
    ft <: Core.Builtin && error("$(latest_string(unsafe_function_from_type(ft))) is not a generic function")

    for sparam in job.source.sparam_vals
        if sparam isa (__has_internal_julia_change(v"1.14-alpha", :svectvar) ? Core.SimpleVector : TypeVar)
            throw(KernelError(job, "method captures typevar '$(latest_string(sparam))' (you probably use an unbound type variable)"))
        end
    end

    # kernels can't return values
    if job.config.kernel
        rt = Dynamic.typeinf_type(Dynamic.get_interpreter(job), job.source)

        if rt != Nothing && rt != Union{}
            throw(KernelError(job, "kernel returns a value of type `$(latest_string(rt))`",
                """Make sure your kernel function ends in `return`, `return nothing` or `nothing`."""))
        end
    end

    return
end

# The actual check is rather complicated
# and might change from version to version...
function hasfieldcount(@nospecialize(dt))
    try
        fieldcount(dt)
    catch
        return false
    end
    return true
end

function explain_nonisbits(@nospecialize(dt), depth=1; maxdepth=10)
    dt===Module && return ""    # work around JuliaLang/julia#33347
    depth > maxdepth && return ""
    hasfieldcount(dt) || return ""
    msg = ""
    for (ft, fn) in zip(fieldtypes(dt), fieldnames(dt))
        if !isbitstype(ft)
            msg *= "  "^depth * ".$fn is of type $(latest_string(ft)) which is not isbits.\n"
            msg *= explain_nonisbits(ft, depth+1)
        end
    end
    return msg
end

function check_invocation(@nospecialize(job::CompilerJob))
    sig = job.source.specTypes::DataType
    ft = sig.parameters[1]
    tt = Tuple{sig.parameters[2:end]...}

    Base.isdispatchtuple(tt) || error("$(latest_string(tt)) is not a dispatch tuple")

    # make sure any non-isbits arguments are unused
    real_arg_i = 0

    for (arg_i,dt) in enumerate(sig.parameters)
        isghosttype(dt) && continue
        Core.Compiler.isconstType(dt) && continue
        real_arg_i += 1

        # XXX: can we support these for CPU targets?
        if dt <: Core.OpaqueClosure
            throw(KernelError(job, "passing an opaque closure",
                """Argument $arg_i to your kernel function is an opaque closure.
                   This is a CPU-only object not supported by GPUCompiler."""))
        end

        # Before `Core.TypeEgal`, `Type{T}` is only a singleton when `T` has a unique
        # representation, so e.g. `Type{Union{Missing, Int}}` or `Type{Vector}` would be
        # passed as a boxed host pointer.
        if Base.isType(dt)
            throw(KernelError(job, "passing a non-singleton type argument",
                """Argument $arg_i to your kernel function is the type $(latest_string(dt.parameters[1])), which
                   cannot be passed to a GPU kernel on this version of Julia.
                   Pass `Val($(latest_string(dt.parameters[1])))` instead, or a value of that type."""))
        end

        # If an object doesn't have fields, it can only be used by identity, so we can allow
        # them to be passed to the GPU (this also applies to e.g. Symbols).
        if fieldcount(dt) == 0
            continue
        end

        if !isbitstype(dt)
            throw(KernelError(job, "passing non-bitstype argument",
                """Argument $arg_i to your kernel function is of type $(latest_string(dt)), which is not a bitstype:
                   $(explain_nonisbits(dt))

                   Only bitstypes, which are "plain data" types that are immutable
                   and contain no references to other values, can be used in GPU kernels.
                   For more information, see the `Base.isbitstype` function."""))
        end
    end

    return
end


## IR validation

"""
    IRError

A reason why code is not supported on the device, see [`validate_ir`](@ref): a tuple with a
description of the kind of error, its backtrace, and additional information or `nothing`.
"""
const IRError = Tuple{String, StackTraces.StackTrace, Any} # kind, bt, meta
@public IRError

# for errors whose backtrace ends at a function with several call sites, the paths of calls
# into that function (see `record_callers!`)
const IRCallers = Dict{IRError,Vector{StackTraces.StackTrace}}

"""
InvalidIRError

Thrown when the generated code is not supported on the device. The `errors` field is a vector
of [`IRError`](@ref)s.
"""
struct InvalidIRError <: Exception
    job::CompilerJob
    errors::Vector{IRError}
    # the Julia code that errors were traced back to (see `explain_error`)
    explanations::Dict{IRError,Any}
    callers::IRCallers
end
InvalidIRError(job::CompilerJob, errors::Vector{IRError}) =
    InvalidIRError(job, errors, Dict{IRError,Any}())
InvalidIRError(job::CompilerJob, errors, explanations) =
    InvalidIRError(job, errors, explanations, IRCallers())

# how many paths into a function with several call sites to show
const MAX_CALLERS = 4

"""
    record_callers!(callers, error::IRError, inst::LLVM.Instruction)

Record the calls through which `error`, raised for `inst`, can be reached, if its backtrace ends
at a function with several call sites. `callers` is the last argument of
[`validate_ir`](@ref).
"""
function record_callers!(callers::IRCallers, error::IRError, inst::LLVM.Instruction)
    f = trace!(StackTraces.StackFrame[], inst)
    f === nothing && return callers
    # one more than is shown, to tell whether there are more
    chains = caller_chains(f, MAX_CALLERS + 1)
    isempty(chains) && return callers
    # identical errors raised for different instructions are reported once
    if haskey(callers, error)
        chains = normalize_chains!(vcat(callers[error], chains), MAX_CALLERS + 1)
    end
    callers[error] = chains
    return callers
end
@public record_callers!

const RUNTIME_FUNCTION = "call to the Julia runtime"
const UNKNOWN_FUNCTION = "call to an unknown function"
const POINTER_FUNCTION = "call through a literal pointer"
const CCALL_FUNCTION   = "call to an external C function"
const LAZY_FUNCTION    = "call to a lazy-initialized function"
const DELAYED_BINDING  = "use of an undefined name"
const NONCONST_GLOBAL  = "use of a non-constant global"
const DYNAMIC_CALL     = "dynamic function invocation"
const NO_METHOD        = "call with no matching method"
const UNKNOWN_INTRINSIC = "call to an unknown LLVM intrinsic"
const UNSUPPORTED_ALLOCATION = "allocation of an object with references"
const UNSUPPORTED_CONSTANT = "use of a constant that is not isbits, a Symbol or a type"

function show_reason(io::IO, err::InvalidIRError, error::IRError)
    kind, bt, meta = error
    prefix = kind == STATIC_ASSERTION ? "Reason: $kind" : "Reason: unsupported $kind"
    printstyled(io, "\n$prefix"; color=:red)
    if meta !== nothing
        if kind in (RUNTIME_FUNCTION, UNKNOWN_FUNCTION, POINTER_FUNCTION, DYNAMIC_CALL,
                    NO_METHOD, CCALL_FUNCTION, LAZY_FUNCTION)
            printstyled(io, " (call to ", meta, ")"; color=:red)
        elseif kind == DELAYED_BINDING
            printstyled(io, " (use of '", meta, "')"; color=:red)
        elseif kind == NONCONST_GLOBAL
            printstyled(io, " (", meta, ")"; color=:red)
        elseif kind == STATIC_ASSERTION
            printstyled(io, " (", meta, ")"; color=:red)
        elseif kind == UNSUPPORTED_ALLOCATION
            printstyled(io, " (", meta, ")"; color=:red)
        elseif kind == UNSUPPORTED_CONSTANT
            printstyled(io, " (of type ", meta, ")"; color=:red)
        end
    end
    explanation = get(err.explanations, error, nothing)
    if explanation !== nothing
        code, precision = explanation
        if precision === :exact
            print(io, "\nJulia code: ", code)
        elseif precision === :likely
            print(io, "\nJulia code (likely): ", code)
        else
            print(io, "\nJulia code (one of): ", join(code, "; "))
        end
    end
    chains = get(err.callers, error, nothing)
    if chains === nothing
        Base.show_backtrace(io, bt)
    else
        marker = Symbol("multiple call sites")
        Base.show_backtrace(io, filter(frame -> frame.func !== marker, bt))
        # each path continues the backtrace above (unnumbered, as Base's numbering of
        # repeated frames differs between Julia versions)
        print(io, length(chains) == 1 ? "\nCalled from:" : "\nCalled from several places:")
        for (i, chain) in enumerate(chains[1:min(end, MAX_CALLERS)])
            i > 1 && print(io, "\nor")
            for frame in chain
                print(io, "\n  ", frame.func, "\n   @ ",
                      Base.contractuser(String(frame.file)), ":", frame.line)
            end
        end
        length(chains) > MAX_CALLERS && print(io, "\nor elsewhere")
    end
end

# Calls that codegen emits into Julia's runtime support on its own, e.g., for exception
# handling, GC frames or boxing. They are invalid too, but where they occur alongside another
# error, that one is usually what needs fixing, and they are not worth listing one by one.
function is_runtime_call((kind, bt, meta)::IRError)
    kind in (RUNTIME_FUNCTION, UNKNOWN_FUNCTION, POINTER_FUNCTION, LAZY_FUNCTION,
             CCALL_FUNCTION) || return false
    (meta isa AbstractString || meta isa Symbol) || return false
    name = String(meta)
    return startswith(name, "jl_") || startswith(name, "ijl_") || startswith(name, "julia.")
end

# The frames of the call in the outermost function that an error originates from, or `nothing`
# if the backtrace does not reach that function.
function error_origin(bt::StackTraces.StackTrace)
    isempty(bt) && return nothing
    any(frame -> frame.func === Symbol("multiple call sites"), bt) && return nothing
    return bt[max(end-1, 1):end]
end

function Base.showerror(io::IO, err::InvalidIRError)
    print(io, "InvalidIRError: compiling ", err.job.source, " resulted in invalid LLVM IR")

    # group errors by where they originate from, keeping them in order
    groups = Dict{Any,Vector{IRError}}()
    origins = []
    for error in err.errors
        origin = error_origin(error[2])
        key = origin === nothing ? nothing : [(frame.func, frame.file, frame.line) for frame in origin]
        if !haskey(groups, key)
            groups[key] = IRError[]
            push!(origins, (key, origin))
        end
        push!(groups[key], error)
    end

    has_other_errors = any(!is_runtime_call, err.errors)
    collapsed = 0
    for (key, origin) in origins
        errors = groups[key]
        # only collapse runtime calls where there are other errors to look at
        others = filter(!is_runtime_call, errors)
        if isempty(others) && (origin !== nothing || !has_other_errors)
            foreach(error -> show_reason(io, err, error), errors)
            continue
        end
        foreach(error -> show_reason(io, err, error), others)
        runtime_calls = filter(is_runtime_call, errors)
        isempty(runtime_calls) && continue
        names = unique(String(error[3]) for error in runtime_calls)
        shown = names[1:min(end, 5)]
        printstyled(io, "\nReason: unsupported calls into the Julia runtime from the same code (",
                    join(shown, ", "), length(names) > length(shown) ? ", …" : "", ")";
                    color=:red)
        if origin === nothing
            print(io, "\nin functions with several callers")
        else
            Base.show_backtrace(io, origin)
        end
        collapsed += length(runtime_calls)
    end
    if collapsed > 0
        print(io, "\n\n", collapsed, " of the ", length(err.errors),
              " errors were summarized; they are all listed in the `errors` field of this exception.")
    end

    println(io)
    printstyled(io, "Hint"; bold = true, color = :cyan)
    printstyled(
        io,
        ": to introspect the erroneous code with Cthulhu.jl, wrap the failing call in",
        " `@device_code_typed only_failed=true interactive=true`, or call",
        " `code_typed(e; interactive=true)` on this exception from within a `catch e` block";
        color = :cyan,
    )
    return
end

# `show` via `showerror`, avoiding the default field-dump that derefs disposed IR
Base.show(io::IO, err::InvalidIRError) = showerror(io, err)

# `compiled` describes the functions in the module, as returned by `irgen`; with it, errors are
# traced back to the Julia code that caused them.
function check_ir(job, mod::LLVM.Module, relocs::Relocations=Relocations(); compiled=nothing)
    explanations = Dict{IRError,Any}()
    explain = if compiled === nothing
        nothing
    else
        emitted = Ref{Dict{String,Any}}()
        function (inst, error)
            error[1] in (DYNAMIC_CALL, NO_METHOD) || return
            explanation = try
                isassigned(emitted) || (emitted[] = emitted_functions(mod, compiled))
                explain_error(inst, error, emitted[], job.world)
            catch e
                @safe_debug "Explaining an IR error failed" exception=(e, catch_backtrace())
                nothing
            end
            explanation === nothing || (explanations[error] = explanation)
        end
    end
    callers = IRCallers()
    # functions that libraries of device code provide
    externals = compiled === nothing ? Set{String}() : external_functions(compiled)
    errors = check_ir!(job, IRError[], mod, relocs, explain, callers, externals)
    if !isempty(errors)
        # not `unique!`, which infers as using an abstract `Set` because `IRError` is not
        # concrete, and is then invalidated by packages that extend `iterate(::Base.KeySet)`
        throw(InvalidIRError(job, unique(errors), explanations, callers))
    end

    return
end

function check_ir!(job, errors::Vector{IRError}, mod::LLVM.Module, relocs::Relocations,
                   explain=nothing, callers::IRCallers=IRCallers(),
                   externals::Set{String}=Set{String}())
    for f in mod.functions
        check_ir!(job, errors, f, relocs, explain, callers, externals)
    end
    check_constants!(job, errors, mod, relocs, callers)

    # custom validation
    append!(errors, Dynamic.validate_ir(job, mod, callers)::Vector{IRError})

    return errors
end

function check_ir!(job, errors::Vector{IRError}, f::LLVM.Function, relocs::Relocations,
                   explain=nothing, callers::IRCallers=IRCallers(),
                   externals::Set{String}=Set{String}())
    dl = f.parent.datalayout
    for bb in f.blocks, inst in bb.instructions
        nerrors = length(errors)
        if isa(inst, LLVM.CallInst)
            check_ir!(job, errors, inst, relocs, externals)
        elseif isa(inst, LLVM.LoadInst)
            check_ir!(job, errors, inst)
        end
        if (isa(inst, LLVM.LoadInst) || isa(inst, LLVM.StoreInst)) && is_binding_access(inst)
            binding = accessed_binding(inst, relocs, dl)
            if binding === nothing
                @safe_debug "Decoding the binding of a global access failed" inst bb=inst.parent
                push!(errors, (NONCONST_GLOBAL, backtrace(inst), nothing))
            else
                gr = binding.globalref
                push!(errors, (global_access_error(job, gr), backtrace(inst), gr))
            end
        end
        for i in nerrors+1:length(errors)
            record_callers!(callers, errors[i], inst)
            explain === nothing || explain(inst, errors[i])
        end
    end

    return errors
end

# Device code can only embed Julia values that are isbits, which are copied into the module,
# and Symbols and types, which are only compared and passed along. Any other value is only
# reachable through its host address, which most devices cannot dereference. A back-end can
# still let device code pass such an address along (see `is_opaque_constant`).
#
# Only relocations that are still symbolic during validation are checked: not those resolved
# before optimization (the `:bake` strategy), nor the addresses Julia 1.10 embeds itself.
is_device_constant(@nospecialize(value)) = isbits(value) || value isa Symbol || value isa Type

function check_constants!(@nospecialize(job::CompilerJob), errors::Vector{IRError},
                          mod::LLVM.Module, relocs::Relocations,
                          callers::IRCallers=IRCallers())
    Dynamic.uses_julia_runtime(job) && return errors
    for rec in relocs.records
        rec.kind === SlotSite && rec.target isa JuliaValueRef || continue
        value = rec.target.value
        is_device_constant(value) && continue
        # bindings are reported as accesses to a global
        value isa Core.Binding && continue
        gv = get(mod.globals, rec.name, nothing)
        gv === nothing && continue
        inst = Dynamic.is_opaque_constant(job, value) ? constant_read(job, gv) : constant_use(job, gv)
        inst === nothing && continue
        error = (UNSUPPORTED_CONSTANT, backtrace(inst), typeof(value))
        push!(errors, error)
        record_callers!(callers, error, inst)
    end
    return errors
end

# The loads of the word in a relocation slot, through casts and merges of the slot's address.
function slot_loads(slot::GlobalVariable)
    loads = LLVM.LoadInst[]
    seen = Set{LLVM.Value}()
    worklist = LLVM.Value[slot]
    while !isempty(worklist)
        address = pop!(worklist)
        address in seen && continue
        push!(seen, address)
        for use in address.uses
            user = use.user
            if user isa LLVM.LoadInst
                push!(loads, user)
            elseif user isa LLVM.ConstantExpr ||
                   (user isa LLVM.Instruction && forwarded_addresses(user) !== nothing)
                push!(worklist, user)
            end
        end
    end
    return loads
end

# The first instruction using the value loaded from a relocation slot, or `nothing`. Calls to
# declarations that are not intrinsics are left out: those are reported themselves.
function constant_use(@nospecialize(job::CompilerJob), slot::GlobalVariable)
    for load in slot_loads(slot), use in load.uses
        user = use.user
        if user isa LLVM.CallInst
            callee = user.called_operand
            callee isa LLVM.Function && isdeclaration(callee) &&
                !LLVM.isintrinsic(callee) && !Dynamic.isintrinsic(job, callee.name) &&
                continue
        end
        return user
    end
    return nothing
end

# The first instruction that does more with the value loaded from a relocation slot than
# pass it along, or `nothing`. Passing along is: casting it, merging it with other values,
# comparing it, converting it to an integer, storing it, returning it (its uses at the call
# sites are checked in turn) and handing it to a function defined in the module (as are the
# uses of that parameter).
#
# This reports reads in ordinary code, such as the length of a String constant. It is not a
# proof that the value is never read: a value that was stored and loaded again, or converted
# to an integer and back, is not followed, and neither is a slot address that is handed to a
# function before it is loaded from. It is not exact in the other direction either: a
# function that returns the value is followed to all of its callers, so a read of what it
# returns elsewhere is reported too.
function constant_read(@nospecialize(job::CompilerJob), slot::GlobalVariable)
    seen = Set{LLVM.Value}()
    worklist = LLVM.Value[slot_loads(slot)...]
    while !isempty(worklist)
        value = pop!(worklist)
        value in seen && continue
        push!(seen, value)
        for use in value.uses
            user = use.user
            if user isa LLVM.PHIInst || user isa LLVM.SelectInst ||
               user isa LLVM.BitCastInst || user isa LLVM.AddrSpaceCastInst ||
               user isa LLVM.FreezeInst
                push!(worklist, user)
            elseif user isa LLVM.PtrToIntInst || user isa LLVM.ICmpInst
                continue
            elseif user isa LLVM.StoreInst
                # stored, as opposed to stored through
                user.operands[2] == value && return user
            elseif user isa LLVM.RetInst
                f = LLVM.parent(LLVM.parent(user))
                for use in f.uses
                    call = use.user
                    call isa LLVM.CallInst && call.called_operand == f || return user
                    push!(worklist, call)
                end
            elseif user isa LLVM.CallInst
                callee = user.called_operand
                callee isa LLVM.Function || return user
                if isdeclaration(callee)
                    # calls to unknown functions are reported themselves
                    (LLVM.isintrinsic(callee) || Dynamic.isintrinsic(job, callee.name)) && return user
                else
                    params = LLVM.parameters(callee)
                    for (i, arg) in enumerate(LLVM.arguments(user))
                        arg == value || continue
                        # a variadic argument cannot be followed
                        i <= length(params) || return user
                        push!(worklist, params[i])
                    end
                end
            else
                return user
            end
        end
    end
    return nothing
end

const libjulia = Ref{Ptr{Cvoid}}(C_NULL)

function check_ir!(job, errors::Vector{IRError}, inst::LLVM.LoadInst)
    bt = backtrace(inst)
    src = inst.operands[1]
    if src isa ConstantExpr
        if src.opcode == LLVM.Opcode.BitCast
            src = src.operands[1]
        end
    end
    if src isa GlobalVariable
        name = src.name
        if startswith(name, "jlplt_")
            try
                rx = r"jlplt_(.*)_\d+_got"
                name = match(rx, name).captures[1]
                push!(errors, (LAZY_FUNCTION, bt, name))
            catch e
                @safe_debug "Decoding name of PLT entry failed" inst bb=inst.parent
                push!(errors, (LAZY_FUNCTION, bt, nothing))
            end
        end
    end
    return errors
end

# Codegen accesses a global at run time when it is not a defined constant in the job's world.
# Tell apart names that are undefined from globals that are defined but not constant.
function global_access_error(@nospecialize(job::CompilerJob), gr::GlobalRef)
    defined = Base.invoke_in_world(job.world, isdefined, gr.mod, gr.name)
    return defined ? NONCONST_GLOBAL : DELAYED_BINDING
end

const BINDING_VALUE_OFFSET = fieldoffset(Core.Binding, Base.fieldindex(Core.Binding, :value))

# Codegen reads and writes non-constant globals through a pointer to the binding's value,
# without calling into the runtime. Often nothing else gives the access away: Julia 1.10 does
# not check the read of a global that was assigned at compile time, and on targets that cannot
# throw, the check for an undefined value is lowered to an exception like any other. Codegen
# tags these accesses with a TBAA type it uses for nothing else.
is_binding_access(inst::LLVM.Instruction) = tbaa_type(inst) == "jtbaa_binding"

# The binding whose value a load or store accesses, or `nothing` if it cannot be identified.
function accessed_binding(inst::Union{LLVM.LoadInst,LLVM.StoreInst}, relocs::Relocations,
                          dl::LLVM.DataLayout)
    ptr = inst.pointer_operand
    offset = 0
    while true
        ptr = strip_pointer_casts(ptr)
        ptr isa LLVM.GetElementPtrInst ||
            (ptr isa ConstantExpr && ptr.opcode == LLVM.Opcode.GetElementPtr) || break
        delta = LLVM.constant_offset(Int, ptr, dl)
        delta === nothing && return nothing
        offset += delta
        ptr = ptr.operands[1]
    end

    obj = if ptr isa ConstantExpr && ptr.opcode == LLVM.Opcode.IntToPtr
        # a literal address, as emitted by Julia 1.10 or resolved from a relocation
        addr = first(ptr.operands)
        addr isa ConstantInt || return nothing
        ref = object_at(convert(UInt, addr) + (offset - BINDING_VALUE_OFFSET) % UInt, relocs)
        ref === nothing ? nothing : something(ref)
    elseif ptr isa LLVM.LoadInst && offset == BINDING_VALUE_OFFSET
        # a relocation slot
        ref = referenced_object(ptr, relocs)
        ref === nothing ? nothing : something(ref)
    else
        nothing
    end
    return obj isa Core.Binding ? obj : nothing
end

# the name of the TBAA type of a memory access, or `nothing`
function tbaa_type(inst::LLVM.Instruction)
    md = LLVM.metadata(inst)
    haskey(md, LLVM.MD_tbaa) || return nothing
    tag = md[LLVM.MD_tbaa]
    # struct-path tags are `!{base type, access type, offset}`, and types `!{name, ...}`
    ops = LLVM.operands(tag)
    length(ops) >= 2 || return nothing
    access = ops[2]
    access isa LLVM.MDNode || return nothing
    name = first(LLVM.operands(access))
    name isa LLVM.MDString || return nothing
    return convert(String, name)
end

# the contents of a constant string global, or `nothing`
function constant_string(val::LLVM.Value)
    while val isa LLVM.ConstantExpr
        val = first(val.operands)
    end
    val isa LLVM.GlobalVariable || return nothing
    init = val.initializer
    init === nothing && return nothing
    isstring(init) || return nothing
    return rstrip(String(init), '\0')
end

# Julia's codegen replaces an `llvmcall` of an intrinsic it doesn't know, e.g. one that was
# removed from LLVM, with a call to `jl_error`, deferring the error to run time.
function is_unknown_intrinsic_error(call::LLVM.CallInst)
    dest = call.called_operand
    dest isa LLVM.Function || return false
    dest.name in ("jl_error", "ijl_error") || return false
    args = call.arguments
    length(args) == 1 || return false
    return constant_string(args[1]) == "llvmcall only supports intrinsic calls"
end

function check_ir!(job, errors::Vector{IRError}, inst::LLVM.CallInst, relocs::Relocations,
                   externals::Set{String}=Set{String}())
    bt = backtrace(inst)
    dest = inst.called_operand
    if isa(dest, LLVM.Function)
        fn = dest.name

        # some special handling for runtime functions that we don't implement
        if fn == STATIC_ASSERT_MARKER
            push!(errors, (STATIC_ASSERTION, bt, static_assert_message(inst)))
        elseif is_unknown_intrinsic_error(inst)
            push!(errors, (UNKNOWN_INTRINSIC, bt, nothing))
        elseif fn == UNSUPPORTED_ALLOCATION_MARKER
            push!(errors, (UNSUPPORTED_ALLOCATION, bt, static_assert_message(inst)))
        elseif fn == "jl_get_binding_or_error" || fn == "ijl_get_binding_or_error"
            try
                m, sym = inst.arguments
                ref = referenced_object(sym, relocs)
                ref === nothing && error("Unknown binding")
                push!(errors, (DELAYED_BINDING, bt, something(ref)))
            catch e
                @safe_debug "Decoding arguments to jl_get_binding_or_error failed" inst bb=inst.parent
                push!(errors, (DELAYED_BINDING, bt, nothing))
            end
        elseif fn == "jl_reresolve_binding_value_seqcst" || fn == "ijl_reresolve_binding_value_seqcst" ||
               fn == "jl_get_binding_value_seqcst" || fn == "ijl_get_binding_value_seqcst"
            try
                # pry the binding from the IR
                ref = referenced_object(inst.arguments[1], relocs)
                ref === nothing && error("Unknown binding")
                gr = something(ref).globalref
                push!(errors, (global_access_error(job, gr), bt, gr))
            catch e
                @safe_debug "Decoding arguments to jl_reresolve_binding_value_seqcst failed" inst bb=inst.parent
                push!(errors, (DELAYED_BINDING, bt, nothing))
            end
        elseif startswith(fn, "tojlinvoke")
            try
                fun, args, nargs = inst.arguments
                ref = referenced_object(fun, relocs)
                ref === nothing && error("Unknown function")
                fun = something(ref)::Base.Function
                push!(errors, (DYNAMIC_CALL, bt, fun))
                # XXX: an invoke trampoline happens when codegen doesn't have access to code
                #      which suggests a GPUCompiler.jl bug. throw an error instead?
            catch e
                @safe_debug "Decoding arguments to jl_invoke failed" inst bb = inst.parent
                push!(errors, (DYNAMIC_CALL, bt, nothing))
            end
        elseif fn == "jl_invoke" || fn == "ijl_invoke"
            # most invokes are contained in a trampoline handled above,
            # but some direct ones remain (e.g., with `@nospecialize`)
            # XXX: this shouldn't be true on 1.12+ anymore; jl_invoke is always trampolined
            caller = inst.parent.parent
            if startswith(caller.name, "tojlinvoke")
                return
            end
            try
                fun, args, nargs, meth = inst.arguments
                ref = referenced_object(meth, relocs)
                ref === nothing && error("Unknown method instance")
                meth = something(ref)::Core.MethodInstance
                push!(errors, (DYNAMIC_CALL, bt, meth.def))
            catch e
                @safe_debug "Decoding arguments to jl_invoke failed" inst bb=inst.parent
                push!(errors, (DYNAMIC_CALL, bt, nothing))
            end
        elseif fn == "jl_apply_generic" || fn == "ijl_apply_generic"
            try
                f, args, nargs = inst.arguments
                ref = referenced_object(f, relocs)
                ref === nothing && error("Unknown function")
                f = something(ref)
                push!(errors, (DYNAMIC_CALL, bt, f))
            catch e
                @safe_debug "Decoding arguments to jl_apply_generic failed" inst bb=inst.parent
                push!(errors, (DYNAMIC_CALL, bt, nothing))
            end
        elseif fn == "jl_f_throw_methoderror"
            # from Julia 1.12, the inliner can turn a call into a throw through this builtin
            # for argument types that no method matches, instead of dispatching it at run
            # time
            try
                f = method_error_function(inst, relocs)
                f === nothing && error("Unknown function")
                push!(errors, (NO_METHOD, bt, something(f)))
            catch e
                @safe_debug "Decoding arguments to jl_f_throw_methoderror failed" inst bb=inst.parent
                push!(errors, (NO_METHOD, bt, nothing))
            end

        elseif fn == "jl_load_and_lookup" || fn == "ijl_load_and_lookup"
            try
                f_lib, f_name, hnd = inst.arguments
                name_value = constant_string(f_name)
                name_value === nothing && error("Unknown function name")
                push!(errors, (CCALL_FUNCTION, bt, String(name_value)))
            catch e
                @safe_debug "Decoding arguments to jl_load_and_lookup failed" inst bb=inst.parent
                push!(errors, (CCALL_FUNCTION, bt, nothing))
            end

        # detect calls to undefined functions
        elseif isdeclaration(dest) && !LLVM.isintrinsic(dest) && !Dynamic.isintrinsic(job, fn) &&
               !(fn in externals)
            # figure out if the function lives in the Julia runtime library
            if libjulia[] == C_NULL
                paths = filter(Libdl.dllist()) do path
                    name = splitdir(path)[2]
                    startswith(name, "libjulia")
                end
                libjulia[] = Libdl.dlopen(first(paths))
            end

            if Libdl.dlsym_e(libjulia[], fn) != C_NULL
                push!(errors, (RUNTIME_FUNCTION, bt, dest.name))
            else
                push!(errors, (UNKNOWN_FUNCTION, bt, dest.name))
            end
        end

    elseif isa(dest, InlineAsm)
        # let's assume it's valid ASM

    elseif isa(dest, ConstantExpr)
        # detect calls to literal pointers
        if dest.opcode == LLVM.Opcode.IntToPtr
            # extract the literal pointer
            ptr_arg = first(dest.operands)
            @compiler_assert isa(ptr_arg, ConstantInt) job
            ptr_val = convert(Int, ptr_arg)
            ptr = Ptr{Cvoid}(ptr_val)

            if !Dynamic.valid_function_pointer(job, ptr)
                # look it up in the Julia JIT cache
                frames = ccall(:jl_lookup_code_address, Any, (Ptr{Cvoid}, Cint,), ptr, 0)
                # XXX: what if multiple frames are returned? rare, but happens
                if length(frames) == 1
                    fn, file, line, linfo, fromC, inlined = last(frames)
                    push!(errors, (POINTER_FUNCTION, bt, fn))
                else
                    push!(errors, (POINTER_FUNCTION, bt, nothing))
                end
            end
        end
    end

    return errors
end

# The function that a call to `jl_f_throw_methoderror` has no method for, as `Some`, or
# `nothing`. Like other builtins, it takes its arguments in a frame, starting with that
# function. Julia's GC lowering shares one frame between all such calls in a function, and
# stores the arguments right before each call, so take the last store to its first slot.
function method_error_function(call::LLVM.CallInst, relocs::Relocations)
    frame = call.arguments[2]
    inst = call
    while (inst = LLVM.prev(inst)) !== nothing
        inst isa LLVM.StoreInst && inst.pointer_operand == frame || continue
        return referenced_object(inst.value_operand, relocs)
    end
    return nothing
end

## explanations

# Errors are found in the LLVM IR, but the user wrote Julia code. Trace an error back to the
# statement in the (optimized) Julia IR that codegen compiled it from, and describe that
# statement. Only debug information connects both: from Julia 1.14, codegen encodes the
# statement in the column of the innermost location of an instruction, while on earlier
# versions statements can only be matched by their source locations, which does not always
# identify a single statement.

# The functions codegen emitted, by the linkage name of their debug information.
function emitted_functions(mod::LLVM.Module, compiled)
    emitted = Dict{String,Any}()
    functions = mod.functions
    for entry in values(compiled)
        for name in (entry.func, entry.specfunc)
            name === nothing && continue
            name = name::String     # `compiled` holds entries of any type
            emitted[name] = entry
            # functions may have been renamed since, but not their debug information
            f = get(functions, name, nothing)
            f === nothing && continue
            sp = f.subprogram
            sp === nothing && continue
            linkage = sp.linkage_name
            linkage === nothing || (emitted[linkage] = entry)
        end
    end
    return emitted
end

# the Julia IR that codegen compiled a function from
function compiled_source(entry)
    src = get(entry, :src, nothing)
    src isa CodeInfo && return src
    isdefined(entry.ci, :inferred) || return nothing
    inferred = entry.ci.inferred
    inferred isa CodeInfo && return inferred
    inferred isa Union{String,Vector{UInt8}} || return nothing
    return Base._uncompressed_ir(entry.ci, inferred)
end

# the lines of a statement and of the calls it was inlined into, innermost first
@static if VERSION >= v"1.12-"
    function statement_lines(src::CodeInfo, @nospecialize(def), pc::Int)
        nodes = Base.IRShow.buildLineInfoNode(src.debuginfo, def, pc)
        return Int[node.line for node in Iterators.reverse(nodes)]
    end
else
    function statement_lines(src::CodeInfo, @nospecialize(def), pc::Int)
        lines = Int[]
        idx = src.codelocs[pc]
        while idx > 0
            node = src.linetable[idx]
            push!(lines, node.line)
            idx = node.inlined_at
        end
        return lines
    end
end

# The statement that an error originates from, as `(description, :exact)` or
# `(description, :likely)`, or as `(descriptions, :ambiguous)`; `nothing` if not found.
function explain_error(inst::LLVM.Instruction, (kind, bt, meta)::IRError, emitted,
                       world::UInt)
    kind in (DYNAMIC_CALL, NO_METHOD) || return nothing
    method_error = kind == NO_METHOD

    # find the function that codegen emitted this code in, and the lines leading up to it
    loc = inst.debug_location
    loc === nothing && return nothing
    pc = Int(loc.column)
    lines = Int[]
    entry = nothing
    while loc !== nothing
        push!(lines, loc.line)
        scope = loc.scope
        name = scope isa LLVM.DISubprogram ? scope.linkage_name : nothing
        entry = name === nothing ? nothing : get(emitted, name, nothing)
        entry === nothing || break
        loc = loc.inlined_at
    end
    entry === nothing && return nothing
    src = compiled_source(entry)
    src === nothing && return nothing
    def = entry.ci.def
    mi = def isa MethodInstance ? def : def.def  # an `ABIOverride`

    if 0 < pc <= length(src.code)
        description = describe_call(src, mi, pc, meta, world; method_error)
        description === nothing || return (description, :exact)
    end
    candidates = filter(pc -> statement_lines(src, mi, pc) == lines, eachindex(src.code))
    # prefer statements that match what was identified in the LLVM IR
    descriptions = String[]
    for strict in (true, false)
        for pc in candidates
            description = describe_call(src, mi, pc, meta, world; strict, method_error)
            description === nothing || push!(descriptions, description)
        end
        isempty(descriptions) || break
    end
    unique!(descriptions)
    isempty(descriptions) && return nothing
    return length(descriptions) == 1 ? (only(descriptions), :likely) :
                                       (descriptions, :ambiguous)
end

function value_type(src::CodeInfo, mi::MethodInstance, @nospecialize(x), world::UInt)
    if x isa Core.SSAValue
        return CC.widenconst(src.ssavaluetypes[x.id])
    elseif x isa Core.Argument
        src.slottypes === nothing || return CC.widenconst(src.slottypes[x.n])
        return fieldtype(mi.specTypes, x.n)
    end
    value = constant_value(x, world)
    return value === nothing ? Any : Core.Typeof(something(value))
end

# the global that an operand reads, if it is one. Julia 1.14 reads globals in optimized IR
# through the binding partition the access was resolved to.
function global_read(@nospecialize(x))
    x isa GlobalRef && return x
    @static if isdefined(Base, :partition_owner)
        x isa Core.BindingPartition && return Base.partition_owner(x).globalref
    end
    return nothing
end

# the value of a constant operand, if it is one
function constant_value(@nospecialize(x), world::UInt)
    gr = global_read(x)
    if gr !== nothing
        Base.invoke_in_world(world, isdefined, gr.mod, gr.name) &&
            Base.invoke_in_world(world, isconst, gr.mod, gr.name) || return nothing
        return Some(Base.invoke_in_world(world, getglobal, gr.mod, gr.name))
    elseif x isa QuoteNode
        return Some(x.value)
    elseif x isa Union{Core.SSAValue,Core.Argument,Expr}
        return nothing
    end
    return Some(x)
end

is_throw_methoderror(@nospecialize(f)) =
    isdefined(Core, :throw_methoderror) && f === Core.throw_methoderror

# Describe a call that is dispatched at run time, to `callee` if that was identified. When
# `strict`, the call has to be to that callee, instead of possibly being to it. With
# `method_error`, describe the call that a `Core.throw_methoderror(f, args...)` statement
# throws for instead.
function describe_call(src::CodeInfo, mi::MethodInstance, pc::Int, @nospecialize(callee),
                       world::UInt; strict::Bool=false, method_error::Bool=false)
    stmt = src.code[pc]
    # separate checks, so that inference narrows `stmt` to an `Expr`
    stmt isa Expr || return nothing
    stmt.head === :call || return nothing
    call = stmt.args
    if method_error
        thrower = constant_value(call[1], world)
        thrower !== nothing && is_throw_methoderror(something(thrower)) || return nothing
        call = call[2:end]
    end
    f = constant_value(call[1], world)
    if callee !== nothing
        f === nothing && strict && return nothing
        f === nothing || something(f) === callee || return nothing
    end
    args = join(("::$(latest_string(value_type(src, mi, arg, world)))" for arg in call[2:end]),
                ", ")
    if f !== nothing
        something(f) isa Core.Builtin && return nothing
        return "$(latest_string(something(f)))($args)"
    end
    # a non-constant callee, e.g., one read from a global
    callee = call[1]
    T = value_type(src, mi, callee, world)
    gr = callee isa Core.SSAValue ? global_read(src.code[callee.id]) : global_read(callee)
    name = gr === nothing ? "the callee" : string(gr)
    return "$name($args), with $name::$(latest_string(T))"
end

# helper function to check for illegal values in an LLVM module
function check_ir_values(mod::LLVM.Module, predicate, msg="value";
                         callers::IRCallers=IRCallers())
    errors = IRError[]
    for fun in mod.functions, bb in fun.blocks, inst in bb.instructions
        if predicate(inst) || any(predicate, inst.operands)
            bt = backtrace(inst)
            # snapshot to a string: the error may outlive the module, and showing a
            # disposed LLVM value segfaults
            push!(errors, (msg, bt, string(inst)))
            record_callers!(callers, errors[end], inst)
        end
    end
    return errors
end
## shorthand to check for illegal value types
function check_ir_values(mod::LLVM.Module, T_bad::LLVMType; callers::IRCallers=IRCallers())
    check_ir_values(mod, val -> val.value_type == T_bad, "use of $(string(T_bad)) value";
                    callers)
end
