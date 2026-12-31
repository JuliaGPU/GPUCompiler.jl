# the LLVM toolchain that optimizes GPU code and generates machine code
#
# Julia's code generator always emits IR into Julia's LLVM. With the default `julia`
# toolchain, that library also optimizes the IR, and external back-ends (e.g.
# NVPTX_LLVM_Backend_jll) generate code. With the `llvmgpu` toolchain, the linked module of a
# top-level GPU job moves to libLLVMGPU, a newer LLVM with GPU back-ends from LLVMGPU_jll,
# which runs the rest of the pipeline: optimization, `finish_ir!`, validation, and code
# generation unless libNVVM, the Khronos SPIR-V translator or Metal does that.
#
# Back-ends choose a toolchain through the `toolchain` field of their target, so one process
# can use both. The `toolchain` preference is the user's choice, and overrides all of them.

import JuliaIR
import LLVMGPU_jll

const TOOLCHAINS = (:julia, :llvmgpu)

const toolchain_preference = let str = @load_preference("toolchain", nothing)
    str === nothing || Symbol(str) in TOOLCHAINS ||
        error("Invalid toolchain preference $(repr(str)); expected \"julia\" or \"llvmgpu\"")
    str === nothing ? nothing : Symbol(str)
end

# Julia's GC lowering crashes on JuliaIR's code on these versions (JuliaLang/julia#62899), so
# only use `llvmgpu` there when the user asks for it.
const llvmgpu_supported =
    !(Sys.islinux() && Sys.ARCH === :aarch64 && v"1.12-" <= VERSION < v"1.13.5")

# the toolchain to use when a back-end requests `toolchain`
function select_toolchain(toolchain::Symbol)
    toolchain in TOOLCHAINS ||
        throw(ArgumentError("Unknown toolchain $(repr(toolchain)); expected :julia or :llvmgpu"))
    toolchain_preference === nothing || return toolchain_preference
    return llvmgpu_supported ? toolchain : :julia
end


# Julia's LLVM. looking it up by name takes a lock, see below.
const julia_library = LLVM.Library(:julia)


## libLLVMGPU

const llvmgpu_lock = ReentrantLock()

# Call `f` while no other task uses the global state of libLLVMGPU: mainly its command-line
# options, which affect the creation of target machines and code generation.
#
# Before Julia 1.12, our callers can hold Julia's codegen lock. Always take that lock first:
# a task that holds `llvmgpu_lock` may need it to compile a method, which would deadlock with
# a task that holds it and waits for `llvmgpu_lock`.
@locked function with_llvmgpu_lock(f)
    @lock llvmgpu_lock f()
end

# the library, once loaded in this process. reading it must not wait for another task, as
# compilations do so while holding Julia's codegen lock (see `@locked`).
mutable struct LLVMGPUState
    @atomic library::Union{Nothing,LLVM.Library}
end
const llvmgpu_state = LLVMGPUState(nothing)

# libLLVMGPU, registered with LLVM.jl and initialized on first use
function llvmgpu_library()
    lib = @atomic :acquire llvmgpu_state.library
    lib === nothing || return lib
    return with_llvmgpu_lock(load_llvmgpu)
end
function load_llvmgpu()
    lib = @atomic :acquire llvmgpu_state.library
    lib === nothing || return lib
    lib = LLVM.register_library!(:gpu, LLVMGPU_jll.libLLVMGPU)
    # we rely on the command-line options and back-end behavior of this version
    lib.version.major == 23 ||
        error("The llvmgpu toolchain requires LLVM 23, but $(lib.path) is LLVM $(lib.version)")
    initialize_llvm(lib)
    @atomic :release llvmgpu_state.library = lib
    return lib
end

# whether `lib` is libLLVMGPU
is_llvmgpu(lib::LLVM.Library=LLVM.library()) =
    lib === @atomic :acquire llvmgpu_state.library

# whether `job` moves to libLLVMGPU. nested jobs don't, but are linked into one that does.
uses_llvmgpu(@nospecialize(job::CompilerJob)) =
    job.config.toplevel && is_llvmgpu(Dynamic.llvm_library(job.config.target))


## moving modules

# Run `f`, disposing of the context of libLLVMGPU that `llvmgpu_context` created for it. Only
# some jobs move to libLLVMGPU, which isn't known before compiling them.
function with_llvmgpu_context(f)
    ctx = Ref{Union{Nothing,Context}}(nothing)
    try
        task_local_storage(f, :GPUCompiler_llvmgpu_context, ctx)
    finally
        if ctx[] !== nothing
            LLVM.activate(ctx[])
            dispose(ctx[])
        end
    end
end

# The context of libLLVMGPU that belongs to the innermost `JuliaContext` block of this task.
function llvmgpu_context()
    ctx = get(task_local_storage(), :GPUCompiler_llvmgpu_context,
              nothing)::Union{Nothing,Base.RefValue{Union{Nothing,Context}}}
    ctx === nothing &&
        error("No context of libLLVMGPU; compile inside a `JuliaContext() do ... end` block, which owns the resulting IR")
    if ctx[] === nothing
        ctx[] = Context(; library=llvmgpu_library())
        # contexts have to be deactivated in reverse order, but this one can outlive others
        # that the caller has activated, so only activate it when needed
        LLVM.deactivate(ctx[])
    end
    return ctx[]::Context
end

# Move `ir` to the context of libLLVMGPU, disposing of the original.
function move_to_llvmgpu!(ir::LLVM.Module)
    ctx = llvmgpu_context()

    # LLVM reads the bitcode of older versions. the module keeps its datalayout: optimization
    # relies on Julia's non-integral address spaces until `RemoveNIPass`, and the layout of
    # types like `Int128` has to match the host's.
    input = bitcode(ir)
    mod = context!(() -> parse(LLVM.Module, input), ctx)
    dispose(ir)
    return mod
end

# call `f(args...)` in the context of `ir`, which can belong to libLLVMGPU
in_context(f, ir::LLVM.Module, args...) =
    is_llvmgpu(ir.library) ? context!(() -> f(args...), context(ir)) : f(args...)


## code generation

# generate code for `mod`, a module of libLLVMGPU, using its back-end for the job's target
function llvmgpu_emit(@nospecialize(job::CompilerJob), mod::LLVM.Module,
                      format::LLVM.CodeGenFileType.T)
    # generating code for an invalid module aborts the process
    verify(mod)

    with_llvmgpu_lock() do
        with_llvm_machine(job.config.target) do tm
            # code generation mutates the module, which is also returned as `meta.ir`
            @dispose mod=copy(mod) begin
                set_subtarget_attributes!(mod, tm)
                LLVM.emit(tm, mod, format)
            end
        end
    end
end

# like `llc`, make functions use the target machine's processor and features unless they
# specify their own. done late, because functions with different attributes don't inline.
function set_subtarget_attributes!(mod::LLVM.Module, tm::LLVM.TargetMachine)
    for f in mod.functions
        isdeclaration(f) && continue
        attrs = f.function_attributes
        for (kind, value) in ("target-cpu" => tm.cpu, "target-features" => tm.features)
            isempty(value) || haskey(attrs, kind) ||
                push!(attrs, StringAttribute(kind, value))
        end
    end
    return
end
