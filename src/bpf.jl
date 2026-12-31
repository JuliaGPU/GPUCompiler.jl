# implementation of the GPUCompiler interfaces for generating eBPF code

## target

export BPFCompilerTarget

"""
BPFCompilerTarget(; function_pointers=1:1000)

A target for the BPF virtual machine of the Linux kernel. `function_pointers` are the numbers
of the helper functions that code can call.
"""
Base.@kwdef struct BPFCompilerTarget <: AbstractCompilerTarget
    function_pointers::UnitRange{Int}=1:1000 # set of valid function "pointers"
end

llvm_triple(::BPFCompilerTarget) = "bpf-bpf-bpf"
# spell out the alignment of i128, whose default differs between versions of LLVM
llvm_datalayout(::BPFCompilerTarget) =
    "e-m:e-p:64:64-i64:64-i128:$(8 * Base.datatype_alignment(Int128))-n32:64-S128"

llvm_library(::BPFCompilerTarget) = toolchain_library()

function llvm_machine(target::BPFCompilerTarget)
    triple = llvm_triple(target)
    t = lookup_target(triple)
    t === nothing && return nothing

    cpu = ""
    feat = ""
    tm = LLVM.TargetMachine(t, triple; cpu, features=feat)
    LLVM.asm_verbosity!(tm, true)

    return tm
end


## job

const bpf_intrinsics = () # TODO
isintrinsic(::CompilerJob{BPFCompilerTarget}, fn::String) = in(fn, bpf_intrinsics)

valid_function_pointer(job::CompilerJob{BPFCompilerTarget}, ptr::Ptr{Cvoid}) =
    reinterpret(UInt, ptr) in job.config.target.function_pointers
