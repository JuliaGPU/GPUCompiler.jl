using ParallelTestRunner
import GPUCompiler, LLVM

const init_code = quote
    using GPUCompiler, LLVM, LLVM.IR, LLVM.Build, LLVM.Passes, LLVM.ORC
    using SPIRV_LLVM_Backend_jll, SPIRV_LLVM_Translator_jll, SPIRV_Tools_jll
    using LLVMDowngrader_jll
    using NVPTX_LLVM_Backend_jll
    using AMDGPU_LLVM_Backend_jll
    using CUDA_Compiler_jll
    import NVVM
    using ScopedValues: with

    # include all helpers
    include(joinpath(@__DIR__, "helpers", "runtime.jl"))
    for file in readdir(joinpath(@__DIR__, "helpers"))
        if endswith(file, ".jl") && file != "runtime.jl"
            include(joinpath(@__DIR__, "helpers", file))
        end
    end
    using FileCheck
end

testsuite = find_tests(@__DIR__)
# files that aren't tests: helpers, a package used by a test, and an application that is
# compiled by a separate CI job
filter!(((name, _),) -> !startswith(name, r"helpers/|prebuilt/|trim/"), testsuite)
args = parse_args(ARGS)

# only decide which tests to run by default here; selecting a test by name runs it regardless.
# tests that need something that may not be available check for that themselves.
if filter_tests!(testsuite, args)
    if LLVM.is_asserts()
        # GCN's non-zero stack address space triggers LLVM assertions
        @warn "LLVM with assertions; skipping GCN tests"
        delete!(testsuite, "gcn")
    end
end

runtests(GPUCompiler, args; testsuite, init_code)
