using ParallelTestRunner
using Test
import GPUCompiler, LLVM
using GPUCompiler, LLVM
using SPIRV_LLVM_Backend_jll, SPIRV_LLVM_Translator_jll, SPIRV_Tools_jll
using NVPTX_LLVM_Backend_jll
using AMDGPU_LLVM_Backend_jll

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
# an application that is compiled by a separate CI job, and a package used by a test
filter!(((name, _),) -> !startswith(name, r"trim/|prebuilt/"), testsuite)
args = parse_args(ARGS)

# captured variables that get boxed (`Core.Box`) lose their type
if isdefined(Test, :detect_closure_boxes)
    testsuite["closure_boxes"] = quote
        @test Test.detect_closure_boxes(GPUCompiler, GPUCompiler.Runtime) == []
    end
end

if filter_tests!(testsuite, args)
    helperkeys = String[]
    for key in collect(keys(testsuite))
        startswith(key, "helpers/") && push!(helperkeys, key)
    end
    for key in helperkeys
        delete!(testsuite, key)
    end

    if LLVM.is_asserts()
        @warn "LLVM with assertions; skipping GCN tests"
        delete!(testsuite, "gcn")
    end
    if VERSION < v"1.11"
        @warn "Julia 1.11+ required for precompile tests; skipping"
        delete!(testsuite, "ptx/precompile")
        delete!(testsuite, "native/precompile")
    end
    if !SPIRV_LLVM_Backend_jll.is_available() || !SPIRV_LLVM_Translator_jll.is_available() || !SPIRV_Tools_jll.is_available()
        @warn "SPIRV back-end not available; skipping SPIRV tests"
        for key in collect(keys(testsuite))
            startswith(key, "spirv") && delete!(testsuite, key)
        end
    end
    if !NVPTX_LLVM_Backend_jll.is_available()
        @warn "NVPTX back-end not available; skipping PTX tests"
        for key in collect(keys(testsuite))
            startswith(key, "ptx") && delete!(testsuite, key)
        end
    end
    # (with the llvmgpu toolchain, libLLVMGPU generates the code)
    if !AMDGPU_LLVM_Backend_jll.is_available() && GPUCompiler.TOOLCHAIN !== :llvmgpu
        @warn "AMDGPU back-end not available; skipping GCN tests"
        delete!(testsuite, "gcn")
    end
end

runtests(GPUCompiler, args; testsuite, init_code)
