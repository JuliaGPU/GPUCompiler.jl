# GPUCompiler.jl

*Reusable compiler infrastructure for Julia GPU backends.*

| **Build Status**                                                                                   | **Coverage**                    |
|:--------------------------------------------------------------------------------------------------:|:-------------------------------:|
| [![][buildkite-img]][buildkite-url] [![][gha-img]][gha-url] [![PkgEval][pkgeval-img]][pkgeval-url] | [![][codecov-img]][codecov-url] |

[buildkite-img]: https://badge.buildkite.com/512eb7dd35ca5b427ddf3240e2b4b3022f0c4f9925f1bdafa8.svg?branch=main
[buildkite-url]: https://buildkite.com/julialang/gpucompiler-dot-jl

[gha-img]: https://github.com/JuliaGPU/GPUCompiler.jl/actions/workflows/Test.yml/badge.svg?branch=main
[gha-url]: https://github.com/JuliaGPU/GPUCompiler.jl/actions?query=workflow%3ACI

[pkgeval-img]: https://juliaci.github.io/NanosoldierReports/pkgeval_badges/G/GPUCompiler.svg
[pkgeval-url]: https://juliaci.github.io/NanosoldierReports/pkgeval_badges/G/GPUCompiler.html

[codecov-img]: https://codecov.io/gh/JuliaGPU/GPUCompiler.jl/branch/main/graph/badge.svg
[codecov-url]: https://codecov.io/gh/JuliaGPU/GPUCompiler.jl

This package offers reusable compiler infrastructure and tooling for
implementing GPU compilers in Julia. **It is not intended for end users!**
Instead, you should use one of the packages that builds on GPUCompiler.jl, such
as [CUDA.jl](https://github.com/JuliaGPU/CUDA.jl), [AMDGPU.jl](https://github.com/JuliaGPU/AMDGPU.jl), [Reactant.jl](https://github.com/EnzymeAD/Reactant.jl), [Metal.jl](https://github.com/JuliaGPU/Metal.jl), [oneAPI.jl](https://github.com/JuliaGPU/oneAPI.jl), or [OpenCL.jl](https://github.com/JuliaGPU/OpenCL.jl).


## Development

### Device libraries

A kernel can call Julia functions from the GPU runtime and functions from vendor bitcode
such as NVIDIA's libdevice. List the libraries in the order GPUCompiler should search them.
For example, this back-end also exports a Julia implementation of `my_exp_f16`.

```julia
GPUCompiler.device_libraries(job::MyJob) =
    (GPUCompiler.runtime_library(MyRuntime),
     GPUCompiler.JuliaLibrary(:half_math, [
         GPUCompiler.DeviceLibraryMethod(half_exp, Float16, (Float16,);
                                         llvm_name="my_exp_f16")]),
     GPUCompiler.BitcodeLibrary(:libdevice, "/path/to/libdevice.bc"))
```

GPUCompiler imports the definitions the kernel needs, follows their dependencies across
libraries and optimizes the result together. Use `prepare_device_ir!` to set target
attributes or fold queries such as libdevice's `__nvvm_reflect`.

Some calls are best introduced after optimization. For example, LLVM can vectorize calls to
`llvm.sin.f32`, but NVPTX can't select the resulting `llvm.sin.v4f32`. A back-end can use
`legalize_device_ir!` to replace it with four calls to `__nv_sinf`. GPUCompiler then searches
the same libraries for the new calls.

Library selection must depend only on the job configuration. Changing a library doesn't
invalidate kernels that already use it.

### Testing

GPUCompiler.jl's own test suite runs on GitHub Actions. In addition, Buildkite runs the test
suites of the GPU back-ends that build on GPUCompiler (CUDA.jl, AMDGPU.jl, Metal.jl, oneAPI.jl
and OpenCL.jl) against the version of GPUCompiler being tested. These back-end tests run on
dedicated hardware, of which there is little, so they are skipped where possible:

- On pull requests, each back-end is only tested when the changes can affect it. Changes to
  back-end-specific code (e.g. `src/metal.jl`) only test that back-end, changes to other
  files in `src/`, `ext/`, `Project.toml` or the CI configuration test all back-ends, and
  changes that only touch tests, documentation or GitHub workflows test none.
- Draft pull requests do not test any back-end, unless asked to by name (see below).
- Pushes to `main`, and tags, test all back-ends.
- On pull requests, oneAPI.jl's tests skip GPUArrays' test suite, which OpenCL.jl's tests also
  run on SPIR-V. Pushes to `main`, and tags, run it on oneAPI.jl as well.

This selection can be overridden by adding one of the following tags to the message of the
last commit of a pull request:

| Tag                  | Effect                                                             |
|:-------------------- |:------------------------------------------------------------------ |
| `[only metal]`       | Test only the listed back-ends, regardless of the files changed, and also on draft pull requests. Multiple back-ends can be listed, e.g., `[only cuda, amdgpu]`. |
| `[skip amdgpu]`      | Do not test the listed back-ends, even when the changes affect them. |
| `[run all]`          | Test all back-ends, regardless of the files changed.               |
| `[skip tests]`       | Do not test any back-end.                                          |

Back-ends are named `cuda`, `amdgpu`, `metal`, `oneapi` and `opencl` (all lowercase), or by
their target: `ptx` for CUDA.jl, `gcn` for AMDGPU.jl, and `spirv` for both oneAPI.jl and
OpenCL.jl.

Each back-end is also tested with the `llvmgpu` toolchain (see below). Use `llvmgpu` as the
name of a back-end to select or skip only those tests, e.g., `[only llvmgpu]`.


## LLVM toolchain

By default, GPUCompiler optimizes code with the LLVM that ships with Julia. The experimental
`llvmgpu` toolchain uses libLLVMGPU instead, a newer LLVM that is the same on every version
of Julia. Back-ends can select it for their users by setting the `toolchain` field of their
target:

```julia
PTXCompilerTarget(; cap=v"8.0", toolchain=:llvmgpu)
```

This is ignored on AArch64 Linux with Julia 1.12 up to 1.13.4, where the toolchain triggers a
bug in Julia.

Users can select a toolchain with a preference, `"llvmgpu"` or `"julia"`, which overrides the
choice of every back-end. Restart Julia after setting it:

```julia
using Preferences, GPUCompiler
set_preferences!(GPUCompiler, "toolchain" => "llvmgpu")
```

Julia still generates IR with its own LLVM. Once a PTX, GCN, SPIR-V, Metal or BPF module is
linked, it moves to libLLVMGPU, which optimizes it using
[JuliaIR.jl](https://github.com/JuliaCompilers/JuliaIR.jl)'s ports of Julia's passes and
generates machine code. libNVVM, the Khronos SPIR-V translator and Metal still generate their
own code, from the IR that libLLVMGPU optimized. Code for other targets, like the host, stays
with Julia's LLVM. A target defined in another package can move too, by defining
`GPUCompiler.llvm_library(::MyTarget) = GPUCompiler.toolchain_library()`, or
`toolchain_library(:llvmgpu)` to do so by default.

IR can only be used with the LLVM library it belongs to, by activating its context. The
do-block form of `compile` does so for either toolchain:

```julia
entry = GPUCompiler.compile(:obj, job) do obj, meta
    meta.entry.name
end
```

When calling `compile(target, job)` in a `JuliaContext() do ... end` block instead, only use
the resulting IR inside `LLVM.context!(LLVM.context(ir)) do ... end`. Hooks that run during or
after optimization, like `optimize_module!` and `finish_ir!`, are called with that context
active.

To run the test suite with this toolchain, set the preference in `test/LocalPreferences.toml`,
or in `LocalPreferences.toml` on Julia 1.10 and 1.11.


### Compiler development with Revise.jl

Back-ends can run their compiler in the world they were loaded in (see
`GPUCompiler.compiler_world`), so that packages loaded later don't make it recompile. That
also hides changes made to the compiler with Revise.jl. To see them, call
`GPUCompiler.unfreeze_compiler!()`, which makes every back-end run its compiler in the world
of the caller for the rest of the session. Changes then apply to the compilations that start
after them, but code that was compiled before is still reused, so check a change with kernels
that weren't compiled yet, or in a new session.
