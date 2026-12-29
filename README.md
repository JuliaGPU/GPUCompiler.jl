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


## Interface

GPUCompiler's interface consists of the documented uses of its exported and `public` names. Other
functions are internal, without a guarantee of compatibility. Back-ends work with three groups:

- **Targets** describe the code to generate. Most back-ends use one from GPUCompiler, such as
  `PTXCompilerTarget`, but packages can define a subtype of `AbstractCompilerTarget` and
  implement `llvm_triple`, `llvm_machine` and similar functions for it.
- **Back-ends** define a subtype of `AbstractCompilerParams`, and add methods for their
  `CompilerJob`s to functions that describe the platform (most need `runtime_module`; others
  include `method_tables`, `kernel_state_type` and `uses_exception_sites`) or that process the
  code (see below).
- **Launching a kernel** involves calling GPUCompiler: `cached_lookup` to reuse the kernel that an
  earlier launch looked up, `cached_results` to find what was compiled for a job before, possibly
  in another session, and `compile` if there is nothing. Call `run_compile_hook`
  whenever looking up a kernel, so that reflection also sees cached ones. Loading the code involves
  `resolved_relocations` or `resolved_relocation_table`, which return the addresses it needs. For
  reflection, there are `code_llvm` and similar functions.

Functions that process the code run in the following order:

| Function | Runs | On |
|:---------|:-----|:---|
| `prepare_job!` | before generating code | every job |
| `finish_module!` | after generating LLVM IR | every job |
| `link_libraries!` | before linking device libraries, and again after lowering allocations (if optimizing, and not using Julia's runtime) | top-level jobs with `libraries` |
| `prepare_device_ir!` | after linking, and again when more code is linked later | top-level jobs, library functions |
| `finish_linked_module!` | after `prepare_device_ir!`, before optimization | top-level jobs |
| `legalize_device_ir!` | after optimizing Julia's code (if optimizing), before lowering allocations | top-level jobs with `libraries`, library functions |
| `optimize_module!` | after the optimization pipeline | top-level jobs with `optimize` |
| `finish_ir!` | before validation and generating machine code | top-level jobs, and other kernels in their module |
| `validate_ir` | after GPUCompiler's own checks | top-level jobs with `validate` |

Names like `libraries` refer to options of the `CompilerConfig`. A job is top-level unless it is
compiled as part of another one, like the functions of the GPU runtime and those requested with
`deferred_codegen`.

Some of these functions also have a method for the target. A back-end's method replaces that
one, so it should usually call it using `invoke`. See the docstring of `finish_module!` for an
example.

Some packages need more control, and use or override internals such as `emit_llvm`, `mcgen`,
`optimize!` or the functions that build the optimization pipeline. Please open an issue if the
interface lacks something you need.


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
of Julia. Select it with a preference, and restart Julia:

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
`GPUCompiler.llvm_library(::MyTarget) = GPUCompiler.toolchain_library()`.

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
