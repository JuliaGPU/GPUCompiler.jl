# Emulating `Float64`

On targets without double precision, kernels can still use `Float64` and math functions
that Base implements in Julia. The back-end supplies a library of integer routines and
asks GPUCompiler to rewrite operations on `Float64` to call them.

```julia
using GPUCompiler.SoftFloat: softfloat_library, legalize!

GPUCompiler.device_libraries(job::MyJob) =
    (GPUCompiler.runtime_library(MyRuntime), softfloat_library())

GPUCompiler.legalize_device_ir!(job::MyJob, mod::LLVM.Module) = legalize!(job, mod)
```

If the back-end also supports devices with native double precision, use the same target
check in both hooks. For SPIR-V, use the LLVM back-end. The Khronos translator rejects
integer widths such as `i11` that LLVM can introduce when optimizing the arithmetic.

The back-end also needs to accept `Float64` arrays, report that it supports the type, and keep
its own math functions from calling double-precision built-ins, as SPIRVIntrinsics.jl does.

Base's `sin`, `cos` and `tan` reduce large arguments using 128-bit integers. On targets that
can't lower those, override `Base.Math.paynehanek(::Float64)`
in the device method table with [`GPUCompiler.SoftFloat.paynehanek`](paynehanek.jl).

## How a kernel adds two values

After optimization, [`legalize!`](legalize.jl) replaces `fadd` with a call. Keeping the
original types lets it rewrite one instruction at a time without changing the types
its users expect.

```llvm
%sum = call double @gpu_softfloat_add64(double %a, double %b)
```

It then rebuilds the module, replacing `double` with `i64` in signatures, aggregates,
constants, globals and attributes. The bits stay the same. The call now matches the
integer routine exported by [`softfloat_library()`](provider.jl).

```llvm
%sum = call i64 @gpu_softfloat_add64(i64 %a, i64 %b)
```

GPUCompiler applies the same rewrite to Julia functions it imports later. Calls with a
binary64 signature must resolve to a definition in the module or a Julia library whose
signature we can rewrite too. Indirect calls and inline assembly with that signature
are unsupported, as are `frem` and atomic arithmetic on `double`. Modules that need
rewriting can't contain global aliases or indirect functions (`ifunc`), and their functions
can't use LLVM attributes to request flushing subnormals to zero.

`muladd` may round once or twice. If nothing else uses the product, legalization calls the
`fma` routine, which is faster than multiplying and adding separately.

GPUCompiler imports each routine from the first library that provides it. A back-end can
override individual routines by listing its own library before `softfloat_library()`.
Replacements must preserve the binary64 semantics LLVM relied on during optimization.

The library inlines comparisons, sign operations, rounding and most conversions. Arithmetic
and narrowing conversions take 79 to 444 LLVM instructions each, so callers share them.

## Arithmetic and rounding

[`SoftFloat64`](binary64/types.jl) has the bit representation of `Float64`. Its methods
use integers up to 64 bits wide. A product of two 53-bit significands can take 106 bits,
so [`U128`](uint128.jl) holds the full product in two words. This lets `fma` add the
third operand before rounding, even when it nearly cancels the product.

[`round_pack`](binary64/rounding.jl) rounds once, after shifting into the subnormal range
if necessary. Arithmetic defaults to round-to-nearest, ties to even. The Julia methods also
accept a rounding mode, e.g. `+(a, b, RoundUp)`. The device library uses the default for
arithmetic and supports signed zeros, gradual underflow and infinities. Arithmetic
canonicalizes NaN results to `0x7ff8000000000000`. Sign operations preserve NaN payloads.
The library doesn't track floating-point exception flags.

[Conversions](binary64/conversions.jl) to `Float16` and `BFloat16` round directly to
avoid double rounding through `Float32`. Widening reads the bits of `Float16`, `BFloat16`
and `Float32` inputs so that even a device that flushes subnormals to zero can preserve them.

The arithmetic in `binary64/` and `uint128.jl` depends only on Base. This lets
[`test/softfloat.jl`](../../test/softfloat.jl) compare the routines directly with native
arithmetic. The library implements only part of Julia's number interface. For example,
it provides `unsafe_trunc` but no checked integer conversions.

## Provenance

The arithmetic and reciprocal tables come from
[Berkeley SoftFloat 3e](https://github.com/ucb-bar/berkeley-softfloat-3) (BSD-3-Clause)
via [metal-softfloat](https://github.com/guyfischman/metal-softfloat/tree/8b6c592e2e383040fe2778bed8dda7904df284b1)
(MIT). The Payne-Hanek reduction is adapted from Julia's `base/special/rem_pio2.jl` (MIT).
See the [license notices](../../LICENSES/).
