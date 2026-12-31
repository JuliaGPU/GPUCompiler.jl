# Run kernels with emulated Float64 through the native JIT.

using GPUCompiler.SoftFloat: softfloat_library
using LLVM, Test

module SoftFloatFixtures
soft_widen16(a::UInt64, b::UInt64) =
    reinterpret(UInt64, Float64(reinterpret(Float16, a % UInt16)))
soft_widen32(a::UInt64, b::UInt64) =
    reinterpret(UInt64, Float64(reinterpret(Float32, a % UInt32)))
soft_add(a::UInt64, b::UInt64) =
    reinterpret(UInt64, reinterpret(Float64, a) + reinterpret(Float64, b))
# Use sqrt_llvm directly because the native test runtime can't throw DomainError.
soft_math(a::UInt64, b::UInt64) =
    reinterpret(UInt64, Base.sqrt_llvm(abs(reinterpret(Float64, a))) * reinterpret(Float64, b) -
                        fma(reinterpret(Float64, a), 2.0, 0.5))
soft_muladd(a::UInt64, b::UInt64) =
    reinterpret(UInt64, muladd(reinterpret(Float64, a), reinterpret(Float64, a),
                               -reinterpret(Float64, b)))
soft_power(a::UInt64, b::UInt64) =
    reinterpret(UInt64, @fastmath(reinterpret(Float64, a)^(b % Int32)))
soft_remainder(a::UInt64, b::UInt64) =
    reinterpret(UInt64, Base.llvmcall("""%3 = frem double %0, %1
                                         ret double %3""", Float64, Tuple{Float64,Float64},
                                      reinterpret(Float64, a), reinterpret(Float64, b)))
end

# Opt in per job so other native tests still use hardware arithmetic.
GPUCompiler.device_libraries(job::Native.NativeCompilerJob) =
    job.config.params.softfloat ?
    (GPUCompiler.runtime_library(TestRuntime), softfloat_library()) : ()

function GPUCompiler.legalize_device_ir!(job::Native.NativeCompilerJob, mod::LLVM.Module)
    job.config.params.softfloat && GPUCompiler.SoftFloat.legalize!(job, mod)
    return
end

function compile_and_load(f)
    job, _ = Native.create_job(f, (UInt64, UInt64); softfloat=true)
    obj, entry, relocs = GPUCompiler.JuliaContext() do ctx
        obj, meta = GPUCompiler.compile(:obj, job)
        obj, LLVM.name(meta.entry), meta.relocations
    end
    Native.load(Vector{UInt8}(codeunits(obj)), entry, relocs)
end

@testset "emulated binary64 on the native back-end" begin
    ir = sprint(io -> Native.code_llvm(io, SoftFloatFixtures.soft_add, Tuple{UInt64, UInt64};
                                       dump_module=true, softfloat=true))
    @test !occursin(r"\bdouble\b", ir)
    @test !occursin("declare i64 @gpu_softfloat_add64", ir)

    for (f, reference) in ((SoftFloatFixtures.soft_add, (a, b) -> a + b),
                           (SoftFloatFixtures.soft_math, (a, b) -> sqrt(abs(a)) * b - fma(a, 2.0, 0.5)))
        ptr, jit, _ = compile_and_load(f)
        try
            for (a, b) in ((1.0, 2.0), (floatmax(Float64), -floatmax(Float64)),
                           (nextfloat(0.0), nextfloat(0.0)), (-0.0, -0.0), (1e-300, 1e300))
                result = ccall(ptr, UInt64, (UInt64, UInt64), reinterpret(UInt64, a), reinterpret(UInt64, b))
                @test result == reinterpret(UInt64, reference(a, b))
            end
        finally
            LLVM.dispose(jit)
        end
    end

    # Rounding the product separately would cancel its lowest bit.
    ptr, jit, _ = compile_and_load(SoftFloatFixtures.soft_muladd)
    try
        a, b = 1 + 2.0^-30, 1 + 2.0^-29
        result = ccall(ptr, UInt64, (UInt64, UInt64), reinterpret(UInt64, a), reinterpret(UInt64, b))
        @test result == reinterpret(UInt64, 2.0^-60)
    finally
        LLVM.dispose(jit)
    end

    ptr, jit, _ = compile_and_load(SoftFloatFixtures.soft_power)
    try
        for (x, n) in ((1.5, 5), (-2.0, 3), (3.0, 0), (2.0, -4))
            result = ccall(ptr, UInt64, (UInt64, UInt64), reinterpret(UInt64, x), n % UInt64)
            @test result == reinterpret(UInt64, x^n)
        end
    finally
        LLVM.dispose(jit)
    end

    # unsupported operations are reported with the code they come from
    job, _ = Native.create_job(SoftFloatFixtures.soft_remainder, (UInt64, UInt64); softfloat=true)
    @test_throws InvalidIRError GPUCompiler.JuliaContext(_ -> GPUCompiler.compile(:llvm, job))
    try
        GPUCompiler.JuliaContext(_ -> GPUCompiler.compile(:llvm, job))
    catch err
        message = sprint(showerror, err)
        @test occursin("unsupported remainder of Float64 values", message)
        @test occursin("soft_remainder", split(message, "Reason")[2])
    end

    plain, _ = Native.create_job(identity, (UInt64,))
    @test isempty(GPUCompiler.device_libraries(plain))
end

@testset "library routines compile to integer code" begin
    # Check the routines before legalization so it can't hide accidental Float64 use.
    # The device also needs to run them without i128 or calls to Julia's runtime.
    for method in GPUCompiler.SoftFloat.METHODS
        ir = sprint(io -> Native.code_llvm(io, method.def, method.types; dump_module=true))
        @test !occursin(r"\bdouble\b", ir)
        @test !occursin(r"(?<![\w.])i128\b(?!:)", ir)
        @test !occursin(r"call .*@i?jl_", ir)
    end
end

@testset "late runtime binary64 ABI" begin
    job, _ = Native.create_job(SoftFloatFixtures.soft_add, (UInt64, UInt64);
                               softfloat=true, jlruntime=false)
    GPUCompiler.JuliaContext() do ctx
        @dispose mod=LLVM.Module("boxed binary64") begin
            LLVM.datalayout!(mod, GPUCompiler.llvm_datalayout(job.config.target))
            method = GPUCompiler.Runtime.get(:box_float64)
            function_type = GPUCompiler.runtime_function_type(job, method)
            entry = LLVM.Function(mod, "entry", function_type)
            block = LLVM.BasicBlock(entry, "entry")
            @dispose builder=LLVM.IRBuilder() begin
                LLVM.position!(builder, LLVM.at_end(block))
                result = LLVM.call!(builder, method, collect(entry.parameters); job)
                LLVM.ret!(builder, result)
            end
            relocations = GPUCompiler.Relocations()
            GPUCompiler.legalize_and_link!(job, mod, relocations)
            @test LLVM.verify(mod) === nothing
            @test !occursin(r"\bdouble\b", string(mod))
            @test !LLVM.isdeclaration(mod.functions[method.llvm_name])
            @test mod.functions["entry"].function_type.parameters[1] == LLVM.Int64Type()
        end
    end
end

@testset "legalized widening with flush-to-zero enabled" begin
    for (f, T, U) in ((SoftFloatFixtures.soft_widen16, Float16, UInt16),
                       (SoftFloatFixtures.soft_widen32, Float32, UInt32))
        ptr, jit, _ = compile_and_load(f)
        old = get_zero_subnormals()
        try
            set_zero_subnormals(false)
            inputs = UInt64[1, Base.significand_mask(T), Base.sign_mask(T) | U(1)]
            expected = [reinterpret(UInt64, Float64(reinterpret(T, x % U))) for x in inputs]
            if set_zero_subnormals(true)
                for (x, y) in zip(inputs, expected)
                    @test ccall(ptr, UInt64, (UInt64, UInt64), x, UInt64(0)) == y
                end
            else
                @test_skip "flush-to-zero is unavailable on this CPU"
            end
        finally
            set_zero_subnormals(old)
            LLVM.dispose(jit)
        end
    end
end
