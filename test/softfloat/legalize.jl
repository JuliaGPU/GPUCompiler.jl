## binary64 legalization in LLVM IR

using GPUCompiler.SoftFloat: legalize_module!, validate_module
using LLVM, Test

# The fixtures use opaque pointers, which require an explicit opt-in on LLVM 15 and 16.

# By default, LLVM aligns `i64` less strictly than `double`. Targets we support don't.
parse_module(ir) =
    parse(LLVM.Module, contains(ir, "target datalayout") ? ir :
                       "target datalayout = \"e-i64:64\"\n" * ir)

@testset "module legalization" begin
    LLVM.Context(; opaque_pointers=true) do ctx
        ir = """
        %node = type { double, ptr }
        @values = constant [2 x double] [double -0.0, double 0x7FF8000000000042]
        @vector = constant <2 x double> <double 1.0, double -0.0>

        declare double @llvm.sqrt.f64(double)
        declare double @llvm.fma.f64(double, double, double)
        declare double @llvm.fabs.f64(double)

        define double @transport(double %a, double %b, ptr byval(double) %ignored) {
        entry:
          %slot = alloca %node
          %field = getelementptr %node, ptr %slot, i32 0, i32 0
          store double %a, ptr %field
          %loaded = load double, ptr %field
          %sum = fadd double %loaded, %b
          %product = fmul double %sum, %b
          %root = call double @llvm.sqrt.f64(double %product)
          %fused = call double @llvm.fma.f64(double %root, double %a, double 1.5)
          %negative = fneg double %fused
          %absolute = call double @llvm.fabs.f64(double %negative)
          %cmp = fcmp ule double %absolute, %a
          %selected = select i1 %cmp, double %absolute, double %a
          br i1 %cmp, label %left, label %right
        left:
          br label %exit
        right:
          br label %exit
        exit:
          %phi = phi double [ %selected, %left ], [ 0x8000000000000000, %right ]
          ret double %phi
        }

        define <2 x double> @vectors(<2 x double> %a, <2 x double> %b) {
          %x = fdiv <2 x double> %a, %b
          ret <2 x double> %x
        }

        !air.kernel = !{!0}
        !0 = !{ptr @transport}
        """
        mod = parse_module(ir)
        legalize_module!(mod)
        entry = LLVM.functions(mod)["transport"]
        output = string(mod)
        @test isempty(validate_module(mod))
        @test LLVM.verify(mod) === nothing
        @test LLVM.function_type(entry) == LLVM.FunctionType(
            LLVM.Int64Type(), [LLVM.Int64Type(), LLVM.Int64Type(), LLVM.PointerType()])
        @test occursin("@values = constant [2 x i64] [i64 -9223372036854775808, i64 9221120237041090626]", output)
        @test occursin("%node.softfloat64 = type { i64, ptr }", output)
        @test occursin("byval(i64)", output)
        @test occursin("!air.kernel", output)
        @test !occursin(r"\bdouble\b", output)
        @test !occursin(r"\bi128\b", output)
        dispose(mod)
    end
end

@testset "nested constant arrays" begin
    LLVM.Context(; opaque_pointers=true) do ctx
        mod = parse_module("""
        @table = constant [3 x [2 x double]] [
          [2 x double] zeroinitializer,
          [2 x double] [double 1.0, double -0.0],
          [2 x double] undef]
        @cube = constant [1 x [2 x [2 x double]]] [[2 x [2 x double]] [
          [2 x double] [double 2.0, double 3.0],
          [2 x double] [double 4.0, double 5.0]]]
        define double @lookup(i64 %i, i64 %j) {
          %ptr = getelementptr [3 x [2 x double]], ptr @table, i64 0, i64 %i, i64 %j
          %x = load double, ptr %ptr
          ret double %x
        }
        """)
        legalize_module!(mod)
        @test LLVM.verify(mod) === nothing
        @test isempty(validate_module(mod))
        table = LLVM.initializer(LLVM.globals(mod)["table"])
        @test LLVM.value_type(table) == LLVM.ArrayType(LLVM.ArrayType(LLVM.Int64Type(), 2), 3)
        elements = collect(LLVM.operands(table))
        @test elements[1] isa LLVM.ConstantAggregateZero
        @test string(elements[2]) == "[2 x i64] [i64 4607182418800017408, i64 -9223372036854775808]"
        @test elements[3] isa LLVM.UndefValue
        cube = LLVM.initializer(LLVM.globals(mod)["cube"])
        @test LLVM.value_type(cube) == LLVM.ArrayType(LLVM.ArrayType(LLVM.ArrayType(LLVM.Int64Type(), 2), 2), 1)
        @test occursin("getelementptr [3 x [2 x i64]]", string(mod))
        dispose(mod)
    end
end

@testset "call-site types and metadata" begin
    LLVM.Context(; opaque_pointers=true) do ctx
        mod = parse_module("""
        define void @callee(ptr byval(double) %x) { ret void }
        define double @caller(double %x, ptr %p) {
          call void @callee(ptr byval(double) %p)
          %y = fadd double %x, 1.0, !fpmath !0
          ret double %y
        }
        !0 = !{float 2.5}
        """)
        legalize_module!(mod)
        @test LLVM.verify(mod) === nothing
        @test occursin("call void @callee(ptr byval(i64)", string(mod))
        @test !occursin("!fpmath", string(mod))
        dispose(mod)
    end
end

@testset "outlined calls have a debug location" begin
    LLVM.Context(; opaque_pointers=true) do ctx
        mod = parse_module("""
        define i1 @caller(double %x) !dbg !3 {
          %y = fadd double %x, 1.0, !dbg !4
          %z = fcmp une double %y, 0.0
          ret i1 %z
        }

        !llvm.dbg.cu = !{!0}
        !llvm.module.flags = !{!5}
        !0 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !1, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly)
        !1 = !DIFile(filename: "julia", directory: ".")
        !2 = !DISubroutineType(types: !{})
        !3 = distinct !DISubprogram(name: "caller", linkageName: "caller", scope: null, file: !1, line: 1, type: !2, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
        !4 = !DILocation(line: 2, scope: !3)
        !5 = !{i32 2, !"Debug Info Version", i32 3}
        """)
        legalize_module!(mod)
        @test LLVM.verify(mod) === nothing
        caller = LLVM.functions(mod)["caller"]
        calls = [inst for block in LLVM.blocks(caller) for inst in LLVM.instructions(block)
                 if inst isa LLVM.CallInst]
        @test !isempty(calls)
        locations = [call.debug_location for call in calls]
        @test all(loc -> loc !== nothing && LLVM.scope(loc) == caller.subprogram, locations)
        # The original fcmp has no location, so the new call uses line 0 in the caller.
        @test any(loc -> loc !== nothing && LLVM.line(loc) == 0, locations)
        dispose(mod)
    end
end

@testset "external binary64 ABI is not silently changed" begin
    LLVM.Context(; opaque_pointers=true) do ctx
        mod = parse_module("""
        declare double @external(double)
        define double @caller(double %x) {
          %y = call double @external(double %x)
          ret double %y
        }
        """)
        @test_throws r"unsupported call to .* with Float64 values" legalize_module!(mod)
        dispose(mod)
    end
    LLVM.Context(; opaque_pointers=true) do ctx
        mod = parse_module("""
        declare double @external(double)
        declare i32 @personality(...)
        define double @caller(double %x) personality ptr @personality {
          %y = invoke double @external(double %x) to label %done unwind label %unwind
        done:
          ret double %y
        unwind:
          %pad = landingpad { ptr, i32 } cleanup
          unreachable
        }
        """)
        @test_throws r"unsupported call to .* with Float64 values" legalize_module!(mod)
        dispose(mod)
    end
    for attribute in ("byval", "sret"), indirect in (false, true)
        LLVM.Context(; opaque_pointers=true) do ctx
            callee = indirect ? "%fn" : "@external"
            mod = parse_module("""
            %payload = type { double }
            declare void @external(ptr $attribute(%payload))
            define void @caller(ptr %fn, ptr %x) {
              call void $callee(ptr $attribute(%payload) %x)
              ret void
            }
            """)
            @test LLVM.verify(mod) === nothing
            @test_throws r"unsupported call to .* with Float64 values" legalize_module!(mod)
            dispose(mod)
        end
    end
end

@testset "variadic binary64 arguments" begin
    # printing the bits as if they were a `double` would give the wrong output
    LLVM.Context(; opaque_pointers=true) do ctx
        mod = parse_module("""
        declare i32 @printf(ptr, ...)
        define void @caller(ptr %format, double %x) {
          call i32 (ptr, ...) @printf(ptr %format, double %x)
          ret void
        }
        """)
        @test_throws r"unsupported call to .* with Float64 values" legalize_module!(mod)
        dispose(mod)
    end
end

@testset "imports with typed attributes" begin
    LLVM.Context(; opaque_pointers=true) do ctx
        mod = parse_module("""
        declare void @imported(ptr byval(double))
        define void @caller(ptr %x) {
          call void @imported(ptr byval(double) %x)
          ret void
        }
        """)
        legalize_module!(mod; imports=Set(["imported"]))
        @test occursin("declare void @imported(ptr byval(i64))", string(mod))
        @test isempty(validate_module(mod))
        dispose(mod)
    end
end

@testset "unsupported binary64 intrinsic diagnostic" begin
    LLVM.Context(; opaque_pointers=true) do ctx
        mod = parse_module("""
            declare double @llvm.ldexp.f64.i32(double, i32)
            define double @caller(double %value, i32 %power) {
                %result = call double @llvm.ldexp.f64.i32(double %value, i32 %power)
                ret double %result
            }
            """)
        try
            @test_throws "unsupported call to `llvm.ldexp.f64.i32`" legalize_module!(mod)
        finally
            dispose(mod)
        end
    end
end

@testset "opaque-pointer storage still requires legalization" begin
    LLVM.Context(; opaque_pointers=true) do ctx
        mod = parse_module("""
        define ptr @storage() {
          %slot = alloca double
          %next = getelementptr double, ptr %slot, i64 1
          ret ptr %next
        }
        """)
        @test LLVM.verify(mod) === nothing
        @test count(contains("retains double"), validate_module(mod)) == 2
        legalize_module!(mod)
        @test occursin("alloca i64", string(mod))
        @test occursin("getelementptr i64", string(mod))
        @test isempty(validate_module(mod))
        dispose(mod)
    end
end

@testset "unrelated equal-width mapping remains generic" begin
    LLVM.Context(; opaque_pointers=true) do ctx
        remapper = GPUCompiler.SoftFloat.Float64TypeRemapper()
        @test GPUCompiler.SoftFloat.remap_type(remapper, LLVM.HalfType()) == LLVM.HalfType()
        @test GPUCompiler.SoftFloat.remap_type(remapper,
            LLVM.ArrayType(LLVM.DoubleType(), 3)) == LLVM.ArrayType(LLVM.Int64Type(), 3)
    end
end

@testset "native floating-point operations survive" begin
    LLVM.Context(; opaque_pointers=true) do ctx
        mod = parse_module("""
        define float @native_float(i1 %flag, float %x) {
          %converted = uitofp i1 %flag to float
          %sum = fadd float %converted, %x
          ret float %sum
        }
        define double @emulated(double %x) { ret double %x }
        """)
        legalize_module!(mod)
        output = string(mod)
        @test isempty(validate_module(mod))
        @test occursin("uitofp i1", output)
        @test occursin("fadd float", output)
        dispose(mod)
    end
end

if LLVM.version() >= v"17"
    @testset "floating-point class attributes" begin
        LLVM.Context(; opaque_pointers=true) do ctx
            mod = parse_module("""
            define nofpclass(nan inf) double @callee(double nofpclass(nan) %x,
                                                    float nofpclass(nan) %y) {
              ret double %x
            }
            define double @caller(double %x, float %y) {
              %z = call nofpclass(nan inf) double @callee(double nofpclass(nan) %x,
                                                          float nofpclass(nan) %y)
              ret double %z
            }
            """)
            @test LLVM.verify(mod) === nothing
            legalize_module!(mod)
            @test LLVM.verify(mod) === nothing
            output = string(mod)
            @test !occursin(r"nofpclass\([^)]*\) i64|i64 nofpclass", output)
            @test count("float nofpclass(nan)", output) == 2
            dispose(mod)
        end
    end
end

@testset "widening preserves input bits" begin
    LLVM.Context(; opaque_pointers=true) do ctx
        mod = parse_module("""
        define double @widen(half %x) {
          %y = fpext half %x to double
          ret double %y
        }
        """)
        legalize_module!(mod)
        @test LLVM.verify(mod) === nothing
        @test occursin("call i64 @gpu_softfloat_f16_to_f64(i16", string(mod))
        @test !occursin("fpext", string(mod))
        dispose(mod)
    end
end

if LLVM.version() < v"19"
    # Older LLVM versions can emit an icmp constant expression in Base's sin.
    @testset "unrelated constant expressions" begin
        LLVM.Context(; opaque_pointers=true) do ctx
            mod = parse_module("""
            @flag = global i8 0

            define double @select_by_address(double %x) {
              %y = fadd double %x, 1.0
              %z = select i1 icmp ult (i64 ptrtoint (ptr @flag to i64), i64 4096), double %x, double %y
              ret double %z
            }
            """)
            legalize_module!(mod)
            @test LLVM.verify(mod) === nothing
            @test isempty(validate_module(mod))
            @test occursin("icmp ult (i64 ptrtoint (ptr @flag to i64), i64 4096)", string(mod))
            dispose(mod)
        end
    end
end

# legalize a module, check that it's valid, and return its IR
function legalized_ir(ir; kwargs...)
    LLVM.Context(; opaque_pointers=true) do ctx
        @dispose mod=parse_module(ir) begin
            @test LLVM.verify(mod) === nothing
            legalize_module!(mod; kwargs...)
            @test LLVM.verify(mod) === nothing
            @test isempty(validate_module(mod))
            string(mod)
        end
    end
end

@testset "undefined operands are frozen" begin
    # The routines branch on their arguments, but `fadd` may have an undefined operand.
    ir = legalized_ir("""
        define double @scalar(double %x, double noundef %y) {
          %a = fadd double %x, %y
          %b = fmul double %a, %a
          ret double %b
        }
        define double @lanes(<2 x double> %x) {
          %a = fadd <2 x double> %x, <double 1.0, double poison>
          %b = extractelement <2 x double> %a, i32 0
          ret double %b
        }
        """)
    scalar, lanes = split(ir, "@lanes")
    @test count("freeze", scalar) == 1
    @test occursin(r"freeze i64 %x", scalar)
    @test !occursin(r"@gpu_softfloat_add64\([^)]*(poison|undef)", lanes)
end

@testset "contraction" begin
    ir = legalized_ir("""
        define double @muladd(double %x, double %y, double %z) {
          %a = fmul contract double %x, %y
          %b = fadd contract double %a, %z
          ret double %b
        }
        define <2 x double> @vector(<2 x double> %x, <2 x double> %y, <2 x double> %z) {
          %a = fmul contract <2 x double> %x, %y
          %b = fsub contract <2 x double> %z, %a
          ret <2 x double> %b
        }
        """)
    @test count(r"call .*@gpu_softfloat_fma64", ir) == 3
    @test count(r"call .*@gpu_softfloat_neg64", ir) == 2
    @test !occursin(r"call .*@gpu_softfloat_(add|mul)64", ir)

    # both operations need to allow it, and fusing doesn't help if the product is still needed
    ir = legalized_ir("""
        define double @strict(double %x, double %y, double %z) {
          %a = fmul double %x, %y
          %b = fadd contract double %a, %z
          ret double %b
        }
        define double @shared(double %x, double %y, double %z) {
          %a = fmul contract double %x, %y
          %b = fadd contract double %a, %z
          %c = fdiv double %b, %a
          ret double %c
        }
        """)
    @test !occursin("@gpu_softfloat_fma64", ir)
end

@testset "integer powers" begin
    ir = legalized_ir("""
        declare double @llvm.powi.f64.i32(double, i32)
        define double @constant(double %x) {
          %y = call double @llvm.powi.f64.i32(double %x, i32 5)
          ret double %y
        }
        define double @variable(double %x, i32 %n) {
          %y = call double @llvm.powi.f64.i32(double %x, i32 %n)
          ret double %y
        }
        """)
    constant, variable = split(split(ir, "@constant")[2], "@variable")
    @test count("@gpu_softfloat_mul64", constant) == 3
    @test !occursin("llvm.powi", ir)
    @test occursin("freeze i32 %n", variable)
end

@testset "types without binary64 are kept" begin
    ir = legalized_ir("""
        %plain = type { i32 }
        @a = constant %plain { i32 42 }
        declare void @sink(%plain)
        define double @f(double %x, %plain %y) {
          call void @sink(%plain %y)
          ret double %x
        }
        """)
    @test occursin("@a = constant %plain { i32 42 }", ir)
    @test occursin("define i64 @f(i64 %x, %plain %y)", ir)
end

@testset "global value properties" begin
    ir = legalized_ir("""
        \$group = comdat any
        @g = global double 1.0, comdat(\$group), align 32, !annotation !0
        @p = global ptr getelementptr (double, ptr @g, i64 1)
        @raw = global [16 x i8] zeroinitializer
        @q = global ptr getelementptr ({ i32, double }, ptr @raw, i64 0, i32 1)
        define double @f(double %x) addrspace(1) { ret double %x }
        define i8 @f.softfloat64.old() { ret i8 1 }
        !0 = !{!"note"}
        """)
    @test occursin(r"@g = global i64 \d+, comdat\(\$group\), align 32, !annotation", ir)
    @test occursin(r"getelementptr( inbounds)? \((i64, ptr @g, i64 1|i8, ptr @g, i64 8)\)", ir)
    @test occursin(r"@q = global ptr getelementptr .*(\{ i32, i64 \}, ptr @raw, i64 0, i32 1|i8, ptr @raw, i64 8)\)", ir)
    @test occursin("define i64 @f(i64 %x) addrspace(1)", ir)
    @test occursin("define i8 @f.softfloat64.old()", ir)
end

@testset "metadata refers to the new values" begin
    ir = legalized_ir("""
        @g = global double 1.0, !note !0
        define double @f(double %x) !note !0 {
          call void @sink()
          %y = call double @source()
          ret double %y
        }
        declare !note !0 void @sink()
        declare !note !0 double @source()
        !named = !{!0, !1}
        !0 = distinct !{ptr getelementptr (double, ptr @g, i64 1)}
        !1 = !{ptr @f, double 1.0}
        """; imports=Set(["source"]))
    @test !occursin("null", ir)
    @test occursin("!{ptr @f, i64 4607182418800017408}", ir)
    @test occursin(r"@g = global .*!note", ir) && occursin(r"@f\(.*!note", ir)
    @test occursin(r"declare !note ![0-9]+ void @sink", ir)
    @test occursin(r"declare !note ![0-9]+ i64 @source", ir)
end

if LLVM.version() < v"17"
    @testset "typed pointers" begin
        LLVM.Context(; opaque_pointers=false) do ctx
            @dispose mod=parse_module("""
                %node = type { double, %node* }
                %plain = type { i32, %plain* }
                @g = addrspace(3) global %node zeroinitializer
                @p = global %plain zeroinitializer
                define double @f(%node addrspace(3)* %x, %plain* %y) {
                  %a = getelementptr %node, %node addrspace(3)* %x, i64 0, i32 0
                  %b = load double, double addrspace(3)* %a
                  %c = load double, double addrspace(3)* getelementptr (%node, %node addrspace(3)* @g, i64 0, i32 0)
                  %d = fadd double %b, %c
                  ret double %d
                }
                !kernels = !{!0}
                !0 = !{double (%node addrspace(3)*, %plain*)* @f}
                """) begin
                legalize_module!(mod)
                @test LLVM.verify(mod) === nothing
                @test isempty(validate_module(mod))
                ir = string(mod)
                @test occursin("%node.softfloat64 = type { i64, %node.softfloat64* }", ir)
                @test occursin("define i64 @f(%node.softfloat64 addrspace(3)* %x, %plain* %y)", ir)
                @test occursin("!{i64 (%node.softfloat64 addrspace(3)*, %plain*)* @f}", ir)
            end
        end
    end
end

@testset "fpmath on values that become integers" begin
    ir = legalized_ir("""
        define double @f(ptr %p, float %y) {
          %x = load double, ptr %p, !fpmath !0
          %z = fdiv float %y, 3.0, !fpmath !0
          store float %z, ptr %p
          ret double %x
        }
        !0 = !{float 2.5}
        """)
    @test count("!fpmath", ir) == 1
end

@testset "BFloat16 conversions" begin
    ir = legalized_ir("""
        define bfloat @f(bfloat %x) {
          %y = fpext bfloat %x to double
          %z = fptrunc double %y to bfloat
          ret bfloat %z
        }
        """)
    @test occursin("call i64 @gpu_softfloat_bf16_to_f64(i16", ir)
    @test occursin("call i16 @gpu_softfloat_f64_to_bf16(i64", ir)
end

@testset "operations on other types are left alone" begin
    ir = legalized_ir("""
        declare float @llvm.vector.reduce.fadd.v2f32(float, <2 x float>)
        declare i32 @llvm.vector.reduce.add.nxv2i32(<vscale x 2 x i32>)
        define float @g(<2 x float> %x) {
          %y = call float @llvm.vector.reduce.fadd.v2f32(float 0.0, <2 x float> %x) [ "deopt"(i32 1) ]
          ret float %y
        }
        define i32 @h(<vscale x 2 x i32> %x) {
          %y = call i32 @llvm.vector.reduce.add.nxv2i32(<vscale x 2 x i32> %x)
          ret i32 %y
        }
        define double @f(double %x) { ret double %x }
        """)
    @test occursin(r"reduce\.fadd\.v2f32\(.*\[ \"deopt\"\(i32 1\) \]", ir)
    @test occursin("call i32 @llvm.vector.reduce.add.nxv2i32", ir)
end

@testset "unsupported modules are rejected" begin
    denormal = LLVM.version() >= v"23" ? "denormal_fpenv(positivezero)" :
               "\"denormal-fp-math\"=\"positive-zero,positive-zero\""
    for (message, ir) in (
            "flushing subnormals" => "define double @f(double %x) $denormal { ret double %x }",
            "flushing subnormals" => """
                define double @f(float %x) \"denormal-fp-math-f32\"=\"preserve-sign,preserve-sign\" {
                  %y = fpext float %x to double
                  ret double %y
                }""",
            "differently" => """
                target datalayout = "e-i64:32-f64:64"
                define double @f(double %x) { ret double %x }""",
            "scalable vectors" => """
                define <vscale x 2 x double> @f(<vscale x 2 x double> %x) {
                  %y = fadd <vscale x 2 x double> %x, %x
                  ret <vscale x 2 x double> %y
                }""",
            "unsupported conversion of" => """
                define fp128 @f(double %x) {
                  %y = fpext double %x to fp128
                  ret fp128 %y
                }""",
            "unsupported conversion of" => """
                define double @f(fp128 %x) {
                  %y = fptrunc fp128 %x to double
                  ret double %y
                }""",
            "operand bundle" => """
                declare double @llvm.sqrt.f64(double)
                define double @f(double %x) {
                  %y = call double @llvm.sqrt.f64(double %x) [ "deopt"(i32 1) ]
                  ret double %y
                }""",
            "operand bundle" => """
                declare double @llvm.vector.reduce.fadd.v2f64(double, <2 x double>)
                define double @f(<2 x double> %x) {
                  %y = call double @llvm.vector.reduce.fadd.v2f64(double 0.0, <2 x double> %x) [ "deopt"(i32 1) ]
                  ret double %y
                }""",
            "operand bundle" => """
                declare void @g()
                define void @f(double %x) {
                  call void @g() [ "deopt"(double %x) ]
                  ret void
                }""",
            "prefix" => """
                @g = global double 0.0
                declare double @f() prefix ptr @g""",
            "block addresses" => """
                define double @f(double %x, ptr %p) {
                  indirectbr ptr %p, [label %exit]
                exit:
                  ret double %x
                }
                define ptr @g() { ret ptr blockaddress(@f, %exit) }""")
        LLVM.Context(; opaque_pointers=true) do ctx
            @dispose mod=parse_module(ir) begin
                @test_throws message legalize_module!(mod)
            end
        end
    end
end
