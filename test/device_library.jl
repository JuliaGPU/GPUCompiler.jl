using Test

module LibraryFixtures
using GPUCompiler, LLVM, LLVM.IR, LLVM.Build

# Keep the allocation path visible in the generated IR.
module Runtime
    malloc(sz) = Ptr{Cvoid}(Int(0xDEADBEEF))
    signal_exception() = return
    report_oom(sz) = return
    report_exception(ex) = return
    report_exception_name(ex) = return
    report_exception_frame(idx, func, file, line) = return
    exception_site(id) = (unsafe_store!(Ptr{Int32}(Int(0xDEADBEEF)), id); return)
end

helper(value::Int32) = value + Int32(7)
vector_export(::Vector) = Int32(7)
exported(value::Int32) = helper(value)
caller(value::Int32) = ccall("extern test_export", llvmcall, Int32, (Int32,), value)
alias_caller(value::Int32) =
    ccall("extern test_alias", llvmcall, Int32, (Int32,), value)
external_caller(value::Int32) =
    GPUCompiler.external_call(helper, Val(:external), Int32, Tuple{Int32}, value)
deferred_caller(value::Int32) =
    unsafe_trunc(Int32, UInt(GPUCompiler.deferred_codegen(Val(helper), Val(Tuple{Int32}))))
other_caller(value::Int32) =
    ccall("extern test_export", llvmcall, Int32, (Int32,), value) +
    ccall("extern other", llvmcall, Int32, (Int32,), value)
const julia_library = GPUCompiler.JuliaLibrary(:test, (GPUCompiler.DeviceLibraryMethod(exported, Int32, (Int32,);
                                             llvm_name="test_export"),
             GPUCompiler.DeviceLibraryMethod(exported, Int32, (Int32,);
                                             llvm_name="test_alias")))

# `legalize_device_ir!` replaces `llvm.exp.f32` with a call to `test_exp`
exp_caller(value::Float32) = ccall("llvm.exp.f32", llvmcall, Float32, (Float32,), value)
both_caller(value::Float32) =
    ccall("extern test_exp", llvmcall, Float32, (Float32,), value) + exp_caller(value)
library_exp(value::Float32) = value * 2f0 + 3f0
# Query flush-to-zero the same way libdevice does.
@eval ftz_exp(value::Float32) = Float32(Base.llvmcall($(("""
    @ftz = private constant [11 x i8] c"__CUDA_FTZ\\00"
    declare i32 @__nvvm_reflect(i8*)
    define i32 @entry() alwaysinline {
        %ftz = call i32 @__nvvm_reflect(i8* getelementptr ([11 x i8], [11 x i8]* @ftz, i32 0, i32 0))
        ret i32 %ftz
    }""", "entry")), Int32, Tuple{}))
fma_exp(value::Float32) = fma(value, 2f0, 3f0)
@noinline function synchronize(value::Float32)
    Base.llvmcall(("""
        define void @entry() alwaysinline {
            call void asm sideeffect "barrier.sync 0;", ""() convergent
            ret void
        }""", "entry"), Nothing, Tuple{})
    return value
end
barrier_exp(value::Float32) =
    value > 0f0 ? synchronize(value) + 1f0 : synchronize(value) * 2f0
mutable struct Box
    value::Float32
end
@noinline escape(box::Box) = (box.value += 1f0; box.value)
allocating_exp(value::Float32) = escape(Box(value))
function loop_exp(value::Float32)
    for i in 1:4
        value *= 3f0
    end
    return value
end
# Give an unrelated local function the name of the export or one of its callees.
local_exp(name) = """
    declare float @llvm.exp.f32(float)
    define internal float @$name(float %value) noinline {
        %result = fmul float %value, 5.0
        ret float %result
    }
    define float @entry(float %value) {
        %tmp = call float @$name(float %value)
        %result = call float @llvm.exp.f32(float %tmp)
        ret float %result
    }"""
@eval helper_caller(value::Float32) =
    Base.llvmcall($((local_exp("helper"), "entry")), Float32, Tuple{Float32}, value)
@eval shadowing_caller(value::Float32) =
    Base.llvmcall($((local_exp("test_exp"), "entry")), Float32, Tuple{Float32}, value)
# This form of `llvmcall` leaves instructions without debug locations.
@eval unlocated_caller(value::Float32) =
    Base.llvmcall($(("""
        declare float @llvm.exp.f32(float)
        define float @entry(float %value) alwaysinline {
            %result = call float @llvm.exp.f32(float %value)
            ret float %result
        }""", "entry")), Float32, Tuple{Float32}, value)
throwing_exp(value::Float32) = (value > 1f6 && throw(nothing); value * 2f0)
throwing_caller(value::Float32) = (value < 0f0 && throw(nothing); exp_caller(value))
exp_library(f; kwargs...) = GPUCompiler.JuliaLibrary(:exp,
    [GPUCompiler.DeviceLibraryMethod(f, Float32, (Float32,); llvm_name="test_exp", kwargs...)])

struct Params <: GPUCompiler.AbstractCompilerParams
    libraries::Tuple
    exception_sites::Bool
end
GPUCompiler.runtime_module(::CompilerJob{<:Any,Params}) = Runtime
GPUCompiler.uses_exception_sites(job::CompilerJob{<:Any,Params}) =
    job.config.params.exception_sites
GPUCompiler.device_libraries(job::CompilerJob{<:Any,Params}) =
    (job.config.params.libraries..., GPUCompiler.runtime_library(Runtime))
function GPUCompiler.legalize_device_ir!(::CompilerJob{<:Any,Params}, mod::LLVM.Module)
    exp = LLVM.Intrinsic("llvm.exp")
    for fun in mod.functions
        isdeclaration(fun) && continue
        GPUCompiler.lower_intrinsic_calls!(fun) do builder, call, intrinsic
            intrinsic == exp || return nothing
            GPUCompiler.call_declared!(builder, "test_exp", LLVM.FloatType(),
                                       collect(LLVM.Value, call.arguments))
        end
    end
end

function job(func, types; libs=(julia_library,), target=:native, exception_sites=false,
             fastmath=false, kwargs...)
    source = GPUCompiler.methodinstance(typeof(func), Base.to_tuple_type(types))
    target = target === :native ? NativeCompilerTarget() : PTXCompilerTarget(; cap=v"7.0", fastmath)
    validate = target isa PTXCompilerTarget
    CompilerJob(source, CompilerConfig(target, Params(libs, exception_sites);
                                       kernel=false, validate, kwargs...))
end
function ir(func, types=(Int32,); kwargs...)
    JuliaContext() do ctx
        mod, meta = GPUCompiler.compile(:llvm, job(func, types; kwargs...))
        try
            @assert LLVM.verify(mod) === nothing
            string(mod)
        finally
            LLVM.dispose(mod)
        end
    end
end

# whether there's a `convergent` function in `ir` that calls `callee`
is_convergent_caller(ir, callee) = JuliaContext() do ctx
    mod = parse(LLVM.Module, ir)
    any(mod.functions) do f
        haskey(f.function_attributes, :convergent) &&
            any(inst isa LLVM.CallInst && occursin(callee, string(inst))
                for bb in f.blocks for inst in bb.instructions)
    end
end

asm(func, types; kwargs...) = JuliaContext() do ctx
    first(GPUCompiler.compile(:asm, job(func, types; kwargs...)))
end

bitcode(text) = JuliaContext() do ctx
    @dispose mod=parse(LLVM.Module, text) begin
        buffer = IOBuffer()
        write(buffer, mod)
        take!(buffer)
    end
end
end

@testset "Julia libraries" begin
    # Early imports participate in optimization with the caller.
    text = LibraryFixtures.ir(LibraryFixtures.caller)
    @test occursin("define internal fastcc i32 @test_export", text)
    @test contains(text, r"add i32 %\S+, 7")
    @test occursin("define internal fastcc i32 @test_alias",
                   LibraryFixtures.ir(LibraryFixtures.alias_caller))

    @test occursin(r"define internal (fastcc )?i32 @test_export",
                   LibraryFixtures.ir(LibraryFixtures.caller; optimize=false))
    @test occursin("declare i32 @test_export",
                   LibraryFixtures.ir(LibraryFixtures.caller; libraries=false))

    # Cached bitcode lacks the information needed to resolve these requests.
    for f in (LibraryFixtures.external_caller, LibraryFixtures.deferred_caller)
        library = GPUCompiler.JuliaLibrary(:unsupported,
            [GPUCompiler.DeviceLibraryMethod(f, Int32, (Int32,); llvm_name="test_export")])
        @test_throws "not supported" LibraryFixtures.ir(LibraryFixtures.caller; libs=(library,))
    end

    # Redefining a callee invalidates the exported method's cached bitcode.
    @eval LibraryFixtures helper(value::Int32) = value + Int32(19)
    @test contains(LibraryFixtures.ir(LibraryFixtures.caller), r"add i32 %\S+, 19")
end

@testset "inlining Julia libraries" begin
    library(; kwargs...) = GPUCompiler.JuliaLibrary(:inlining,
        [GPUCompiler.DeviceLibraryMethod(LibraryFixtures.exported, Int32, (Int32,);
                                         llvm_name="test_export", kwargs...)])
    @test occursin("call fastcc i32 @test_export",
                   LibraryFixtures.ir(LibraryFixtures.caller; libs=(library(),)))
    @test !occursin("@test_export",
                    LibraryFixtures.ir(LibraryFixtures.caller; libs=(library(; always_inline=true),)))
end

@testset "bitcode libraries" begin
    bitcode = LibraryFixtures.bitcode
    upstream = GPUCompiler.BitcodeLibrary(:upstream, bitcode("""
        declare i32 @downstream(i32)
        define i32 @test_export(i32 %value) {
            %result = call i32 @downstream(i32 %value)
            ret i32 %result
        }"""))
    downstream = GPUCompiler.BitcodeLibrary(:downstream, bitcode("""
        define i32 @downstream(i32 %value) {
            %result = mul i32 %value, 37
            ret i32 %result
        }"""))

    # The dependency can precede or follow its caller in the search order.
    for libraries in ((upstream, downstream), (downstream, upstream))
        text = LibraryFixtures.ir(LibraryFixtures.caller; libs=libraries)
        @test occursin("mul i32 %value, 37", text)
        @test !occursin("declare", text)
    end

    # Restart at the first library when `upstream` introduces `downstream`.
    multiplies(name, factor) = GPUCompiler.BitcodeLibrary(name, bitcode("""
        define i32 @downstream(i32 %value) {
            %result = mul i32 %value, $factor
            ret i32 %result
        }"""))
    text = LibraryFixtures.ir(LibraryFixtures.caller;
                              libs=(multiplies(:first, 11), upstream, multiplies(:last, 13)))
    @test occursin("mul i32 %value, 11", text)
    @test !occursin("mul i32 %value, 13", text)

    # Leave unresolved calls for IR validation.
    @test occursin("declare i32 @downstream",
                   LibraryFixtures.ir(LibraryFixtures.caller; libs=(upstream,)))

    # LLVM should coalesce identical `linkonce_odr` definitions.
    shared(name, constant) = GPUCompiler.BitcodeLibrary(Symbol(name), bitcode("""
        define linkonce_odr i32 @shared() { ret i32 $constant }
        define i32 @$name(i32 %value) {
            %shared = call i32 @shared()
            %result = add i32 %value, %shared
            ret i32 %result
        }"""))
    text = LibraryFixtures.ir(LibraryFixtures.other_caller;
                              libs=(shared("test_export", 41), shared("other", 41)))
    @test occursin("ret i32 41", text)
    @test count("define internal fastcc i32 @shared", text) == 1
    @test !occursin("declare", text)

    # An alias can supply the requested symbol.
    aliased = GPUCompiler.BitcodeLibrary(:aliased, bitcode("""
        define i32 @implementation(i32 %value) {
            %result = mul i32 %value, 53
            ret i32 %result
        }
        @test_export = alias i32 (i32), i32 (i32)* @implementation"""))
    text = LibraryFixtures.ir(LibraryFixtures.caller; libs=(aliased,))
    @test occursin("mul i32 %value, 53", text)
    @test !occursin("declare", text)

    # Convergent operations in a library affect its callers, also through an alias.
    barrier = GPUCompiler.BitcodeLibrary(:barrier, bitcode("""
        define i32 @implementation(i32 %value) {
            call void asm sideeffect "barrier.sync 0;", ""() convergent
            ret i32 %value
        }
        @test_export = alias i32 (i32), i32 (i32)* @implementation"""))
    text = LibraryFixtures.ir(LibraryFixtures.caller; libs=(barrier,), optimize=false)
    @test LibraryFixtures.is_convergent_caller(text, "@implementation")
    text = LibraryFixtures.ir(LibraryFixtures.caller; libs=(aliased,), optimize=false)
    @test !LibraryFixtures.is_convergent_caller(text, "@implementation")

    mismatch = GPUCompiler.BitcodeLibrary(:mismatch, bitcode("""
        define float @implementation(float %value) { ret float %value }
        @test_export = alias float (float), float (float)* @implementation"""))
    @test_throws "incompatible" LibraryFixtures.ir(LibraryFixtures.caller; libs=(mismatch,))

    # The two modules have distinct `%pair` types with the same layout.
    returns_struct = GPUCompiler.BitcodeLibrary(:returns_struct, bitcode("""
        %pair = type { i32, i32 }
        declare %pair @make_pair(i32)
        define i32 @test_export(i32 %value) {
            %pair = call %pair @make_pair(i32 %value)
            %result = extractvalue %pair %pair, 1
            ret i32 %result
        }"""))
    makes_struct = GPUCompiler.BitcodeLibrary(:makes_struct, bitcode("""
        %pair = type { i32, i32 }
        define %pair @make_pair(i32 %value) {
            %first = insertvalue %pair undef, i32 %value, 0
            %second = insertvalue %pair %first, i32 43, 1
            ret %pair %second
        }"""))
    text = LibraryFixtures.ir(LibraryFixtures.caller; libs=(returns_struct, makes_struct))
    @test occursin("i32 43", text)
    @test !occursin("declare", text)

    # Reject mismatches before LLVM links the modules.
    mismatch = GPUCompiler.BitcodeLibrary(:mismatch, bitcode("""
        define float @test_export(float %value) { ret float %value }"""))
    @test_throws "incompatible" LibraryFixtures.ir(LibraryFixtures.caller;
                                                   libs=(mismatch,))

    convention = GPUCompiler.BitcodeLibrary(:convention, bitcode("""
        define spir_func i32 @test_export(i32 %value) { ret i32 %value }"""))
    @test_throws "calling convention" LibraryFixtures.ir(LibraryFixtures.caller;
                                                         libs=(convention,))
    convention = GPUCompiler.BitcodeLibrary(:convention, bitcode("""
        define spir_func i32 @implementation(i32 %value) { ret i32 %value }
        @test_export = alias i32 (i32), i32 (i32)* @implementation"""))
    @test_throws "calling convention" LibraryFixtures.ir(LibraryFixtures.caller;
                                                         libs=(convention,))
    variable = GPUCompiler.BitcodeLibrary(:variable, bitcode("""
        @test_export = constant i32 1"""))
    @test_throws "incompatible" LibraryFixtures.ir(LibraryFixtures.caller; libs=(variable,))
    loads = GPUCompiler.BitcodeLibrary(:loads, bitcode("""
        @shared = external global i64
        define i32 @test_export(i32 %value) {
            %shared = load i64, i64* @shared
            %result = trunc i64 %shared to i32
            ret i32 %result
        }"""))
    provides(def) = GPUCompiler.BitcodeLibrary(:provides, bitcode("@shared = $def"))
    @test occursin("ret i32 41",
                   LibraryFixtures.ir(LibraryFixtures.caller;
                                      libs=(loads, provides("constant i64 41"))))
    for def in ("constant i32 41", "addrspace(1) constant i64 41")
        @test_throws "incompatible" LibraryFixtures.ir(LibraryFixtures.caller;
                                                       libs=(loads, provides(def)))
    end

    # Only force inlining when requested.
    noinline = GPUCompiler.BitcodeLibrary(:noinline, bitcode("""
        define i32 @test_export(i32 %value) noinline {
            %result = mul i32 %value, 47
            ret i32 %result
        }"""))
    inline = GPUCompiler.BitcodeLibrary(:inline, bitcode("""
        define i32 @test_export(i32 %value) {
            %result = mul i32 %value, 47
            ret i32 %result
        }"""), always_inline=true)
    @test occursin("call fastcc i32 @test_export",
                   LibraryFixtures.ir(LibraryFixtures.caller; libs=(noinline,)))
    @test !occursin("@test_export",
                    LibraryFixtures.ir(LibraryFixtures.caller; libs=(inline,)))
end

@testset "late imports" begin
    exp_library = LibraryFixtures.exp_library

    # Legalization introduces the first reference to `test_exp`.
    for always_inline in (false, true)
        library = exp_library(LibraryFixtures.library_exp; always_inline)
        text = LibraryFixtures.ir(LibraryFixtures.exp_caller, (Float32,); libs=(library,))
        @test !occursin("llvm.exp", text)
        @test !occursin("declare float @test_exp", text)
        @test occursin("3.000000e+00", text)
        @test occursin("call fastcc float @test_exp", text) == !always_inline
    end
    text = LibraryFixtures.ir(LibraryFixtures.exp_caller, (Float32,);
                              libs=(exp_library(LibraryFixtures.library_exp),),
                              optimize=false)
    @test !occursin("llvm.exp", text)
    @test occursin(r"define internal (fastcc )?float @test_exp", text)
    @test occursin("3.000000e+00", text)

    # Optimizing `loop_exp` separately should unroll its loop.
    text = LibraryFixtures.ir(LibraryFixtures.exp_caller, (Float32,);
                              libs=(exp_library(LibraryFixtures.loop_exp),))
    @test occursin("fmul float", text)
    @test !occursin("phi", text)

    # The verifier needs a location for the new call even if the intrinsic had none.
    unlocated = exp_library(LibraryFixtures.library_exp; always_inline=true)
    @test !occursin("@test_exp", LibraryFixtures.ir(LibraryFixtures.unlocated_caller, (Float32,);
                                                   libs=(unlocated,), debug_level=2))

    # The same export can be called both directly and through a legalized intrinsic.
    text = LibraryFixtures.ir(LibraryFixtures.both_caller, (Float32,);
                              libs=(exp_library(LibraryFixtures.library_exp),))
    @test !occursin("llvm.exp", text)
    @test !occursin("declare float @test_exp", text)
    @test !occursin("unreachable", text)
    @test count("call fastcc float @test_exp", text) == 2

    # Convergent operations in a late import affect its optimization and its callers.
    text = LibraryFixtures.ir(LibraryFixtures.exp_caller, (Float32,);
                              libs=(exp_library(LibraryFixtures.barrier_exp),))
    @test count(r"call .*synchronize", text) == 2
    @test LibraryFixtures.is_convergent_caller(text, "@test_exp")

    # An allocation in a late import still goes through GC lowering.
    library = exp_library(LibraryFixtures.allocating_exp)
    text = LibraryFixtures.ir(LibraryFixtures.exp_caller, (Float32,);
                              libs=(library,), target=:ptx)
    @test !occursin("@julia.", text)
    @test occursin("gpu_gc_pool_alloc", text)

    # Late imports need reflection, CPU feature folding and target sync scopes.
    prepared = GPUCompiler.BitcodeLibrary(:prepared, LibraryFixtures.bitcode("""
        @arch = private constant [12 x i8] c"__CUDA_ARCH\\00"
        declare i32 @__nvvm_reflect(i8*)
        define float @test_exp(float %value) {
            %arch = call i32 @__nvvm_reflect(i8* getelementptr ([12 x i8], [12 x i8]* @arch, i32 0, i32 0))
            %result = uitofp i32 %arch to float
            ret float %result
        }"""))
    text = LibraryFixtures.ir(LibraryFixtures.exp_caller, (Float32,);
                              libs=(prepared,), target=:ptx)
    @test !occursin("__nvvm_reflect", text)
    @test occursin("7.000000e+02", text)
    for fastmath in (false, true)
        text = LibraryFixtures.ir(LibraryFixtures.exp_caller, (Float32,);
                                  libs=(exp_library(LibraryFixtures.ftz_exp),), target=:ptx,
                                  fastmath)
        @test occursin(fastmath ? "1.000000e+00" : "0.000000e+00", text)
    end
    text = LibraryFixtures.ir(LibraryFixtures.exp_caller, (Float32,);
                              libs=(exp_library(LibraryFixtures.fma_exp),), target=:ptx)
    @test !occursin("@julia.cpu", text)
    fence = GPUCompiler.BitcodeLibrary(:fence, LibraryFixtures.bitcode("""
        define float @test_exp(float %value) {
            fence syncscope("workgroup") seq_cst
            ret float %value
        }"""))
    text = LibraryFixtures.ir(LibraryFixtures.exp_caller, (Float32,);
                              libs=(fence,), target=:ptx)
    @test occursin("syncscope(\"block\")", text)

    # An exported alias would require PTX 6.3.
    if NVPTX_LLVM_Backend_jll.is_available()
        aliased = GPUCompiler.BitcodeLibrary(:aliased, LibraryFixtures.bitcode("""
            define float @implementation(float %value) { ret float %value }
            @test_exp = alias float (float), float (float)* @implementation"""))
        text = LibraryFixtures.asm(LibraryFixtures.exp_caller, (Float32,);
                                   libs=(aliased,), target=:ptx)
        @test !occursin(".alias", text)
    end

    # Both the local multiply and the library's addition must survive the name clash.
    helper = GPUCompiler.BitcodeLibrary(:helper, LibraryFixtures.bitcode("""
        define float @helper(float %value) noinline {
            %result = fadd float %value, 7.0
            ret float %result
        }
        define float @test_exp(float %value) {
            %result = call float @helper(float %value)
            ret float %result
        }"""))
    for caller in (LibraryFixtures.helper_caller, LibraryFixtures.shadowing_caller)
        text = LibraryFixtures.ir(caller, (Float32,); libs=(helper,))
        @test count(r"fmul float %\S+, 5\.0", text) == 1
        @test count(r"fadd float %\S+, 7\.0", text) == 1
    end

    # Late imports can bring in fresh copies of runtime functions the kernel already uses.
    library = exp_library(LibraryFixtures.throwing_exp)
    text = LibraryFixtures.ir(LibraryFixtures.throwing_caller, (Float32,);
                              libs=(library,), target=:ptx)
    @test !occursin(r"declare [^@]*@gpu_", text)
    @test !occursin(r"define (?!internal )[^@]*@gpu_", text)

    # The kernel and its late import must report distinct throw sites.
    JuliaContext() do ctx
        job = LibraryFixtures.job(LibraryFixtures.throwing_caller, (Float32,);
                                  libs=(library,), target=:ptx, exception_sites=true,
                                  debug_level=2)
        mod, meta = GPUCompiler.compile(:llvm, job)
        text = string(mod)
        @test !occursin("julia.gpu.exception_site_id", text)
        @test count(r"define [^@]*@gpu_exception_site\d*\(", text) <= 1
        @test length(meta.exception_sites) == 2
        @test any(site -> first(site.frames).func == "throwing_exp", meta.exception_sites)
        LLVM.dispose(mod)
    end
end
