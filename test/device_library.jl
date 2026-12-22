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

struct Params <: GPUCompiler.AbstractCompilerParams
    libraries::Tuple
    exception_sites::Bool
end
GPUCompiler.runtime_module(::CompilerJob{<:Any,Params}) = Runtime
GPUCompiler.uses_exception_sites(job::CompilerJob{<:Any,Params}) =
    job.config.params.exception_sites
GPUCompiler.device_libraries(job::CompilerJob{<:Any,Params}) =
    (job.config.params.libraries..., GPUCompiler.runtime_library(Runtime))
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
