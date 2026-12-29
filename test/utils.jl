# loading Highlights activates the HighlightsExt extension providing the renderer
import Highlights

@testset "deprecated launch-macro helpers" begin
    kwargs = [:(a=1), :(b=2), :(c=3), :(d=4)]
    groups = GPUCompiler.split_kwargs(kwargs, [:a], [:b, :c])
    @test groups == ([:(a=1)], [:(b=2), :(c=3)], [:(d=4)])

    code = Expr(:block)
    vars, var_exprs = GPUCompiler.assign_args!(code, Any[:x, :(y...)])
    @test code.args == [:($(vars[1]) = x), :($(vars[2]) = y)]
    @test var_exprs == [vars[1], :($(vars[2])...)]
end

@testset "failure dumps" begin
    # files of one dump share a base name, wherever they are written
    function check_dump(paths, dir)
        @test length(paths) == 2
        @test all(path -> dirname(path) == dir, paths)
        @test first.(splitext.(paths))[1] == first.(splitext.(paths))[2]
        @test read(paths[1]) == UInt8[1, 2, 3]
        @test read(paths[2], String) == "output"
        rm.(paths)
    end

    withenv("GITHUB_ACTIONS" => nothing, "BUILDKITE" => nothing) do
        paths = GPUCompiler.dump_failure(".bc" => UInt8[1, 2, 3], ".spv" => "output")
        check_dump(paths, tempdir())
    end

    # on GitHub Actions, next to the runner's other temporary files, with a notice
    mktempdir() do runner_temp
        withenv("GITHUB_ACTIONS" => "true", "RUNNER_TEMP" => runner_temp,
                "BUILDKITE" => nothing) do
            paths, output = mktemp() do log, io
                paths = redirect_stdout(io) do
                    GPUCompiler.dump_failure(".bc" => UInt8[1, 2, 3], ".spv" => "output")
                end
                flush(io)
                paths, read(log, String)
            end
            dir = joinpath(runner_temp, "gpucompiler-dumps")
            @test startswith(output, "::notice")
            @test all(path -> occursin(basename(path), output), paths)
            check_dump(paths, dir)

            # failures of the external back-ends point at their dump
            backend = GPUCompiler.ExternalBackend("libdoesnotexist", "Test")
            err = try
                redirect_stdout(devnull) do
                    GPUCompiler.external_result(backend, 1, "Failed to compile", Cstring(C_NULL),
                                                String[], UInt8[1, 2, 3])
                end
                nothing
            catch err
                err
            end
            @test err isa ErrorException
            m = match(r"attach (\S+\.bc)\.", err.msg)
            @test m !== nothing && dirname(m[1]) == dir && read(m[1]) == UInt8[1, 2, 3]
        end
    end
end

using Logging

safe_log() = GPUCompiler.@safe_debug "safe_log"

@testset "safe logging" begin
    # the compiler may run in an older world than the global logger's methods
    # (e.g., when invoked through `invoke_in_world` to reuse precompiled code)
    world = Base.get_world_counter()
    @eval struct NewerLogger <: AbstractLogger end
    @eval Logging.min_enabled_level(::NewerLogger) = Logging.Info
    @eval Logging.shouldlog(::NewerLogger, args...) = true
    @eval Logging.handle_message(::NewerLogger, args...; kwargs...) = nothing
    old_logger = global_logger(NewerLogger())
    try
        @test Base.invoke_in_world(world, safe_log) === nothing
    finally
        global_logger(old_logger)
    end
end

# A function under `@locked` runs with a logger of its own, and the task's logger is also
# where ScopedValues.jl keeps the dynamic scope before Julia 1.11.
const locked_scoped_value = GPUCompiler.ScopedValues.ScopedValue(0)
GPUCompiler.@locked function locked_scoped_read()
    return locked_scoped_value[]
end

@testset "scoped values under the codegen lock" begin
    @test locked_scoped_read() == 0
    @test GPUCompiler.ScopedValues.with(locked_scoped_read, locked_scoped_value => 1) == 1
    # and the scope is the caller's again afterwards
    @test locked_scoped_value[] == 0
end

@testset "mangling" begin
    using demumble_jll

    function mangle(f, argtyps...)
        mangled = GPUCompiler.mangle_sig(Tuple{typeof(f), argtyps...})
        chomp(read(`$(demumble_jll.demumble()) $mangled`, String))
    end

    # basic stuff
    @test mangle(identity) == "identity"
    @test mangle(identity, Nothing) == "identity()"

    # `missing` as a type parameter: comparing against `Nothing` with `==` returns
    # `missing` instead of `false`, which used to throw a `TypeError` in a boolean context.
    @test mangle(identity, Val{missing}) == "identity(Val<missing>)"

    # primitive types
    @test mangle(identity, Int32) == "identity(Int32)"
    @test mangle(identity, Int64) == "identity(Int64)"

    # literals
    @test mangle(identity, Val{1}) == "identity(Val<1>)"
    @test mangle(identity, Val{-1}) == "identity(Val<-1>)"
    @test mangle(identity, Val{Cshort(1)}) == "identity(Val<(short)1>)"
    @test mangle(identity, Val{1.0}) == "identity(Val<0x1p+0>)"
    @test mangle(identity, Val{1f0}) == "identity(Val<0x1p+0f>)"
    @test mangle(identity, Val{'a'}) == "identity(Val<97u>)"
    @test mangle(identity, Val{'∅'}) == "identity(Val<8709u>)"

    # unions
    @test mangle(identity, Union{Int32, Int64}) == "identity(Union<Int32, Int64>)"
    @test mangle(identity, Union, Int, Union{Int64, Int32}) == "identity(Union, Int64, Union<Int32, Int64>)"

    # union alls
    @test mangle(identity, Array) == "identity(Array<T, N>)"
    @test mangle(identity, Tuple) == "identity(Tuple)"
    @test mangle(identity, Vector) == "identity(Array<T, 1>)"
    @test mangle(identity, NTuple{2, I} where {I <: Integer}) == "identity(Tuple<I__Integer, I__Integer>)"

    # Vararg
    @test mangle(identity, Vararg{Int}) == "identity(Int64, ...)"
    @test mangle(identity, Vararg{Int, 2}) == "identity(Int64, Int64)"
    @test mangle(identity, Tuple{1, 2}, Tuple{}, Tuple) == "identity(Tuple<1, 2>, Tuple<>, Tuple)"
    @test mangle(identity, NTuple{2, Int}) == "identity(Tuple<Int64, Int64>)"
    @test mangle(identity, Tuple{Vararg{Int}}) == "identity(Tuple<>)"
    # A `Vararg` whose length is still a `TypeVar`, which is what unwrapping a `UnionAll`
    # leaves behind. It is the same type as the unbounded `Vararg` above, so it mangles alike.
    @test mangle(identity, NTuple{N, Int} where {N}) == "identity(Tuple<>)"
    @test mangle(identity, Val{NTuple{N, Int} where {N}}) == "identity(Val<Tuple<>>)"

    # many substitutions
    @test mangle(identity, Val{1}, Val{2}, Val{3}, Val{4}, Val{5}, Val{6}, Val{7}, Val{8},
                           Val{9}, Val{10}, Val{11}, Val{12}, Val{13}, Val{14}, Val{15},
                           Val{16}, Val{16}) ==
          "identity(Val<1>, Val<2>, Val<3>, Val<4>, Val<5>, Val<6>, Val<7>, Val<8>, Val<9>, Val<10>, Val<11>, Val<12>, Val<13>, Val<14>, Val<15>, Val<16>, Val<16>)"

    # intertwined substitutions
    @test mangle(
        identity, Val{1}, Ptr{Tuple{Ptr{Int}}}, Ptr{Int}, Val{1}, Val{2},
        Tuple{Ptr{Int}}, Tuple{Int8}, Int64, Int8
    ) ==
        "identity(Val<1>, Tuple<Int64*>*, Int64*, Val<1>, Val<2>, Tuple<Int64*>, Tuple<Int8>, Int64, Int8)"

    # problematic examples
    @test mangle(identity, String, Matrix{Float32}, Broadcast.Broadcasted{Broadcast.ArrayStyle{Matrix{Float32}}, Tuple{Base.OneTo{Int64}, Base.OneTo{Int64}}, typeof(Base.literal_pow), Tuple{Base.RefValue{typeof(sin)}, Broadcast.Extruded{Matrix{Float32}, Tuple{Bool, Bool}, Tuple{Int64, Int64}}}}) == "identity(String, Array<Float32, 2>, Broadcasted<ArrayStyle<Array<Float32, 2>>, Tuple<OneTo<Int64>, OneTo<Int64>>, literal_pow, Tuple<RefValue<sin>, Extruded<Array<Float32, 2>, Tuple<Bool, Bool>, Tuple<Int64, Int64>>>>)"

    # the compiler may run in an older world than the methods that print a type parameter
    # value (e.g. when invoked through `invoke_in_world` to reuse precompiled code)
    world = Base.get_world_counter()
    @eval struct NewerVector <: AbstractVector{Float32} end
    @eval Base.size(::NewerVector) = (2,)
    @eval Base.getindex(::NewerVector, i::Int) = Float32(i)
    sig = Tuple{typeof(identity), Val{@eval(NewerVector())}}
    @test Base.invoke_in_world(world, GPUCompiler.mangle_sig, sig) ==
          Base.invokelatest(GPUCompiler.mangle_sig, sig)
end

@testset "highlighting" begin
    ansi_color = "\x1B[3"  # beginning of any foreground color change

    @test GPUCompiler.environment_background("15;0") == (0, 0, 0)
    @test GPUCompiler.environment_background("0;15") == (1, 1, 1)
    @test GPUCompiler.environment_background("0;231") == (1, 1, 1)
    @test GPUCompiler.environment_background("15;232") == ntuple(_ -> 8/255, 3)
    @test GPUCompiler.environment_background("0;255") == ntuple(_ -> 238/255, 3)
    @test GPUCompiler.environment_background("ignored;15;0") == (0, 0, 0)
    @test GPUCompiler.environment_background("") === nothing
    @test GPUCompiler.environment_background("15;unknown") === nothing
    @test GPUCompiler.environment_background("15;256") === nothing

    @test GPUCompiler.is_light_background((1, 1, 1))
    @test !GPUCompiler.is_light_background((0, 0, 0))
    @test GPUCompiler.terminal_background("\e]11;rgb:f/f/f\a") == (1, 1, 1)
    @test GPUCompiler.terminal_background("\e]11;rgb:00/80/ff\e\\") == (0, 128/255, 1)
    @test GPUCompiler.terminal_background("\e]11;rgb:0000/0000/0000\a") == (0, 0, 0)
    @test GPUCompiler.terminal_background("\e]10;rgb:ffff/ffff/ffff\a") === nothing

    old_theme = GPUCompiler.highlight_theme[]
    try
        GPUCompiler.highlight_theme[] = "GitHub"
        @test GPUCompiler.selected_highlight_theme(IOBuffer()) == "GitHub"
    finally
        GPUCompiler.highlight_theme[] = old_theme
    end
    withenv("COLORFGBG" => "0;15") do
        @test GPUCompiler.selected_highlight_theme(IOBuffer()) == "Monokai Pro Light"
    end
    withenv("COLORFGBG" => "15;0") do
        @test GPUCompiler.selected_highlight_theme(IOBuffer()) == "Monokai Pro"
    end

    @testset "PTX" begin
        sample = """
            max.s64         %rd24, %rd18, 0;
            add.s64         %rd7, %rd23, -1;
            setp.lt.u64     %p2, %rd7, %rd24;
            @%p2 bra        \$L__BB0_3;
        """
        highlighted = sprint(GPUCompiler.highlight, sample, "ptx"; context = (:color => true))
        @test occursin(ansi_color, highlighted)

        # no color without a color-enabled IO
        plain = sprint(GPUCompiler.highlight, sample, "ptx")
        @test plain == sample
    end

    @testset "SPIR-V" begin
        sample = """
                       OpCapability Kernel
                  %1 = OpExtInstImport "OpenCL.std"
                 %10 = OpTypeInt 32 0
        """
        highlighted = sprint(GPUCompiler.highlight, sample, "spirv"; context = (:color => true))
        @test occursin(ansi_color, highlighted)
    end

    @testset "LLVM" begin
        sample = """
            define i32 @add(i32 %x, i32 %y) {
              %sum = add i32 %x, %y
              ret i32 %sum
            }
        """
        highlighted = sprint(GPUCompiler.highlight, sample, "llvm"; context = (:color => true))
        @test occursin(ansi_color, highlighted)
    end

    @testset "GCN" begin
        sample = """
            v_add_u32     v3, vcc, s0, v0
            v_mov_b32     v4, s1
            s_endpgm
        """
        highlighted = sprint(GPUCompiler.highlight, sample, "gcn"; context = (:color => true))
        @test occursin(ansi_color, highlighted)
    end

    @testset "unknown lexers pass through" begin
        sample = "some random text\n"
        highlighted = sprint(GPUCompiler.highlight, sample, "metal"; context = (:color => true))
        @test highlighted == sample
    end
end


import GPUCompiler: StackedMethodTable
import Core.Compiler: findsup, findall, isoverlayed

Base.Experimental.@MethodTable(LayerMT)
Base.Experimental.@MethodTable(OtherMT)

OverlayMT() = Core.Compiler.OverlayMethodTable(Base.get_world_counter(), LayerMT)
StackedMT() = StackedMethodTable(Base.get_world_counter(), LayerMT)
DoubleStackedMT() = StackedMethodTable(Base.get_world_counter(), OtherMT, LayerMT)

@testset "StackedMethodTable -- Unoverlayed" begin
    if VERSION >= v"1.11.0-DEV.363"
        @test isoverlayed(OverlayMT()) == true
        @test isoverlayed(StackedMT()) == true
        @test isoverlayed(DoubleStackedMT()) == true
    end

    o_sin  = findsup(Tuple{typeof(sin), Float64}, OverlayMT())
    s_sin  = findsup(Tuple{typeof(sin), Float64}, StackedMT())
    ss_sin = findsup(Tuple{typeof(sin), Float64}, DoubleStackedMT())
    @test s_sin == o_sin
    @test ss_sin == o_sin

    o_sin  = findall(Tuple{typeof(sin), Float64}, OverlayMT())
    s_sin  = findall(Tuple{typeof(sin), Float64}, StackedMT())
    ss_sin = findall(Tuple{typeof(sin), Float64}, DoubleStackedMT())
    if VERSION >= v"1.11.0-DEV.363"
        @test o_sin.matches == s_sin.matches
        @test o_sin.matches == ss_sin.matches
    else
        @test o_sin.matches.matches == s_sin.matches.matches
        @test o_sin.matches.matches == ss_sin.matches.matches
        @test o_sin.overlayed == s_sin.overlayed
        @test o_sin.overlayed == ss_sin.overlayed
        @test o_sin.overlayed == false
    end
end

# Note: This must be a top-level otherwise the tests below will not see the new function.
prev_world = Base.get_world_counter()
Base.Experimental.@overlay LayerMT function Base.sin(x::Float64) end
next_world = Base.get_world_counter()

@test next_world > prev_world

@testset "StackedMethodTable -- Overlayed" begin
    o_sin = findsup(Tuple{typeof(sin), Float64}, OverlayMT())
    s_sin = findsup(Tuple{typeof(sin), Float64}, StackedMT())
    ss_sin = findsup(Tuple{typeof(sin), Float64}, DoubleStackedMT())
    @test s_sin == o_sin
    @test ss_sin == o_sin

    worlds = o_sin[2]
    @test worlds.min_world > prev_world
    @test worlds.max_world == typemax(typeof(next_world))

    o_sin  = findall(Tuple{typeof(sin), Float64}, OverlayMT())
    s_sin  = findall(Tuple{typeof(sin), Float64}, StackedMT())
    ss_sin = findall(Tuple{typeof(sin), Float64}, DoubleStackedMT())
    if VERSION >= v"1.11.0-DEV.363"
        @test o_sin.matches == s_sin.matches
        @test o_sin.matches == ss_sin.matches
    else
        @test o_sin.matches.matches == s_sin.matches.matches
        @test o_sin.matches.matches == ss_sin.matches.matches
        @test o_sin.overlayed == s_sin.overlayed
        @test o_sin.overlayed == ss_sin.overlayed
        @test o_sin.overlayed == true
    end
end


module StackTables
    Base.Experimental.@MethodTable(A)
    Base.Experimental.@MethodTable(B)
    Base.Experimental.@MethodTable(C)
    f(x) = 0
    Base.Experimental.@overlay A f(x::Int) = 1
    Base.Experimental.@overlay B f(x::Integer) = 2
    Base.Experimental.@overlay C f(x) = 3
    g(x) = 0
    Base.Experimental.@overlay B g(x::Float64) = 1
    h(x::Int) = 0
    h(x::Float64) = 0
    function k end
    Base.Experimental.@overlay C k(x) = 1
    function amb end
    Base.Experimental.@overlay A amb(x::Int, y) = 1
    Base.Experimental.@overlay A amb(x, y::Int) = 2
end

@testset "stacked method tables" begin
    # the flat stack that `method_table_view` uses behaves like nested `StackedMethodTable`s
    world = Base.get_world_counter()
    T = StackTables
    lookup(r) = r isa Core.Compiler.MethodLookupResult ?
        ([(m.method, m.spec_types, m.fully_covers) for m in r.matches],
         r.valid_worlds.min_world, r.valid_worlds.max_world, r.ambig) :
        r === nothing ? nothing : (lookup(r.matches), r.overlayed)
    sup((match, worlds, rest...)) =
        (match === nothing ? nothing : match.method, worlds.min_world, worlds.max_world, rest...)
    for (tables, nested) in (
            ((T.A, T.B, T.C), StackedMethodTable(world, T.A,
                                  StackedMethodTable(world, T.B, StackedMethodTable(world, T.C)))),
            ((T.A, T.B), StackedMethodTable(world, T.A, StackedMethodTable(world, T.B))))
        flat = GPUCompiler.stack_method_tables(world, tables...)
        @test isoverlayed(flat)
        for sig in (Tuple{typeof(T.f),Int}, Tuple{typeof(T.f),Int32}, Tuple{typeof(T.f),Any},
                    Tuple{typeof(T.f),Float64}, Tuple{typeof(T.g),Any},
                    Tuple{typeof(T.g),Float64}, Tuple{typeof(T.h),Any}, Tuple{typeof(T.h),Int},
                    Tuple{typeof(T.k),Int}, Tuple{typeof(T.amb),Int,Int},
                    Tuple{typeof(T.amb),Any,Any}, Tuple{typeof(+),Any,Any}),
            limit in (-1, 1, 3)
            @test lookup(findall(sig, flat; limit)) == lookup(findall(sig, nested; limit))
            @test sup(findsup(sig, flat)) == sup(findsup(sig, nested))
        end
    end
    @test !isoverlayed(GPUCompiler.stack_method_tables(world))

    # the comparison above covers `ambig`
    r = findall(Tuple{typeof(T.amb),Any,Any}, GPUCompiler.stack_method_tables(world, T.A))
    @test (r isa Core.Compiler.MethodLookupResult ? r : r.matches).ambig
end

@testset "Mock Enzyme" begin
    id = Enzyme.deferred_codegen_id(typeof(identity), Tuple{Vector{Float64}}, Val(false))
    @test id isa UInt && id >= UInt(1) << 62
    # Check that we can call this function from the CPU, to support deferred codegen for Enzyme.
    @test ccall("extern deferred_codegen", llvmcall, UInt, (UInt,), id) == id
end

@testset "deserves_argbox" begin
    @test !GPUCompiler.deserves_argbox(Int)
    @test !GPUCompiler.deserves_argbox(Tuple{Int, Vector{Int}})
    @test GPUCompiler.deserves_argbox(Vector{Int})
    @test GPUCompiler.deserves_argbox(Base.RefValue{Int})

    # A large immutable with GC pointers needs 32-bit field descriptors, so Julia stores it
    # boxed even though `mayinlinealloc` is set.
    BigWithPointer = Tuple{NTuple{4100, Float64}, Vector{Float64}}
    @test !Base.allocatedinline(BigWithPointer)
    @test GPUCompiler.deserves_argbox(BigWithPointer)
    @test !GPUCompiler.deserves_argbox(NTuple{4100, Float64})
end

# a target that no LLVM library has
struct UnknownTarget <: GPUCompiler.AbstractCompilerTarget end
GPUCompiler.llvm_triple(::UnknownTarget) = "unknown-unknown-unknown"

@testset "target machines" begin
    # targets that the LLVM library lacks have no target machine
    @test GPUCompiler.llvm_machine(UnknownTarget()) === nothing
    @test GPUCompiler.lookup_target(SubString(Sys.MACHINE)) isa LLVM.Target
    @test GPUCompiler.with_llvm_machine(tm -> tm isa LLVM.TargetMachine, NativeCompilerTarget())
end

@testset "back-end LLVM versions" begin
    # the back-end libraries report the version of their LLVM (with the llvmgpu toolchain,
    # libLLVMGPU generates the code; see test/toolchain.jl)
    function library_version(library, prefix)
        major, minor, patch = Ref{Cuint}(), Ref{Cuint}(), Ref{Cuint}()
        Libdl = GPUCompiler.Libdl
        f = Libdl.dlsym(Libdl.dlopen(library), "$(prefix)GetLLVMVersion")
        ccall(f, Cvoid, (Ref{Cuint}, Ref{Cuint}, Ref{Cuint}), major, minor, patch)
        VersionNumber(major[], minor[], patch[])
    end
    if !llvmgpu && NVPTX_LLVM_Backend_jll.is_available()
        @test GPUCompiler.backend_llvm_version(PTXCompilerTarget(; cap=v"7.0")) ==
              library_version(NVPTX_LLVM_Backend_jll.libnvptx, "NVPTX")
    end
    if !llvmgpu && SPIRV_LLVM_Backend_jll.is_available()
        @test GPUCompiler.backend_llvm_version(SPIRVCompilerTarget(; backend=:llvm)) ==
              library_version(SPIRV_LLVM_Backend_jll.libspirv, "SPIRV")
    end
    @test GPUCompiler.backend_llvm_version(NativeCompilerTarget()) == LLVM.version()

    # code generators that aren't LLVM
    @test GPUCompiler.backend_llvm_version(PTXCompilerTarget(; cap=v"7.0", backend=:nvvm)) ===
          nothing
    @test GPUCompiler.backend_llvm_version(SPIRVCompilerTarget(; backend=:khronos)) === nothing
    @test GPUCompiler.backend_llvm_version(
        MetalCompilerTarget(; macos=v"15", metal=v"3.2", air=v"2.7")) === nothing
end

# run the legalized reversals on the host to check their results
@testset "legalization of $op.i$width" for (op, width) in
        (("bitreverse", 2), ("bitreverse", 7), ("bitreverse", 12), ("bitreverse", 24),
         ("bitreverse", 31), ("bitreverse", 33), ("bitreverse", 63), ("bswap", 48))
    ir = Context() do ctx
        mod = parse(LLVM.Module, """
            declare i$width @llvm.$op.i$width(i$width)
            define i64 @entry(i64 %x) {
              %t = trunc i64 %x to i$width
              %r = call i$width @llvm.$op.i$width(i$width %t)
              %z = zext i$width %r to i64
              ret i64 %z
            }""")
        @test GPUCompiler.legalize_odd_width_integers!(mod)
        @test !GPUCompiler.legalize_odd_width_integers!(mod)
        @test verify(mod) === nothing
        string(mod)
    end
    @test !occursin("call i$width ", ir)
    f = @eval x -> Base.llvmcall(($ir, "entry"), UInt64, Tuple{UInt64}, x)
    reference = op == "bswap" ? bswap : bitreverse
    for x in UInt64[0, 1, 2, 5, typemax(UInt64), 1 << (width - 1), rand(UInt64, 20)...]
        @test Base.invokelatest(f, x) == reference(x << (64 - width))
    end
end

# run the expanded operations on the host, comparing with LLVM's own legalization
@testset "expansion of i$width" for width in (65, 67, 96, 128)
    T = "i$width"
    amount = """
        %m = urem i64 %n, $width
        %s = zext i64 %m to $T"""
    binop(op) = "%r = $op $T %a, %b"
    icmp(pred) = "%c = icmp $pred $T %a, %b\n%r = zext i1 %c to $T"
    bodies = [binop.(["add", "sub", "mul", "and", "or", "xor"]);
              icmp.(["eq", "ne", "ult", "ule", "ugt", "uge", "slt", "sle", "sgt", "sge"]);
              ["$amount\n%r = $op $T %a, %s" for op in ("shl", "lshr", "ashr")];
              ["%r = $op $T %a, $n" for op in ("shl", "lshr", "ashr") for n in (1, 63, 64)];
              """
              %c = icmp ult i64 %n, 128
              %q = select i1 %c, $T %a, $T 36893488147419103231
              %r = freeze $T %q"""]
    # (combining the inputs to use every bit of the operands, and returning either half)
    ir(body) = """
        define i64 @entry(i64 %x, i64 %y, i64 %n, i8 %h) {
        entry:
          %high = trunc i8 %h to i1
          %upper = icmp ugt i8 %h, 1
          %xs = sext i64 %x to $T
          %yz = zext i64 %y to $T
          %xh = shl $T %xs, $(width - 64)
          %a = xor $T %xh, %yz
          %ys = sext i64 %y to $T
          br i1 %high, label %other, label %exit
        other:
          br label %exit
        exit:
          %b = phi $T [ %yz, %entry ], [ %ys, %other ]
          $body
          %rh = ashr $T %r, $(width - 64)
          %lo = trunc $T %r to i64
          %hi = trunc $T %rh to i64
          %z = select i1 %upper, i64 %hi, i64 %lo
          ret i64 %z
        }"""
    values = UInt64[0, 1, 2, typemax(UInt64), typemax(Int64), UInt64(1) << 63, 1 << 32,
                    0x0123456789abcdef]
    inputs = [(x, y, n, h) for x in values for y in values
                           for n in UInt64[0, 1, 31, 63, 64, 65, 127, 200] for h in 0x00:0x03]
    @testset "$body" for body in bodies
        expanded = Context() do ctx
            mod = parse(LLVM.Module, ir(body))
            @test GPUCompiler.expand_wide_integers!(mod) do builder, x, y
                hi = mul!(builder, zext!(builder, x, LLVM.Int128Type()),
                          zext!(builder, y, LLVM.Int128Type()))
                trunc!(builder, lshr!(builder, hi, ConstantInt(LLVM.Int128Type(), 64)),
                       x.value_type)
            end
            @test verify(mod) === nothing
            string(mod)
        end
        body == binop("mul") || @test !occursin(Regex("\\b$T\\b"), expanded)
        run(ir) = @eval (x, y, n, h) -> Base.llvmcall(($ir, "entry"), UInt64,
                                                      Tuple{UInt64,UInt64,UInt64,UInt8}, x, y, n, h)
        f, g = run(ir(body)), run(expanded)
        @test Base.invokelatest(map, args -> f(args...), inputs) ==
              Base.invokelatest(map, args -> g(args...), inputs)
    end

    # freezing a value makes both halves defined
    for body in ("%q = select i1 undef, $T %a, $T %b", "%q = shl $T %a, $width",
                 "%q = lshr $T %a, 36893488147419103231")
        Context() do ctx
            mod = parse(LLVM.Module, ir("$body\n%r = freeze $T %q"))
            @test GPUCompiler.expand_wide_integers!((builder, x, y) -> error(), mod)
            @test verify(mod) === nothing
            @test !occursin(r"poison|select i1 undef|shl i64 .*, (6[4-9]|[7-9]\d)$"m, string(mod))
        end
    end

    # functions with operations that aren't supported are left alone
    Context() do ctx
        for body in ("%r = udiv $T %a, 3",
                     "%w = sext $T %a to i256\n%r = trunc i256 %w to $T")
            mod = parse(LLVM.Module, ir(body))
            before = string(mod)
            @test !GPUCompiler.expand_wide_integers!((args...) -> error(), mod)
            @test string(mod) == before
        end
    end
end

@testset "elementwise scalarization" begin
    JuliaContext() do ctx
        @dispose mod=parse(LLVM.Module, """
            declare <2 x float> @llvm.powi.v2f32.i32(<2 x float>, i32)
            define <2 x float> @test(<2 x float> %value, i32 %power) {
                %result = call afn <2 x float> @llvm.powi.v2f32.i32(<2 x float> %value, i32 %power)
                ret <2 x float> %result
            }
            """) begin
            @test GPUCompiler.scalarize_vector_calls!((call, intrinsic) -> true,
                                                       mod.functions["test"])
            @test verify(mod) === nothing
            @test count("call afn float @llvm.powi.f32.i32", string(mod)) == 2
        end
    end
end

@testset "has_color" begin
    @test !GPUCompiler.has_color(IOBuffer())
    @test !GPUCompiler.has_color(IOContext(IOBuffer()))
    @test !GPUCompiler.has_color(IOContext(IOBuffer(), :color => false))
    @test GPUCompiler.has_color(IOContext(IOBuffer(), :color => true))
    @test GPUCompiler.has_color(stderr) == get(stderr, :color, false)
end
