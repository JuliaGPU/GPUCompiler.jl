for backend in (:nvptx, :nvvm)
if backend === :nvptx && !NVPTX_LLVM_Backend_jll.is_available()
    @test_skip "requires NVPTX_LLVM_Backend_jll"
    continue
elseif backend === :nvvm && !PTX.nvvm_available()
    @test_skip "requires libNVVM from CUDA 13.5+"
    continue
end
@testset "$backend" begin

@testset "IR" begin

@testset "exceptions" begin
    # plain exceptions should get lowered to a call to the GPU run-time, not a
    # jl_throw referencing a jl_value_t representing the exception
    @test @filecheck PTX.code_llvm(Tuple{}; backend, dump_module=true) do
        @check_not "jl_throw"
        @check "gpu_report_exception"
        throw(DivideError())
    end
end

@testset "functions named like throw functions" begin
    # only calls to the run-time's throw functions are lowered, not calls to a
    # Julia function whose name happens to contain one of their names
    mod = @eval module $(gensym())
        @noinline handle_jl_error(x) = x > 0 ? x + 1 : x - 1
        kernel(p, x) = (unsafe_store!(p, handle_jl_error(x)); nothing)
    end
    @test @filecheck begin
        @check_label "define void @{{(julia|j)_kernel[0-9_]*}}"
        @check "call {{.*}}handle_jl_error"
        @check "store"
        @check_not "gpu_report_exception"
        PTX.code_llvm(mod.kernel, Tuple{Ptr{Int},Int}; backend)
    end
end

@testset "atomic errors" begin
    # `jl_atomic_error` is one of codegen's throw functions too
    mod = @eval module $(gensym())
        mutable struct Atomic
            @atomic x::Int
        end
        kernel(p, a) = (unsafe_store!(p, getfield(a, :x, :not_atomic)); nothing)
    end
    @test @filecheck begin
        @check_label "define void @{{(julia|j)_kernel[0-9_]*}}"
        @check_not "atomic_error"
        @check "gpu_report_exception"
        PTX.code_llvm(mod.kernel, Tuple{Ptr{Int},mod.Atomic}; backend)
    end
end

@testset "bounds-checked loops" begin
    mod = @eval module $(gensym())
        @inline function load(ptr, len, i)
            (i - 1) % UInt < len % UInt || throw(BoundsError())
            return unsafe_load(ptr, i)
        end
        # the check on `a` isn't on the induction variable, so IRCE can't remove it
        function dot(c, a, b, len, n, m, stride)
            acc = 0f0
            for k in 1:n
                acc += load(a, len, m + (k - 1) * stride) * load(b, len, k)
            end
            unsafe_store!(c, acc)
            return
        end
    end
    types = Tuple{Ptr{Float32},Ptr{Float32},Ptr{Float32},Int,Int,Int,Int}

    # the check's side exit is weighed as unlikely, which lets LLVM 23+ runtime-unroll the loop
    if llvmgpu || LLVM.version() >= v"23"
        @test @filecheck begin
            @check_label "define void @{{.*}}dot"
            @check "epil"
            PTX.code_llvm(mod.dot, types)
        end
    end
end

@testset "membership of a tuple" begin
    # inference evaluates this, so that a branch that isn't taken doesn't have to compile
    mod = @eval module $(gensym())
        only_for_size_4(::Val{4}) = 1
        function kernel(p::Core.LLVMPtr{T,1}, n) where {T}
            for i in 1:n
                if sizeof(T) in (4, 8, 16) || T in (Float32, Float64)
                    only_for_size_4(Val(sizeof(T)))
                end
                unsafe_store!(p, unsafe_load(p, i))
            end
            return
        end
        folded() = Val((2 in (4, 8, 16), 8 in (4, 8, 16), Int in (Int, Float32), 1 in (),
                        :a in (:a, :b)))

        # long tuples aren't unrolled
        long(p, x) = (unsafe_store!(p, x in $(Tuple(1:3:192))); nothing)

        # methods for other types still apply
        struct Needle end
        Base.in(::Needle, ::Tuple{Int}) = true
        custom() = Val(Needle() in (1,))
    end
    job, _ = PTX.create_job(mod.kernel, Tuple{Core.LLVMPtr{Float16,1}, Int}; backend, kernel=true)
    asm = GPUCompiler.compile((asm, meta) -> asm, :asm, job)
    @test occursin(".visible .entry", asm)

    job, _ = PTX.create_job(mod.folded, Tuple{}; backend)
    @test only(GPUCompiler.code_typed(job))[2] ===
          Val{(false, true, true, false, true)}
    job, _ = PTX.create_job(mod.custom, Tuple{}; backend)
    @test only(GPUCompiler.code_typed(job))[2] === Val{true}

    job, _ = PTX.create_job(mod.long, Tuple{Core.LLVMPtr{Bool,1}, Int}; backend, kernel=true)
    @test length(only(GPUCompiler.code_typed(job))[1].code) < 100
    asm = GPUCompiler.compile((asm, meta) -> asm, :asm, job)
    @test occursin(".visible .entry", asm)
end

@testset "exception sites" begin
    mod = @eval module $(gensym())
        import ..GPUCompiler
        function kernel(p, i)
            i == 1 && GPUCompiler.@gputhrow "FirstError" "first reason"
            i == 2 && GPUCompiler.@gputhrow "SecondError" "second reason"
            unsafe_store!(p, i)
            return
        end
    end
    types = Tuple{Ptr{Int},Int}
    line = first(methods(mod.kernel)).line

    # the sites share a single report of their id, which the test runtime stores
    @test @filecheck begin
        @check_label "define ptx_kernel void @{{.*}}kernel"
        @check_not "julia.gpu.exception_site_id"
        @check_not "gpu_report_exception"
        @check_label "exception:"
        @check "phi i32 [ {{[12]}}, %{{.*}} ], [ {{[12]}}, %{{.*}} ]"
        @check "store i32"
        @check "trap"
        PTX.code_llvm(mod.kernel, types; backend, exception_sites=true, kernel=true, debug_level=1)
    end

    # with backtraces, which start at the caller of `@gputhrow`
    for debug_level in (1, 2)
        _, meta = PTX.code_execution(mod.kernel, types; backend, exception_sites=true,
                                     debug_level)
        sites = sort(meta.exception_sites; by=site -> site.name)
        @test [(site.name, site.reason) for site in sites] ==
              [("FirstError", "first reason"), ("SecondError", "second reason")]
        for (i, site) in enumerate(sites)
            frame = only(site.frames)
            @test frame.func == "kernel"
            @test frame.line == line + i
        end
    end

    # at debug level 0, nothing is known about the exception
    @test @filecheck begin
        @check_label "define ptx_kernel void @{{.*}}kernel"
        @check_not "phi i32"
        @check "store i32 0"
        PTX.code_llvm(mod.kernel, types; backend, exception_sites=true, kernel=true, debug_level=0)
    end
    _, meta = PTX.code_execution(mod.kernel, types; backend, exception_sites=true, debug_level=0)
    @test isempty(meta.exception_sites)

    # back-ends that don't opt in are unaffected (the test runtime's `signal_exception`
    # doesn't validate)
    _, meta = PTX.code_execution(mod.kernel, types; backend, debug_level=1, validate=false)
    @test !haskey(meta, :exception_sites)
    @test @filecheck begin
        @check "gpu_report_exception"
        @check_not "gpu_exception_site"
        PTX.code_llvm(mod.kernel, types; backend, kernel=true, debug_level=1)
    end

    # sites in runtime functions that optimization introduces calls to (`gc_pool_alloc`,
    # which reports running out of memory) are numbered along with the kernel's
    mod = @eval module $(gensym())
        import ..GPUCompiler
        mutable struct Box
            x::Int
        end
        @noinline value(b) = b.x
        function kernel(p, i)
            unsafe_store!(p, value(Box(i)))
            i == 0 && GPUCompiler.@gputhrow "Error" "reason"
            return
        end
    end
    _, meta = PTX.code_execution(mod.kernel, Tuple{Ptr{Int},Int};
                                 backend, exception_sites=true, debug_level=1)
    @test length(meta.exception_sites) == 2
    @test any(site -> (site.name, site.reason) == ("Error", "reason"), meta.exception_sites)

    # throwing the same exception from several places only costs an id for each at level 2;
    # below, they share one, and the backtrace ends where they differ
    mod = @eval module $(gensym())
        import ..GPUCompiler
        @inline check(i, n) = i == n && GPUCompiler.@gputhrow "Error" "reason"
        function kernel(p, i)
            check(i, 1)
            unsafe_store!(p, i)
            check(i, 2)
            return
        end
    end
    line = first(methods(mod.kernel)).line
    sites(debug_level) = PTX.code_execution(mod.kernel, types; backend, exception_sites=true,
                                            debug_level)[2].exception_sites
    # (listing how it could continue)
    site = only(sites(1))
    @test [frame.func for frame in site.frames] == ["check", "multiple call sites"]
    @test [[(frame.func, frame.line) for frame in caller] for caller in site.callers] ==
          [[("kernel", line + 1)], [("kernel", line + 3)]]
    @test occursin(r"\[1\] check at .*\nCalled from one of:\n  - kernel at .*:\d+\n  - kernel at .*:\d+$",
                   sprint(GPUCompiler.show_backtrace, site))
    @test sort([[(frame.func, frame.line) for frame in site.frames[2:end]] for site in sites(2)]) ==
          [[("kernel", line + 1)], [("kernel", line + 3)]]
    @test @filecheck begin
        @check_label "exception:"
        @check_not "phi"
        @check "store i32 1"
        PTX.code_llvm(mod.kernel, types; backend, exception_sites=true, kernel=true, debug_level=1)
    end

    # functions that aren't inlined have a single site, at any debug level
    mod = @eval module $(gensym())
        import ..GPUCompiler
        @noinline fail() = GPUCompiler.@gputhrow "Error" "reason"
        function kernel(p, i)
            i == 1 && fail(); unsafe_store!(p, i, 1)
            i == 2 && fail(); unsafe_store!(p, i, 2)
            i == 3 && fail(); unsafe_store!(p, i, 3)
            i == 4 && fail(); unsafe_store!(p, i, 4)
            i == 5 && fail(); unsafe_store!(p, i, 5)
            return
        end
    end
    for debug_level in (1, 2)
        site = only(sites(debug_level))
        @test [frame.func for frame in site.frames] == ["fail", "multiple call sites"]
        @test all(caller -> only(caller).func == "kernel", site.callers)
        # only some are listed
        @test endswith(sprint(GPUCompiler.show_backtrace, site), "\n  - ...")
    end

    # only the calls to such a function are listed. walking every path to the kernel would take
    # exponential time here, as the last function can call the first one again
    mod = @eval module $(gensym()) end
    row(n) = Symbol(:row, n)
    @eval mod import ..GPUCompiler
    @eval mod @noinline function $(row(30))(i)
        i < 0 && GPUCompiler.@gputhrow "Error" "reason"
        return i > 1000 ? $(row(1))(i - 1)::Int : i
    end
    for n in 29:-1:1
        @eval mod @noinline function $(row(n))(i)
            a = $(row(n + 1))(i)::Int
            b = $(row(n + 1))(i + 1)::Int
            return a + b
        end
    end
    @eval mod kernel(p, i) = (unsafe_store!(p, $(row(1))(i)); nothing)
    for debug_level in (1, 2)
        site = only(sites(debug_level))
        @test [frame.func for frame in site.frames] == ["row30", "multiple call sites"]
        @test [[frame.func for frame in caller] for caller in site.callers] ==
              [["row29", "multiple call sites"], ["row29", "multiple call sites"]]
        @test allunique(first(caller).line for caller in site.callers)
    end

    # one backtrace can also be the start of another, or be missing
    frames = [GPUCompiler.ExceptionFrame("f$i", "file", i) for i in 1:2]
    merged(a, b) = GPUCompiler.merge_backtraces(GPUCompiler.ExceptionSite("Error", "", a),
                                                GPUCompiler.ExceptionSite("Error", "", b))
    @test sprint(GPUCompiler.show_backtrace, merged(frames[1:1], frames)) ==
          "\nStacktrace:\n [1] f1 at file:1\nCalled from one of:\n  - f2 at file:2\n  - unknown"
    @test sprint(GPUCompiler.show_backtrace, merged(empty(frames), frames[1:1])) ==
          "\nThrown from one of:\n  - f1 at file:1\n  - unknown"
    @test merged(frames, frames).callers == []
    let a = GPUCompiler.ExceptionSite("Error", "", frames[1:1]),
        b = GPUCompiler.ExceptionSite("Error", "", frames)
        ab = GPUCompiler.merge_backtraces(a, b)
        @test GPUCompiler.merge_backtraces(ab, a) == GPUCompiler.merge_backtraces(ab, b) == ab
    end
end

@testset "exception sites in a fresh session" begin
    # back-ends opt in after GPUCompiler's precompiled pipeline was inferred without their
    # method. code coverage recompiles that pipeline, so check without it.
    script = """
        using GPUCompiler, NVPTX_LLVM_Backend_jll
        include($(repr(joinpath(@__DIR__, "helpers", "runtime.jl"))))
        include($(repr(joinpath(@__DIR__, "helpers", "ptx.jl"))))
        function kernel(p, i)
            i == 1 && GPUCompiler.@gputhrow "Error" "reason"
            unsafe_store!(p, i)
            return
        end
        _, meta = PTX.code_execution(kernel, Tuple{Ptr{Int},Int};
                                     exception_sites=true, debug_level=1)
        site = only(meta.exception_sites)
        (site.name, site.reason) == ("Error", "reason") || exit(1)
        """
    cmd = `$(Base.julia_cmd()) --code-coverage=none --project=$(Base.active_project()) -e $script`
    @test success(pipeline(cmd; stdout, stderr))
end

LLVM.version() >= v"17" && @testset "alignment inference" begin
    # accesses get the alignment that can be proven, here from that of a global, which the
    # back-end needs to vectorize them
    mod = @eval module $(gensym())
        kernel(i::Int) = Base.llvmcall(("""
            @shmem = internal addrspace(3) global [64 x i64] zeroinitializer, align 16
            define i64 @entry(i64 %i) #0 {
              %j = xor i64 %i, 1
              %q = getelementptr inbounds i64, ptr addrspace(3) @shmem, i64 %j
              store i64 %i, ptr addrspace(3) %q, align 1
              %p = getelementptr inbounds i64, ptr addrspace(3) @shmem, i64 %i
              %v = load i64, ptr addrspace(3) %p, align 1
              ret i64 %v
            }
            attributes #0 = { alwaysinline }""", "entry"), Int, Tuple{Int}, i)
    end
    @test @filecheck begin
        @check "store i64 {{.*}}, ptr addrspace(3) {{.*}}, align 8"
        @check "load i64, ptr addrspace(3) {{.*}}, align 8"
        PTX.code_llvm(mod.kernel, Tuple{Int}; backend)
    end
end

:NVPTX in LLVM.backends() && @testset "middle-end subtarget" begin
    # the cost model needs the device's subtarget to know whether `half` pairs can be
    # multiplied as a vector (issue #1191). both loads come first, as the pointers may alias
    mod = @eval module $(gensym())
        using Core.Intrinsics: pointerref, pointerset
        function kernel(y, x)
            a, b = pointerref(x, 1, 4), pointerref(x, 2, 2)
            pointerset(y, Float16(60) * a + Float16(127), 1, 4)
            pointerset(y, Float16(60) * b + Float16(127), 2, 2)
            return
        end
    end
    tt = Tuple{Ptr{Float16}, Ptr{Float16}}
    @test @filecheck begin
        @check_not "fmul half"
        @check "fmul <2 x half>"
        @check_not "fmul half"
        PTX.code_llvm(mod.kernel, tt; backend)
    end
    # sm_52 has no `half` arithmetic, and libNVVM doesn't support it
    backend === :nvptx && @test @filecheck begin
        @check_not "fmul <2 x half>"
        PTX.code_llvm(mod.kernel, tt; backend, cap=v"5.2")
    end

    # the CPU is the newest that the in-process LLVM knows, without architecture-specific
    # features, and the PTX ISA isn't forced below what that CPU needs (which LLVM 22+
    # rejects), as libNVVM targets ignore it
    function machine_cpu(; kwargs...)
        tm = GPUCompiler.llvm_machine(PTXCompilerTarget(; backend, kwargs...))
        cpu = tm.cpu
        dispose(tm)
        return cpu
    end
    @test machine_cpu(cap=v"7.5") == "sm_75"
    @test machine_cpu(cap=v"7.4") == "sm_72"
    @test machine_cpu(cap=v"1.0") == ""
    newest = machine_cpu(cap=v"99.0", ptx=v"99.0")
    @test startswith(newest, "sm_") && isdigit(last(newest))
    @test startswith(machine_cpu(cap=v"10.0", ptx=v"6.0"), "sm_")
end

# the reflected architecture is the device's, also when the in-process LLVM doesn't know it
LLVM.version() >= v"17" && @testset "NVVM reflection" begin
    mod = @eval module $(gensym())
        # the key passed directly, and through an address space cast as clang does
        arch() = Base.llvmcall(("""
            @key = private unnamed_addr constant [12 x i8] c"__CUDA_ARCH\\00"
            @key_const = private unnamed_addr addrspace(4) constant [12 x i8] c"__CUDA_ARCH\\00"
            declare i32 @llvm.nvvm.reflect(ptr)
            define i32 @entry() #0 {
              %a = call i32 @llvm.nvvm.reflect(ptr @key)
              %b = call i32 @llvm.nvvm.reflect(ptr addrspacecast (ptr addrspace(4) @key_const to ptr))
              %v = add i32 %a, %b
              ret i32 %v
            }
            attributes #0 = { alwaysinline }""", "entry"), Int32, Tuple{})
        kernel(p) = (unsafe_store!(p, arch()); nothing)
    end
    @test @filecheck begin
        @check_not "llvm.nvvm.reflect"
        @check "store i32 2420"
        PTX.code_llvm(mod.kernel, Tuple{Ptr{Int32}}; backend, cap=v"12.1", ptx=v"8.8",
                      dump_module=true)
    end
end

@testset "stack objects copied through a loop" begin
    # a struct carried through a loop is copied in and out of a dynamically indexed `Ref`;
    # the copies of the loop-carried state can be promoted to registers, leaving the `Ref`
    # as the only stack object
    mod = @eval module $(gensym())
        struct State
            values::NTuple{63,Float32}
            steps::Int32
        end
        @inline function advance(state::State, i)
            updated = Ref(state)
            GC.@preserve updated begin
                ptr = Ptr{Float32}(Base.unsafe_convert(Ptr{State}, updated))
                unsafe_store!(ptr, unsafe_load(ptr, mod1(5i, 63)) + 1f0, mod1(i, 63))
            end
            next = updated[]
            return State(next.values, next.steps + Int32(1))
        end
        function kernel(out, start, steps, rounds)
            state = State(start.values, steps)
            for i in 1:rounds
                state = advance(state, i + Int(state.steps))
            end
            unsafe_store!(out, state.values[1] + state.steps)
            return
        end
    end
    @test @filecheck begin
        @check_label "define ptx_kernel void @{{.*}}kernel"
        @check "alloca"
        @check_not "alloca"
        @check_not "llvm.memcpy"
        PTX.code_llvm(mod.kernel, Tuple{Ptr{Float32},mod.State,Int32,Int};
                      backend, kernel=true)
    end
end

@testset "synchronization scopes" begin
    # front-ends spell scopes like LLVM's SPIR-V back-end; they're renamed for the target
    mod = @eval module $(gensym())
        kernel() = Base.llvmcall("""
            fence syncscope("singlethread") seq_cst
            fence syncscope("subgroup") seq_cst
            fence syncscope("device") seq_cst
            fence syncscope("workgroup") seq_cst
            fence seq_cst
            fence syncscope("cluster") seq_cst
            fence syncscope("device-mem-global") acquire
            fence syncscope("workgroup-mem-local+image") release
            ret void
            """, Nothing, Tuple{})
    end
    @test @filecheck begin
        @check_label "define void @{{(julia|j)_kernel[0-9_]*}}"
        @check "fence syncscope(\"singlethread\") seq_cst"
        @check "fence syncscope(\"block\") seq_cst"
        @check "fence syncscope(\"device\") seq_cst"
        @check "fence syncscope(\"block\") seq_cst"
        @check "fence seq_cst"
        @check "fence syncscope(\"cluster\") seq_cst"
        # PTX orders all memory, so the memory a scope names is dropped
        @check "fence syncscope(\"device\") acquire"
        @check "fence syncscope(\"block\") release"
        PTX.code_llvm(mod.kernel, Tuple{}; backend)
    end
end

@testset "atomic validation" begin
    # validate textual IR, with NVPTX's synchronization scopes, for a PTX target
    function validate_atomics(body; cap, ptx=v"8.4", system_atomics=true)
        source = methodinstance(typeof(identity), Tuple{Int}, Base.get_world_counter())
        target = PTXCompilerTarget(; cap, ptx, system_atomics, backend)
        job = CompilerJob(source, CompilerConfig(target, PTX.CompilerParams(); kernel=true))
        Context(; opaque_pointers=true) do ctx
            mod = parse(LLVM.Module, """
                target datalayout = "$(GPUCompiler.llvm_datalayout(target))"
                define void @kernel(ptr addrspace(1) %p, ptr addrspace(3) %s,
                                    ptr addrspace(7) %c, ptr addrspace(5) %l, ptr %g) {
                  $body
                  ret void
                }""")
            join(first.(GPUCompiler.validate_ir(job, mod)), "\n")
        end
    end

    @testset "unsupported" begin
        for (body, target, reason) in (
                ("%a = atomicrmw add ptr addrspace(1) %p, i32 1 syncscope(\"agent\") monotonic, align 4",
                 (; cap=v"7.0"), "atomic operation with synchronization scope \"agent\""),
                ("fence syncscope(\"agent\") seq_cst",
                 (; cap=v"7.0"), "fence with synchronization scope \"agent\""),
                ("%a = atomicrmw add ptr addrspace(5) %l, i32 1 syncscope(\"device\") monotonic, align 4",
                 (; cap=v"7.0"), "atomic operation in address space 5"),
                ("%a = atomicrmw add ptr addrspace(7) %c, i32 1 syncscope(\"cluster\") monotonic, align 4",
                 (; cap=v"8.0"), "atomic operation on shared::cluster memory"),
                ("%a = load atomic fp128, ptr addrspace(1) %p syncscope(\"device\") monotonic, align 16",
                 (; cap=v"9.0"), "atomic operation on a fp128 value"),
                ("%a = cmpxchg ptr addrspace(1) %p, i128 0, i128 1 syncscope(\"device\") monotonic monotonic, align 16",
                 (; cap=v"8.0", ptx=v"7.8"), "128-bit atomic operation (requires compute capability 9.0 and PTX ISA 8.3)"),
                ("%a = atomicrmw xchg ptr addrspace(1) %p, i128 1 syncscope(\"device\") monotonic, align 16",
                 (; cap=v"9.0", ptx=v"8.0"), "128-bit atomic operation (requires compute capability 9.0 and PTX ISA 8.3)"),
                ("%a = cmpxchg ptr addrspace(1) %p, i128 0, i128 1 monotonic monotonic, align 16",
                 (; cap=v"9.0", ptx=v"8.3"), "system-scope 128-bit atomic operation (requires PTX ISA 8.4)"),
                ("%a = atomicrmw add ptr addrspace(1) %p, i64 1 syncscope(\"device\") monotonic, align 4",
                 (; cap=v"7.0"), "atomic operation with alignment 4 (requires at least 8-byte alignment)"),
                ("%a = atomicrmw add ptr addrspace(1) %p, i32 1 monotonic, align 4",
                 (; cap=v"5.2"), "system-scope atomic operation (requires compute capability 6.0"),
                ("%a = cmpxchg ptr %g, i32 0, i32 1 monotonic monotonic, align 4",
                 (; cap=v"5.2"), "system-scope atomic operation (requires compute capability 6.0"),
                ("%a = atomicrmw fadd ptr addrspace(1) %p, double 1.0 seq_cst, align 8",
                 (; cap=v"5.2"), "system-scope atomic operation (requires compute capability 6.0"),
                ("%a = atomicrmw add ptr addrspace(1) %p, i32 1 monotonic, align 4",
                 (; cap=v"6.1", system_atomics=false), "system-scope atomic operation (not supported on this platform"),
                ("%a = load atomic i128, ptr addrspace(1) %p syncscope(\"device\") seq_cst, align 16",
                 (; cap=v"9.0"), "sequentially-consistent 128-bit atomic load or store"),
                ("store atomic i128 0, ptr addrspace(1) %p syncscope(\"device\") seq_cst, align 16",
                 (; cap=v"9.0"), "sequentially-consistent 128-bit atomic load or store"),
            )
            @test occursin(reason, validate_atomics(body; target...))
        end
    end

    @testset "supported" begin
        for (body, target) in (
                # system scope where it doesn't need system-scope atomics
                ("%a = atomicrmw add ptr addrspace(3) %s, i32 1 monotonic, align 4", (; cap=v"5.2")),
                ("%a = load atomic i32, ptr addrspace(1) %p acquire, align 4\nstore atomic i32 %a, ptr addrspace(1) %p release, align 4",
                 (; cap=v"5.2", system_atomics=false)),
                ("fence seq_cst", (; cap=v"5.2", system_atomics=false)),
                ("%a = atomicrmw add ptr addrspace(1) %p, i32 1 syncscope(\"device\") monotonic, align 4", (; cap=v"5.2")),
                ("%a = atomicrmw add ptr addrspace(1) %p, i32 1 monotonic, align 4", (; cap=v"6.0")),
                # a cluster is a block before sm_90
                ("%a = atomicrmw add ptr addrspace(1) %p, i32 1 syncscope(\"cluster\") monotonic, align 4\nfence syncscope(\"cluster\") acquire",
                 (; cap=v"8.0", ptx=v"7.8")),
                ("%a = atomicrmw add ptr addrspace(7) %c, i32 1 syncscope(\"cluster\") monotonic, align 4", (; cap=v"9.0", ptx=v"7.8")),
                # operations NVPTX expands
                ("%a = atomicrmw nand ptr addrspace(1) %p, i8 1 syncscope(\"block\") monotonic, align 1", (; cap=v"5.2")),
                ("%a = atomicrmw fmax ptr %g, half 1.0 syncscope(\"singlethread\") monotonic, align 2", (; cap=v"5.2")),
                ("%a = load atomic ptr, ptr addrspace(1) %p unordered, align 8", (; cap=v"5.2")),
                ("%a = cmpxchg ptr addrspace(1) %p, i128 0, i128 1 syncscope(\"device\") seq_cst seq_cst, align 16",
                 (; cap=v"9.0", ptx=v"8.3")),
                ("%a = load atomic i128, ptr addrspace(1) %p acquire, align 16", (; cap=v"9.0", ptx=v"8.4")),
            )
            @test validate_atomics(body; target...) == ""
        end
    end

    # the platform restriction is part of the target identity
    @test hash(PTXCompilerTarget(cap=v"6.1")) !=
          hash(PTXCompilerTarget(cap=v"6.1", system_atomics=false))
end

@testset "atomics on the stack" begin
    # atomics on the thread's own memory become plain accesses
    # (typed-pointer IR, which also parses with opaque pointers)
    mod = @eval module $(gensym())
        rmw(v) = Base.llvmcall("""
            %a = alloca i32, align 4
            store i32 1, i32* %a, align 4
            %old = atomicrmw add i32* %a, i32 %0 monotonic, align 4
            ret i32 %old""", Int32, Tuple{Int32}, v)
        cmpxchg(v) = Base.llvmcall("""
            %a = alloca i32, align 4
            store i32 1, i32* %a, align 4
            %r = cmpxchg volatile i32* %a, i32 1, i32 %0 seq_cst seq_cst, align 4
            %old = extractvalue { i32, i1 } %r, 0
            ret i32 %old""", Int32, Tuple{Int32}, v)
        load_store(v) = Base.llvmcall("""
            %a = alloca i32, align 4
            %g = addrspacecast i32* %a to i32 addrspace(5)*
            store atomic i32 %0, i32 addrspace(5)* %g release, align 4
            %old = load atomic i32, i32* %a acquire, align 4
            ret i32 %old""", Int32, Tuple{Int32}, v)
        local_arg(p, v) = Base.llvmcall("""
            %p = bitcast i8 addrspace(5)* %0 to i32 addrspace(5)*
            %old = atomicrmw xchg i32 addrspace(5)* %p, i32 %1 seq_cst, align 4
            ret i32 %old""", Int32, Tuple{Core.LLVMPtr{Int32,5}, Int32}, p, v)
        kernel(v) = (rmw(v); nothing)
    end
    for (f, types) in ((mod.rmw, Tuple{Int32}), (mod.cmpxchg, Tuple{Int32}),
                       (mod.load_store, Tuple{Int32}),
                       (mod.local_arg, Tuple{Core.LLVMPtr{Int32,5}, Int32}))
        for optimize in (true, false)
            ir = sprint(io->PTX.code_llvm(io, f, types; backend, optimize))
            @test !occursin(r"atomicrmw |cmpxchg |load atomic |store atomic ", ir)
        end
        # NVPTX selects an `atom.local` for `cmpxchg`, which ptxas rejects
        asm = sprint(io->PTX.code_native(io, f, types; backend))
        @test !occursin(r"\batom\.|\.(relaxed|acquire|release)\.", asm)
    end
    # the volatile `cmpxchg` keeps its volatile accesses
    @test @filecheck begin
        @check "load volatile i32"
        @check "store volatile i32"
        PTX.code_llvm(mod.cmpxchg, Tuple{Int32}; backend)
    end

    # they aren't validated either, as they don't need atomic instructions
    # (on an architecture without system-scope atomics, which libNVVM doesn't support)
    backend === :nvptx &&
        @test PTX.code_execution(mod.kernel, Tuple{Int32}; backend, cap=v"5.2") isa Tuple
end

@testset "atomics on generic pointers" begin
    # atomics on generic pointers that may point to the stack check whether they do
    mod = @eval module $(gensym())
        rmw(p, v) = Base.llvmcall("""
            %p = inttoptr i64 %0 to i32*
            %old = atomicrmw add i32* %p, i32 %1 syncscope("block") monotonic, align 4
            ret i32 %old""", Int32, Tuple{Ptr{Int32}, Int32}, p, v)
        cmpxchg(p, v) = Base.llvmcall("""
            %p = inttoptr i64 %0 to i32*
            %r = cmpxchg weak volatile i32* %p, i32 1, i32 %1 seq_cst acquire, align 4
            %old = extractvalue { i32, i1 } %r, 0
            ret i32 %old""", Int32, Tuple{Ptr{Int32}, Int32}, p, v)
        load_store(p, v) = Base.llvmcall("""
            %p = inttoptr i64 %0 to i32*
            store atomic i32 %1, i32* %p release, align 4
            %old = load atomic i32, i32* %p monotonic, align 4
            ret i32 %old""", Int32, Tuple{Ptr{Int32}, Int32}, p, v)
        unordered(p) = Base.llvmcall("""
            %p = inttoptr i64 %0 to i32*
            %old = load atomic i32, i32* %p unordered, align 4
            ret i32 %old""", Int32, Tuple{Ptr{Int32}}, p)
        global_cast(p, v) = Base.llvmcall("""
            %p = bitcast i8 addrspace(1)* %0 to i32 addrspace(1)*
            %g = addrspacecast i32 addrspace(1)* %p to i32*
            %old = atomicrmw add i32* %g, i32 %1 monotonic, align 4
            ret i32 %old""", Int32, Tuple{Core.LLVMPtr{Int32,1}, Int32}, p, v)
    end

    for optimize in (true, false)
        # the original operation for other memory, plain accesses for local memory
        @test @filecheck begin
            @check "call i1 @llvm.nvvm.isspacep.local"
            @check "[[OLD:%[^ ]+]] = load i32,"
            @check "[[NEW:%[^ ]+]] = add i32 [[OLD]]"
            @check "store i32 [[NEW]]"
            @check "atomicrmw add {{.*}} syncscope(\"block\") monotonic, align 4{{.*}}, !noalias.addrspace"
            @check "phi i32 [ [[OLD]]"
            @check_not "atomicrmw"
            PTX.code_llvm(mod.rmw, Tuple{Ptr{Int32}, Int32}; backend, optimize, raw=true)
        end
        @test @filecheck begin
            @check "call i1 @llvm.nvvm.isspacep.local"
            @check "load volatile i32"
            @check "store volatile i32"
            @check "cmpxchg weak volatile {{.*}} seq_cst acquire, align 4{{.*}}, !noalias.addrspace"
            PTX.code_llvm(mod.cmpxchg, Tuple{Ptr{Int32}, Int32}; backend, optimize, raw=true)
        end
        @test @filecheck begin
            @check "call i1 @llvm.nvvm.isspacep.local"
            @check "store atomic i32 {{.*}} release, align 4{{.*}}, !noalias.addrspace"
            @check "call i1 @llvm.nvvm.isspacep.local"
            @check "load atomic i32{{.*}} monotonic, align 4{{.*}}, !noalias.addrspace"
            PTX.code_llvm(mod.load_store, Tuple{Ptr{Int32}, Int32}; backend, optimize, raw=true)
        end
    end

    # not for Julia's unordered heap-reference accesses, or pointers to other memory
    @test @filecheck begin
        @check_not "isspacep"
        @check "load atomic i32{{.*}} unordered"
        PTX.code_llvm(mod.unordered, Tuple{Ptr{Int32}}; backend)
    end
    @test @filecheck begin
        @check_not "isspacep"
        @check "atomicrmw add"
        PTX.code_llvm(mod.global_cast, Tuple{Core.LLVMPtr{Int32,1}, Int32}; backend)
    end

    # checked atomics aren't checked again, and the checks are inlined
    Context() do ctx
        ir = parse(LLVM.Module, """
            define i32 @f(i32* %p, i32 %v) {
              %old = atomicrmw add i32* %p, i32 %v monotonic, align 4
              ret i32 %old
            }""")
        @test GPUCompiler.lower_local_atomics!(ir)
        @test !GPUCompiler.lower_local_atomics!(ir)
        @test [LLVM.name(f) for f in ir.functions] == ["f", "llvm.nvvm.isspacep.local"]
    end
    # neither are ones whose `!noalias.addrspace` otherwise rules out local memory
    Context() do ctx
        for (ranges, checked) in (("i32 5, i32 6", false), ("i32 0, i32 -1", false),
                                  ("i32 7, i32 6", false), ("i32 3, i32 4", true))
            ir = parse(LLVM.Module, """
                define void @f(i32* %p) {
                  %old = atomicrmw add i32* %p, i32 1 monotonic, align 4, !noalias.addrspace !0
                  ret void
                }
                !0 = !{$ranges}""")
            @test GPUCompiler.lower_local_atomics!(ir) == checked
        end
    end

    asm = sprint(io->PTX.code_native(io, mod.cmpxchg, Tuple{Ptr{Int32}, Int32}; backend))
    @test occursin("isspacep.local", asm)
    @test occursin("atom.acquire.sys.cas.b32", asm)
end

@testset "floating-point atomics" begin
    # (typed-pointer IR, which also parses with opaque pointers)
    mod = @eval module $(gensym())
        import Core: LLVMPtr
        global_fadd(p, v) = Base.llvmcall("""
            %p = bitcast i8 addrspace(1)* %0 to float addrspace(1)*
            %old = atomicrmw fadd float addrspace(1)* %p, float %1 monotonic, align 4
            ret float %old""", Float32, Tuple{LLVMPtr{UInt8,1}, Float32}, p, v)
        global_fsub(p, v) = Base.llvmcall("""
            %p = bitcast i8 addrspace(1)* %0 to float addrspace(1)*
            %old = atomicrmw fsub float addrspace(1)* %p, float %1 monotonic, align 4
            ret float %old""", Float32, Tuple{LLVMPtr{UInt8,1}, Float32}, p, v)
        shared_fadd(p, v) = Base.llvmcall("""
            %p = bitcast i8 addrspace(3)* %0 to float addrspace(3)*
            %old = atomicrmw fadd float addrspace(3)* %p, float %1 monotonic, align 4
            ret float %old""", Float32, Tuple{LLVMPtr{UInt8,3}, Float32}, p, v)
        generic_fadd(p, v) = Base.llvmcall("""
            %p = inttoptr i64 %0 to float*
            %old = atomicrmw fadd float* %p, float %1 monotonic, align 4
            ret float %old""", Float32, Tuple{Ptr{Float32}, Float32}, p, v)
        others(p) = Base.llvmcall("""
            %h = bitcast i8 addrspace(1)* %0 to half addrspace(1)*
            %d = bitcast i8 addrspace(1)* %0 to double addrspace(1)*
            %f = bitcast i8 addrspace(1)* %0 to float addrspace(1)*
            %i = bitcast i8 addrspace(1)* %0 to i32 addrspace(1)*
            %a = atomicrmw fadd half addrspace(1)* %h, half 0xH3C00 monotonic, align 2
            %b = atomicrmw fadd double addrspace(1)* %d, double 1.0 monotonic, align 8
            %c = atomicrmw fmax float addrspace(1)* %f, float 1.0 monotonic, align 4
            %e = atomicrmw add i32 addrspace(1)* %i, i32 1 monotonic, align 4
            ret void""", Cvoid, Tuple{LLVMPtr{UInt8,1}}, p)
    end
    f32_atomics = ((mod.global_fadd, Core.LLVMPtr{UInt8,1}), (mod.global_fsub, Core.LLVMPtr{UInt8,1}),
                   (mod.shared_fadd, Core.LLVMPtr{UInt8,3}), (mod.generic_fadd, Ptr{Float32}))
    function atomics(f, types; kwargs...)
        ir = sprint(io->PTX.code_llvm(io, f, types; backend, raw=true, kwargs...))
        return filter(contains("atomicrmw"), split(ir, '\n'))
    end

    # single-precision additions and subtractions may ignore the denormal mode, in every
    # address space, unless the target withholds that
    for unsafe_fp_atomics in (true, false), (f, P) in f32_atomics
        tagged = unsafe_fp_atomics && backend === :nvptx
        rmw = atomics(f, Tuple{P, Float32}; unsafe_fp_atomics)
        @test !isempty(rmw)
        @test all(rmw) do inst
            contains(inst, "!atomic.ignore.denormal.mode") == tagged
        end
    end

    # other formats don't flush, and other operations need a compare-and-swap loop anyway
    rmw = atomics(mod.others, Tuple{Core.LLVMPtr{UInt8,1}})
    @test length(rmw) == 4
    @test !any(contains("atomic.ignore.denormal.mode"), rmw)

    job, _ = PTX.create_job(mod.global_fadd, Tuple{Core.LLVMPtr{UInt8,1}, Float32}; backend)
    strict, _ = PTX.create_job(mod.global_fadd, Tuple{Core.LLVMPtr{UInt8,1}, Float32};
                               backend, unsafe_fp_atomics=false)
    @test hash(job.config.target) != hash(strict.config.target)

    # without the permission, LLVM 24's NVPTX only selects `atom.add.f32` where it flushes
    # subnormals as the denormal mode says to: on global memory when flushing (`fastmath`),
    # on shared memory otherwise, and never on generic memory
    if backend === :nvptx
        major, minor, patch = Ref{Cuint}(), Ref{Cuint}(), Ref{Cuint}()
        @ccall NVPTX_LLVM_Backend_jll.libnvptx.NVPTXGetLLVMVersion(
            major::Ref{Cuint}, minor::Ref{Cuint}, patch::Ref{Cuint})::Cvoid
        strict_backend = major[] >= 24
        for unsafe_fp_atomics in (true, false), fastmath in (false, true),
            (f, P, matches) in ((mod.global_fadd, Core.LLVMPtr{UInt8,1}, fastmath),
                                (mod.shared_fadd, Core.LLVMPtr{UInt8,3}, !fastmath),
                                (mod.generic_fadd, Ptr{Float32}, false),
                                (mod.global_fsub, Core.LLVMPtr{UInt8,1}, fastmath))
            native = unsafe_fp_atomics || matches || !strict_backend
            asm = sprint(io->PTX.code_native(io, f, Tuple{P, Float32};
                                             backend, fastmath, unsafe_fp_atomics))
            @test occursin(r"atom\.[\w.]*add\.f32", asm) == native
            @test occursin(r"atom\.[\w.]*cas\.b32", asm) == !native
        end
    end
end

@testset "kernel state survives compiling the runtime" begin
    # Redefining a runtime function makes linking it, inside of `emit_llvm`, compile it again
    # (nested compilation); the kernel must still get its state argument afterwards.
    mod = @eval module $(gensym())
        function kernel(x)
            x < 1 && throw(DivideError())
            return
        end
    end
    @eval PTX.PTXTestRuntime report_exception(ex) = return
    ir = sprint() do io
        PTX.code_llvm(io, mod.kernel, Tuple{Int}; backend, kernel=true, dump_module=true)
    end
    @test occursin("gpu_report_exception", ir)
    @test occursin("[1 x i64] %state", ir)
end

@testset "global variable relocation" begin
    # Julia-object references must remain declarations until relocation lowering. Null
    # definitions would let GlobalOpt fold comparisons against them.
    mod = @eval module $(gensym())
        kernel(name::Symbol) = name === :var ? 1 : 2
    end
    # `patch=true` keeps the slot symbolic instead of resolving it into the IR.
    ir = sprint() do io
        PTX.code_llvm(io, mod.kernel, Tuple{Symbol}; backend, dump_module=true, patch=true)
    end
    # Julia embeds the Symbol pointer before exposing the IR to GPUCompiler when it
    # can't emit relocatable global metadata; otherwise it stays a symbolic slot we preserve.
    # the slot keeps its content-derived name under the per-job namespace prefix
    if GPUCompiler.supports_relocatable_ir()
        @test occursin(r"jl_sym_var_[0-9a-f]+\"? = external", ir)
    else
        @test occursin(r"jl_sym_var_[0-9a-f]+\"? = external", ir) || occursin("inttoptr", ir)
    end
    @test !occursin("@\"jl_sym#", ir)
end

@testset "DWARF version" begin
    # Julia links the globals for looking up C functions from a module of its own, which
    # declares its DWARF version. That must not conflict with the target's.
    mod = @eval module $(gensym())
        kernel() = (ccall(:external_function, Cvoid, ()); return)
    end
    ir = @test_logs min_level=Base.CoreLogging.Warn sprint() do io
        PTX.code_llvm(io, mod.kernel, Tuple{}; backend, dump_module=true, validate=false)
    end
    @test only(eachmatch(r"!\"Dwarf Version\", i32 (\d+)", ir))[1] == "2"
end

@testset "source paths in debug info" begin
    # Julia records Base files relative to its `base` directory, and standard library files
    # by their path on the machine that built Julia. Both should point at the installed
    # sources (JuliaGPU/CUDA.jl#2460).
    mod = @eval module $(gensym())
        import Random
        kernel(p, x) = (unsafe_store!(p, Random.XoshiroSimd._rotl45(x + 1)); nothing)
    end
    ir = sprint() do io
        PTX.code_llvm(io, mod.kernel, Tuple{Ptr{UInt64},UInt64}; backend, dump_module=true,
                      target_debuginfo=true, raw=true, debuginfo=:source)
    end
    # LLVM prints a backslash in metadata strings as `\\`, and other unprintable bytes
    # (including those of non-ASCII characters) as `\XX`
    function unescape(s)
        io = IOBuffer()
        for m in eachmatch(r"\\(\\|[0-9A-Fa-f]{2})|[^\\]+", s)
            esc = m[1]
            if esc === nothing
                print(io, m.match)
            else
                write(io, esc == "\\" ? UInt8('\\') : parse(UInt8, esc; base=16))
            end
        end
        return String(take!(io))
    end
    files = [(unescape(m[1]), unescape(m[2]))
             for m in eachmatch(r"!DIFile\(filename: \"([^\"]+)\", directory: \"([^\"]*)\"", ir)]
    for name in ("int.jl", "XoshiroSimd.jl")
        matches = filter(((f, _),) -> basename(f) == name, files)
        @test !isempty(matches)
        @test all(((f, d),) -> isabspath(joinpath(d, f)) && isfile(joinpath(d, f)), matches)
    end
    # Base files keep their recorded name, which is what `code_llvm` prints, while standard
    # library files get the installed path, with the directory it is in (unless Julia was
    # built where it is installed, and already recorded that path)
    @test any(((f, _),) -> f == "int.jl", files)
    if normpath(Sys.BUILD_STDLIB_PATH) != normpath(Sys.STDLIB)
        @test all(((f, d),) -> d == dirname(f),
                  filter(((f, _),) -> basename(f) == "XoshiroSimd.jl", files))
    end
end

@testset "Julia value global names" begin
    # Julia's external codegen can name the declaration for this Symbol with `#`.
    # The final PTX path must see the sanitized Julia value global, not the original
    # declaration name rejected by NVPTX.
    mod = @eval module $(gensym())
        const unusual_symbol = Symbol("value#global")
        kernel(name::Symbol) = (name === unusual_symbol; return)
    end
    @test PTX.code_execution(mod.kernel, Tuple{Symbol}; backend) !== nothing
end

@testset "boxed Bool singleton relocation" begin
    @static if VERSION >= v"1.14.0-DEV.1348"
        mod = @eval module $(gensym())
            @noinline produce_true(cond::Bool, a::Int32) = cond ? a : true
            @noinline produce_false(cond::Bool, a::Int32) = cond ? a : false
            function consume_true(cond::Bool, a::Int32)
                x = produce_true(cond, a)
                x isa Bool && x && return Int32(1)
                return Int32(0)
            end
            function consume_false(cond::Bool, a::Int32)
                x = produce_false(cond, a)
                x isa Bool && !x && return Int32(1)
                return Int32(0)
            end
        end

        for (f, name) in ((mod.consume_true, "jl_true"),
                          (mod.consume_false, "jl_false"))
            ir = sprint(io->PTX.code_llvm(io, f, Tuple{Bool, Int32};
                                          backend, dump_module=true))
            @test occursin("@$(name)_box = private unnamed_addr constant", ir)
            @test !occursin("@$name = external", ir)
            @test !occursin("inttoptr", ir)
        end
    end
end

@testset "boxed header relocation" begin
    mod = @eval module $(gensym())
        @noinline produce(cond::Bool, value::Int32) = cond ? value : 1.5
        function consume(cond::Bool, value::Int32)
            x = produce(cond, value)
            x isa Float64 && return x
            return 0.0
        end
    end
    # `patch=true` keeps the interior header relocation symbolic (externally_initialized).
    ir = sprint(io->PTX.code_llvm(io, mod.consume, Tuple{Bool,Int32};
                                  backend, dump_module=true, patch=true))
    # As with Symbol literals above, Julia embeds the type pointer when it can't emit
    # relocatable global metadata; otherwise GPUCompiler represents it as a relocation.
    if GPUCompiler.supports_relocatable_ir()
        @test occursin(r"@[A-Za-z0-9_]+_box = externally_initialized global", ir)
    else
        @test occursin(r"@[A-Za-z0-9_]+_box = externally_initialized global", ir) ||
              occursin("inttoptr", ir)
    end
end

@testset "type tag loads" begin
    # Julia reads type tags with volatile atomic loads, which are meaningless without a GC
    # and used to keep dead loads of boxed constants alive (JuliaGPU/CUDA.jl#3694)
    mod = @eval module $(gensym())
        function mixed_ifelse(y, x)
            unsafe_store!(y, ifelse(unsafe_load(x) > 0.5, 1.0, 2))
            return
        end
        function live_tag(y, x)
            unsafe_store!(y, unsafe_load(x) isa Float64 ? 1.0 : 2.0)
            return
        end
        function exchange(dst, src)
            unsafe_store!(dst, unsafe_load(src, :unordered), :unordered)
            return
        end
    end

    @test @filecheck begin
        @check_label "define ptx_kernel void @{{.*}}mixed_ifelse"
        @check_not "load atomic"
        @check_not "load volatile"
        PTX.code_llvm(mod.mixed_ifelse, Tuple{Ptr{Float64},Ptr{Float64}}; backend,
                      kernel=true)
    end
    @test @filecheck begin
        @check ".entry {{.*}}mixed_ifelse"
        PTX.code_native(mod.mixed_ifelse, Tuple{Ptr{Float64},Ptr{Float64}}; backend,
                        kernel=true)
    end

    # a tag that is needed is read with a plain load
    @test @filecheck begin
        @check_label "define ptx_kernel void @{{.*}}live_tag"
        @check_not "load atomic"
        @check "load i64"
        @check_not "load atomic"
        PTX.code_llvm(mod.live_tag, Tuple{Ptr{Float64},Ptr{Any}}; backend, kernel=true)
    end

    # user atomics are not affected
    @test @filecheck begin
        @check "load atomic i64{{.*}} unordered"
        @check "store atomic i64{{.*}} unordered"
        PTX.code_llvm(mod.exchange, Tuple{Ptr{Int},Ptr{Int}}; backend, kernel=true)
    end
end

@testset "kernel functions" begin
@testset "kernel argument attributes" begin
    mod = @eval module $(gensym())
        kernel(x) = return

        struct Aggregate
            x::Int
        end
    end

    @test @filecheck begin
        @check_label "define void @{{(julia|j)_kernel_[0-9]+}}"
        @check_same cond=gpu_typed_ptrs "({{({ i64 }|\\[1 x i64\\])}}*"
        @check_same cond=gpu_opaque_ptrs "(ptr"
        PTX.code_llvm(mod.kernel, Tuple{mod.Aggregate}; backend)
    end

    @test @filecheck begin
        @check_label "define ptx_kernel void @_Z6kernel9Aggregate"
        @check_not cond=gpu_typed_ptrs "*"
        @check_not cond=gpu_opaque_ptrs "ptr"
        PTX.code_llvm(mod.kernel, Tuple{mod.Aggregate}; backend, kernel=true)
    end
end

@testset "aggregate kernel arguments" begin
    mod = @eval module $(gensym())
        const T = NTuple{64,Float32}
        index(t::T, i::Int, out::Ptr{Float32}) = (unsafe_store!(out, @inbounds t[i]); return)
        index2(a::T, b::T, i::Int, j::Int, out::Ptr{Float32}) =
            (unsafe_store!(out, @inbounds a[i] + b[j]); return)

        @noinline child(t, i) = @inbounds t[i]
        noinline(t::T, i::Int, out::Ptr{Float32}) = (unsafe_store!(out, child(t, i)); return)

        # with padding
        struct Padded
            flag::Bool
            values::NTuple{16,Float64}
        end
        padded(p::Padded, i::Int, out::Ptr{Float64}) =
            (unsafe_store!(out, p.flag ? @inbounds(p.values[i]) : 0.0); return)

        struct Buffer
            ptr::Core.LLVMPtr{Float32,1}
            len::Int
        end

        # choosing between arguments (#92)
        function choose(a::Buffer, b::Buffer, first::Bool, i::Int)
            buf = first ? a : b
            unsafe_store!(buf.ptr, 0f0, i)
            return
        end

        # swapping arguments in a loop
        function pingpong(a::Buffer, b::Buffer, n::Int, i::Int)
            src, dst = a, b
            for _ in 1:n
                unsafe_store!(dst.ptr, unsafe_load(src.ptr, i) * 2f0, i)
                src, dst = dst, src
            end
            return
        end
    end
    tt = Tuple{mod.T,Int,Ptr{Float32}}

    if :NVPTX in LLVM.backends()
        # indexing an argument dynamically reads it in place, without copying it to the
        # stack (JuliaGPU/CUDA.jl#215)
        @test @filecheck begin
            @check_label ".entry _Z5index"
            @check_not ".local"
            @check "ld.param.{{.*}}[%rd"
            @check_not ".local"
            PTX.code_native(mod.index, tt; backend, kernel=true)
        end
        @test @filecheck begin
            @check_label ".entry _Z6index2"
            @check_not ".local"
            PTX.code_native(mod.index2, Tuple{mod.T,mod.T,Int,Int,Ptr{Float32}}; backend,
                            kernel=true)
        end
        @test @filecheck begin
            @check_label ".entry _Z6padded"
            @check_not ".local"
            PTX.code_native(mod.padded, Tuple{mod.Padded,Int,Ptr{Float64}}; backend,
                            kernel=true)
        end

        # functions that aren't inlined get a pointer to the argument (with PTX ISA 7.7+)
        @test @filecheck begin
            @check_label ".entry _Z8noinline"
            @check_not ".local"
            @check "cvta.param"
            @check_not ".local"
            @check "call{{.*}}child"
            PTX.code_native(mod.noinline, tt; backend, kernel=true, ptx=v"7.8",
                            dump_module=true)
        end

        # arguments that are chosen between or swapped aren't copied to the stack either
        for (f, tt) in ((mod.choose, Tuple{mod.Buffer,mod.Buffer,Bool,Int}),
                        (mod.pingpong, Tuple{mod.Buffer,mod.Buffer,Int,Int}))
            @test @filecheck begin
                @check_not ".local"
                PTX.code_native(f, tt; backend, kernel=true)
            end
        end
    end
end

@testset "calling convention" begin
    @test @filecheck PTX.code_llvm(Tuple{}; backend, dump_module=true) do
        @check_not "ptx_kernel"
        return
    end
    @test @filecheck PTX.code_llvm(Tuple{}; backend, dump_module=true, kernel=true) do
        @check "ptx_kernel"
        return
    end
end

@testset "kernel state" begin
    # state should be passed by value to kernel functions

    mod = @eval module $(gensym())
        kernel() = return
    end

    @test @filecheck begin
        @check "@{{(julia|j)_kernel[0-9_]*}}()"
        PTX.code_llvm(mod.kernel, Tuple{}; backend)
    end

    @test @filecheck begin
        @check "@_Z6kernel([1 x i64] %state)"
        PTX.code_llvm(mod.kernel, Tuple{}; backend, kernel=true)
    end

    # state should only passed to device functions that use it

    mod = @eval module $(gensym())
        @noinline child1(ptr) = unsafe_load(ptr)
        @noinline function child2()
            data = $PTX.kernel_state().data
            ptr = reinterpret(Ptr{Int}, data)
            unsafe_load(ptr)
        end

        function kernel(ptr)
            unsafe_store!(ptr, child1(ptr) + child2())
            return
        end
    end

    # kernel should take state argument before all else
    @test @filecheck begin
        @check_label "define ptx_kernel void @_Z6kernelP5Int64([1 x i64] %state"
        @check_not "julia.gpu.state_getter"
        PTX.code_llvm(mod.kernel, Tuple{Ptr{Int64}}; backend, kernel=true, dump_module=true)
    end
    # child1 doesn't use the state
    @test @filecheck begin
        @check_label "define{{.*}} i64 @{{(julia|j)_child1_[0-9]+}}"
        PTX.code_llvm(mod.kernel, Tuple{Ptr{Int64}}; backend, kernel=true, dump_module=true)
    end
    # child2 does
    @test @filecheck begin
        @check_label "define{{.*}} i64 @{{(julia|j)_child2_[0-9]+}}"
        PTX.code_llvm(mod.kernel, Tuple{Ptr{Int64}}; backend, kernel=true, dump_module=true)
    end
end

@testset "kernel parameter budget" begin
    mod = @eval module $(gensym())
        const T = NTuple{64,Float32}

        # indexes the argument dynamically, which by value needs a local copy
        function kernel(t::T, i::Int, out::Ptr{Float32})
            unsafe_store!(out, @inbounds t[i])
            return
        end

        # copies the argument
        copy(t::T, out::Ptr{T}) = (unsafe_store!(out, t); return)

        # a ghost argument before the large one
        ghost(::Val, t::T, i::Int, out::Ptr{Float32}) = kernel(t, i, out)

        @noinline child(t, i) = @inbounds t[i]
        function noinline(t::T, i::Int, out::Ptr{Float32})
            unsafe_store!(out, child(t, i))
            return
        end

        # Julia checks the address of a field it loads in a loop against null
        struct Vec
            ptr::Core.LLVMPtr{Int,1}
            len::Int
        end
        Base.length(v::Vec) = v.len
        Base.getindex(v::Vec, i::Int) = unsafe_load(v.ptr, i)
        struct Segments
            offsets::Vec
            pad::NTuple{40,Int}
        end
        function search(s::Segments, i::Int, out::Ptr{Int})
            lo, hi = 1, length(s.offsets)
            @inbounds while lo < hi
                mid = (lo + hi) >> 1
                s.offsets[mid] < i ? (lo = mid + 1) : (hi = mid)
            end
            unsafe_store!(out, lo)
            return
        end
    end
    (; ParamSpillPlan, SpilledParam, ParamBudgetError) = GPUCompiler
    T = mod.T
    # (Julia 1.10 and 1.11 emit bounds checks for `@inbounds` tuple indexing, which the test
    # runtime can't report)
    plan(f, tt; kwargs...) =
        PTX.code_execution(f, tt; backend, validate=false, kwargs...)[2].param_spill

    # with the 8-byte kernel state, the parameters take 8 + 256 + 8 + 8 bytes
    tt = Tuple{T,Int,Ptr{Float32}}
    @test plan(mod.kernel, tt) === nothing
    @test plan(mod.kernel, tt; kernel_param_budget=280) ==
          ParamSpillPlan(SpilledParam[], 280)
    @test plan(mod.kernel, tt; kernel_param_budget=279) ==
          ParamSpillPlan([SpilledParam(2, 256, 4, false)], 32)

    # the parameter becomes a global pointer, loaded from without a local copy
    @test @filecheck begin
        @check_label "define ptx_kernel void @_Z6kernel"
        @check_same cond=gpu_opaque_ptrs "ptr addrspace(1) {{.*}}readonly align 4 {{.*}}dereferenceable(256)"
        @check_same cond=gpu_typed_ptrs "[64 x float] addrspace(1)* {{.*}}readonly align 4 {{.*}}dereferenceable(256)"
        @check_not "alloca"
        @check "load {{.*}}addrspace(1)"
        PTX.code_llvm(mod.kernel, tt; backend, kernel=true, kernel_param_budget=279)
    end
    if :NVPTX in LLVM.backends()
        @test @filecheck begin
            @check_not ".local"
            @check "ld.global"
            PTX.code_native(mod.kernel, tt; backend, kernel=true, kernel_param_budget=279)
        end
    end

    # the argument keeps its debug location
    if LLVM.version() >= v"18"
        @test @filecheck begin
            @check "dbg{{.}}declare({{(metadata )?}}ptr addrspace(1) %"
            PTX.code_llvm(mod.kernel, tt; backend, kernel=true, kernel_param_budget=279,
                          target_debuginfo=true, debug_level=2, optimize=false,
                          raw=true, debuginfo=:source)
        end
    end

    # parameters that don't fit even then
    msg = try
        plan(mod.kernel, tt; kernel_param_budget=31)
        ""
    catch err
        @test err isa ParamBudgetError
        @test err.plan == ParamSpillPlan([SpilledParam(2, 256, 4, false)], 32)
        sprint(showerror, err)
    end
    @test occursin("take 32 bytes, which exceeds the limit of 31 bytes", msg)
    @test occursin("kernel state: 8 bytes", msg)
    @test occursin("argument 1 ($T): 8 bytes, a pointer to its 256 bytes in memory", msg)

    # copying the argument reads from the global pointer
    @test plan(mod.copy, Tuple{T,Ptr{T}}; kernel_param_budget=64) ==
          ParamSpillPlan([SpilledParam(2, 256, 4, false)], 24)
    @test @filecheck begin
        @check_label "define ptx_kernel void @_Z4copy"
        @check "call void @llvm.memcpy.p0{{.*}}.p1{{.*}}"
        PTX.code_llvm(mod.copy, Tuple{T,Ptr{T}}; backend, kernel=true, optimize=false,
                      kernel_param_budget=64)
    end

    # positions count arguments that aren't passed
    @test plan(mod.ghost, Tuple{Val{1},T,Int,Ptr{Float32}}; kernel_param_budget=64) ==
          ParamSpillPlan([SpilledParam(3, 256, 4, false)], 32)

    # the function is an argument too
    t = ntuple(Float32, 64)
    closure = (i, out) -> (unsafe_store!(out, @inbounds t[i]); nothing)
    @test plan(closure, Tuple{Int,Ptr{Float32}}; kernel_param_budget=64) ==
          ParamSpillPlan([SpilledParam(1, 256, 4, false)], 32)

    # functions that aren't inlined get a generic pointer
    @test plan(mod.noinline, Tuple{T,Int,Ptr{Float32}}; kernel_param_budget=64) ==
          ParamSpillPlan([SpilledParam(2, 256, 4, false)], 32)
    @test @filecheck begin
        @check_label "define ptx_kernel void @_Z8noinline"
        @check "addrspacecast {{.*}}addrspace(1){{.*}} to"
        @check "call {{.*}}@{{(julia|j)_child_[0-9]+}}"
        PTX.code_llvm(mod.noinline, Tuple{T,Int,Ptr{Float32}}; backend, kernel=true,
                      kernel_param_budget=64)
    end

    # comparing the pointer against null
    @test plan(mod.search, Tuple{mod.Segments,Int,Ptr{Int}}; kernel_param_budget=100) ==
          ParamSpillPlan([SpilledParam(2, 336, 8, false)], 32)

    # uses that Julia doesn't emit for immutable arguments
    if opaque_ptrs
        nocapture = LLVM.version() >= v"21" ? "captures(none)" : "nocapture"
        ptx_job, _ = PTX.create_job(mod.kernel, tt; backend, kernel=true)
        spirv_job = CompilerJob(ptx_job.source,
                                CompilerConfig(SPIRVCompilerTarget(), ptx_job.config.params))
        JuliaContext() do ctx
            ir = parse(LLVM.Module, """
                declare void @unknown(ptr)
                declare void @reader(ptr $nocapture readonly)
                declare void @aligned(ptr $nocapture readonly align 16)
                declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)

                define void @kernel(ptr $nocapture readonly %ok, ptr readonly %captured,
                                    ptr $nocapture %written, ptr $nocapture readonly %stored,
                                    ptr $nocapture readonly %selected,
                                    ptr $nocapture readonly %compared,
                                    ptr $nocapture readonly %volatile,
                                    ptr $nocapture readonly %called,
                                    ptr $nocapture readonly %passed,
                                    ptr $nocapture readonly %overaligned,
                                    ptr $nocapture readonly %offset,
                                    ptr $nocapture readonly %local,
                                    ptr $nocapture readonly %volcopy,
                                    ptr %out, i1 %cond, i64 %i) {
                  %gep = getelementptr inbounds i8, ptr %ok, i64 8
                  %val = load i64, ptr %gep
                  %null = icmp eq ptr %gep, null
                  call void @llvm.memcpy.p0.p0.i64(ptr %out, ptr %ok, i64 8, i1 false)
                  store ptr %stored, ptr %out
                  %sel = select i1 %cond, ptr %selected, ptr %out
                  %cmp = icmp ult ptr %compared, %out
                  %vol = load volatile i64, ptr %volatile
                  call void @unknown(ptr %called)
                  call void @reader(ptr %passed)
                  call void @aligned(ptr %overaligned)
                  %wrapped = getelementptr i8, ptr %offset, i64 %i
                  %null2 = icmp eq ptr %wrapped, null
                  %stack = addrspacecast ptr %local to ptr addrspace(5)
                  call void @llvm.memcpy.p0.p0.i64(ptr %out, ptr %volcopy, i64 8, i1 true)
                  ret void
                }""")
            f = ir.functions["kernel"]
            obstacle(job, i) = GPUCompiler.param_spill_obstacle(job, LLVM.parameters(f)[i], 8)
            @test obstacle(ptx_job, 1) === nothing
            @test obstacle(ptx_job, 2) == "its address may be captured"
            @test obstacle(ptx_job, 3) == "it may be written to"
            @test obstacle(ptx_job, 4) == "its address is used by `store`"
            @test obstacle(ptx_job, 5) == "its address is used by `select`"
            @test obstacle(ptx_job, 6) == "its address is used by `icmp`"
            @test obstacle(ptx_job, 7) == "it is loaded from with a volatile load"
            @test obstacle(ptx_job, 8) ==
                  "it is passed to `unknown`, which may write to it or capture it"
            @test obstacle(ptx_job, 9) === nothing
            @test obstacle(spirv_job, 9) == "it is passed to `reader`"
            @test obstacle(ptx_job, 10) ==
                  "it is passed to `aligned`, which requires a larger alignment"
            # (a GEP that isn't `inbounds` could wrap around to null)
            @test obstacle(ptx_job, 11) == "its address is used by `icmp`"
            @test obstacle(ptx_job, 12) == "its address is cast to address space 5"
            @test obstacle(ptx_job, 13) == "it is passed to `llvm.memcpy.p0.p0.i64`"
            dispose(ir)

            # a copy is written by the kernel, so loads from it lose Julia's metadata for
            # constant memory, also through merged pointers
            ir = parse(LLVM.Module, """
                define void @kernel(ptr %copy, ptr %other, i1 %cond) {
                top:
                  %sel = select i1 %cond, ptr %copy, ptr %other
                  %a = load i64, ptr %sel, !invariant.load !0
                  br i1 %cond, label %l, label %r
                l:
                  br label %r
                r:
                  %phi = phi ptr [ %copy, %top ], [ %other, %l ]
                  %b = load i64, ptr %phi, !invariant.load !0
                  %c = load i64, ptr %other, !invariant.load !0
                  ret void
                }
                !0 = !{}""")
            f = ir.functions["kernel"]
            GPUCompiler.strip_julia_const_region_metadata_from_derived_uses!(
                LLVM.parameters(f)[1])
            loads = Dict(LLVM.name(inst) => inst for bb in LLVM.blocks(f)
                         for inst in LLVM.instructions(bb) if inst isa LLVM.LoadInst)
            @test !haskey(LLVM.metadata(loads["a"]), LLVM.MD_invariant_load)
            @test !haskey(LLVM.metadata(loads["b"]), LLVM.MD_invariant_load)
            @test haskey(LLVM.metadata(loads["c"]), LLVM.MD_invariant_load)
            dispose(ir)
        end
    end
end
end

@testset "Mock Enzyme" begin
    function kernel(a)
        unsafe_store!(a, unsafe_load(a)^2)
        return
    end
    
    function dkernel(a)
        ptr = Enzyme.deferred_codegen(typeof(kernel), Tuple{Ptr{Float64}})
        ccall(ptr, Cvoid, (Ptr{Float64},), a)
        return
    end

    ir = sprint(io->PTX.code_llvm(io, dkernel, Tuple{Ptr{Float64}};
                                  backend, debuginfo=:none, dump_module=true, kernel=true))
    @test !occursin("deferred_codegen", ir)
    @test occursin(r"define internal .*@enzyme_(julia|j)_kernel", ir)
    @test occursin(r"call .*@(julia|j)_kernel", ir)
end

end

############################################################################################
if :NVPTX in LLVM.backends()
@testset "assembly" begin

@testset "boxed Bool singleton relocation" begin
    @static if VERSION >= v"1.14.0-DEV.1348"
        mod = @eval module $(gensym())
            @noinline produce(cond::Bool, a::Int32) = cond ? a : true
            function consume(cond::Bool, a::Int32)
                x = produce(cond, a)
                x isa Bool && x && return Int32(1)
                return Int32(0)
            end
        end
        ptx = sprint(io->PTX.code_native(io, mod.consume, Tuple{Bool, Int32};
                                         backend, dump_module=true))
        @test occursin("jl_true_box", ptx)
        @test !occursin(r"(?m)^\.extern .*\bjl_true\b", ptx)
    end
end

@testset "patchable relocation" begin
    # A patching back-end (like CUDA.jl) keeps relocations symbolic; the patchable box must
    # survive lowering into the generated PTX as a `.global` for the loader to write.
    if GPUCompiler.supports_relocatable_ir()
        mod = @eval module $(gensym())
            @noinline produce(cond::Bool, value::Int32) = cond ? value : 1.5
            function consume(cond::Bool, value::Int32)
                x = produce(cond, value)
                x isa Float64 && return x
                return 0.0
            end
        end
        ptx = sprint(io->PTX.code_native(io, mod.consume, Tuple{Bool,Int32};
                                         backend, dump_module=true, patch=true))
        @test occursin(r"\.global .*_box", ptx)
    end
end

@testset "dead relocation slot" begin
    # The `InexactError` path references `:trunc`, but the slot's only remaining load is dead
    # once the exception arguments are dropped; it must not be handed to the loader.
    mod = @eval module $(gensym())
        kernel(x::Int) = (Int16(x); return)
    end
    ptx = sprint(io->PTX.code_native(io, mod.kernel, Tuple{Int};
                                     backend, kernel=true, dump_module=true, patch=true))
    @test !occursin("jl_sym_trunc", ptx)
end

@testset "child functions" begin
    # we often test using @noinline child functions, so test whether these survive
    # (despite not having side-effects)

    mod = @eval module $(gensym())
        import ..sink
        @noinline child(i) = sink(i)
        function parent(i)
            child(i)
            return
        end
    end

    # the assembler emits `call.uni` and the callee name on the same line in
    # LLVM 21+, but on separate lines on older releases.
    @test @filecheck begin
        @check_label ".visible .func {{(julia|j)_parent[0-9_]*}}"
        @check "call.uni"
        @check_same "{{(julia|j)_child_}}"
        PTX.code_native(mod.parent, Tuple{Int64}; backend)
    end
end

@testset "kernel functions" begin
    mod = @eval module $(gensym())
        import ..sink
        @noinline nonentry(i) = sink(i)
        function entry(i)
            nonentry(i)
            return
        end
    end

    @test @filecheck begin
        @check_not ".visible .func {{(julia|j)_nonentry}}"
        @check_label ".visible .entry _Z5entry5Int64"
        @check "{{(julia|j)_nonentry}}"
        PTX.code_native(mod.entry, Tuple{Int64}; backend, kernel=true, dump_module=true)
    end

@testset "property_annotations" begin
    @test @filecheck begin
        @check_not "maxntid"
        PTX.code_native(mod.entry, Tuple{Int64}; backend, kernel=true)
    end

    @test @filecheck begin
        @check ".maxntid 42, 1, 1"
        PTX.code_native(mod.entry, Tuple{Int64}; backend, kernel=true, maxthreads=42)
    end

    @test @filecheck begin
        @check ".reqntid 42, 1, 1"
        PTX.code_native(mod.entry, Tuple{Int64}; backend, kernel=true, minthreads=42)
    end

    @test @filecheck begin
        @check ".minnctapersm 42"
        PTX.code_native(mod.entry, Tuple{Int64}; backend, kernel=true, blocks_per_sm=42)
    end

    @test @filecheck begin
        @check ".maxnreg 42"
        PTX.code_native(mod.entry, Tuple{Int64}; backend, kernel=true, maxregs=42)
    end
end
end

@testset "child function reuse" begin
    # bug: depending on a child function from multiple parents resulted in
    #      the child only being present once

    mod = @eval module $(gensym())
        import ..sink
        @noinline child(i) = sink(i)
        function parent1(i)
            child(i)
            return
        end
        function parent2(i)
            child(i+1)
            return
        end
    end

    @test @filecheck begin
        @check ".func {{(julia|j)_child}}"
        PTX.code_native(mod.parent1, Tuple{Int}; backend)
    end

    @test @filecheck begin
        @check ".func {{(julia|j)_child}}"
        PTX.code_native(mod.parent2, Tuple{Int}; backend)
    end
end

@testset "child function reuse bis" begin
    # bug: similar, but slightly different issue as above
    #      in the case of two child functions

    mod = @eval module $(gensym())
        import ..sink
        @noinline child1(i) = sink(i)
        @noinline child2(i) = sink(i+1)
        function parent1(i)
            child1(i) + child2(i)
            return
        end
        function parent2(i)
            child1(i+1) + child2(i+1)
            return
        end
    end

    @test @filecheck begin
        @check_dag ".func {{(julia|j)_child1}}"
        @check_dag ".func {{(julia|j)_child2}}"
        PTX.code_native(mod.parent1, Tuple{Int}; backend)
    end

    @test @filecheck begin
        @check_dag ".func {{(julia|j)_child1}}"
        @check_dag ".func {{(julia|j)_child2}}"
        PTX.code_native(mod.parent2, Tuple{Int}; backend)
    end
end

@testset "indirect sysimg function use" begin
    # issue #9: re-using sysimg functions should force recompilation
    #           (host fldmod1->mod1 throws, so the PTX code shouldn't contain a throw)

    # NOTE: Int32 to test for #49
    mod = @eval module $(gensym())
        function kernel(out)
            wid, lane = fldmod1(unsafe_load(out), Int32(32))
            unsafe_store!(out, wid)
            return
        end
    end

    @test @filecheck begin
        @check_label ".visible .func {{(julia|j)_kernel[0-9_]*}}"
        @check_not "jl_throw"
        @check_not "jl_invoke"
        PTX.code_native(mod.kernel, Tuple{Ptr{Int32}}; backend)
    end
end

@testset "LLVM intrinsics" begin
    # issue #13 (a): cannot select trunc
    mod = @eval module $(gensym())
        function kernel(x)
            unsafe_trunc(Int, x)
            return
        end
    end
    PTX.code_native(devnull, mod.kernel, Tuple{Float64}; backend)
    @test "We did not crash!" != ""
end

@testset "exception arguments" begin
    mod = @eval module $(gensym())
        function kernel(a)
            unsafe_store!(a, trunc(Int, unsafe_load(a)))
            return
        end
    end
    PTX.code_native(devnull, mod.kernel, Tuple{Ptr{Float64}}; backend)
    @test "We did not crash!" != ""
end

@testset "runtime functions called by GC lowering" begin
    mod = @eval module $(gensym())
        mutable struct Box
            x::Int
        end
        @noinline value(b) = b.x
        function kernel(p, i)
            unsafe_store!(p, value(Box(i)))
            i == 0 && throw(nothing)
            return
        end
    end
    types = Tuple{Ptr{Int},Int}

    # `gc_pool_alloc` and the reporting functions it calls are linked once, and internalized
    @test @filecheck begin
        @check_not ".visible .func"
        @check ".visible .entry"
        @check_not ".visible .func"
        PTX.code_native(mod.kernel, types; backend, kernel=true, dump_module=true)
    end
end

@testset "runtime functions that allocate" begin
    mod = @eval module $(gensym())
        using ..GPUCompiler

        # a runtime whose `signal_exception` allocates, so needs `gc_pool_alloc` too
        module AllocatingRuntime
            mutable struct Box
                x::Int
            end
            @noinline value(b) = b.x
            function signal_exception()
                unsafe_store!(Ptr{Int}(Int(0xDEADBEEF)), value(Box(42)))
                return
            end
            malloc(sz) = ccall("extern test_malloc", llvmcall, Ptr{Cvoid}, (Csize_t,), sz)
            report_oom(sz) = return
            report_exception(ex) = return
            report_exception_name(ex) = return
            report_exception_frame(idx, func, file, line) = return
        end

        struct Params <: GPUCompiler.AbstractCompilerParams end
        GPUCompiler.runtime_module(::CompilerJob{<:Any,Params}) = AllocatingRuntime

        function kernel(i)
            i == 0 && throw(nothing)
            return
        end
    end

    source = methodinstance(typeof(mod.kernel), Tuple{Int}, Base.get_world_counter())
    target = PTXCompilerTarget(; cap=v"7.0", backend)
    job = CompilerJob(source, CompilerConfig(target, mod.Params(); kernel=true, validate=false))
    @test @filecheck begin
        @check_not "declare {{.*}}@gpu_gc_pool_alloc"
        @check "call {{.*}}@test_malloc"
        @check_not "declare {{.*}}@gpu_gc_pool_alloc"
        GPUCompiler.code_llvm(stdout, job; dump_module=true)
    end
end

@testset "GC and TLS lowering" begin
    mod = @eval module $(gensym())
        import ..sink

        mutable struct PleaseAllocate
            y::Csize_t
        end

        # common pattern in Julia 0.7: outlined throw to avoid a GC frame in the calling code
        @noinline function inner(x)
            sink(x.y)
            nothing
        end

        function kernel(i)
            inner(PleaseAllocate(Csize_t(42)))
            nothing
        end
    end

    @test @filecheck begin
        @check_label ".visible .func {{(julia|j)_kernel[0-9_]*}}"
        @check_not "julia.push_gc_frame"
        @check_not "julia.pop_gc_frame"
        @check_not "julia.get_gc_frame_slot"
        @check_not "julia.new_gc_frame"
        @check "gpu_gc_pool_alloc"
        PTX.code_native(mod.kernel, Tuple{Int}; backend)
    end

    # make sure that we can still ellide allocations
    mod = @eval module $(gensym())
        function ref_kernel(ptr, i)
            data = Ref{Int64}()
            data[] = 0
            if i > 1
                data[] = 1
            else
                data[] = 2
            end
            unsafe_store!(ptr, data[], i)
            return nothing
        end
    end

    @test @filecheck begin
        @check_label ".visible .func {{(julia|j)_ref_kernel[0-9_]*}}"
        @check_not "gpu_gc_pool_alloc"
        PTX.code_native(mod.ref_kernel, Tuple{Ptr{Int64}, Int}; backend)
    end

    # storing a heap object into a field of another one emits a write barrier
    # (split into object and field-aware variants on Julia 1.14)
    mod = @eval module $(gensym())
        mutable struct Outer
            x::Any
        end

        function store_field(outer, inner)
            outer.x = inner
            nothing
        end
    end

    @test @filecheck begin
        @check_label "define void @{{(julia|j)_store_field_[0-9]+}}"
        @check_not "write_barrier"
        PTX.code_llvm(mod.store_field, Tuple{mod.Outer, Base.RefValue{Int}}; backend)
    end
end

@testset "unknown intrinsics" begin
    # an `llvmcall` of an unknown intrinsic becomes a run-time error in Julia's codegen,
    # which would otherwise be lowered to an ordinary device-side exception
    mod = @eval module $(gensym())
        kernel() = (ccall("llvm.nvvm.nonexistent", llvmcall, Cvoid, ()); return)
    end

    @test_throws_message(InvalidIRError,
                         PTX.code_execution(mod.kernel, Tuple{}; backend)) do msg
        occursin(GPUCompiler.UNKNOWN_INTRINSIC, msg) &&
        occursin(r"\[\d+\] kernel", msg)
    end
end

@testset "kernel constants" begin
    # constants that are only reachable through their host address are rejected
    mod = @eval module $(gensym())
        const ref = Ref(42)
        const vec = [1, 2, 3]
        const pairs = ((:a, 1), (:b, 2), (:c, 3))
        const fmt = (UInt8('%'), UInt8('d'), UInt8(0))
        read_ref(p::Ptr{Int}) = (unsafe_store!(p, ref[]); return)
        print_ref() = (ccall("extern vprintf", llvmcall, Cint, (Any, Any), fmt, ref); return)
        read_vec(p::Ptr{Int}, i::Int) = (unsafe_store!(p, @inbounds vec[i]); return)
        read_pairs(p::Ptr{Int}, i::Int) = (unsafe_store!(p, @inbounds pairs[i][2]); return)
    end
    # Julia 1.10 embeds the addresses itself, without relocation records to check
    cases = ((mod.read_ref, Tuple{Ptr{Int}}, Base.RefValue{Int}),
             (mod.read_vec, Tuple{Ptr{Int},Int}, Vector{Int}),
             (mod.read_pairs, Tuple{Ptr{Int},Int}, typeof(mod.pairs)),
             (mod.print_ref, Tuple{}, Base.RefValue{Int}))
    VERSION >= v"1.11" && for (f, types, T) in cases
        # relocations are checked before being resolved, so keep them symbolic
        @test_throws_message(InvalidIRError,
                             PTX.code_execution(f, types; backend, patch=true)) do msg
            occursin("unsupported $(GPUCompiler.UNSUPPORTED_CONSTANT) (of type $T)", msg) &&
            occursin(r"\[\d+\] (read|print)_", msg)
        end
    end

    # Symbols and types are compared and passed along
    mod = @eval module $(gensym())
        compare_symbol(p::Ptr{Int}, s::Symbol) = (unsafe_store!(p, s === :b); return)
        @noinline produce(cond::Bool, value::Int32) = cond ? value : 1.5
        function check_type(p::Ptr{Float64}, cond::Bool, value::Int32)
            x = produce(cond, value)
            x isa Float64 && unsafe_store!(p, x)
            return
        end
    end
    @test PTX.code_execution(mod.compare_symbol, Tuple{Ptr{Int},Symbol};
                             backend, patch=true) !== nothing
    @test PTX.code_execution(mod.check_type, Tuple{Ptr{Float64},Bool,Int32};
                             backend, patch=true) !== nothing
end

@testset "opaque constants" begin
    # a back-end can let code pass a constant along that it cannot read
    mod = @eval module $(gensym())
        const greeting = "hello"
        word(s::String) = reinterpret(UInt, ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), s))
        @noinline forward(p::Ptr{UInt}, s::String) = (unsafe_store!(p, word(s)); return)
        @noinline pick(flag::Bool) = flag ? "left" : "right"
        @noinline len(s::String) = ncodeunits(s)

        direct(p::Ptr{UInt}) = (unsafe_store!(p, word(greeting)); return)
        merged(p::Ptr{UInt}, flag::Bool) = (unsafe_store!(p, word(flag ? "yes" : "no")); return)
        passed(p::Ptr{UInt}, flag::Bool) = (forward(p, flag ? "yes" : "no"); return)
        returned(p::Ptr{UInt}, flag::Bool) = (forward(p, pick(flag)); return)

        read(p::Ptr{UInt8}, i::Int) = (unsafe_store!(p, codeunit(greeting, i)); return)
        read_in_callee(p::Ptr{Int}, flag::Bool) =
            (unsafe_store!(p, len(flag ? "yes" : "no!")); return)
        read_returned(p::Ptr{Int}, flag::Bool) =
            (unsafe_store!(p, ncodeunits(pick(flag))); return)
    end
    forwards = ((mod.direct, Tuple{Ptr{UInt}}), (mod.merged, Tuple{Ptr{UInt},Bool}),
                (mod.passed, Tuple{Ptr{UInt},Bool}), (mod.returned, Tuple{Ptr{UInt},Bool}))
    reads = ((mod.read, Tuple{Ptr{UInt8},Int}), (mod.read_in_callee, Tuple{Ptr{Int},Bool}),
             (mod.read_returned, Tuple{Ptr{Int},Bool}))
    # Julia 1.10 embeds the addresses itself, without relocation records to check
    if VERSION >= v"1.11"
        for (f, types) in forwards
            @test PTX.code_execution(f, types; backend, patch=true,
                                     opaque_strings=true) !== nothing
            # not without the back-end's say-so
            @test_throws_message(InvalidIRError,
                                 PTX.code_execution(f, types; backend, patch=true)) do msg
                occursin("unsupported $(GPUCompiler.UNSUPPORTED_CONSTANT) (of type String)", msg)
            end
        end
        for (f, types) in reads
            @test_throws_message(InvalidIRError,
                                 PTX.code_execution(f, types; backend, patch=true,
                                                    opaque_strings=true)) do msg
                occursin("unsupported $(GPUCompiler.UNSUPPORTED_CONSTANT) (of type String)", msg)
            end
        end
    end

    # the uses that count as passing the value along, including ones Julia does not emit
    job, _ = PTX.create_job(identity, (Nothing,); backend)
    function first_read(body)
        Context(; opaque_pointers=true) do ctx
            ir_mod = parse(LLVM.Module, """
                @slot = external global ptr
                @other_slot = external global ptr
                declare void @unknown(ptr)
                declare i64 @llvm.objectsize.i64.p0(ptr, i1, i1, i1)
                define internal void @variadic(i64 %n, ...) {
                  ret void
                }
                define internal ptr @id(ptr %x) {
                  ret ptr %x
                }
                define internal i8 @deref(ptr %x) {
                  %byte = load i8, ptr %x
                  ret i8 %byte
                }
                define void @kernel(i1 %flag, ptr %other, ptr %out) {
                  %value = load ptr, ptr @slot
                  $body
                  ret void
                }""")
            inst = GPUCompiler.constant_read(job, LLVM.globals(ir_mod)["slot"])
            inst === nothing ? nothing : string(inst)
        end
    end
    @test first_read("%sel = select i1 %flag, ptr %value, ptr %other") === nothing
    @test first_read("%cmp = icmp eq ptr %value, %other") === nothing
    @test first_read("%int = ptrtoint ptr %value to i64") === nothing
    @test first_read("store ptr %value, ptr %out") === nothing
    @test first_read("call void @unknown(ptr %value)") === nothing
    @test first_read("%same = call ptr @id(ptr %value)") === nothing
    @test occursin("load i8", first_read("%byte = load i8, ptr %value"))
    @test occursin("store i8", first_read("store i8 0, ptr %value"))
    @test occursin("getelementptr", first_read("%gep = getelementptr i8, ptr %value, i64 8"))
    @test occursin("load i8", first_read("%byte = call i8 @deref(ptr %value)"))
    @test occursin("load i8", first_read("""%same = call ptr @id(ptr %value)
                                            %byte = load i8, ptr %same"""))
    @test occursin("load i8", first_read("""%sel = select i1 %flag, ptr %value, ptr %other
                                            %byte = load i8, ptr %sel"""))
    # (the slot's address can be merged with others before the value is loaded)
    @test first_read("""%address = select i1 %flag, ptr @slot, ptr @other_slot
                        %merged = load ptr, ptr %address
                        store ptr %merged, ptr %out""") === nothing
    @test occursin("load i8", first_read("""%address = select i1 %flag, ptr @slot, ptr @other_slot
                                            %merged = load ptr, ptr %address
                                            %byte = load i8, ptr %merged"""))
    @test occursin("@variadic", first_read("call void (i64, ...) @variadic(i64 1, ptr %value)"))
    @test occursin("@llvm.objectsize", first_read(
        "%size = call i64 @llvm.objectsize.i64.p0(ptr %value, i1 0, i1 0, i1 0)"))
end

@testset "atomic validation" begin
    # atomics in Julia code are reported with the frame that performs them.
    # emit the atomic directly, as Julia's own intrinsics lower to a CAS loop calling `+`
    # (dynamically, on 1.10) or fold an unused swap into a store, depending on the version.
    mod = @eval module $(gensym())
        function kernel(p::Ptr{Int})
            Base.llvmcall("""%ptr = inttoptr i64 %0 to i64*
                             %old = atomicrmw add i64* %ptr, i64 1 monotonic, align 8
                             ret void""", Cvoid, Tuple{Ptr{Int}}, p)
            return
        end
    end
    @test_throws_message(InvalidIRError,
                         PTX.code_execution(mod.kernel, Tuple{Ptr{Int}};
                                            backend, cap=v"5.2")) do msg
        occursin("Reason: unsupported system-scope atomic operation (requires compute capability 6.0", msg) &&
        occursin(r"\[\d+\] kernel", msg)
    end
    @test_throws_message(InvalidIRError,
                         PTX.code_execution(mod.kernel, Tuple{Ptr{Int}}; backend, cap=v"6.1",
                                            system_atomics=false)) do msg
        occursin("Reason: unsupported system-scope atomic operation (not supported on this platform", msg)
    end

    # in a function with several callers, they are listed too
    shared = @eval module $(gensym())
        @noinline function add(p::Ptr{Int})
            Base.llvmcall("""%ptr = inttoptr i64 %0 to i64*
                             %old = atomicrmw add i64* %ptr, i64 1 monotonic, align 8
                             ret void""", Cvoid, Tuple{Ptr{Int}}, p)
            return
        end
        function kernel(p::Ptr{Int})
            add(p)
            add(p + 8)
            return
        end
    end
    @test_throws_message(InvalidIRError,
                         PTX.code_execution(shared.kernel, Tuple{Ptr{Int}};
                                            backend, cap=v"5.2")) do msg
        occursin("Reason: unsupported system-scope atomic operation", msg) &&
        occursin("Called from several places:", msg) &&
        count("\n  kernel\n", msg) == 2
    end

    # (libNVVM doesn't support sm_61)
    if backend === :nvptx
        asm, _ = PTX.code_execution(mod.kernel, Tuple{Ptr{Int}}; backend, cap=v"6.1")
        @test occursin("atom.sys.global.add.u64", asm)
    end
end

@testset "float boxes" begin
    mod = @eval module $(gensym())
        function kernel(a,b)
            # Int32(a) may fail, throwing an `InexactError`, whose `@nospecialize`
            # constructor would box the Float32
            c = Int32(a)
            unsafe_store!(b, c)
            return
        end
    end

    # the exception object isn't constructed, as nothing looks at it
    @test @filecheck begin
        @check_label "define void @{{(julia|j)_kernel_[0-9]+}}"
        @check_not "jl_box_float32"
        @check_not "gpu_gc_pool_alloc"
        PTX.code_llvm(mod.kernel, Tuple{Float32,Ptr{Float32}}; backend, dump_module=true)
    end
    PTX.code_native(devnull, mod.kernel, Tuple{Float32,Ptr{Float32}}; backend)
end

@testset "FMA contraction" begin
    function contract(x)
        for _ in 1:8
            x = 2.001f0 * x - x
        end
        return x
    end

    ptx = sprint(io->PTX.code_native(io, contract, Tuple{Float32}; backend))
    @test occursin("mul.f32", ptx)
    @test occursin("sub.f32", ptx)
    @test !occursin("mul.rn.f32", ptx)
    @test !occursin("sub.rn.f32", ptx)
end

@testset "FMA contraction disabled" begin
    function contract(x)
        for _ in 1:8
            x = 2.001f0 * x - x
        end
        return x
    end

    ptx = sprint(io->PTX.code_native(io, contract, Tuple{Float32}; backend, fma_contraction=false))
    @test occursin("mul.rn.f32", ptx)
    @test occursin("sub.rn.f32", ptx)
    @test !occursin("fma", ptx)

    # explicitly contractable operations are still fused
    explicit(x) = muladd(2.001f0, x, -x)
    ptx = sprint(io->PTX.code_native(io, explicit, Tuple{Float32}; backend, fma_contraction=false))
    @test occursin("fma.rn.f32", ptx)

    job, _ = PTX.create_job(contract, Tuple{Float32}; backend, fma_contraction=false)
    fused, _ = PTX.create_job(contract, Tuple{Float32}; backend)
    @test hash(job.config.target) != hash(fused.config.target)
    @test GPUCompiler.cache_owner(job) != GPUCompiler.cache_owner(fused)
end

@testset "fastmath" begin
    # `fastmath=true` on the target calls `apply_fastmath!` from
    # `prepare_device_ir!`, stamping `unsafe-fp-math` + fast-math flags on
    # every FP op and setting `denormal-fp-math-f32` so NVPTX picks the FTZ
    # variants. Sweep both axes (IR attributes + PTX selection) across the
    # flag.
    for fastmath in (false, true)
        # IR attributes; the back-end selects approximate instructions from these.
        @test @filecheck PTX.code_llvm(Tuple{Ptr{Float32},Ptr{Float32}};
                                       backend, dump_module=true, fastmath) do x, out
            @check_not cond=!fastmath "unsafe-fp-math"
            @check_not cond=!fastmath "denormal-fp-math-f32"
            @check     cond=!fastmath "call float @llvm.sqrt.f32"
            @check     cond=fastmath  "call fast float @llvm.sqrt.f32"
            # (libLLVMGPU upgrades the string attribute to `denormal_fpenv`)
            @check     cond=fastmath&&!llvmgpu "\"denormal-fp-math-f32\"=\"preserve-sign,preserve-sign\""
            @check     cond=fastmath&&llvmgpu  "denormal_fpenv(float: preservesign)"
            @check     cond=fastmath  "\"unsafe-fp-math\"=\"true\""
            unsafe_store!(out, sqrt(unsafe_load(x)))
            return
        end
        # PTX-level selection.
        @test @filecheck PTX.code_native(Tuple{Ptr{Float32},Ptr{Float32}}; backend, fastmath) do x, out
            @check     cond=fastmath  "sqrt.approx.ftz.f32"
            @check     cond=!fastmath "sqrt.rn.f32"
            @check_not cond=!fastmath "sqrt.approx"
            unsafe_store!(out, sqrt(unsafe_load(x)))
            return
        end
    end
end

@testset "fastmath fdiv/fsqrt" begin
    # `afn`-flagged f32 fdiv / `llvm.sqrt.f32` are selected as
    # `*.approx{,.ftz}.f32` by the back-end. For f64, `PTXFDivFastPass` and
    # `PTXFSqrtFastPass` rewrite fdiv → `rcp.approx.ftz.d` + Newton refinement
    # and sqrt → `rcp.approx.ftz.d(rsqrt.approx.d(x))` (NVPTX has no native
    # fast f64). Per-call `@fastmath` is what we test here; the job-wide path
    # is covered by the testset above.

    @test @filecheck PTX.code_native(Tuple{Float32, Float32}; backend) do x, y
        @check "div.approx.f32"
        @fastmath x / y
    end
    @test @filecheck PTX.code_native(Tuple{Float32, Float32}; backend) do x, y
        @check_not "div.approx"
        x / y
    end
    @test @filecheck PTX.code_native(Tuple{Float64, Float64}; backend) do x, y
        @check "rcp.approx.ftz.f64"
        @fastmath x / y
    end
    @test @filecheck PTX.code_native(Tuple{Float64, Float64}; backend) do x, y
        @check_not "rcp.approx"
        x / y
    end

    @test @filecheck PTX.code_native(Tuple{Float32}; backend) do x
        @check "sqrt.approx.f32"
        @fastmath sqrt(x)
    end
    @test @filecheck PTX.code_native(Tuple{Float32}; backend) do x
        @check "sqrt.rn.f32"
        @check_not "sqrt.approx"
        sqrt(x)
    end
    @test @filecheck PTX.code_native(Tuple{Float64}; backend) do x
        @check "rsqrt.approx.f64"
        @check "rcp.approx.ftz.f64"
        @fastmath sqrt(x)
    end
    @test @filecheck PTX.code_native(Tuple{Float64}; backend) do x
        @check "sqrt.rn.f64"
        @check_not "rsqrt"
        sqrt(x)
    end
end

@testset "fastmath rsqrt" begin
    # `fdiv afn 1.0, sqrt afn(x)` folds to a single `rsqrt.approx`
    # instruction: for f32 by the back-end's ISel patterns, for f64 by
    # `PTXRSqrtFastPass` (which must claim the pattern before the per-op f64
    # rewrites expand it into `rcp(rsqrt(...))` and a Newton step). Without
    # afn on both operands, the fold doesn't fire — it would change precision.
    mod = @eval module $(gensym())
        rsqrt32_fast(x::Float32) = @fastmath 1f0 / sqrt(x)
        rsqrt64_fast(x::Float64) = @fastmath 1.0 / sqrt(x)
        rsqrt32(x::Float32) = 1f0 / sqrt(x)
        rsqrt64(x::Float64) = 1.0 / sqrt(x)
    end

    @test @filecheck begin
        @check "rsqrt.approx.f32"
        @check_not "sqrt.approx"
        @check_not "div.approx"
        PTX.code_native(mod.rsqrt32_fast, Tuple{Float32}; backend)
    end
    @test @filecheck begin
        @check "rsqrt.approx.ftz.f32"
        @check_not "sqrt.approx"
        @check_not "div.approx"
        PTX.code_native(mod.rsqrt32_fast, Tuple{Float32}; backend, fastmath=true)
    end
    @test @filecheck begin
        @check "rsqrt.approx.f64"
        @check_not "rcp.approx"
        PTX.code_native(mod.rsqrt64_fast, Tuple{Float64}; backend)
    end
    @test @filecheck begin
        # job-wide fastmath stamps afn on all FP ops, so the pattern still fires
        @check "rsqrt.approx.f64"
        @check_not "rcp.approx"
        PTX.code_native(mod.rsqrt64, Tuple{Float64}; backend, fastmath=true)
    end

    # Without afn, plain `1/sqrt(x)` must NOT fold to rsqrt: it would change
    # precision. The non-fast f64 emits `sqrt.rn.f64 + div.rn.f64`.
    @test @filecheck begin
        @check "sqrt.rn.f64"
        @check_not "rsqrt.approx"
        PTX.code_native(mod.rsqrt64, Tuple{Float64}; backend)
    end
end

@testset "fastmath f32 approximations" begin
    # each operation selects exactly one approximate instruction (`1f0 / sqrt(x)` is a
    # single `rsqrt`, `1f0 / x` a single `rcp`), with the FTZ variant under job-wide fastmath
    mod = @eval module $(gensym())
        sqrt_fast(ptr, x) = (unsafe_store!(ptr, @fastmath sqrt(x)); nothing)
        div_fast(ptr, x, y) = (unsafe_store!(ptr, @fastmath x / y); nothing)
        inv_fast(ptr, x) = (unsafe_store!(ptr, @fastmath 1f0 / x); nothing)
        rsqrt_fast(ptr, x) = (unsafe_store!(ptr, @fastmath 1f0 / sqrt(x)); nothing)
    end
    for (f, types, instr) in ((mod.sqrt_fast, Tuple{Ptr{Float32},Float32}, "sqrt"),
                              (mod.div_fast, Tuple{Ptr{Float32},Float32,Float32}, "div"),
                              (mod.inv_fast, Tuple{Ptr{Float32},Float32}, "rcp"),
                              (mod.rsqrt_fast, Tuple{Ptr{Float32},Float32}, "rsqrt"))
        @test @filecheck begin
            @check "$instr.approx.f32"
            @check_not "{{(rcp|sqrt|div).approx}}"
            PTX.code_native(f, types; backend)
        end
        @test @filecheck begin
            @check "$instr.approx.ftz.f32"
            @check_not "{{(rcp|sqrt|div).approx}}"
            PTX.code_native(f, types; backend, fastmath=true)
        end
    end
end

@testset "fastmath on vectors" begin
    mod = @eval module $(gensym())
        const V = NTuple{2,VecElement{Float32}}
        div_fast(ptr, x, y) = unsafe_store!(ptr, Base.llvmcall("""
            %r = fdiv afn <2 x float> %0, %1
            ret <2 x float> %r""", V, Tuple{V,V}, x, y))
        # a full module, as Julia 1.10 does not declare intrinsics used by `llvmcall`
        rsqrt_fast(ptr, x) = unsafe_store!(ptr, Base.llvmcall(("""
            define <2 x float> @entry(<2 x float> %0) #0 {
              %s = call afn <2 x float> @llvm.sqrt.v2f32(<2 x float> %0)
              %r = fdiv afn <2 x float> <float 1.0, float 1.0>, %s
              ret <2 x float> %r
            }
            declare <2 x float> @llvm.sqrt.v2f32(<2 x float>)
            attributes #0 = { alwaysinline }""", "entry"), V, Tuple{V}, x))
    end
    @test @filecheck begin
        @check "div.approx.f32"
        @check "div.approx.f32"
        PTX.code_native(mod.div_fast, Tuple{Ptr{mod.V},mod.V,mod.V}; backend)
    end
    @test @filecheck begin
        @check "rsqrt.approx.f32"
        @check "rsqrt.approx.f32"
        @check_not "{{(rcp|[^r]sqrt|div).approx}}"
        PTX.code_native(mod.rsqrt_fast, Tuple{Ptr{mod.V},mod.V}; backend)
    end
end

@testset "atomic scopes and orderings" begin
    # (typed-pointer IR, which also parses with opaque pointers)
    mod = @eval module $(gensym())
        system(p) = Base.llvmcall("""
            %p = inttoptr i64 %0 to i64*
            %o = atomicrmw add i64* %p, i64 1 monotonic, align 8
            ret void""", Cvoid, Tuple{Ptr{Int}}, p)
        device_seq_cst(p) = Base.llvmcall("""
            %p = inttoptr i64 %0 to i64*
            %o = atomicrmw add i64* %p, i64 1 syncscope("device") seq_cst, align 8
            ret void""", Cvoid, Tuple{Ptr{Int}}, p)
    end
    @test @filecheck begin
        @check "atom.relaxed.sys.global.add.u64"
        PTX.code_native(mod.system, Tuple{Ptr{Int}}; backend, kernel=true)
    end
    @test @filecheck begin
        @check "fence.sc.gpu"
        @check "atom.acquire.gpu.global.add.u64"
        PTX.code_native(mod.device_seq_cst, Tuple{Ptr{Int}}; backend, kernel=true)
    end
end

@testset "debug info" begin
    mod = @eval module $(gensym())
        kernel(ptr, x) = (unsafe_store!(ptr, x * x + 1f0); nothing)
    end
    # at debug level 1, only the directives that `ptxas` generates line tables from. sections
    # with debug info are for level 2, as is `.target debug`, which disables optimizations.
    # (for an architecture that ptxas from CUDA 13 still supports)
    for (debug_level, ptxas_flag) in ((0, ``), (1, "--generate-line-info"), (2, "--device-debug"))
        asm, _ = PTX.code_execution(mod.kernel, Tuple{Ptr{Float32},Float32};
                                    backend, cap=v"7.5", ptx=v"6.3", target_debuginfo=true,
                                    debug_level)
        @test occursin(r"\.target sm_75, debug", asm) == (debug_level == 2)
        @test occursin(r"\.loc\s", asm) == (debug_level >= 1)
        @test occursin(r"\.file\s+\d+ \".*pointer\.jl\"", asm) == (debug_level >= 1)
        @test occursin(r"\.section\s+\.debug_info", asm) == (debug_level == 2)

        # ptxas accepts it with the flags CUDA.jl passes at that level
        CUDA_Compiler_jll.is_available() || continue
        path = tempname() * ".ptx"
        write(path, asm)
        try
            @test success(`$(CUDA_Compiler_jll.ptxas()) -arch=sm_75 $ptxas_flag $path -o $path.cubin`)
        finally
            rm(path; force=true)
            rm("$path.cubin"; force=true)
        end
    end
end

@testset "loops with bounds checks" begin
    # NVPTX's code generator strength-reduces loops that exit through bounds checks, and
    # libNVVM's doesn't (see `optimize_nvvm!`)
    mod = @eval module $(gensym())
        # strided accesses: the address is a multiplication of the induction variable
        function strided(out::Ptr{Float32}, a::Ptr{Float32}, stride::Int, n::Int, len::Int)
            acc = 0f0
            for i in 1:n
                idx = (i - 1) * stride + 1
                idx <= len || throw(BoundsError())
                acc += unsafe_load(a, idx)
            end
            unsafe_store!(out, acc)
            return
        end
    end

    # inside the loop, the address is incremented by the stride instead of recomputed.
    # (once unrolled, the remainder iteration may still multiply, outside of the loop.)
    @test @filecheck begin
        @check_label ".entry"
        @check "[[LOOP:\\\$L__BB[0-9_]+]]:"
        @check_not "{{(mul|mad)\\.(lo|wide)}}"
        @check "bra{{(\\.uni)?}}{{[ \t]+}}[[LOOP]];"
        PTX.code_native(mod.strided, Tuple{Ptr{Float32},Ptr{Float32},Int,Int,Int};
                        backend, kernel=true)
    end
end

@testset "nvvm_reflect" begin
    reflect(key; kwargs...) = JuliaContext() do ctx
        ir = if LLVM.version() >= v"17"
            """
            @key = private unnamed_addr constant [$(sizeof(key)+1) x i8] c"$(key)\\00"
            declare i32 @__nvvm_reflect(ptr)
            define i32 @test() {
                %value = call i32 @__nvvm_reflect(ptr @key)
                ret i32 %value
            }"""
        else
            """
            @key = private unnamed_addr constant [$(sizeof(key)+1) x i8] c"$(key)\\00"
            declare i32 @__nvvm_reflect(i8*)
            define i32 @test() {
                %value = call i32 @__nvvm_reflect(i8* getelementptr ([$(sizeof(key)+1) x i8], [$(sizeof(key)+1) x i8]* @key, i64 0, i64 0))
                ret i32 %value
            }"""
        end
        @dispose mod=parse(LLVM.Module, ir) begin
            job, _ = PTX.create_job(identity, (Int,); cap=v"7.5", kwargs...)
            GPUCompiler.nvvm_reflect!(job, mod)
            ret = LLVM.terminator(only(mod.functions["test"].blocks))
            convert(Int, ret.operands[1])
        end
    end

    @test reflect("__CUDA_ARCH") == 750
    @test reflect("__CUDA_PREC_SQRT") == 1
    @test reflect("__CUDA_PREC_DIV") == 1
    @test reflect("__CUDA_PREC_SQRT"; fastmath=true) == 0
    @test reflect("__CUDA_PREC_DIV"; fastmath=true) == 0
    @test reflect("__CUDA_UNKNOWN") == 0
end

@testset "feature_set" begin
    # PTXCompilerTarget.feature_set controls the suffix on the LLVM CPU name, which is
    # what the NVPTX backend uses to flip `hasArchAccelFeatures()`. Verify it makes its
    # way into the `.target` directive that LLVM emits and into the hash.

    mod = @eval module $(gensym())
        kernel() = return
    end

    # cpu_name reflects feature_set
    @test GPUCompiler.cpu_name(PTXCompilerTarget(cap=v"9.0")) == "sm_90"
    @test GPUCompiler.cpu_name(PTXCompilerTarget(cap=v"9.0", feature_set=:baseline)) == "sm_90"
    @test GPUCompiler.cpu_name(PTXCompilerTarget(cap=v"9.0", feature_set=:arch)) == "sm_90a"
    @test GPUCompiler.cpu_name(PTXCompilerTarget(cap=v"10.0", feature_set=:family)) == "sm_100f"
    @test_throws ErrorException GPUCompiler.cpu_name(PTXCompilerTarget(cap=v"9.0", feature_set=:bogus))

    # hash must discriminate, otherwise two targets differing only on feature_set
    # could compare equal inside cache-owner keys.
    @test hash(PTXCompilerTarget(cap=v"9.0", feature_set=:baseline)) !=
          hash(PTXCompilerTarget(cap=v"9.0", feature_set=:arch))

    # LLVM picked up `sm_90a` in v18 (NVPTX.td); older releases don't know the suffix.
    if LLVM.version() >= v"18"
        @test @filecheck begin
            @check ".target sm_90a"
            PTX.code_native(mod.kernel, Tuple{}; backend, cap=v"9.0", ptx=v"8.0",
                            feature_set=:arch, kernel=true, dump_module=true)
        end
    end
    # `sm_100f` (and the rest of the family-/arch-specific Blackwell variants) was added in LLVM 20.
    if LLVM.version() >= v"20"
        @test @filecheck begin
            @check ".target sm_100f"
            PTX.code_native(mod.kernel, Tuple{}; backend, cap=v"10.0", ptx=v"8.8",
                            feature_set=:family, kernel=true, dump_module=true)
        end
        @test @filecheck begin
            @check ".target sm_100a"
            PTX.code_native(mod.kernel, Tuple{}; backend, cap=v"10.0", ptx=v"8.6",
                            feature_set=:arch, kernel=true, dump_module=true)
        end
    end
end

end
end # NVPTX in LLVM.backends()

end
end # backend
