for backend in (:khronos, :llvm)

@testset "IR" begin

@testset "kernel functions" begin
@testset "calling convention" begin
    mod = @eval module $(gensym())
        kernel() = return
    end

    @test @filecheck begin
        @check_not "spir_kernel"
        SPIRV.code_llvm(mod.kernel, Tuple{}; backend, dump_module=true)
    end

    @test @filecheck begin
        @check "spir_kernel"
        SPIRV.code_llvm(mod.kernel, Tuple{}; backend, dump_module=true, kernel=true)
    end
end

@testset "byval workaround" begin
    mod = @eval module $(gensym())
        kernel(x) = return
    end

    @test @filecheck begin
        @check_label "define void @{{(julia|j)_kernel_[0-9]+}}"
        SPIRV.code_llvm(mod.kernel, Tuple{Tuple{Int}}; backend)
    end

    @test @filecheck begin
        @check_label "define spir_kernel void @_Z6kernel"
        SPIRV.code_llvm(mod.kernel, Tuple{Tuple{Int}}; backend, kernel=true)
    end
end

@testset "byval bug" begin
    # byval added alwaysinline, which could conflict with noinline and fail verification
    mod = @eval module $(gensym())
        @noinline kernel() = return
    end
    @test @filecheck begin
        @check_label "define spir_kernel void @_Z6kernel"
        SPIRV.code_llvm(mod.kernel, Tuple{}; backend, kernel=true)
    end
end

@testset "kernel state" begin
    # the kernel state is passed by reference, as a byval pointer
    mod = @eval module $(gensym())
        using ..GPUCompiler
        import ..TestRuntime
        struct State
            x::Int64
        end
        struct Params <: GPUCompiler.AbstractCompilerParams end
        GPUCompiler.runtime_module(::CompilerJob{<:Any,Params}) = TestRuntime
        GPUCompiler.kernel_state_type(::CompilerJob{SPIRVCompilerTarget,Params}) = State

        kernel() = return
        kernel(x::Int) = return
    end
    function job(tt)
        source = methodinstance(typeof(mod.kernel), tt, Base.get_world_counter())
        target = SPIRVCompilerTarget(; backend, validate=true)
        CompilerJob(source, CompilerConfig(target, mod.Params(); kernel=true))
    end

    for tt in (Tuple{}, Tuple{Int})
        @test @filecheck begin
            @check_label "define spir_kernel void @_Z6kernel"
            @check_same "byval"
            GPUCompiler.code_llvm(stdout, job(tt); dump_module=true)
        end

        # without optimization, there is no kernel state parameter to pass by reference
        @test @filecheck begin
            @check_label "define spir_kernel void @_Z6kernel"
            @check_not "byval"
            GPUCompiler.code_llvm(stdout, job(tt); dump_module=true, optimize=false)
        end
    end
end

@testset "kernel parameter budget" begin
    mod = @eval module $(gensym())
        const T = NTuple{64,Float32}

        # Julia guards loads from a field of a field with a null check of its address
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

        function kernel(t::T, i::Int, out::Ptr{Float32})
            unsafe_store!(out, @inbounds t[i])
            return
        end

        # Julia's references are private memory here, unless they are generic pointers, so a
        # function that isn't inlined can't take a pointer to global memory, and the kernel
        # copies the argument
        @noinline child(t, i) = @inbounds t[i]
        function noinline(t::T, u::NTuple{32,Float32}, i::Int, out::Ptr{Float32})
            unsafe_store!(out, child(t, i) + @inbounds u[i])
            return
        end

        # of equally large arguments, the one that doesn't need a copy is spilled first
        function tie(t::T, u::T, i::Int, out::Ptr{Float32})
            unsafe_store!(out, child(t, i) + @inbounds u[i])
            return
        end
    end
    (; ParamSpillPlan, SpilledParam, ParamBudgetError) = GPUCompiler
    T = mod.T
    plan(f, tt; kwargs...) = SPIRV.code_execution(f, tt; backend, kwargs...)[2].param_spill

    tt = Tuple{T,Int,Ptr{Float32}}
    @test plan(mod.kernel, tt; kernel_param_budget=272) ==
          ParamSpillPlan(SpilledParam[], 272)
    @test plan(mod.kernel, tt; kernel_param_budget=271) ==
          ParamSpillPlan([SpilledParam(2, 256, 4, false)], 24)
    @test @filecheck begin
        @check_label "define spir_kernel void @_Z6kernel"
        @check_same cond=gpu_opaque_ptrs "(ptr addrspace(1) {{.*}}readonly align 4 {{.*}}dereferenceable(256)"
        @check_same cond=gpu_typed_ptrs "([64 x float] addrspace(1)* {{.*}}readonly align 4 {{.*}}dereferenceable(256)"
        @check_not "alloca"
        @check "load {{.*}}addrspace(1)"
        SPIRV.code_llvm(mod.kernel, tt; backend, kernel=true, kernel_param_budget=271)
    end

    tt = Tuple{T,NTuple{32,Float32},Int,Ptr{Float32}}
    @test plan(mod.noinline, tt; kernel_param_budget=200) ==
          ParamSpillPlan([SpilledParam(2, 256, 4, true)], 152)
    @test @filecheck begin
        @check_label "define spir_kernel void @_Z8noinline"
        @check_same cond=gpu_opaque_ptrs "(ptr addrspace(1) {{.*}}readonly align 4 {{.*}}dereferenceable(256) %"
        @check_same cond=gpu_typed_ptrs "([64 x float] addrspace(1)* {{.*}}readonly align 4 {{.*}}dereferenceable(256) %"
        @check "alloca [64 x float], align 4"
        @check "call void @llvm.memcpy.p0{{.*}}.p1{{.*}}i64 256, i1 false)"
        SPIRV.code_llvm(mod.noinline, tt; backend, kernel=true, kernel_param_budget=200,
                        optimize=false)
    end
    @test plan(mod.tie, Tuple{T,T,Int,Ptr{Float32}}; kernel_param_budget=300) ==
          ParamSpillPlan([SpilledParam(3, 256, 4, false)], 280)

    # with generic pointers (which need opaque pointers), the function can take a pointer to
    # the argument in global memory
    @test plan(mod.noinline, tt; kernel_param_budget=200, supports_generic_pointers=true) ==
          ParamSpillPlan([SpilledParam(2, 256, 4, typed_ptrs)], 152)
    # all arguments, but not enough
    @test_throws ParamBudgetError plan(mod.noinline, tt; kernel_param_budget=20)

    # comparing the pointer against null
    @test plan(mod.search, Tuple{mod.Segments,Int,Ptr{Int}}; kernel_param_budget=100) ==
          ParamSpillPlan([SpilledParam(2, 336, 8, false)], 24)
end

@testset "generic pointers" begin
    mod = @eval module $(gensym())
        # (without bounds checks, which would get the function inlined)
        @noinline child(t, i) = t[1] * Float32(i) + t[64]
        function kernel(out::Core.LLVMPtr{Float32,1}, t::NTuple{64,Float32}, i::Int)
            local_t = ntuple(j -> Float32(i + j), Val(64))
            unsafe_store!(out, child(t, i) + child(local_t, i))
            return
        end

        # (a function that can throw is inlined after Julia's references are lowered, see
        # `lower_unreachable_control_flow!`)
        @noinline checked_child(t, i) = t[i] * Float32(i)
        function checked_kernel(out::Core.LLVMPtr{Float32,1}, i::Int)
            local_t = ntuple(j -> Float32(i + j), Val(64))
            unsafe_store!(out, checked_child(local_t, i))
            return
        end
    end
    tt = Tuple{Core.LLVMPtr{Float32,1},NTuple{64,Float32},Int}

    if gpu_opaque_ptrs
        # references become generic pointers. the kernel's `byval` argument and its stack
        # slots stay in private memory, cast to generic where passed by reference.
        @test @filecheck begin
            @check_label "define internal fastcc float @{{(julia|j)_child_[0-9]+}}"
            @check_same "(ptr addrspace(4)"
            @check "load float, ptr addrspace(4)"
            @check_label "define spir_kernel void @_Z6kernel"
            @check_same "ptr byval"
            @check "addrspacecast ptr {{%.*}} to ptr addrspace(4)"
            @check "alloca"
            @check "addrspacecast ptr {{%.*}} to ptr addrspace(4)"
            SPIRV.code_llvm(mod.kernel, tt; backend, kernel=true, dump_module=true,
                            supports_generic_pointers=true)
        end
        asm, _ = SPIRV.code_execution(mod.kernel, tt; backend, supports_generic_pointers=true)
        @test occursin("OpCapability GenericPointer", asm)
        @test occursin(r"OpTypePointer Generic", asm)
        @test occursin(r"OpFunctionParameter %_ptr_Function", asm)

        # once the callee is inlined, its accesses to the kernel's stack are no longer generic
        @test @filecheck begin
            @check_label "define spir_kernel void @_Z14checked_kernel"
            @check_not "load float, ptr addrspace(4)"
            @check "load float, ptr %"
            @check_not "load float, ptr addrspace(4)"
            SPIRV.code_llvm(mod.checked_kernel, Tuple{Core.LLVMPtr{Float32,1},Int}; backend,
                            kernel=true, dump_module=true, supports_generic_pointers=true)
        end
    end

    # Spilling runs before the move to libLLVMGPU, in Julia's LLVM.
    if opaque_ptrs
        # a function that isn't inlined, taking both a stack slot and an argument passed
        # through memory
        @test SPIRV.code_execution(mod.kernel, tt; backend, supports_generic_pointers=true,
                                   kernel_param_budget=100)[2].param_spill ==
              GPUCompiler.ParamSpillPlan([GPUCompiler.SpilledParam(3, 256, 4, false)], 24)
        @test @filecheck begin
            @check_label "define spir_kernel void @_Z6kernel"
            @check_not "memcpy"
            @check "[[GLOBAL:%[0-9]+]] = addrspacecast ptr addrspace(1) {{%.*}} to ptr addrspace(4)"
            @check "call fastcc float @{{(julia|j)_child_[0-9]+}}(ptr addrspace(4) {{.*}}[[GLOBAL]],"
            @check "[[STACK:%[0-9]+]] = addrspacecast ptr {{%.*}} to ptr addrspace(4)"
            @check "call fastcc float @{{(julia|j)_child_[0-9]+}}(ptr addrspace(4) {{.*}}[[STACK]],"
            SPIRV.code_llvm(mod.kernel, tt; backend, kernel=true, kernel_param_budget=100,
                            supports_generic_pointers=true)
        end
    end

    # otherwise, or with typed pointers, references are pointers to private memory
    @test @filecheck begin
        @check_label "define spir_kernel void @_Z6kernel"
        @check_not "addrspace(4)"
        SPIRV.code_llvm(mod.kernel, tt; backend, kernel=true, dump_module=true,
                        supports_generic_pointers=gpu_typed_ptrs)
    end
    asm, _ = SPIRV.code_execution(mod.kernel, tt; backend, supports_generic_pointers=gpu_typed_ptrs)
    @test !occursin("GenericPointer", asm)

    # as without optimization, when they remain in Julia's address spaces
    @test @filecheck begin
        @check_label "define spir_kernel void @_Z6kernel"
        @check_not "addrspace(4)"
        SPIRV.code_llvm(mod.kernel, tt; backend, kernel=true, dump_module=true,
                        optimize=false, supports_generic_pointers=true)
    end

    if opaque_ptrs
        job = SPIRV.create_job(identity, Tuple{Int}; backend, kernel=true,
                               supports_generic_pointers=true)[1]
        datalayout = GPUCompiler.llvm_datalayout(job.config.target)

        # converting a reference to a private pointer is only valid if it points there.
        # what it points to is followed through casts, selects, and the callers of functions
        # that are only called directly.
        errors(body) = LLVM.Context(; opaque_pointers=true) do ctx
            mod = parse(LLVM.Module, """
                target datalayout = "$datalayout"
                @global = addrspace(1) global i64 0
                define void @f(ptr addrspace(4) %ref, ptr byval(i64) %copy,
                               ptr addrspace(1) byval(i64) %device, i1 %c) {
                  %stack = alloca i64
                $body
                  ret void
                }
                define internal void @callee(ptr addrspace(4) %x) {
                  %r = addrspacecast ptr addrspace(4) %x to ptr
                  store i8 0, ptr %r
                  atomicrmw add ptr addrspace(4) %x, i32 1 monotonic
                  ret void
                }""")
            map(first, GPUCompiler.validate_ir(job, mod))
        end
        ref_error = "may not point to private memory"
        @test isempty(errors("""
            %p = addrspacecast ptr %stack to ptr addrspace(4)
            %q = getelementptr i8, ptr addrspace(4) %p, i64 4
            %r = addrspacecast ptr addrspace(4) %q to ptr
            store i8 0, ptr %r"""))
        @test isempty(errors("""
            %p = addrspacecast ptr %stack to ptr addrspace(4)
            %c2 = addrspacecast ptr %copy to ptr addrspace(4)
            %s = select i1 %c, ptr addrspace(4) %p, ptr addrspace(4) %c2
            %r = addrspacecast ptr addrspace(4) %s to ptr
            store i8 0, ptr %r"""))
        @test isempty(errors("""
            %p = addrspacecast ptr %stack to ptr addrspace(4)
            call void @callee(ptr addrspace(4) %p)"""))
        @test only(errors("""
            %r = addrspacecast ptr addrspace(4) %ref to ptr
            store i8 0, ptr %r""")) |> contains(ref_error)
        @test only(errors("""
            %p = addrspacecast ptr %stack to ptr addrspace(4)
            %s = select i1 %c, ptr addrspace(4) %p, ptr addrspace(4) %ref
            %r = addrspacecast ptr addrspace(4) %s to ptr
            store i8 0, ptr %r""")) |> contains(ref_error)
        # (a `byval` argument in global memory isn't private)
        @test only(errors("""
            %p = addrspacecast ptr addrspace(1) %device to ptr addrspace(4)
            %r = addrspacecast ptr addrspace(4) %p to ptr
            store i8 0, ptr %r""")) |> contains(ref_error)
        # (also in a constant expression)
        @test only(errors("""
            store i8 0, ptr getelementptr (i8, ptr addrspacecast (ptr addrspace(4) addrspacecast (ptr addrspace(1) @global to ptr addrspace(4)) to ptr), i64 1)""")) |>
              contains(ref_error)
        @test only(LLVM.Context(; opaque_pointers=true) do ctx
            mod = parse(LLVM.Module, """
                target datalayout = "$datalayout"
                @x = addrspace(1) global i64 0
                @s = global { ptr, i32 } { ptr addrspacecast (ptr addrspace(1) @x to ptr), i32 0 }""")
            map(first, GPUCompiler.validate_ir(job, mod))
        end) |> contains(ref_error)
        # an atomic operation on a reference that may point to private memory is undefined
        # (one known to point to the thread's stack is a plain access)
        @test only(errors("""
            %p = addrspacecast ptr %stack to ptr addrspace(4)
            %g = addrspacecast ptr addrspace(1) @global to ptr addrspace(4)
            %s = select i1 %c, ptr addrspace(4) %p, ptr addrspace(4) %g
            atomicrmw add ptr addrspace(4) %s, i32 1 monotonic""")) |>
              contains("atomic operation on a reference that may point to private memory")
        # (only the thread's stack is known not to be shared, not memory through a `Ptr`)
        @test only(errors("""
            %i = ptrtoint ptr addrspace(4) %ref to i64
            %ptr = inttoptr i64 %i to ptr
            %p = addrspacecast ptr %ptr to ptr addrspace(4)
            call void @callee(ptr addrspace(4) %p)""")) |>
              contains("atomic operation on a reference that may point to private memory")
        @test isempty(errors("""
            %g = addrspacecast ptr addrspace(1) @global to ptr addrspace(4)
            atomicrmw add ptr addrspace(4) %g, i32 1 monotonic"""))
        # (as in OpenCL C, a generic pointer of unknown origin is assumed not to)
        @test isempty(errors("""
            atomicrmw add ptr addrspace(4) %ref, i32 1 monotonic"""))
        @test errors("""
            %g = addrspacecast ptr addrspace(1) @global to ptr addrspace(4)
            call void @callee(ptr addrspace(4) %g)""") ==
              ["conversion of a reference that may not point to private memory to a pointer to private memory (e.g. a `Ptr`)"]

        # without optimization, references remain in Julia's address spaces, so the argument
        # is copied
        mod_noinline = @eval module $(gensym())
            @noinline child(t, i) = @inbounds t[i]
            kernel(t::NTuple{64,Float32}, i::Int, out::Ptr{Float32}) =
                (unsafe_store!(out, child(t, i)); return)
        end
        job_unopt, _ = SPIRV.create_job(mod_noinline.kernel,
                                        Tuple{NTuple{64,Float32},Int,Ptr{Float32}};
                                        backend, kernel=true, supports_generic_pointers=true,
                                        optimize=false, validate=false,
                                        kernel_param_budget=100)
        @test JuliaContext() do ctx
            GPUCompiler.compile(:llvm, job_unopt)[2].param_spill
        end == GPUCompiler.ParamSpillPlan([GPUCompiler.SpilledParam(2, 256, 4, true)], 24)

        # what the remapping changes besides instructions
        @test @filecheck begin
            @check "@g = global ptr addrspace(4) addrspacecast (ptr addrspace(1) @x to ptr addrspace(4))"
            @check "declare void @ext(ptr addrspace(4) byval({ ptr addrspace(4) }))"
            @check "declare void @ext2(ptr byval({ ptr addrspace(4) }))"
            @check_label "define void @f(ptr addrspace(4) nonnull %a, ptr %b) !dbg"
            @check "call void @llvm.memcpy.p4.p0.i64(ptr addrspace(4) %a"
            @check_not "addrspacecast"
            @check "call void @ext(ptr addrspace(4) byval({ ptr addrspace(4) }) %a)"
            @check "call void @g2(ptr byval({ ptr addrspace(4) }) %b)"
            @check_label "define spir_kernel void @k(ptr byval([2 x i64]) %p)"
            @check_next "addrspacecast ptr %p to ptr addrspace(4)"
            @check_next "alloca"
            LLVM.Context(; opaque_pointers=true) do ctx
                mod = parse(LLVM.Module, """
                    target datalayout = "$datalayout"
                    @x = addrspace(1) global i64 0
                    @g = global ptr addrspace(11) addrspacecast (ptr addrspace(10) addrspacecast (ptr addrspace(1) @x to ptr addrspace(10)) to ptr addrspace(11))
                    @llvm.used = appending global [1 x ptr] [ptr @f], section "llvm.metadata"

                    declare void @ext(ptr addrspace(11) byval({ ptr addrspace(10) }))
                    declare void @ext2(ptr byval({ ptr addrspace(10) }))
                    declare void @llvm.memcpy.p11.p0.i64(ptr addrspace(11), ptr, i64, i1 immarg)

                    define void @g2(ptr byval({ ptr addrspace(10) }) %p) {
                      ret void
                    }

                    define void @f(ptr addrspace(11) nonnull %a, ptr %b) !dbg !2 {
                      call void @llvm.memcpy.p11.p0.i64(ptr addrspace(11) %a, ptr %b, i64 8, i1 false), !dbg !4
                      %c = addrspacecast ptr addrspace(11) %a to ptr addrspace(10)
                      %d = addrspacecast ptr addrspace(10) %c to ptr addrspace(11)
                      call void @ext(ptr addrspace(11) byval({ ptr addrspace(10) }) %d)
                      call void @g2(ptr byval({ ptr addrspace(10) }) %b)
                      call void @ext2(ptr byval({ ptr addrspace(10) }) %b)
                      ret void, !dbg !4
                    }

                    define spir_kernel void @k(ptr addrspace(11) byval([2 x i64]) %p) {
                      %s = alloca i64
                      call void @f(ptr addrspace(11) %p, ptr %s)
                      ret void
                    }

                    !llvm.dbg.cu = !{!0}
                    !llvm.module.flags = !{!5}
                    !0 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !1, emissionKind: FullDebug)
                    !1 = !DIFile(filename: "a.jl", directory: ".")
                    !2 = distinct !DISubprogram(name: "f", scope: !1, file: !1, type: !3, unit: !0, spFlags: DISPFlagDefinition)
                    !3 = !DISubroutineType(types: !{})
                    !4 = !DILocation(line: 1, scope: !2)
                    !5 = !{i32 2, !"Debug Info Version", i32 3}""")
                GPUCompiler.remap_julia_addrspaces!(mod, 4)
                LLVM.verify(mod)
                string(mod)
            end
        end
    end
end

@testset "exception strings" begin
    # the exception name and backtrace strings are globals in the cross-workgroup address
    # space, so the reporting runtime should accept them there without a cast.
    mod = @eval module $(gensym())
        kernel() = throw(DivideError())
    end
    # Keep the IR unoptimized because the test runtime ignores and otherwise drops the strings.
    @test @filecheck begin
        @check_label "define spir_kernel void @_Z6kernel"
        @check "gpu_report_exception_name("
        @check_same cond=gpu_opaque_ptrs "ptr addrspace(1) @exception"
        @check_same cond=gpu_typed_ptrs "i8 addrspace(1)* getelementptr inbounds ({{.*}} @exception"
        @check "gpu_report_exception_frame(i32 1,"
        @check_same cond=gpu_opaque_ptrs "ptr addrspace(1) @di_func"
        @check_same cond=gpu_opaque_ptrs "ptr addrspace(1) @di_file"
        @check_same cond=gpu_typed_ptrs "i8 addrspace(1)* getelementptr inbounds ({{.*}} @di_func"
        @check_same cond=gpu_typed_ptrs "i8 addrspace(1)* getelementptr inbounds ({{.*}} @di_file"
        SPIRV.code_llvm(mod.kernel, Tuple{}; backend, kernel=true, debug_level=2, optimize=false)
    end

    # Exercise translation too, and ensure this does not introduce generic pointers.
    @test @filecheck begin
        @check_not "OpCapability GenericPointer"
        @check "OpEntryPoint Kernel"
        @check_not "OpPtrCastToGeneric"
        SPIRV.code_native(mod.kernel, Tuple{}; backend, kernel=true,
                          debug_level=2, optimize=false)
    end
end

@testset "exception sites" begin
    mod = @eval module $(gensym())
        import ..GPUCompiler
        @noinline function helper(i)
            i == 1 && GPUCompiler.@gputhrow "FirstError" "first reason"
            return i
        end
        function kernel(p, i)
            unsafe_store!(p, helper(i))
            i == 2 && GPUCompiler.@gputhrow "SecondError" "second reason"
            unsafe_store!(p, helper(i + 1))
            return
        end
    end
    types = Tuple{Ptr{Int},Int}
    line = first(methods(mod.kernel)).line

    # throwing code is inlined into the kernel, duplicating the helper's site, before all
    # sites branch to a single report and the trap is removed
    @test @filecheck begin
        @check_label "define spir_kernel void"
        @check_label "exception:"
        @check "phi i32 [ {{[1-3]}}, %{{.*}} ], [ {{[1-3]}}, %{{.*}} ], [ {{[1-3]}}, %{{.*}} ]"
        @check "store i32"
        @check_not "trap"
        SPIRV.code_llvm(mod.kernel, types; backend, exception_sites=true, kernel=true,
                        debug_level=2)
    end

    # the copies are the same site, unless their backtraces tell them apart
    for debug_level in (1, 2)
        job, _ = SPIRV.create_job(mod.kernel, types; backend, exception_sites=true,
                                  kernel=true, debug_level)
        sites = JuliaContext() do ctx
            _, meta = GPUCompiler.compile(:asm, job)
            dispose(meta.ir)
            meta.exception_sites
        end
        firsts = filter(site -> site.name == "FirstError", sites)
        @test length(sites) == debug_level + 1
        @test all(site -> site.reason == "first reason", firsts)
        if debug_level == 2
            @test all(site -> first(site.frames).func == "helper", firsts)
            @test sort([site.frames[2].line for site in firsts]) == [line + 1, line + 3]
        end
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
    job, _ = SPIRV.create_job(mod.kernel, Tuple{Core.LLVMPtr{Int,1},Int}; backend,
                              exception_sites=true, kernel=true, debug_level=1)
    sites = JuliaContext() do ctx
        _, meta = GPUCompiler.compile(:asm, job)
        dispose(meta.ir)
        meta.exception_sites
    end
    @test length(sites) == 2
    @test GPUCompiler.ExceptionSite("Error", "reason", []) in sites
end

@testset "failed runtime boxing" begin
    mod = @eval module $(gensym())
        import ..GPUCompiler

        function kernel(x::Float32)
            throw(GPUCompiler.Runtime.box_float32(x))
        end
    end

    # Call the helper directly because Julia's lowering of boxed exception fields varies by
    # version. The allocator-less SPIR-V runtime should take a real OOM path before the stores.
    @test @filecheck begin
        @check_label "define spir_kernel void @_Z6kernel"
        @check "gpu_malloc"
        @check "icmp eq"
        @check "br i1"
        @check "gpu_report_oom"
        @check "gpu_signal_exception"
        @check "store"
        @check "store"
        @check "gpu_report_exception"
        @check "gpu_signal_exception"
        SPIRV.code_llvm(mod.kernel, Tuple{Float32}; backend, kernel=true, dump_module=true)
    end
end

@testset "baked boxed relocation cleanup" begin
    mod = @eval module $(gensym())
        @noinline produce(cond::Bool, value::Int32) = cond ? value : 1.5
        function kernel(out::Core.LLVMPtr{UInt,1}, cond::Bool, value::Int32)
            x = produce(cond, value)
            Base.unsafe_store!(out, UInt(x isa Float64))
            return
        end
    end

    # Baking an interior relocation can expose a dead pointer component of an isbits-union
    # result. It must be folded before SPIR-V translation, which otherwise emits a reference
    # to the now-unused box without defining it.
    job, kwargs = SPIRV.create_job(mod.kernel, (Core.LLVMPtr{UInt,1}, Bool, Int32);
                                   kernel=true, backend)
    JuliaContext() do ctx
        _, meta = GPUCompiler.compile(:asm, job; kwargs...)
        @test all(!endswith(gv.name, "_box") for gv in meta.ir.globals)
        dispose(meta.ir)
    end
end

@testset "merged cglobal relocations" begin
    globals = """
        @jl_float32_type = external global ptr
        @jl_float64_type = external global ptr
        """
    # (the instruction that selects the loaded value, and the code that loads it)
    entries = [
        # a select of two slots
        "OpSelect" => """
        define void @entry(ptr addrspace(1) %out, i8 %c) {
          %cond = trunc i8 %c to i1
          %addr = select i1 %cond, ptr @jl_float32_type, ptr @jl_float64_type
          %value = load ptr, ptr %addr
          %word = ptrtoint ptr %value to i64
          store i64 %word, ptr addrspace(1) %out
          ret void
        }
        """,
        # a phi of two slots
        "OpPhi" => """
        define void @entry(ptr addrspace(1) %out, i8 %c) {
        top:
          %cond = trunc i8 %c to i1
          br i1 %cond, label %l, label %r
        l:
          store i64 1, ptr addrspace(1) %out
          br label %m
        r:
          store i64 2, ptr addrspace(1) %out
          br label %m
        m:
          %addr = phi ptr [ @jl_float32_type, %l ], [ @jl_float64_type, %r ]
          %value = load ptr, ptr %addr
          %word = ptrtoint ptr %value to i64
          store i64 %word, ptr addrspace(1) %out
          ret void
        }
        """,
        # a loop-carried phi and select, which stay behind as a dead cycle once folded
        "OpSelect" => """
        define void @entry(ptr addrspace(1) %out, i8 %c) {
        top:
          %cond = trunc i8 %c to i1
          br label %loop
        loop:
          %i = phi i64 [ 0, %top ], [ %n, %loop ]
          %p = phi ptr [ @jl_float32_type, %top ], [ %s, %loop ]
          %s = select i1 %cond, ptr %p, ptr @jl_float64_type
          %n = add i64 %i, 1
          store i64 %n, ptr addrspace(1) %out
          %done = icmp eq i64 %n, 10
          br i1 %done, label %exit, label %loop
        exit:
          %value = load ptr, ptr %s
          %word = ptrtoint ptr %value to i64
          store i64 %word, ptr addrspace(1) %out
          ret void
        }
        """]

    # baking the slots of a merged load leaves them as private globals in a SPIR-V address
    # space they cannot be in, so the load needs to be folded, and the slots dropped,
    # before translation
    if VERSION >= v"1.12.0-DEV.225"   # (opaque pointers in `llvmcall`)
        for (op, entry) in entries
            ir = globals * entry
            mod = @eval module $(gensym())
                function kernel(out::Core.LLVMPtr{UInt,1}, cond::Bool)
                    Base.llvmcall(($ir, "entry"), Nothing, Tuple{Core.LLVMPtr{UInt,1},Bool},
                                  out, cond)
                    return
                end
            end
            # (the LLVM back-end emits a leftover slot as a variable of the function, ahead of
            # the instructions)
            @test @filecheck begin
                @check_not "OpVariable %_ptr_Function"
                @check "$op"
                @check_not "OpVariable %_ptr_Function"
                SPIRV.code_native(mod.kernel, Tuple{Core.LLVMPtr{UInt,1},Bool}; backend,
                                  kernel=true, optimize=false, validate=false,
                                  dump_module=true)
            end
        end
    end
end

@testset "boxed union constants" begin
    mod = @eval module $(gensym())
        @noinline produce(cond::Bool, a::Int32) = cond ? a : Int64(7)
        @noinline forward(cond::Bool, a::Int32) = produce(cond, a + Int32(1))
        function kernel(ptr::Core.LLVMPtr{Int64,1}, cond::Bool, a::Int32)
            x = forward(cond, a)
            Base.unsafe_store!(ptr, x isa Int64 ? x : Int64(x))
            return
        end

        @noinline recurse(cond::Bool, a::Int32) =
            a > Int32(0) ? recurse(cond, a - Int32(1)) : produce(cond, a)
        function recursive_kernel(ptr::Core.LLVMPtr{Int64,1}, cond::Bool, a::Int32)
            x = recurse(cond, a)
            Base.unsafe_store!(ptr, x isa Int64 ? x : Int64(x))
            return
        end
    end

    # `produce` returns the address of the payload of the box holding the constant. A
    # module-scope variable cannot be in the address space of that pointer, so the box moves to
    # the kernel's stack, which takes inlining `produce` and `forward` into the kernel.
    # (on 1.10, codegen embeds the address of the host's box instead)
    if LLVM.version() >= v"17"
        job, kwargs = SPIRV.create_job(mod.kernel, (Core.LLVMPtr{Int64,1}, Bool, Int32);
                                       kernel=true, backend)
        JuliaContext() do ctx
            ir, meta = GPUCompiler.compile(:llvm, job; kwargs...)
            # (with the llvmgpu toolchain, the IR belongs to another LLVM library)
            context!(context(ir)) do
                @test all(!endswith(gv.name, "_box") for gv in ir.globals)
                @test [f for f in ir.functions if !LLVM.isdeclaration(f)] == [meta.entry]
            end
            dispose(ir)
        end

        # the Khronos translator does not support reading through the pointer of an isbits
        # `Union` returned by a function, whether or not it refers to a box
        if backend === :llvm
            @test SPIRV.code_execution(mod.kernel, (Core.LLVMPtr{Int64,1}, Bool, Int32);
                                       kernel=true, backend) !== nothing
        end

        @test_throws "could not be inlined" SPIRV.code_llvm(devnull, mod.recursive_kernel,
            (Core.LLVMPtr{Int64,1}, Bool, Int32); kernel=true, backend)

        # a box cannot outlive the frame of a non-kernel entry point returning its address
        @test_throws "may return the address of a boxed constant" SPIRV.code_llvm(devnull,
            mod.produce, (Bool, Int32); kernel=false, backend)
    end
end

@testset "small type tags" begin
    mod = @eval module $(gensym())
        function kernel(out::Core.LLVMPtr{UInt,1}, p::Ptr{Cvoid})
            x = unsafe_pointer_to_objref(p)
            T = ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), typeof(x))
            Base.unsafe_store!(out, UInt(T))
            return
        end
    end

    # Julia looks up the type of a boxed value in `jl_small_typeof`, a global in the
    # cross-workgroup address space, which older versions cast with a `bitcast`.
    # With LLVM assertions, those versions abort while emitting that cast, before we can
    # fix it up.
    if VERSION < v"1.12" && LLVM.is_asserts()
        @test_skip false
    else
        job, _ = SPIRV.create_job(mod.kernel, (Core.LLVMPtr{UInt,1}, Ptr{Cvoid});
                                  backend, kernel=true)
        JuliaContext() do ctx
            ir, _ = GPUCompiler.compile(:llvm, job)
            @test (verify(ir); true)
        end
    end
end
end

@testset "unsupported type detection" begin
    mod = @eval module $(gensym())
        function kernel(ptr, val)
            unsafe_store!(ptr, val)
            return
        end
    end

    @test @filecheck begin
        @check_label "define void @{{(julia|j)_kernel_[0-9]+}}"
        @check "store half"
        SPIRV.code_llvm(mod.kernel, Tuple{Ptr{Float16}, Float16}; backend)
    end

    @test @filecheck begin
        @check_label "define void @{{(julia|j)_kernel_[0-9]+}}"
        @check "store float"
        SPIRV.code_llvm(mod.kernel, Tuple{Ptr{Float32}, Float32}; backend)
    end

    @test @filecheck begin
        @check_label "define void @{{(julia|j)_kernel_[0-9]+}}"
        @check "store double"
        SPIRV.code_llvm(mod.kernel, Tuple{Ptr{Float64}, Float64}; backend)
    end

    @test_throws_message(InvalidIRError,
                         SPIRV.code_execution(mod.kernel, Tuple{Ptr{Float16}, Float16};
                                              backend, supports_fp16=false)) do msg
        occursin("unsupported use of half value", msg) &&
        occursin("[1] unsafe_store!", msg) &&
        occursin(r"\[\d+\] kernel", msg)
    end

    @test_throws_message(InvalidIRError,
                         SPIRV.code_execution(mod.kernel, Tuple{Ptr{Float64}, Float64};
                                              backend, supports_fp64=false)) do msg
        occursin("unsupported use of double value", msg) &&
        occursin("[1] unsafe_store!", msg) &&
        occursin(r"\[\d+\] kernel", msg)
    end

    @static if isdefined(Core, :BFloat16)
        @test @filecheck begin
            @check_label "define void @{{(julia|j)_kernel_[0-9]+}}"
            @check "store bfloat"
            SPIRV.code_llvm(mod.kernel, Tuple{Ptr{Core.BFloat16}, Core.BFloat16};
                            backend, supports_bfloat16=true)
        end

        @test_throws_message(InvalidIRError,
                             SPIRV.code_execution(mod.kernel, Tuple{Ptr{Core.BFloat16}, Core.BFloat16};
                                                  backend, supports_bfloat16=false)) do msg
            occursin("unsupported use of bfloat value", msg) &&
            occursin("[1] unsafe_store!", msg) &&
            occursin(r"\[\d+\] kernel", msg)
        end
    end

    @test_throws_message(InvalidIRError,
                         SPIRV.code_execution(mod.kernel, Tuple{Ptr{Int128}, Int128};
                                              backend)) do msg
        occursin("unsupported use of i128 value", msg) &&
        occursin("[1] unsafe_store!", msg) &&
        occursin(r"\[\d+\] kernel", msg)
    end
    @test_throws_message(InvalidIRError,
                         SPIRV.code_execution(mod.kernel,
                                              Tuple{Ptr{NTuple{2,VecElement{Int128}}},
                                                    NTuple{2,VecElement{Int128}}};
                                              backend)) do msg
        occursin("unsupported use of i128 value", msg)
    end
    # (the Khronos translator crashes on unused ones too, also in aggregates)
    unused(ptr, val) = (unsafe_store!(ptr, 1); return)
    @testset "unused $T" for T in (Int128, Tuple{Int32,Int128})
        @test_throws_message(InvalidIRError,
                             SPIRV.code_execution(unused, Tuple{Ptr{Int}, T};
                                                  backend)) do msg
            occursin("unsupported i128 argument or return value", msg)
        end
    end
    # (unless they're enabled by an extension)
    @testset "$ext" for ext in ("SPV_ALTERA_arbitrary_precision_integers",
                                "SPV_INTEL_arbitrary_precision_integers")
        startswith(ext, "SPV_INTEL") && backend == :llvm && continue
        asm, _ = SPIRV.code_execution(mod.kernel, Tuple{Ptr{Int128}, Int128}; backend,
                                      extensions="+$ext")
        @test occursin("OpTypeInt 128", asm)
    end
end

end

@testset "fma" begin
    # `fma` uses the hardware instruction, not the Float64-based `fma_emulated`
    mod = @eval module $(gensym())
        kernel(p::Ptr{Float32}, x::Float32, y::Float32, z::Float32) =
            (unsafe_store!(p, fma(x, y, z)); return)
    end

    @test @filecheck begin
        @check_label "define {{.*}} @{{(julia|j)_kernel_[0-9]+}}"
        @check "call float @llvm.fma.f32"
        @check_not "double"
        SPIRV.code_llvm(mod.kernel, Tuple{Ptr{Float32}, Float32, Float32, Float32}; backend)
    end
end

@testset "odd-width integers" begin
    # SPIR-V doesn't have integers whose width is not a power of two, and the back-ends
    # miscompile them or crash
    p(T) = opaque_ptrs ? "ptr addrspace(1)" : "$T addrspace(1)*"
    mod = @eval module $(gensym())
        # InstCombine turns `bitreverse(x << 1)` into a reversal of an `i63` (use the intrinsic
        # directly: LLVM doesn't do so on every Julia version)
        rev63(x) = Base.llvmcall(("""
            declare i63 @llvm.bitreverse.i63(i63)
            define i64 @entry(i64 %x) #0 {
              %t = trunc i64 %x to i63
              %r = call i63 @llvm.bitreverse.i63(i63 %t)
              %z = zext i63 %r to i64
              ret i64 %z
            }
            attributes #0 = { alwaysinline }""", "entry"), UInt64, Tuple{UInt64}, x)
        reverse_bits(p, x) = (unsafe_store!(p, rev63(x)); return)

        # a store of 3 bytes should not overwrite the fourth
        store24(p, x) = Base.llvmcall(($("""
            define void @entry($(p("i8")) %p, i32 %x) #0 {
              %t = trunc i32 %x to i24
              $(opaque_ptrs ? "" : "%q = bitcast i8 addrspace(1)* %p to i24 addrspace(1)*")
              store i24 %t, $(p("i24")) $(opaque_ptrs ? "%p" : "%q"), align 4
              ret void
            }
            attributes #0 = { alwaysinline }"""), "entry"), Nothing,
            Tuple{Core.LLVMPtr{UInt8,1},UInt32}, p, x)
        store_bytes(p, x) = (store24(p, x); return)
    end

    tt = Tuple{Ptr{UInt64}, UInt64}
    @test @filecheck begin
        @check_not "i63"
        @check "[[REV:%.+]] = call i64 @llvm.bitreverse.i64"
        @check "lshr i64 [[REV]], 1"
        SPIRV.code_llvm(mod.reverse_bits, tt; backend, kernel=true)
    end
    @test SPIRV.code_native(devnull, mod.reverse_bits, tt; backend, kernel=true) === nothing
    # LLVM's back-end cannot reverse an `i63` with this extension either
    extensions = "+SPV_ALTERA_arbitrary_precision_integers"
    @test SPIRV.code_native(devnull, mod.reverse_bits, tt; backend, extensions, kernel=true) === nothing

    tt = Tuple{Core.LLVMPtr{UInt8,1}, UInt32}
    @test @filecheck begin
        @check_not "store i24"
        @check "store i16"
        @check "i64 2"
        @check "store i8"
        SPIRV.code_llvm(mod.store_bytes, tt; backend, kernel=true)
    end
    @test SPIRV.code_native(devnull, mod.store_bytes, tt; backend, kernel=true) === nothing

    # there is no wider type to promote these to
    @dispose ctx=Context() begin
        wide = parse(LLVM.Module, """
            define i64 @f(i64 %x) {
              %z = zext i64 %x to i65
              %s = lshr i65 %z, 1
              %t = trunc i65 %s to i64
              ret i64 %t
            }""")
        @test !GPUCompiler.legalize_odd_width_integers!(wide; max_width=64)
    end
end

@testset "wide integers" begin
    mod = @eval module $(gensym())
        # these loops are replaced by their closed form, which ScalarEvolution computes in more
        # than 64 bits (to divide, e.g., n*(n+1) by 2 without losing the upper bit)
        function sum1(n)
            s = 0
            for i in 1:n
                s += i
            end
            return s
        end
        function sum3(n)
            s = 0
            for i in 1:n
                s += i * i * i
            end
            return s
        end
        mulhi(n) = (widemul(n, n + 1) >> 64) % Int
        kernel(p, n, f) = (unsafe_store!(p, f(n)); return)
    end

    for f in (mod.sum1, mod.sum3, mod.mulhi)
        tt = Tuple{Ptr{Int}, Int, typeof(f)}
        @test @filecheck begin
            @check_not "{{i(6[5-9]|[7-9][0-9]|1[0-2][0-9])[^0-9]}}"
            @check "u_mul_hi"
            @check_not "{{i(6[5-9]|[7-9][0-9]|1[0-2][0-9])[^0-9]}}"
            SPIRV.code_llvm(mod.kernel, tt; backend, kernel=true)
        end
        @test SPIRV.code_native(devnull, mod.kernel, tt; backend, kernel=true) === nothing
    end
end

@testset "nested insertvalue" begin
    # Intel's graphics compiler drops fields when legalizing aggregates built by nested
    # `insertvalue`s, so these are flattened for that driver (JuliaGPU/OpenCL.jl#502)
    mod = @eval module $(gensym())
        struct FlagFirst
            valid::Bool
            value::Tuple{Float32, Int32}
        end
        kernel(p::Core.LLVMPtr{FlagFirst,1}, x::Float32, i::Int32) =
            (unsafe_store!(p, FlagFirst(x >= 0, (x, i))); return)
    end
    tt = Tuple{Core.LLVMPtr{mod.FlagFirst,1}, Float32, Int32}

    @test @filecheck begin
        @check_label "define {{.*}} @{{(julia|j)_kernel_[0-9]+}}"
        @check "insertvalue {{.*}}, 1, 0"
        SPIRV.code_llvm(mod.kernel, tt; backend)
    end

    @test @filecheck begin
        @check_label "define {{.*}} @{{(julia|j)_kernel_[0-9]+}}"
        @check_not "insertvalue {{.*}}, {{[0-9]+}}, {{[0-9]+}}"
        @check "extractvalue {{.*}}, 1"
        @check "insertvalue {{.*}}, 0"
        @check "insertvalue {{.*}}, 1"
        SPIRV.code_llvm(mod.kernel, tt; backend, driver=:intel)
    end

    # the flattened form must survive the passes that run between `finish_ir!` and the
    # back end
    @test @filecheck begin
        @check "OpFunction"
        @check_not "OpCompositeInsert {{.*}} {{[0-9]+}} {{[0-9]+}}{{\$}}"
        SPIRV.code_native(mod.kernel, tt; backend, driver=:intel)
    end
end

@testset "overflow from the back end's loop passes" begin
    # the LLVM back-end's loop strength reduction and CodeGenPrepare turn this loop's
    # counter into a 64-bit `OpIAddCarry`, which Intel's graphics compiler cannot link;
    # for that driver the back end runs without them
    mod = @eval module $(gensym())
        function kernel(out::Core.LLVMPtr{Float64,1}, inp::Core.LLVMPtr{Float64,1},
                        c::Int, chunk::Int, span::Int, cut::Float64)
            start = c * chunk
            len = min(start + chunk, span) - start
            offset = len == 0 ? 0 : c % len
            a1 = a2 = 0.0
            for j in 0:(len - 1)
                k = offset + j
                k >= len && (k -= len)
                k += start
                x = unsafe_load(inp, k + 1)
                x > cut || continue
                a1 += x; a2 += x * x
                unsafe_store!(out, a1 + a2, k + 1)
            end
            unsafe_store!(out, a1 - a2)
            return
        end
    end
    P = Core.LLVMPtr{Float64,1}
    tt = Tuple{P, P, Int, Int, Int, Float64}

    # if this check fails, the back end no longer emits the carry here, and the
    # opt_level workaround in `mcgen` may no longer be needed
    if backend == :llvm
        @test @filecheck begin
            @check "OpIAddCarry"
            SPIRV.code_native(mod.kernel, tt; backend)
        end
    end

    @test @filecheck begin
        @check "OpFunction"
        @check_not "OpIAddCarry"
        SPIRV.code_native(mod.kernel, tt; backend, driver=:intel)
    end
end

############################################################################################

@testset "asm" begin

@testset "trap removal" begin
    mod = @eval module $(gensym())
        function kernel(x)
            x && error()
            return
        end
    end

    # at the IR level, `lower_unreachable_control_flow!` must have stripped the device-side
    # `llvm.trap` and lowered the throw's `unreachable` into a clean `ret`.
    @test @filecheck begin
        @check_label "define spir_kernel void @_Z6kernel"
        @check_not "llvm.trap"
        @check_not "unreachable"
        @check "ret void"
        SPIRV.code_llvm(mod.kernel, Tuple{Bool}; backend, kernel=true)
    end

    # and at the SPIR-V level, no `OpUnreachable` (UB if reached) should survive.
    @test @filecheck begin
        @check "OpEntryPoint Kernel %[[KERNEL:[^ ]+]] \"_Z6kernel4Bool\""
        @check "%[[KERNEL]] = OpFunction %void None"
        @check_not "OpUnreachable"
        SPIRV.code_native(mod.kernel, Tuple{Bool}; backend, kernel=true)
    end
end

@testset "merge instructions" begin
    # MachineCSE used to hoist the `or` between the OpLoopMerge and its branch
    # (llvm/llvm-project#245799, JuliaGPU/GPUArrays.jl#871)
    mod = @eval module $(gensym())
        kernel() = return
    end
    job, _ = SPIRV.create_job(mod.kernel, Tuple{}; backend, kernel=true)
    asm = Context(; opaque_pointers=true, library=gpu_library()) do ctx
        mod = parse(LLVM.Module, """
            define spir_kernel void @kernel(i1 %c, ptr addrspace(1) %out) {
            entry:
              br label %header
            exit:
              %r = or i64 %i, 1
              store i64 %r, ptr addrspace(1) %out
              ret void
            header:
              %i = phi i64 [ %i.next, %latch ], [ 0, %entry ]
              br i1 %c, label %latch, label %exit
            latch:
              %i.next = or i64 %i, 1
              br label %header, !llvm.loop !0
            }
            !0 = distinct !{!0, !1}
            !1 = !{!"llvm.loop.unroll.disable"}""")
        mod.triple = GPUCompiler.llvm_triple(job.config.target)
        # (before Julia 1.12, `mcgen` releases the type-inference lock its caller holds)
        locked = VERSION < v"1.12.0-DEV.769"
        locked && ccall(:jl_typeinf_lock_begin, Cvoid, ())
        try
            GPUCompiler.mcgen(job, mod)
        finally
            locked && ccall(:jl_typeinf_lock_end, Cvoid, ())
        end
    end
    # (validated by `mcgen`; the Khronos translator emits no merge here)
    @test occursin("OpBranchConditional", asm)
    if backend === :llvm
        @test occursin(r"OpLoopMerge [^\n]*\n\s*OpBranchConditional", asm)
    end
end

@testset "SPIR-V tools" begin
    mod = @eval module $(gensym())
        kernel() = return
    end
    job, _ = SPIRV.create_job(mod.kernel, Tuple{}; backend, kernel=true)
    obj = JuliaContext() do ctx
        obj, meta = GPUCompiler.compile(:obj, job)
        dispose(meta.ir)
        obj
    end

    @test GPUCompiler.spirv_validate(obj) === nothing
    # dropping the last two instructions leaves the function unterminated
    @test occursin("Missing OpFunctionEnd", GPUCompiler.spirv_validate(obj[1:end-8]))

    optimized = GPUCompiler.spirv_optimize(obj)
    @test optimized !== nothing
    @test GPUCompiler.spirv_validate(optimized) === nothing

    asm = GPUCompiler.spirv_disassemble(obj)
    @test occursin(r"OpEntryPoint Kernel %\w+ \"_Z6kernel\"", asm)
end

@testset "reproducible output" begin
    # Compiling the same kernel twice in one session has to yield the same SPIR-V: up to
    # Julia 1.13, a second compilation draws new codegen counters for the callees' names
    mod = @eval module $(gensym())
        @noinline child(x) = x * 2f0 + 1f0
        function kernel(ptr, x)
            unsafe_store!(ptr, child(x), 1)
            return
        end
    end
    asm() = first(SPIRV.code_execution(mod.kernel, Tuple{Core.LLVMPtr{Float32,1}, Float32};
                                       backend))
    @test asm() == asm()
end

@testset "min and max" begin
    # Julia's `min` and `max` propagate NaNs and order -0.0 before +0.0, which OpenCL's `fmin`
    # and `fmax` don't do, so the back-ends expand `llvm.minimum` and `llvm.maximum` around
    # them, fixing up the sign of zeros with `copysign` and returning NaN for unordered operands
    # (call the intrinsics directly: on Julia 1.10 and 1.11, `min` and `max` only use them
    #  on aarch64 hosts)
    mod = @eval module $(gensym())
        const V = NTuple{4, VecElement{Float32}}
        smin(x, y) = ccall("llvm.minimum.f32", llvmcall, Float32, (Float32, Float32), x, y)
        smax(x, y) = ccall("llvm.maximum.f32", llvmcall, Float32, (Float32, Float32), x, y)
        vmin(x, y) = ccall("llvm.minimum.v4f32", llvmcall, V, (V, V), x, y)
        function kernel(p::Ptr{Float32}, q::Ptr{V}, x::Float32, y::Float32, v::V, w::V)
            unsafe_store!(p, smin(x, y), 1)
            unsafe_store!(p, smax(x, y), 2)
            unsafe_store!(q, vmin(v, w))
            return
        end
        fast_kernel(p::Ptr{Float32}, x::Float32, y::Float32) =
            (unsafe_store!(p, Base.FastMath.min_fast(x, y)); return)
    end
    V = mod.V

    @test @filecheck begin
        @check "OpEntryPoint Kernel"
        @check "OpExtInst %float %{{[0-9]+}} fmin"
        @check "OpExtInst %float %{{[0-9]+}} copysign"
        @check "OpUnordered %bool"
        @check "OpExtInst %float %{{[0-9]+}} fmax"
        @check "OpExtInst %float %{{[0-9]+}} copysign"
        @check "OpUnordered %bool"
        @check "OpExtInst %v4float %{{[0-9]+}} fmin"
        @check "OpExtInst %v4float %{{[0-9]+}} copysign"
        @check "OpUnordered %v4bool"
        SPIRV.code_native(mod.kernel, Tuple{Ptr{Float32}, Ptr{V}, Float32, Float32, V, V};
                          backend, kernel=true)
    end

    # with fast-math flags, NaNs and signed zeros don't need to be handled
    # (Julia 1.12+ implements `min_fast` using `llvm.minimum`)
    if VERSION >= v"1.12"
        @test @filecheck begin
            @check "OpEntryPoint Kernel"
            @check "OpExtInst %float %{{[0-9]+}} fmin"
            @check_not "copysign"
            @check_not "OpUnordered"
            SPIRV.code_native(mod.fast_kernel, Tuple{Ptr{Float32}, Float32, Float32};
                              backend, kernel=true)
        end
    end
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

    # `gc_pool_alloc` and the reporting functions it calls are linked once, and internalized
    @test @filecheck begin
        @check_not "LinkageAttributes \"gpu_"
        SPIRV.code_native(mod.kernel, Tuple{Core.LLVMPtr{Int,1},Int}; backend, kernel=true,
                          dump_module=true)
    end
end

@testset "exception allocations" begin
    # a thrown exception's construction is dead once `throw` is lowered, but it used to survive
    # (e.g. as an un-inlined constructor call), allocating through the device allocator, with
    # Julia's GC orderings on the stores into it, which SPIR-V cannot express for pointers
    # (#924)
    mod = @eval module $(gensym())
        using ..GPUCompiler
        import ..ExternalAllocatorRuntime
        struct Params <: GPUCompiler.AbstractCompilerParams end
        GPUCompiler.runtime_module(::CompilerJob{<:Any,Params}) = ExternalAllocatorRuntime
        GPUCompiler.isintrinsic(job::CompilerJob{SPIRVCompilerTarget,Params}, fn::String) =
            fn == "test_malloc" ||
            @invoke GPUCompiler.isintrinsic(job::CompilerJob{SPIRVCompilerTarget}, fn::String)

        # `InexactError` boxes its arguments in a tuple
        function bool(out, x)
            unsafe_store!(out, Bool(x))
            return
        end

        # `DomainError` with a lazily-built message
        function domain(out, x)
            x < 0 && throw(DomainError(x, LazyString("log1p was called with ", x)))
            unsafe_store!(out, x)
            return
        end
    end

    for (f, tt) in ((mod.bool, Tuple{Core.LLVMPtr{Bool,1},Int}),
                    (mod.domain, Tuple{Core.LLVMPtr{Float32,1},Float32}))
        source = methodinstance(typeof(f), tt, Base.get_world_counter())
        target = SPIRVCompilerTarget(; backend, validate=true)
        job = CompilerJob(source, CompilerConfig(target, mod.Params(); kernel=true))

        @test @filecheck implicit_check_not=["{{(load|store) atomic|atomicrmw|cmpxchg}}", "call {{.*}}@test_malloc"] begin
            @check "define spir_kernel void @_Z"
            GPUCompiler.code_llvm(stdout, job; dump_module=true)
        end
    end
end

@testset "unsupported allocations" begin
    # without a garbage collector, device code can only allocate objects that do not
    # reference other objects
    mod = @eval module $(gensym())
        using ..GPUCompiler
        import ..ExternalAllocatorRuntime
        struct Params <: GPUCompiler.AbstractCompilerParams end
        GPUCompiler.runtime_module(::CompilerJob{<:Any,Params}) = ExternalAllocatorRuntime
        GPUCompiler.isintrinsic(job::CompilerJob{SPIRVCompilerTarget,Params}, fn::String) =
            fn == "test_malloc" ||
            @invoke GPUCompiler.isintrinsic(job::CompilerJob{SPIRVCompilerTarget}, fn::String)

        mutable struct Counter
            x::Int
        end
        mutable struct Holder
            c::Counter
        end
        @noinline bump!(c::Counter) = (c.x += 1; return)
        @noinline bump!(h::Holder) = bump!(h.c)

        # an escaping object with plain data
        function plain(out, x)
            c = Counter(x)
            bump!(c)
            unsafe_store!(out, c.x)
            return
        end

        # one that references another object
        function nested(out, x)
            h = Holder(Counter(x))
            bump!(h)
            unsafe_store!(out, h.c.x)
            return
        end
    end
    function compile(f)
        source = methodinstance(typeof(f), Tuple{Core.LLVMPtr{Int,1},Int},
                                Base.get_world_counter())
        target = SPIRVCompilerTarget(; backend, validate=true)
        job = CompilerJob(source, CompilerConfig(target, mod.Params(); kernel=true))
        JuliaContext() do ctx
            GPUCompiler.compile(:llvm, job)
        end
    end

    @test compile(mod.plain) isa Tuple
    @test_throws_message(InvalidIRError, compile(mod.nested)) do msg
        occursin("unsupported allocation of an object with references", msg) &&
        occursin("Holder)", msg) && occursin("[2] nested", msg)
    end
end

@testset "type tag loads" begin
    # Julia reads type tags with volatile atomic loads, which are meaningless without a GC
    # and used to keep dead loads of boxed constants alive (JuliaGPU/CUDA.jl#3694)
    mod = @eval module $(gensym())
        function kernel(y, x)
            unsafe_store!(y, ifelse(unsafe_load(x) > 0.5, 1.0, 2))
            return
        end
    end
    @test @filecheck begin
        @check_label "define spir_kernel void @{{.*}}kernel"
        @check_not "load atomic"
        @check_not "load volatile"
        SPIRV.code_llvm(mod.kernel, Tuple{Ptr{Float64},Ptr{Float64}}; backend, kernel=true)
    end
end

@testset "LLVM atomics" begin
    # atomics in user code (e.g. UnsafeAtomics' `load`/`store!`, Atomix' `get`/`set!`) are
    # selected to SPIR-V builtins, while Julia's `unordered` heap-reference accesses, which
    # SPIR-V cannot express when they are of pointers, become plain ones
    mod = @eval module $(gensym())
        import ..SPIRV: Atomics
        function kernel(p::Ptr{Int32}, q::Ptr{Int32},
                        r::Core.LLVMPtr{Int32,1}, s::Core.LLVMPtr{Int32,1})
            y = Core.Intrinsics.atomic_pointerref(reinterpret(Ptr{Ptr{Int32}}, p), :unordered)
            Core.Intrinsics.atomic_pointerset(reinterpret(Ptr{Ptr{Int32}}, q), y, :unordered)
            x = Atomics.load(r, Int32, Val(Atomics.Ordering.Acquire))
            Atomics.store!(s, x, Val(Atomics.Ordering.Release))
            return
        end
    end
    tt = Tuple{Ptr{Int32}, Ptr{Int32}, Core.LLVMPtr{Int32,1}, Core.LLVMPtr{Int32,1}}

    @test @filecheck begin
        @check_label "define spir_kernel void @_Z6kernel"
        @check_not "unordered"
        @check "call i32 @_Z18__spirv_AtomicLoadPU3AS1Vijj({{.+}}, i32 0, i32 898)"
        @check "call void @_Z19__spirv_AtomicStorePU3AS1Vijji({{.+}}, i32 0, i32 900, i32 {{.+}})"
        @check_not "unordered"
        @check "ret void"
        SPIRV.code_llvm(mod.kernel, tt; backend, kernel=true)
    end

    # the SPIR-V is validated by the helper, so an invalid pointer-typed atomic would fail here
    @test @filecheck begin
        @check "OpEntryPoint Kernel %[[KERNEL:[^ ]+]]"
        @check "%[[KERNEL]] = OpFunction %void None"
        @check "OpAtomicLoad"
        @check "OpAtomicStore"
        SPIRV.code_native(mod.kernel, tt; backend, kernel=true)
    end
end

@testset "inlining of throwing callees" begin
    mod = @eval module $(gensym())
        @noinline function guard(x)
            x || error()
            return
        end
        function kernel(x)
            guard(x)
            return
        end
    end

    # `guard` throws on one path and returns on the other; rewriting its `unreachable` into a
    # `ret` is only sound if `guard` is inlined into the kernel first (otherwise the kernel would
    # resume after the call on the throwing path). even though `guard` is `@noinline`, the lowering
    # must have force-inlined it: the throw's `signal_exception` now lives in the kernel's own body
    # (it would sit in `guard` had it stayed out-of-line), with the trap/unreachable lowered away.
    @test @filecheck begin
        @check_label "define spir_kernel void @_Z6kernel"
        @check "gpu_signal_exception"
        @check_not "llvm.trap"
        @check_not "unreachable"
        @check "ret void"
        SPIRV.code_llvm(mod.kernel, Tuple{Bool}; backend, kernel=true)
    end
end

end

@testset "deferred codegen" begin
    # Enzyme's deferred wrappers are `alwaysinline` and take arguments the SPIR-V back-end
    # cannot always express. once inlined they have to be dropped, rather than left behind
    # as external definitions that still need to be translated.
    mod = @eval module $(gensym())
        import ..Enzyme
        function child(a)
            unsafe_store!(a, unsafe_load(a)^2)
            return
        end
        function kernel(a)
            ptr = Enzyme.deferred_codegen(typeof(child), Tuple{Ptr{Float64}};
                                          always_inline=true)
            ccall(ptr, Cvoid, (Ptr{Float64},), a)
            return
        end
    end

    @test @filecheck begin
        @check_not "@{{(enzyme_)?(julia|j)_child}}"
        @check "define spir_kernel void @{{.*}}"
        @check_not "@{{(enzyme_)?(julia|j)_child}}"
        SPIRV.code_llvm(mod.kernel, Tuple{Ptr{Float64}}; backend, kernel=true,
                        dump_module=true)
    end

    asm = sprint(io->SPIRV.code_native(io, mod.kernel, Tuple{Ptr{Float64}};
                                       backend, kernel=true, dump_module=true))
    @test occursin("OpEntryPoint Kernel", asm)
    @test count("= OpFunction ", asm) == 1

    # showing only the entry point still has to resolve the request: SPIR-V can't express
    # the indirect call through the unresolved `deferred_codegen` marker
    asm = sprint(io->SPIRV.code_native(io, mod.kernel, Tuple{Ptr{Float64}};
                                       backend, kernel=true))
    @test occursin("OpEntryPoint Kernel", asm)
    @test !occursin("deferred_codegen", asm)
    @test occursin("OpFMul", asm)
end

@testset "replace i128 allocas" begin
    mod = @eval module $(gensym())
        using LLVM, LLVM.Build, LLVM.Interop

        # reimplement some of SIMD.jl
        struct Vec{N, T}
            data::NTuple{N, Core.VecElement{T}}
        end
        const VF32{N} = NTuple{N, Core.VecElement{Float32}}
        @llvmgenerated builder function vfadd(x::VF32{N}, y::VF32{N})::VF32{N} where {N}
            fadd!(builder, x, y)
        end
        fadd(x::Vec{N, Float32}, y::Vec{N, Float32}) where {N} = Vec(vfadd(x.data, y.data))
        kernel(x, y) = @noinline fadd(x, y)
    end

    @test @filecheck begin
        # TODO: should structs of `NTuple{VecElement{T}}` be passed by value instead of sret?
        # no i128 left, other than the `-i128:` entry of the datalayout
        @check_not "{{[^-]}}i128"
        @check_label "define void @{{(julia|j)_kernel_[0-9]+}}"
        @check cond=(v"1.12" <= VERSION < v"1.12.5") "alloca <2 x i64>, align 16"
        @check cond=(VERSION >= v"1.12.5") "alloca [2 x i64], align 16"
        SPIRV.code_llvm(mod.kernel, Tuple{mod.Vec{4, Float32}, mod.Vec{4, Float32}};
                        backend, dump_module=true)
    end

    @test @filecheck begin
        @check_not "{{[^-]}}i128"
        @check_label "define void @{{(julia|j)_kernel_[0-9]+}}"
        @check cond=(v"1.12" <= VERSION < v"1.12.5") "alloca [2 x <2 x i64>], align 16"
        @check cond=(VERSION >= v"1.12.5") "alloca [4 x i64], align 16"
        SPIRV.code_llvm(mod.kernel, Tuple{mod.Vec{8, Float32}, mod.Vec{8, Float32}};
                        backend, dump_module=true)
    end
end

@testset "native integer widths" begin
    # without native integer widths in the datalayout, InstCombine narrows this switch to
    # an i2, which the Khronos translator does not support
    mod = @eval module $(gensym())
        function kernel(out, x)
            v = unsafe_load(x) & 3
            if v == 1
                unsafe_store!(out, 10)
            elseif v == 2
                unsafe_store!(out, 20)
            elseif v == 3
                unsafe_store!(out, 30)
            end
            return
        end
    end

    @test @filecheck begin
        @check_label "define spir_kernel void @_Z6kernel"
        @check_not "{{[^0-9A-Za-z_]i2[^0-9]}}"
        @check "switch i64"
        SPIRV.code_llvm(mod.kernel, Tuple{Ptr{Int64}, Ptr{Int64}}; backend, kernel=true)
    end
end

@testset "no switch lookup tables" begin
    # SimplifyCFG would turn these into an odd-width bitmap and a lookup table once the
    # datalayout declares native integer widths
    mod = @eval module $(gensym())
        function bitmap(out, x)
            v = unsafe_load(x)
            r = v == 0 ? Int8(5) : v == 1 ? Int8(17) : v == 2 ? Int8(9) :
                v == 3 ? Int8(100) : v == 4 ? Int8(42) : Int8(0)
            unsafe_store!(out, r)
            return
        end
        function table(out, x)
            v = unsafe_load(x)
            r = v == 0 ? Int32(1000) : v == 1 ? Int32(77) : v == 2 ? Int32(123456) :
                v == 3 ? Int32(9) : v == 4 ? Int32(31337) : Int32(0)
            unsafe_store!(out, r)
            return
        end
    end

    @test @filecheck begin
        @check_label "define spir_kernel void @_Z6bitmap"
        @check_not "switch."
        @check "ret void"
        SPIRV.code_llvm(mod.bitmap, Tuple{Ptr{Int8}, Ptr{Int64}}; backend, kernel=true)
    end

    @test @filecheck begin
        @check_not "switch.table"
        @check_label "define spir_kernel void @_Z5table"
        @check_not "switch."
        @check "ret void"
        SPIRV.code_llvm(mod.table, Tuple{Ptr{Int32}, Ptr{Int64}}; backend, kernel=true,
                        dump_module=true)
    end

    # front-ends that set other options, dispatching only on their params, keep the target's
    # default (and are not ambiguous with it)
    opts = @eval module $(gensym())
        using ..GPUCompiler
        import ..TestRuntime
        struct Params <: GPUCompiler.AbstractCompilerParams end
        GPUCompiler.runtime_module(::CompilerJob{<:Any,Params}) = TestRuntime
        GPUCompiler.optimization_options(@nospecialize(job::CompilerJob{<:Any,Params})) =
            (; instcombine=true)
    end
    source = methodinstance(typeof(mod.bitmap), Tuple{Ptr{Int8}, Ptr{Int64}},
                            Base.get_world_counter())
    config = CompilerConfig(SPIRVCompilerTarget(; backend), opts.Params(); kernel=true)
    @test @filecheck begin
        @check_label "define spir_kernel void @_Z6bitmap"
        @check_not "switch."
        @check "ret void"
        GPUCompiler.code_llvm(stdout, CompilerJob(source, config))
    end
end

@testset "freeze" begin
    # both back-ends lower `freeze` themselves, so it must reach them
    mod = @eval module $(gensym())
        frozen(x::Int32) = Base.llvmcall("""
            %y = freeze i32 %0
            ret i32 %y""", Int32, Tuple{Int32}, x)
        function kernel(out::Ptr{Int32}, x::Int32)
            unsafe_store!(out, frozen(x))
            return
        end
    end

    @test @filecheck begin
        @check "freeze i32"
        SPIRV.code_llvm(mod.kernel, Tuple{Ptr{Int32}, Int32}; backend, kernel=true)
    end

    @test @filecheck begin
        @check "OpStore"
        SPIRV.code_native(mod.kernel, Tuple{Ptr{Int32}, Int32}; backend, kernel=true)
    end
end

@testset "checked multiplication" begin
    # becomes OpenCL's `mul_hi` instead of OpSMulExtended and OpUMulExtended
    mod = @eval module $(gensym())
        function kernel(out::Ptr{T}, x::T, y::T) where {T}
            r, f = Base.Checked.mul_with_overflow(x, y)
            unsafe_store!(out, f ? zero(T) : r)
            return
        end
    end

    @testset "$T" for (T, op) in ((Int64, "s_mul_hi"), (UInt64, "u_mul_hi"),
                                 (Int32, "s_mul_hi"), (UInt8, "u_mul_hi"))
        @test @filecheck begin
            @check "OpExtInst {{.*}} $op"
            @check_not "MulExtended"
            SPIRV.code_native(mod.kernel, Tuple{Ptr{T}, T, T}; backend, kernel=true)
        end
    end

    # InstCombine forms `llvm.umul.with.overflow` from division-based overflow checks. That
    # doesn't happen after target finalization, so without optimization the division stays.
    mod = @eval module $(gensym())
        overflows(x::UInt64, y::UInt64) = Base.llvmcall("""
            %d = udiv i64 -1, %0
            %f = icmp ult i64 %d, %1
            %r = zext i1 %f to i8
            ret i8 %r""", UInt8, Tuple{UInt64, UInt64}, x, y)
        function kernel(out::Ptr{UInt8}, x::UInt64, y::UInt64)
            unsafe_store!(out, overflows(x, y))
            return
        end
    end
    @test @filecheck begin
        @check "OpExtInst {{.*}} u_mul_hi"
        @check_not "MulExtended"
        SPIRV.code_native(mod.kernel, Tuple{Ptr{UInt8}, UInt64, UInt64}; backend,
                          kernel=true)
    end
    @test @filecheck begin
        @check "OpUDiv"
        @check_not "MulExtended"
        SPIRV.code_native(mod.kernel, Tuple{Ptr{UInt8}, UInt64, UInt64}; backend,
                          kernel=true, optimize=false)
    end
end

end

@testset "min and max lowering" begin
    # `lower_minimum_maximum!` lowers every family of floating-point minimum and maximum to
    # `llvm.minnum`/`llvm.maxnum`, which the back-ends translate to OpenCL's `fmin`/`fmax`.
    # check the result on the host, implementing those intrinsics like `fmin`/`fmax` may:
    # returning either operand when they compare equal, and NaN for a signaling NaN.
    function fminmax(name, pred, equal)
        """
        define float @$name(float %x, float %y) {
          %xi = bitcast float %x to i32
          %yi = bitcast float %y to i32
          %xq = and i32 %xi, 2143289344
          %xsnan = icmp eq i32 %xq, 2139095040
          %xm = and i32 %xi, 4194303
          %xpayload = icmp ne i32 %xm, 0
          %xs = and i1 %xsnan, %xpayload
          %yq = and i32 %yi, 2143289344
          %ysnan = icmp eq i32 %yq, 2139095040
          %ym = and i32 %yi, 4194303
          %ypayload = icmp ne i32 %ym, 0
          %ys = and i1 %ysnan, %ypayload
          %signaling = or i1 %xs, %ys
          %xnan = fcmp uno float %x, %x
          %ynan = fcmp uno float %y, %y
          %lt = fcmp $pred float %x, %y
          %eq = fcmp oeq float %x, %y
          %r0 = select i1 %lt, float %x, float %y
          %r1 = select i1 %eq, float $equal, float %r0
          %r2 = select i1 %ynan, float %x, float %r1
          %r3 = select i1 %xnan, float %y, float %r2
          %r4 = select i1 %signaling, float 0x7FF8000000000000, float %r3
          ret float %r4
        }
        """
    end
    function lower(intr, flags="")
        Context() do ctx
            mod = parse(LLVM.Module, """
                declare float @llvm.$intr.f32(float, float)
                define float @entry(float %x, float %y) {
                  %r = call $flags float @llvm.$intr.f32(float %x, float %y)
                  ret float %r
                }""")
            GPUCompiler.lower_minimum_maximum!(mod)
            ir = string(mod)
            # lowering again doesn't change anything
            GPUCompiler.lower_minimum_maximum!(mod)
            @test string(mod) == ir
            ir
        end
    end
    function evaluate(ir, equal)
        ir = replace(ir, r"^(;|source_filename|declare|attributes).*$"m => "",
                     "@llvm.minnum.f32" => "@fmin", "@llvm.maxnum.f32" => "@fmax")
        ir *= fminmax("fmin", "olt", equal) * fminmax("fmax", "ogt", equal)
        f = @eval (x, y) -> Base.llvmcall(($ir, "entry"), Float32, Tuple{Float32,Float32}, x, y)
        (x, y) -> Base.invokelatest(f, x, y)
    end

    snan = reinterpret(Float32, 0x7f800001)
    values = Float32[0, -0.0, 1, -1, Inf, NaN, snan]
    # Julia's `min` and `max` order -0.0 before +0.0
    isnum(x) = !isnan(x)
    families = [("minnum", min, :quiet), ("maxnum", max, :quiet)]
    if LLVM.version() >= v"19"
        append!(families, [("minimumnum", min, :number), ("maximumnum", max, :number)])
    end
    @testset "$intr" for (intr, op, nans) in families
        ir = lower(intr)
        for equal in ("%x", "%y")
            f = evaluate(ir, equal)
            for x in values, y in values
                res = f(x, y)
                signaling = x === snan || y === snan
                if isnan(x) || isnan(y)
                    if isnan(x) && isnan(y)
                        @test isnan(res)
                    elseif nans === :quiet && signaling
                        # (`llvm.minnum` may return NaN for a signaling NaN)
                        @test isnan(res) || res === (isnan(x) ? y : x)
                    else
                        @test res === (isnan(x) ? y : x)
                    end
                else
                    @test res === op(x, y)
                end
            end
        end

        # fast-math flags say which cases don't need fixing up
        @test !occursin("bitcast", lower(intr, "nsz"))
        @test !occursin("fcmp uno", lower(intr, "nnan"))
        @test occursin("bitcast", lower(intr, "nnan"))
    end
    @test !occursin("fcmp", lower("minnum", "nsz"))

    # the back-ends expand `llvm.minimum` and `llvm.maximum` themselves
    @test occursin("call float @llvm.minimum.f32", lower("minimum"))
end

@testset "mul.with.overflow lowering" begin
    # `lower_mul_with_overflow!` computes the overflow flag from OpenCL's `mul_hi`; check
    # the result on the host, implementing `mul_hi` by widening the multiplication
    function evaluate(T)
        bits = 8 * sizeof(T)
        ty = "i$bits"
        s = T <: Signed ? "s" : "u"
        ir = Context() do ctx
            mod = parse(LLVM.Module, """
                declare {$ty, i1} @llvm.$(s)mul.with.overflow.$ty($ty, $ty)
                define $ty @product($ty %x, $ty %y) {
                  %r = call {$ty, i1} @llvm.$(s)mul.with.overflow.$ty($ty %x, $ty %y)
                  %v = extractvalue {$ty, i1} %r, 0
                  ret $ty %v
                }
                define i8 @overflow($ty %x, $ty %y) {
                  %r = call {$ty, i1} @llvm.$(s)mul.with.overflow.$ty($ty %x, $ty %y)
                  %f = extractvalue {$ty, i1} %r, 1
                  %b = zext i1 %f to i8
                  ret i8 %b
                }""")
            @test GPUCompiler.lower_mul_with_overflow!(mod)
            string(mod)
        end
        @test !occursin("with.overflow", ir)
        ext = T <: Signed ? "sext" : "zext"
        ir = replace(ir, r"^(;|source_filename|declare|attributes).*$"m => "",
                     r"@_Z\d+__spirv_ocl_[su]_mul_hi\w+" => "@mul_hi")
        ir *= """
            define $ty @mul_hi($ty %x, $ty %y) {
              %wx = $ext $ty %x to i$(2bits)
              %wy = $ext $ty %y to i$(2bits)
              %w = mul i$(2bits) %wx, %wy
              %h = lshr i$(2bits) %w, $bits
              %r = trunc i$(2bits) %h to $ty
              ret $ty %r
            }"""
        f = @eval (x, y) ->
            (Base.llvmcall(($ir, "product"), $T, Tuple{$T,$T}, x, y),
             Base.llvmcall(($ir, "overflow"), Int8, Tuple{$T,$T}, x, y) != 0)
        (x, y) -> Base.invokelatest(f, x, y)
    end

    @testset "$T" for T in (Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64)
        f = evaluate(T)
        values = T[typemin(T), typemin(T) + 1, -1 % T, 0, 1, 2, 3, typemax(T) - 1, typemax(T),
                   (typemax(T) >> 4sizeof(T)) .+ T[0, 1, 2] .- one(T)..., rand(T, 20)...]
        for x in values, y in values
            @test f(x, y) == Base.Checked.mul_with_overflow(x, y)
        end
    end

    @testset "vectors" begin
        ir = Context() do ctx
            mod = parse(LLVM.Module, """
                declare {<2 x i64>, <2 x i1>} @llvm.smul.with.overflow.v2i64(<2 x i64>, <2 x i64>)
                define {<2 x i64>, <2 x i1>} @entry(<2 x i64> %x, <2 x i64> %y) {
                  %r = call {<2 x i64>, <2 x i1>} @llvm.smul.with.overflow.v2i64(<2 x i64> %x, <2 x i64> %y)
                  ret {<2 x i64>, <2 x i1>} %r
                }""")
            @test GPUCompiler.lower_mul_with_overflow!(mod)
            verify(mod)
            string(mod)
        end
        @test occursin("@_Z20__spirv_ocl_s_mul_hiDv2_lS_(<2 x i64> %x, <2 x i64> %y)", ir)
        @test !occursin("with.overflow", ir)
    end
end

@testset "local memory padding" begin
    # 8- and 16-bit atomics access the 32-bit word containing the value, so the local memory
    # variables they access are aligned and padded to words
    ir = Context(; opaque_pointers=true) do ctx
        mod = parse(LLVM.Module, """
            @odd = internal addrspace(3) global [6 x i8] zeroinitializer, align 2
            @even = internal addrspace(3) global [8 x i8] zeroinitializer, align 8
            define void @kernel(i64 %i) {
              %p = getelementptr i8, ptr addrspace(3) @odd, i64 %i
              store i8 1, ptr addrspace(3) %p
              store i8 2, ptr addrspace(3) @even
              ret void
            }""")
        GPUCompiler.pad_variable!(mod.globals["odd"])
        GPUCompiler.pad_variable!(mod.globals["even"])
        verify(mod)
        string(mod)
    end
    @test occursin("@odd = internal addrspace(3) global { [6 x i8], [2 x i8] } zeroinitializer, align 4", ir)
    @test occursin("@even = internal addrspace(3) global [8 x i8] zeroinitializer, align 8", ir)
    @test occursin("getelementptr i8, ptr addrspace(3) @odd", ir)
end

@testset "Int128 layout" begin
    # Julia aligns Int128 to 16 bytes since 1.12, which LLVM doesn't by default; otherwise
    # array strides and the offsets of fields after an Int128 differ from the host's
    mod = @eval module $(gensym())
        struct S
            a::Int8
            b::Int128
        end
    end
    @dispose ctx=Context() dl=LLVM.DataLayout(GPUCompiler.llvm_datalayout(SPIRVCompilerTarget())) begin
        @testset "$T" for T in (Int128, mod.S, Tuple{Int32,Int128}, NTuple{2,mod.S})
            @test host_layout(dl, T)
        end
    end
end
