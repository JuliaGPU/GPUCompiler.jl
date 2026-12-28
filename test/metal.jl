@testset "IR" begin

@testset "kernel functions" begin
@testset "byref aggregates" begin
    mod = @eval module $(gensym())
        kernel(x) = return
    end

    @test @filecheck begin
        @check_label "define void @{{(julia|j)_kernel_[0-9]+}}"
        @check_same cond=gpu_typed_ptrs "({{(\\{ i64 \\}|\\[1 x i64\\])}}*"
        @check_same cond=gpu_opaque_ptrs "(ptr"
        Metal.code_llvm(mod.kernel, Tuple{Tuple{Int}})
    end

    # for kernels, every pointer argument needs to take an address space
    @test @filecheck begin
        @check_label "define void @_Z6kernel5TupleI5Int64E"
        @check_same cond=gpu_typed_ptrs "({{(\\{ i64 \\}|\\[1 x i64\\])}} addrspace(1)*"
        @check_same cond=gpu_opaque_ptrs "(ptr addrspace(1)"
        Metal.code_llvm(mod.kernel, Tuple{Tuple{Int}}; kernel=true)
    end
end

@testset "byref aggregates read in place" begin
    # A byref argument that is only read from is accessed in device memory. A copy on the
    # stack would survive here because of the dynamic index, which the AGX back-end can
    # miscompile (Metal.jl#1018).
    mod = @eval module $(gensym())
        function kernel(out, t, i)
            unsafe_store!(out, @inbounds t[i])
            return
        end
    end
    tt = (Core.LLVMPtr{Float32,1}, NTuple{8,Float32}, Int)
    air = sprint(io -> Metal.code_native(io, mod.kernel, tt; kernel=true))
    @test !occursin("alloca", air)
    @test !occursin("addrspacecast", air)
end

@testset "byref aggregates passed along" begin
    # When the argument also flows into a call that is passed stack memory elsewhere, its
    # address cannot be inferred to be in device memory, so it is still copied to the stack.
    mod = @eval module $(gensym())
        @noinline get(t, i) = @inbounds t[i]
        function kernel(out, t, i)
            local_t = ntuple(j -> Float32(i * j), Val(8))
            unsafe_store!(out, get(t, i) + get(local_t, i))
            return
        end
    end
    tt = (Core.LLVMPtr{Float32,1}, NTuple{8,Float32}, Int)
    air = sprint(io -> Metal.code_native(io, mod.kernel, tt; kernel=true))
    @test !occursin("addrspacecast", air)
    @test count("alloca [8 x float]", air) == 2  # the argument's copy and `local_t`
end

@testset "byref primitives" begin
    mod = @eval module $(gensym())
        kernel(x) = return
    end

    @test @filecheck begin
        @check_label "define void @{{(julia|j)_kernel_[0-9]+}}"
        @check_same "(i64"
        Metal.code_llvm(mod.kernel, Tuple{Int})
    end

    # for kernels, every pointer argument needs to take an address space
    @test @filecheck begin
        @check_label "define void @_Z6kernel5Int64"
        @check_same cond=gpu_typed_ptrs "(i64 addrspace(1)*"
        @check_same cond=gpu_opaque_ptrs "(ptr addrspace(1)"
        Metal.code_llvm(mod.kernel, Tuple{Int}; kernel=true)
    end
end

@testset "byref primitives merged with device pointers" begin
    # `neutral` is a device pointer during optimization, which can merge the two loads into
    # a load from a phi of device pointers (JuliaGPU/GPUCompiler.jl#1004)
    mod = @eval module $(gensym())
        function kernel(out, x, neutral, n, i)
            v = i <= n ? (i > 64 ? throw(BoundsError()) : unsafe_load(x, i)) : neutral
            n > 256 && return
            unsafe_store!(out, v, i)
            return
        end
    end

    ir = sprint() do io
        Metal.code_llvm(io, mod.kernel,
                        Tuple{Core.LLVMPtr{Int32,1}, Core.LLVMPtr{Int32,1}, Int32, Int32, Int};
                        dump_module=true, kernel=true)
    end
    @test Context(; opaque_pointers=gpu_opaque_ptrs, library=gpu_library()) do ctx
        verify(parse(LLVM.Module, ir))
        true
    end

    # `neutral` is now mapped through, but must not keep its `noalias`: Apple's back-end
    # crashes on `noalias` kernel parameters in modules with Julia's alias scopes
    @test !occursin(r"noalias[^\n]*%\"neutral::Int32\"", ir)
end

@testset "byref parameter attributes" begin
    # by-reference parameters are read-only and as large as the argument, as for MSL's
    # `constant T&` arguments (without `noalias`, see above)
    mod = @eval module $(gensym())
        struct Params
            a::Float32
            b::Int32
            c::NTuple{2,Float32}
        end
        @noinline get(t, i) = @inbounds t[i]
        function kernel(out, n, p, t, u, sym, i)
            if i <= n
                local_t = ntuple(j -> Float32(i * j), Val(8))
                unsafe_store!(out, p.a + p.c[2] + (@inbounds t[i]) + get(u, i) +
                                   get(local_t, i) + (sym === :byref_attribute_probe))
            end
            return
        end
    end
    tt = (Core.LLVMPtr{Float32,1}, Int32, mod.Params, NTuple{8,Float32}, NTuple{8,Float32},
          Symbol, Int)

    # (by position, as older Julia versions do not name the parameters)
    function kernel_parameter_attributes(ir)
        Context(; opaque_pointers=gpu_opaque_ptrs, library=gpu_library()) do ctx
            m = parse(LLVM.Module, ir)
            f = only(filter(f -> startswith(f.name, "_Z6kernel"), collect(m.functions)))
            [Dict(LLVM.kind(attr) => LLVM.value(attr)
                  for attr in collect(f.parameter_attributes[i]) if attr isa EnumAttribute)
             for i in 1:length(f.parameters)]
        end
    end
    attrs = kernel_parameter_attributes(sprint() do io
        Metal.code_llvm(io, mod.kernel, tt; kernel=true, dump_module=true)
    end)
    # (`u` is copied to the stack, as `get` is also passed stack memory)
    sizes = [nothing, 4, 16, 32, 32, sizeof(UInt), sizeof(Int)]
    @test length(attrs) == length(sizes)
    for (param, size) in zip(attrs, sizes)
        @test get(param, :dereferenceable, nothing) == size
        # device pointers have no known extent and may be written through
        @test haskey(param, :readonly) == (size !== nothing)
        @test !haskey(param, :noalias)
    end

    # the kernel state, too
    job, _ = Metal.create_table_job(mod.kernel, tt; kernel=true)
    attrs = kernel_parameter_attributes(sprint() do io
        GPUCompiler.code_llvm(io, job; dump_module=true)
    end)
    @test get(attrs[1], :dereferenceable, nothing) == sizeof(Metal.TableKernelState)
    @test haskey(attrs[1], :readonly)
    @test !haskey(attrs[1], :noalias)
end

@testset "byref aggregates do not alias" begin
    # the host binds every by-value argument as its own copy, so stores through a pointer
    # the argument holds cannot change it, and its fields need not be reloaded in the loop
    mod = @eval module $(gensym())
        struct Vec
            ptr::Core.LLVMPtr{Float32,1}
            len::Int
        end
        function kernel(v, i, stride)
            while 1 <= i <= v.len
                unsafe_store!(v.ptr, 1f0, i)
                i += stride
            end
            return
        end
    end
    tt = Tuple{mod.Vec, Int, Int}

    ir = sprint(io -> Metal.code_llvm(io, mod.kernel, tt; kernel=true, dump_module=true))
    Context(; opaque_pointers=gpu_opaque_ptrs, library=gpu_library()) do ctx
        m = parse(LLVM.Module, ir)
        f = only(filter(f -> startswith(f.name, "_Z6kernel"), collect(m.functions)))
        store = only(inst for bb in f.blocks for inst in bb.instructions
                     if inst isa LLVM.StoreInst)
        function reach(next)
            seen = Set([LLVM.parent(store)])
            work = collect(seen)
            while !isempty(work)
                for bb in next(pop!(work))
                    bb in seen || (push!(seen, bb); push!(work, bb))
                end
            end
            return seen
        end
        loop = intersect(reach(bb -> bb.successors), reach(bb -> bb.predecessors))
        @test any(bb -> LLVM.parent(store) in bb.successors, loop)
        @test !any(inst -> inst isa LLVM.LoadInst, Iterators.flatten(bb.instructions for bb in loop))
    end

    # (without the `noalias` that made this possible, see "byref parameter attributes")
    air = sprint(io -> Metal.code_native(io, mod.kernel, tt; kernel=true))
    @test !occursin(r"define[^\n]*\bnoalias\b", air)
end

@testset "byref parameters written through" begin
    # parameters are only marked read-only when that is evident from the IR
    Context(; opaque_pointers=true) do ctx
        mod = parse(LLVM.Module, """
            declare void @g(ptr addrspace(1))
            declare void @llvm.memcpy.p1.p1.i64(ptr addrspace(1), ptr addrspace(1), i64, i1)
            define void @f(ptr addrspace(1) %p, ptr addrspace(1) %q, i1 %c,
                           ptr addrspace(1) %volatile, ptr addrspace(1) %call,
                           ptr addrspace(1) %int, ptr addrspace(1) %memcpy,
                           ptr addrspace(1) %rmw, ptr addrspace(1) %loop) {
            entry:
              %r = select i1 %c, ptr addrspace(1) %p, ptr addrspace(1) %q
              %g = getelementptr i8, ptr addrspace(1) %r, i64 4
              %v = load i32, ptr addrspace(1) %g
              store i32 %v, ptr addrspace(1) %q
              %w = load volatile i32, ptr addrspace(1) %volatile
              call void @g(ptr addrspace(1) %call)
              %i = ptrtoint ptr addrspace(1) %int to i64
              call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) %q, ptr addrspace(1) %memcpy, i64 4, i1 false)
              %x = atomicrmw add ptr addrspace(1) %rmw, i32 1 monotonic
              br label %header
            header:
              %l = phi ptr addrspace(1) [ %loop, %entry ], [ %next, %header ]
              %y = load i32, ptr addrspace(1) %l
              %next = getelementptr i32, ptr addrspace(1) %l, i64 1
              br i1 %c, label %header, label %exit
            exit:
              ret void
            }
            """)
        f = mod.functions["f"]
        read_only = Dict(LLVM.name(p) => GPUCompiler.only_read_through(p) for p in f.parameters
                         if p.value_type isa LLVM.PointerType)
        @test read_only == Dict("p" => true, "q" => false, "volatile" => false,
                                "call" => false, "int" => false, "memcpy" => false,
                                "rmw" => false, "loop" => true)
    end
end

@testset "versioned triple" begin
    # Apple encodes the AIR version in the triple's architecture as air64_v<major><minor>;
    # tools derive the expected AIR version from it. Old toolchains used the plain air64.
    @test GPUCompiler.llvm_triple(MetalCompilerTarget(; macos=v"14", air=v"2.6", metal=v"3.1")) ==
        "air64_v26-apple-macosx14.0.0"
    @test GPUCompiler.llvm_triple(MetalCompilerTarget(; macos=v"15", air=v"2.7", metal=v"3.2")) ==
        "air64_v27-apple-macosx15.0.0"
    @test GPUCompiler.llvm_triple(MetalCompilerTarget(; macos=v"26", air=v"2.8", metal=v"4.0")) ==
        "air64_v28-apple-macosx26.0.0"
    # pre-2.6 targets keep the unversioned architecture
    @test GPUCompiler.llvm_triple(MetalCompilerTarget(; macos=v"13", air=v"2.5", metal=v"3.0")) ==
        "air64-apple-macosx13.0.0"
end

@testset "module metadata" begin
    mod = @eval module $(gensym())
        kernel() = return
    end

    @test @filecheck begin
        @check "air.version"
        @check "air.language_version"
        @check "air.max_device_buffers"
        Metal.code_llvm(mod.kernel, Tuple{}; dump_module=true, kernel=true)
    end
end

@testset "source file" begin
    # like Apple's front-end, name the kernel's source file, also in the debug info
    mod = @eval module $(gensym())
        function kernel(ptr)
            unsafe_store!(ptr, 42f0)
            return
        end
    end

    tt = Tuple{Core.LLVMPtr{Float32,1}}
    air = sprint(io -> Metal.code_native(io, mod.kernel, tt; kernel=true, debug_level=1, raw=true))
    @test occursin(r"!air.source_file_name = !\{(![0-9]+)\}", air)
    ref = match(r"!air.source_file_name = !\{(![0-9]+)\}", air).captures[1]
    # (only checking the file name, as LLVM escapes Windows path separators)
    @test occursin(Regex("$ref = !\\{!\"[^\"]+$(basename(@__FILE__))\"\\}"), air)
    @test occursin(Regex("!DIFile\\(filename: \"$(basename(@__FILE__))\", directory: \"[^\"]+\"\\)"), air)
    @test !occursin("!DIFile(filename: \"julia\"", air)

    # kernels defined at the REPL or with `julia -e` have no file to record
    for file in (Symbol("REPL[1]"), :none)
        mod = @eval module $(gensym()) end
        body = Expr(:block, LineNumberNode(1, file), :(unsafe_store!(ptr, 42f0)), nothing)
        kernel = Core.eval(mod, Expr(:function, :(kernel(ptr)), body))
        @test first(methods(kernel)).file == file
        air = sprint(io -> Metal.code_native(io, kernel, tt; kernel=true, debug_level=1, raw=true))
        @test !occursin("air.source_file_name", air)
        @test !occursin(abspath(string(file)), air)
        @test occursin("!DIFile(filename: \"julia\", directory: \".\")", air)
    end
end

@testset "kernel marker" begin
    # Julia's kernel marker is replaced by `air.kernel`, and should not reach AIR
    mod = @eval module $(gensym())
        kernel() = return
    end

    @test @filecheck begin
        @check "!julia.kernel = !{!{{[0-9]+}}}"
        Metal.code_llvm(mod.kernel, Tuple{}; dump_module=true, kernel=true)
    end

    @test @filecheck begin
        @check_not "!julia.kernel"
        @check "!air.kernel = !{!{{[0-9]+}}}"
        Metal.code_native(mod.kernel, Tuple{}; dump_module=true, kernel=true)
    end
end

@testset "compile options" begin
    # Apple's frontend emits an air.compile_options named metadata node. denorms and
    # framebuffer fetch match its defaults; fast math tracks the target's `fastmath`.
    mod = @eval module $(gensym())
        kernel() = return
    end

    function dump_with_fastmath(io, fastmath)
        source = methodinstance(typeof(mod.kernel), Tuple{}, Base.get_world_counter())
        target = MetalCompilerTarget(; macos=v"12.2", metal=v"3.0", air=v"3.0", fastmath)
        config = CompilerConfig(target, Metal.CompilerParams(); kernel=true)
        GPUCompiler.code_llvm(io, CompilerJob(source, config); dump_module=true)
    end

    @test @filecheck begin
        @check "air.compile.denorms_disable"
        @check "air.compile.fast_math_enable"
        @check "air.compile.framebuffer_fetch_enable"
        dump_with_fastmath(stdout, true)
    end

    @test @filecheck begin
        @check "air.compile.denorms_disable"
        @check "air.compile.fast_math_disable"
        @check "air.compile.framebuffer_fetch_enable"
        dump_with_fastmath(stdout, false)
    end
end

@testset "argument metadata" begin
    mod = @eval module $(gensym())
        kernel(x) = return
    end

    @test @filecheck begin
        @check "air.buffer"
        Metal.code_llvm(mod.kernel, Tuple{Int}; dump_module=true, kernel=true)
    end

    # XXX: perform more exhaustive testing of argument passing metadata here,
    #      or just defer to execution testing in Metal.jl?
end

@testset "argument type names" begin
    # the Metal runtime derives the reflected data type of an argument from its MSL type name
    mod = @eval module $(gensym())
        struct Params{T,N}
            scale::T
            shift::NTuple{N,T}
        end
        kernel(args...) = return
    end
    tt = (Float32, UInt16, Bool, Float16, Int64, Core.LLVMPtr{Float32,1},
          Core.LLVMPtr{Nothing,1}, NTuple{4,VecElement{Float32}}, mod.Params{Float32,2},
          Tuple{Int,Float32})
    air = sprint(io -> Metal.code_llvm(io, mod.kernel, tt; dump_module=true, kernel=true))
    type_names = map(eachmatch(r"!\"air.arg_type_name\", !\"([^\"]+)\"", air)) do m
        m.captures[1]
    end
    @test type_names == ["float", "ushort", "bool", "half", "long", "float", "void",
                         "float4", "Params_Float32_2", "Tuple_Int64_Float32"]

    # identifiers don't depend on how types print, which changes with the bindings in `Main`
    @test GPUCompiler.msl_type_name(Some{Union{Nothing,mod.Params{Float32,2}}}) ==
          "Some_Union_Nothing_Params_Float32_2"
    @test GPUCompiler.msl_type_name(Val{Tuple{mod.Params}}) == "Val_Tuple_Params_T_N"
    zeta = @eval module $(gensym()) struct Zeta end end
    alpha = @eval module $(gensym()) struct Alpha end end
    @test GPUCompiler.msl_type_name(Val{Union{zeta.Zeta,alpha.Alpha}}) == "Val_Union_Alpha_Zeta"
    @test GPUCompiler.msl_type_name(Val{Union{alpha.Alpha,zeta.Zeta}}) == "Val_Union_Alpha_Zeta"
end

@testset "argument layouts" begin
    # what MSL emits for `constant T&` arguments: the size of the referenced value, and the
    # layout of structs (nested structs inline, homogeneous tuples as arrays)
    mod = @eval module $(gensym())
        struct Inner
            x::Float32
            y::Int16
        end
        struct Outer
            a::Int8
            inner::Inner
            inners::NTuple{2,Inner}
            nothing::Nothing
            v::NTuple{2,VecElement{Float32}}
            p::Core.LLVMPtr{Float32,1}
        end
        kernel(scalar, ptr, outer, inner_ptr) = return
    end
    tt = (Float32, Core.LLVMPtr{Float32,1}, mod.Outer, Core.LLVMPtr{mod.Inner,1})
    air = sprint(io -> Metal.code_llvm(io, mod.kernel, tt; dump_module=true, kernel=true))

    # the operands of the argument metadata node of `name`, and of metadata node `ref`
    node(ref) = match(Regex("^$ref = !\\{(.*)\\}\$", "m"), air).captures[1]
    arg(name) = only(filter(l -> occursin("!\"air.arg_name\", !\"$name\"", l), split(air, '\n')))
    struct_info(name) = node(match(r"!\"air.struct_type_info\", (![0-9]+)", arg(name)).captures[1])

    @test occursin("!\"air.buffer\", !\"air.buffer_size\", i32 4, !\"air.location_index\"", arg("scalar"))
    @test !occursin("air.buffer_size", arg("ptr"))
    @test !occursin("air.struct_type_info", arg("scalar"))
    @test occursin("!\"air.buffer_size\", i32 $(sizeof(mod.Outer))", arg("outer"))

    inner = "i32 0, i32 4, i32 0, !\"float\", !\"x\", i32 4, i32 2, i32 0, !\"short\", !\"y\""
    outer = struct_info("outer")
    @test occursin(r"^i32 0, i32 1, i32 0, !\"char\", !\"a\", "
                   * r"!\"air.struct_type_info\", ![0-9]+, i32 4, i32 8, i32 0, !\"Inner\", !\"inner\", "
                   * r"!\"air.struct_type_info\", ![0-9]+, i32 12, i32 8, i32 2, !\"Inner\", !\"inners\", "
                   * r"i32 32, i32 8, i32 0, !\"float2\", !\"v\", "
                   * r"i32 40, i32 8, i32 0, !\"ulong\", !\"p\"$", outer)
    for m in eachmatch(r"!\"air.struct_type_info\", (![0-9]+)", outer)
        @test node(m.captures[1]) == inner
    end

    # MSL describes the struct a `device T*` points to as well, without a buffer size
    @test struct_info("inner_ptr") == inner
    @test !occursin("air.buffer_size", arg("inner_ptr"))

    # a pointer may point to data that isn't stored inline, which has no layout to describe
    mod = @eval module $(gensym())
        struct Boxed
            x::Real
        end
        mutable struct Node
            next::Node
        end
        kernel(a, b) = return
    end
    tt = (Core.LLVMPtr{mod.Boxed,1}, Core.LLVMPtr{mod.Node,1})
    air = sprint(io -> Metal.code_llvm(io, mod.kernel, tt; dump_module=true, kernel=true))
    @test !occursin("air.struct_type_info", air)
end

@testset "work-group size" begin
    mod = @eval module $(gensym())
        kernel() = return
    end

    @test @filecheck begin
        @check_not "work-group-size"
        @check_not "air.max_work_group_size"
        Metal.code_llvm(mod.kernel, Tuple{}; dump_module=true, kernel=true)
    end

    # maxthreads only sets the maximum
    @test @filecheck begin
        @check "\"max-work-group-size\"=\"42\""
        @check_not "\"work-group-size\""
        @check "!{!\"air.max_work_group_size\", i32 42}"
        Metal.code_llvm(mod.kernel, Tuple{}; dump_module=true, kernel=true, maxthreads=42)
    end

    # minthreads requires an exact size, and implies the maximum
    @test @filecheck begin
        @check "\"max-work-group-size\"=\"42\""
        @check "\"work-group-size\"=\"42,1,1\""
        @check "!{!\"air.max_work_group_size\", i32 42}"
        Metal.code_llvm(mod.kernel, Tuple{}; dump_module=true, kernel=true, minthreads=42)
    end

    # partial tuples are padded
    @test @filecheck begin
        @check "\"max-work-group-size\"=\"32\""
        @check "\"work-group-size\"=\"4,8,1\""
        @check "!{!\"air.max_work_group_size\", i32 32}"
        Metal.code_llvm(mod.kernel, Tuple{}; dump_module=true, kernel=true, minthreads=(4,8))
    end

    # like in MSL, the required size takes precedence over the maximum
    @test @filecheck begin
        @check "\"max-work-group-size\"=\"32\""
        @check "\"work-group-size\"=\"32,1,1\""
        @check "!{!\"air.max_work_group_size\", i32 32}"
        Metal.code_llvm(mod.kernel, Tuple{}; dump_module=true, kernel=true, minthreads=32, maxthreads=64)
    end

    # the attributes only apply to kernels
    @test @filecheck begin
        @check_not "work-group-size"
        Metal.code_llvm(mod.kernel, Tuple{}; dump_module=true, minthreads=42)
    end
end

@testset "input arguments" begin
    mod = @eval module $(gensym())
        function kernel(ptr)
            idx = ccall("extern julia.air.thread_position_in_threadgroup.i32",
                        llvmcall, UInt32, ()) + 1
            unsafe_store!(ptr, 42, idx)
            return
        end
    end

    @test @filecheck begin
        @check_label "define void @{{(julia|j)_kernel_[0-9]+}}"
        @check_same cond=gpu_typed_ptrs "({{.+}} addrspace(1)* %{{.+}})"
        @check_same cond=gpu_opaque_ptrs "(ptr addrspace(1) %{{.+}})"
        @check "call i32 @julia.air.thread_position_in_threadgroup.i32"
        Metal.code_llvm(mod.kernel, Tuple{Core.LLVMPtr{Int,1}})
    end

    @test @filecheck begin
        @check_label "define void @_Z6kernel7LLVMPtrI5Int64Li1EE"
        @check_same cond=gpu_typed_ptrs "({{.+}} addrspace(1)* %{{.+}}, i32 %thread_position_in_threadgroup)"
        @check_same cond=gpu_opaque_ptrs "(ptr addrspace(1) %{{.+}}, i32 %thread_position_in_threadgroup)"
        @check_not "call i32 @julia.air.thread_position_in_threadgroup.i32"
        Metal.code_llvm(mod.kernel, Tuple{Core.LLVMPtr{Int,1}}; kernel=true)
    end

    @test @filecheck begin
        @check "!{i32 1, !\"air.thread_position_in_threadgroup\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"thread_position_in_threadgroup\"}"
        Metal.code_llvm(mod.kernel, Tuple{Core.LLVMPtr{Int,1}}; dump_module=true, kernel=true)
    end

    # MSL attributes whose AIR arguments are named differently
    mod = @eval module $(gensym())
        function kernel(ptr)
            origin = ccall("extern julia.air.grid_origin.i32", llvmcall, UInt32, ())
            size = ccall("extern julia.air.grid_size.i32", llvmcall, UInt32, ())
            width = ccall("extern julia.air.thread_execution_width.i32", llvmcall, UInt32, ())
            simd = ccall("extern julia.air.threads_per_simdgroup.i32", llvmcall, UInt32, ())
            unsafe_store!(ptr, origin + size + width + simd)
            return
        end
    end
    ir = sprint(io->Metal.code_llvm(io, mod.kernel, Tuple{Core.LLVMPtr{UInt32,1}};
                                    dump_module=true, kernel=true))
    @test occursin("!\"air.stage_in_grid_origin\", !\"air.arg_type_name\", !\"uint\"", ir)
    @test occursin("!\"air.stage_in_grid_size\", !\"air.arg_type_name\", !\"uint\"", ir)
    # `thread_execution_width` is an alias, so both share one argument
    @test occursin("!\"air.threads_per_simdgroup\", !\"air.arg_type_name\", !\"uint\"", ir)
    @test count("air.threads_per_simdgroup", ir) == 1

    # as do the same value at different widths, truncated from the widest
    mod = @eval module $(gensym())
        function kernel(ptr)
            width = ccall("extern julia.air.thread_execution_width.i16", llvmcall, UInt16, ())
            simd = ccall("extern julia.air.threads_per_simdgroup.i32", llvmcall, UInt32, ())
            pos = ccall("extern julia.air.thread_position_in_grid.v3i16", llvmcall,
                        NTuple{3, VecElement{UInt16}}, ())
            pos32 = ccall("extern julia.air.thread_position_in_grid.v3i32", llvmcall,
                          NTuple{3, VecElement{UInt32}}, ())
            unsafe_store!(ptr, width + simd + pos[1].value + pos32[1].value)
            return
        end
    end
    ir = sprint(io->Metal.code_llvm(io, mod.kernel, Tuple{Core.LLVMPtr{UInt32,1}};
                                    dump_module=true, kernel=true))
    @test occursin("!\"air.threads_per_simdgroup\", !\"air.arg_type_name\", !\"uint\"", ir)
    @test count("air.threads_per_simdgroup", ir) == 1
    @test occursin("!\"air.thread_position_in_grid\", !\"air.arg_type_name\", !\"uint3\"", ir)
    @test count("air.thread_position_in_grid", ir) == 1

    # passed on by a function that calls itself
    mod = @eval module $(gensym())
        @noinline rec(n) = n <= 1 ?
            ccall("extern julia.air.thread_position_in_threadgroup.i32", llvmcall, UInt32, ()) :
            rec(n - 1) + rec(n - 2)
        function kernel(ptr, n)
            unsafe_store!(ptr, rec(n))
            return
        end
    end

    @test @filecheck begin
        @check_label "define internal fastcc i32 @{{(julia|j)_rec_[0-9]+}}"
        @check "call fastcc i32 @{{(julia|j)_rec_[0-9]+}}(i64 {{.*}}, i32 %thread_position_in_threadgroup)"
        @check "call fastcc i32 @{{(julia|j)_rec_[0-9]+}}(i64 {{.*}}, i32 %thread_position_in_threadgroup)"
        @check_label "define void @_Z6kernel"
        Metal.code_llvm(mod.kernel, Tuple{Core.LLVMPtr{UInt32,1}, Int};
                        dump_module=true, kernel=true)
    end

    # ... that also takes the kernel state, which is added to the call afterwards
    mod = @eval module $(gensym())
        using ..GPUCompiler, ..Metal
        @inline @generated kernel_state() =
            GPUCompiler.kernel_state_value(Metal.TableKernelState)
        @noinline rec(n) = n <= 1 ?
            ccall("extern julia.air.thread_position_in_threadgroup.i32", llvmcall, UInt32, ()) +
                UInt32(UInt(kernel_state().reloc_table)) :
            rec(n - 1) + rec(n - 2)
        function kernel(ptr, n)
            unsafe_store!(ptr, rec(n))
            return
        end
    end
    job, _ = Metal.create_table_job(mod.kernel, Tuple{Core.LLVMPtr{UInt32,1}, Int};
                                    kernel=true)

    @test @filecheck begin
        @check_label "define internal fastcc i32 @{{(julia|j)_rec_[0-9]+}}"
        @check "call fastcc i32 @{{(julia|j)_rec_[0-9]+}}({{.*}} %state, i64 {{.*}}, i32 %thread_position_in_threadgroup)"
        @check "call fastcc i32 @{{(julia|j)_rec_[0-9]+}}({{.*}} %state, i64 {{.*}}, i32 %thread_position_in_threadgroup)"
        @check_label "define void @_Z6kernel"
        GPUCompiler.code_llvm(stdout, job; dump_module=true)
    end
end

@testset "byte GEP coalescing" begin
    # The AGX back-end miscompiles a 1-byte load/store addressed through a *chained* byte
    # `getelementptr` (`gep i8, (gep i8, p, i), 1`) on a grid of exactly two threadgroups,
    # silently dropping the first threadgroup's access. LLVM deliberately leaves such chains
    # split (`InstCombine`'s `visitGEPOfGEP` only merges when the combined index folds, to avoid
    # an extra `add`), so `merge_byte_gep_chains!` coalesces them into a single GEP during AIR
    # lowering. Without that pass the kernel below keeps two GEPs.
    mod = @eval module $(gensym())
        function kernel(ptr::Core.LLVMPtr{Int8,1}, i::Int64)
            p = ptr + i
            Base.unsafe_store!(p + Int64(1), Int8(0))
            return
        end
    end

    air = sprint(io -> Metal.code_native(io, mod.kernel,
                                         Tuple{Core.LLVMPtr{Int8,1}, Int64}; kernel=true))
    @test count("getelementptr", air) == 1
end

@testset "byte GEP coalescing across blocks" begin
    # Regression: when the outer GEP's block is laid out before its (dominating) inner base's
    # block, the inner GEP can be erased before it is reached. A stale worklist would then
    # dereference a freed instruction (`BoundsError` on a 0-element operand set), so the pass
    # must rescan live instructions instead. It must also still fully coalesce the 3-level chain.
    p = opaque_ptrs ? "ptr addrspace(1)" : "i8 addrspace(1)*"
    ir = """
    define void @k($p %p, i64 %i, i64 %a, i64 %b) {
    entry:
      br label %bbB
    bbA:
      %g3 = getelementptr i8, $p %g2, i64 %b
      store i8 0, $p %g3, align 1
      br label %end
    bbB:
      %g1 = getelementptr i8, $p %p, i64 %i
      %g2 = getelementptr i8, $p %g1, i64 %a
      br label %bbA
    end:
      ret void
    }
    """
    @dispose ctx=Context() begin
        mod = parse(LLVM.Module, ir)
        GPUCompiler.merge_byte_gep_chains!(mod)
        f = mod.functions["k"]
        ngep = sum(bb -> count(i -> i isa LLVM.GetElementPtrInst, collect(bb.instructions)),
                   collect(f.blocks))
        @test ngep == 1
    end
end

@testset "GC runtime input arguments" begin
    mod = @eval module $(gensym())
        mutable struct PleaseAllocate
            y::Csize_t
        end

        @noinline function inner(x)
            sink(x.y)
            return
        end

        function kernel(i)
            inner(PleaseAllocate(Csize_t(i)))
            return
        end

        function ref_kernel(ptr, i)
            data = Ref{Int64}()
            data[] = 0
            if i > 1
                data[] = 1
            else
                data[] = 2
            end
            unsafe_store!(ptr, data[], i)
            return
        end
    end

    ir = sprint() do io
        Metal.code_llvm_threaded_runtime(io, mod.kernel, Tuple{Int};
                                         kernel=true, dump_module=true)
    end
    # `gpu_gc_pool_alloc` is inlined, so the kernel takes the input its `report_oom` reads
    @test occursin(r"define void @\S+\(.*<3 x i32> %thread_position_in_grid\)", ir)
    @test !occursin(r"declare .*@gpu_gc_pool_alloc\(", ir)

    # Make sure moving Metal's input-argument threading after GC lowering does not force
    # allocations that the optimizer can still prove unnecessary.
    ir = sprint() do io
        Metal.code_llvm_threaded_runtime(io, mod.ref_kernel,
                                         Tuple{Core.LLVMPtr{Int64,1}, Int};
                                         kernel=true, dump_module=true)
    end
    @test !occursin("gpu_gc_pool_alloc", ir)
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
    types = Tuple{Core.LLVMPtr{Int,1},Int}

    # throwing code is inlined into the kernel before the sites get their ids, and the
    # single report gets the kernel input that the runtime's reporting function needs
    @test @filecheck begin
        @check_label "define void @{{.*}}kernel{{.*}}<3 x i32> %thread_position_in_grid"
        @check_label "exception:"
        @check "phi i32 [ {{[1-3]}}, %{{.*}} ], [ {{[1-3]}}, %{{.*}} ], [ {{[1-3]}}, %{{.*}} ]"
        @check "extractelement <3 x i32> %thread_position_in_grid"
        Metal.code_llvm_threaded_runtime(mod.kernel, types; exception_sites=true,
                                         kernel=true, debug_level=2)
    end

    # and the trap becomes a return
    job, _ = Metal.create_threaded_runtime_job(mod.kernel, types; exception_sites=true,
                                               kernel=true, debug_level=2)
    asm, sites = JuliaContext() do ctx
        asm, meta = GPUCompiler.compile(:asm, job)
        dispose(meta.ir)
        asm, meta.exception_sites
    end
    @test !occursin("llvm.trap", asm)
    @test length(sites) == 3
end

@testset "vector intrinsics" begin
    mod = @eval module $(gensym())
        foo(x, y) = ccall("llvm.smax.v2i64", llvmcall, NTuple{2, VecElement{Int64}},
                          (NTuple{2, VecElement{Int64}}, NTuple{2, VecElement{Int64}}), x, y)
    end

    # intrinsics survive the `:llvm` stage as-is; they are only lowered to AIR during mcgen
    @test @filecheck begin
        @check_label "define <2 x i64> @{{(julia|j)_foo_[0-9]+}}"
        @check "llvm.smax.v2i64"
        Metal.code_llvm(mod.foo, (NTuple{2, VecElement{Int64}}, NTuple{2, VecElement{Int64}}))
    end

    @test @filecheck begin
        @check_label "define <2 x i64> @{{(julia|j)_foo_[0-9]+}}"
        @check "air.max.s.v2i64"
        Metal.code_native(mod.foo, (NTuple{2, VecElement{Int64}}, NTuple{2, VecElement{Int64}}))
    end
end

@testset "sincos intrinsics" begin
    mod = @eval module $(gensym())
        using LLVM.Interop

        function kernel(x)
            c = Ref{Float32}()
            s = @typed_ccall("air.sincos.f32", llvmcall, Float32,
                             (Float32, Ptr{Float32}), x, c)
            return s + c[]
        end

        function kernel_fast(x)
            c = Ref{Float32}()
            s = @typed_ccall("air.fast_sincos.f32", llvmcall, Float32,
                             (Float32, Ptr{Float32}), x, c)
            return s + c[]
        end
    end

    # the output argument of sincos should be annotated `nocapture writeonly`
    # (`nocapture` having been replaced by `captures(none)` in LLVM 21)
    @test @filecheck begin
        @check "declare float @air.sincos.f32"
        @check_same cond=gpu_typed_ptrs "(float, float* nocapture writeonly)"
        @check_same cond=(gpu_opaque_ptrs && LLVM.version(gpu_library()) < v"21") "(float, ptr nocapture writeonly)"
        @check_same cond=(LLVM.version(gpu_library()) >= v"21") "(float, ptr writeonly captures(none))"
        Metal.code_llvm(mod.kernel, Tuple{Float32}; dump_module=true)
    end

    @test @filecheck begin
        @check "declare float @air.fast_sincos.f32"
        @check_same cond=gpu_typed_ptrs "(float, float* nocapture writeonly)"
        @check_same cond=(gpu_opaque_ptrs && LLVM.version(gpu_library()) < v"21") "(float, ptr nocapture writeonly)"
        @check_same cond=(LLVM.version(gpu_library()) >= v"21") "(float, ptr writeonly captures(none))"
        Metal.code_llvm(mod.kernel_fast, Tuple{Float32}; dump_module=true)
    end

    # with opaque pointers, the downgrader is told the output argument's element type
    @test @filecheck begin
        @check "declare !arg_eltypes [[MD:![0-9]+]] float @air.sincos.f32"
        @check "[[MD]] = !{i32 1, float 0.000000e+00}"
        Metal.code_native(mod.kernel, Tuple{Float32}; dump_module=true, raw=true)
    end
end

@testset "unsupported type detection" begin
    mod = @eval module $(gensym())
        function kernel(ptr)
            buf = reinterpret(Ptr{Float32}, ptr)
            val = unsafe_load(buf)
            dval = Cdouble(val)
            # ccall("extern metal_os_log", llvmcall, Nothing, (Float64,), dval)
            Base.llvmcall(("""
                declare void @llvm.va_start(i8*)
                declare void @llvm.va_end(i8*)
                declare void @air.os_log(i8*, i64)

                define void @metal_os_log(...) {
                    %1 = alloca i8*
                    %2 = bitcast i8** %1 to i8*
                    call void @llvm.va_start(i8* %2)
                    %3 = load i8*, i8** %1
                    call void @air.os_log(i8* %3, i64 8)
                    call void @llvm.va_end(i8* %2)
                    ret void
                }

                define void @entry(double %val) #0 {
                    call void (...) @metal_os_log(double %val)
                    ret void
                }

                attributes #0 = { alwaysinline }""", "entry"),
                Nothing, Tuple{Float64}, dval)
            return
        end
    end

    @test @filecheck begin
        @check_label "define void @{{(julia|j)_kernel_[0-9]+}}"
        @check "@metal_os_log"
        Metal.code_llvm(mod.kernel, Tuple{Core.LLVMPtr{Float32,1}}; validate=true)
    end

    function kernel2(ptr)
        val = unsafe_load(ptr)
        res = val * val
        unsafe_store!(ptr, res)
        return
    end

    @test_throws_message(InvalidIRError,
                         Metal.code_execution(kernel2,
                                              Tuple{Core.LLVMPtr{Float64,1}})) do msg
        occursin("unsupported use of double value", msg)
    end
end

@testset "constant globals" begin
    mod = @eval module $(gensym())
        const xs = (1.0f0, 2f0)

        function kernel(ptr, i)
            unsafe_store!(ptr, xs[i])

            return
        end
    end

    @test @filecheck begin
        @check "@{{.+}} ={{.*}} addrspace(2) constant [2 x float]"
        @check "define void @_Z6kernel7LLVMPtrI7Float32Li1EE5Int64"
        Metal.code_llvm(mod.kernel, Tuple{Core.LLVMPtr{Float32,1}, Int};
                        dump_module=true, kernel=true)
    end
end

@testset "boxed Bool singleton relocation" begin
    @static if VERSION >= v"1.14.0-DEV.1348"
        mod = @eval module $(gensym())
            @noinline produce(cond::Bool, a::Int32) = cond ? a : true
            function consume(cond::Bool, a::Int32)
                x = produce(cond, a)
                x isa Bool && x && return Int32(1)
                return Int32(0)
            end
            function kernel(ptr, cond::Bool, a::Int32)
                unsafe_store!(ptr, consume(cond, a))
                return
            end
        end

        ir = sprint() do io
            Metal.code_llvm(io, mod.kernel,
                            Tuple{Core.LLVMPtr{Int32,1}, Bool, Int32};
                            dump_module=true, kernel=true)
        end
        # Either codegen references `jl_true` as a named global and we materialize it as a
        # device-resident box, or (newer 1.14-DEV) codegen constructs the smalltag box on
        # the stack itself and no `jl_true` reference exists at all. Both satisfy the
        # invariant this testset guards: no unresolved `jl_true` reaches the back-end.
        @test occursin("@jl_true_box = private unnamed_addr addrspace(2) constant", ir) ||
              !occursin("jl_true", ir)
        @test !occursin("@jl_true = external", ir)
    end
end

@testset "relocations through the kernel state" begin
    # Under the `:table` strategy (Metal.jl's choice), GPUCompiler rewrites each relocation
    # into an indexed load from a word table the loader passes in the kernel state, rather
    # than baking a session address into the module. Compile a relocation-carrying kernel and
    # check the emitted AIR reads its words that way (no device needed — this runs through
    # the LLVM downgrader).
    if GPUCompiler.supports_relocatable_ir() && LLVM.version() >= v"17"
        mod = @eval module $(gensym())
            function kernel(ptr::Core.LLVMPtr{UInt,1})
                Base.unsafe_store!(ptr, UInt(pointer_from_objref(:table_probe)))
                return
            end
        end

        # the relocation records the kernel carries (at the `:llvm` level, before lowering)
        job, _ = Metal.create_table_job(mod.kernel, (Core.LLVMPtr{UInt,1},); kernel=true)
        relocs = JuliaContext() do ctx
            _, meta = GPUCompiler.compile_unhooked(:llvm, job; resolve_relocations=false)
            meta.relocations
        end
        @test !isempty(relocs)
        @test any(rec -> rec.target isa GPUCompiler.JuliaValueRef, relocs.records)

        air = sprint() do io
            Metal.code_native_table(io, mod.kernel, (Core.LLVMPtr{UInt,1},); kernel=true)
        end
        # the table base is loaded out of the kernel-state argument, and the words out of the
        # table -- a bake would instead leave a private constant holding the resolved address
        @test occursin("reloc_table", air)
        @test occursin(r"load i64, (i64 addrspace\(1\)\*|ptr addrspace\(1\))", air)
        # nothing is left of the site globals the records named
        for rec in relocs.records
            @test !occursin("@$(rec.name) ", air)
        end
    end
end

@testset "relocation words" begin
    # The table holds host words, such as the address of a Symbol, that the device only
    # compares. Loaded as a pointer, a word would be a pointer into thread memory, whose bits
    # Metal's shader validation does not preserve; so it is loaded as an integer, just like
    # the Symbol argument it is compared against.
    if GPUCompiler.supports_relocatable_ir() && LLVM.version() >= v"17"
        mod = @eval module $(gensym())
            function kernel(ptr, sym::Symbol)
                unsafe_store!(ptr, sym === :foo ? 1f0 : sym === :bar ? 2f0 : 3f0)
                return
            end
        end
        tt = (Core.LLVMPtr{Float32,1}, Symbol)

        air = sprint(io -> Metal.code_native_table(io, mod.kernel, tt; kernel=true))
        @test occursin("reloc_table", air)
        @test !occursin("load ptr, ptr addrspace(1)", air)
    end
end

@testset "merged relocation slots" begin
    # With five possible values, inference widens `pick`'s result to `Val`, so `v` is boxed
    # and `===` compares its address with those of the singletons. LLVM merges the loads of
    # those addresses into one load from a `phi` of their slots, which the table lowering
    # redirects to the device-space table (#959), still reading the words as integers.
    if GPUCompiler.supports_relocatable_ir() && LLVM.version() >= v"17"
        mod = @eval module $(gensym())
            pick(i) = i == 1 ? Val(1) : i == 2 ? Val(2) : i == 3 ? Val(3) :
                      i == 4 ? Val(4) : Val(5)
            function kernel(ptr, i)
                v = pick(unsafe_load(i))
                unsafe_store!(ptr, v === Val(1) ? 1f0 : v === Val(2) ? 2f0 : 3f0)
                return
            end
            # `nothing` is merged in through `jl_nothing`, which needs a slot of its own
            function maybe_kernel(ptr, i)
                x = unsafe_load(i)
                v = x > 5 ? Base.inferencebarrier(nothing) : pick(x)
                unsafe_store!(ptr, v === Val(1) ? 1f0 : v === nothing ? 2f0 : 3f0)
                return
            end
            function loop_kernel(ptr, i)
                n = unsafe_load(i)
                v = pick(n)
                for k in 1:n
                    v = k == 3 ? pick(k) : v
                end
                unsafe_store!(ptr, v === Val(1) ? 1f0 : v === Val(2) ? 2f0 : 3f0)
                return
            end
        end
        tt = (Core.LLVMPtr{Float32,1}, Core.LLVMPtr{Int,1})

        @test @filecheck begin
            @check "phi ptr addrspace(1)"
            @check "load i64, ptr addrspace(1)"
            Metal.code_native_table(mod.kernel, tt; kernel=true)
        end
        for f in (mod.kernel, mod.maybe_kernel, mod.loop_kernel)
            air = sprint(io -> Metal.code_native_table(io, f, tt; kernel=true))
            @test occursin("reloc_table", air)
            @test !occursin(r"(?m)^@.*jl_global", air)
            @test !occursin(r"(?m)^@.*jl_nothing", air)
            @test !occursin("load ptr, ptr addrspace(1)", air)
        end
    end
end

@testset "codegen counter normalization" begin
    # Julia's per-session codegen counter has to be scrubbed from everything that reaches the
    # bitcode, or the metallib is not reproducible: symbol names, the block labels inlining
    # synthesizes from them, and the metadata strings (orphaned `DISubprogram` linkage names,
    # Julia's alias scopes) that mention them. The rewrite is deterministic but it must not
    # reach into names that merely resemble the pattern.
    JuliaContext() do ctx
        @dispose m=parse(LLVM.Module, """
            define void @julia_probe_4242() {
            julia_inlinee_77.exit:
              ret void, !alias.scope !0
            }

            define void @myjulia_probe_4242() {
              ret void
            }

            define void @julia_probe_12bar() {
              ret void
            }

            define void @"julia_record_exception!_18521"() {
              ret void, !alias.scope !2
            }

            define void @"julia_#closure#42_777"() {
              ret void
            }

            !0 = !{!1}
            !1 = distinct !{!1, !"julia_inlinee_77: %union_bytes_return"}
            !2 = !{!3}
            !3 = distinct !{!3, !"julia_record_exception!_18521"}""") begin
            GPUCompiler.normalize_julia_symbol_names!(m)
            ir = string(m)

            # a codegen name is replaced by a deterministic module-local rank, wherever it sits
            @test !occursin("@julia_probe_4242", ir)
            @test !occursin("julia_inlinee_77", ir)
            @test occursin("@julia_probe_1(", ir)
            @test occursin(r"julia_inlinee_[0-9]+\.exit", ir)
            @test occursin(r"!\"julia_inlinee_[0-9]+: %union_bytes_return\"", ir)

            # names outside `\w` — mutating `!`, closure `#` — are codegen names too
            @test !occursin("julia_record_exception!_18521", ir)
            @test !occursin("julia_#closure#42_777", ir)
            @test occursin(r"@\"julia_record_exception!_[0-9]+\"", ir)
            @test occursin(r"!\"julia_record_exception!_[0-9]+\"", ir)
            @test occursin(r"@\"julia_#closure#42_[0-9]+\"", ir)

            # ...but a user symbol that merely ends or contains the pattern is left alone
            @test occursin("@myjulia_probe_4242", ir)
            @test occursin("@julia_probe_12bar", ir)
        end
    end

    # A function's value symbol table retains name-insertion order even though textual IR
    # only exposes value order. Recreate the same block names in different orders, as
    # pointer-keyed lowering worklists can, and ensure normalization canonicalizes the
    # otherwise-different bitcode string tables.
    function named_block_module(order)
        m = parse(LLVM.Module, """
            define void @probe(i1 %cond) {
            conversion:
              br i1 %cond, label %julia_throw_boundserror_5.exit, label %L25
            julia_throw_boundserror_5.exit:
              br label %ret
            L25:
              br label %ret
            ret:
              ret void
            }
            """)
        bbs = collect(m.functions["probe"].blocks)
        names = [bb.name for bb in bbs]
        for bb in bbs
            bb.name = ""
        end
        for i in order
            bbs[i].name = names[i]
        end
        return m
    end

    JuliaContext() do ctx
        @dispose a=named_block_module(1:4) b=named_block_module((4, 2, 1, 3)) begin
            @test string(a) == string(b)
            GPUCompiler.normalize_julia_symbol_names!(a)
            GPUCompiler.normalize_julia_symbol_names!(b)
            bytes(mod) = (io = IOBuffer(); write(io, mod); take!(io))
            @test bytes(a) == bytes(b)
        end
    end
end

@testset "loop exits" begin
    # the blocks outside the loop with header `name` that the loop branches to
    function exit_blocks(f, name)
        header = only(filter(bb -> bb.name == name, collect(f.blocks)))
        function reach(next)
            seen = Set([header])
            work = [header]
            while !isempty(work)
                for bb in next(pop!(work))
                    bb in seen || (push!(seen, bb); push!(work, bb))
                end
            end
            return seen
        end
        body = intersect(reach(bb -> bb.successors), reach(bb -> bb.predecessors))
        return unique(succ for bb in body for succ in bb.successors if !(succ in body))
    end

    JuliaContext() do ctx
        # every exception leaves the loop it is in, which the back-end can hang or
        # miscompile on (Metal.jl#1127)
        mod = parse(LLVM.Module, """
            define i32 @checked(i32 %n, i32 %m) {
            entry:
              br label %loop
            loop:
              %i = phi i32 [ 0, %entry ], [ %next, %latch ]
              %oob = icmp ugt i32 %i, %m
              br i1 %oob, label %throw, label %latch
            latch:
              %next = add i32 %i, 1
              %more = icmp ult i32 %next, %n
              br i1 %more, label %loop, label %done
            throw:
              ret i32 -1
            done:
              ret i32 %next
            }

            define i32 @switched(i32 %n, i32 %k) {
            entry:
              br label %loop
            loop:
              %i = phi i32 [ 0, %entry ], [ %next, %latch ]
              switch i32 %k, label %latch [ i32 1, label %one
                                            i32 2, label %two ]
            latch:
              %next = add i32 %i, 1
              %more = icmp ult i32 %next, %n
              br i1 %more, label %loop, label %done
            one:
              ret i32 1
            two:
              ret i32 2
            done:
              ret i32 %next
            }

            define i32 @irreducible(i1 %c, i32 %n, i32 %m) {
            entry:
              br i1 %c, label %a, label %b
            a:
              %i = phi i32 [ 0, %entry ], [ %j, %b ]
              %next = add i32 %i, 1
              %oob = icmp ugt i32 %next, %m
              br i1 %oob, label %throw, label %b
            b:
              %j = phi i32 [ 0, %entry ], [ %next, %a ]
              %more = icmp ult i32 %j, %n
              br i1 %more, label %a, label %done
            throw:
              ret i32 -1
            done:
              ret i32 %j
            }

            define i32 @consecutive(i32 %n) {
            entry:
              br label %first
            first:
              %i = phi i32 [ 0, %entry ], [ %inext, %first ]
              %inext = add i32 %i, 1
              %imore = icmp ult i32 %inext, %n
              br i1 %imore, label %first, label %second
            second:
              %j = phi i32 [ 0, %first ], [ %jnext, %second ]
              %jnext = add i32 %j, 1
              %jmore = icmp ult i32 %jnext, %n
              br i1 %jmore, label %second, label %done
            done:
              %sum = add i32 %inext, %jnext
              ret i32 %sum
            }

            define void @endless() {
            entry:
              br label %loop
            loop:
              br label %loop
            }

            define void @endless_after_lowering() {
            entry:
              br label %loop
            loop:
              switch i32 0, label %done [ i32 0, label %loop ]
            done:
              ret void
            }
            """)
        GPUCompiler.unify_loop_exits!(mod)
        @test isnothing(verify(mod))
        @test length(exit_blocks(mod.functions["checked"], "loop")) == 1
        @test length(exit_blocks(mod.functions["switched"], "loop")) == 1
        @test length(exit_blocks(mod.functions["irreducible"], "a")) == 1
        dispose(mod)
    end

    # the same for exceptions in a kernel, after the rest of the lowering
    mod = @eval module $(gensym())
        function kernel(ptr, n, m)
            acc = 0f0
            i = 1
            while i <= n
                i > m && throw(BoundsError())
                acc += unsafe_load(ptr, i)
                i + 1 > m && throw(BoundsError())
                acc += unsafe_load(ptr, i + 1)
                i += 2
            end
            unsafe_store!(ptr, acc)
            return
        end
    end
    air = sprint(io -> Metal.code_native(io, mod.kernel, (Core.LLVMPtr{Float32,1}, Int, Int);
                                         kernel=true))
    @test occursin("loop.exit", air)
end

@testset "undefined phi values" begin
    # the back-end of M3 and newer GPUs can miscompile these, even on a path that is never
    # taken (a KernelAbstractions kernel with `@synchronize` returned wrong results)
    Context(; opaque_pointers=true) do ctx
        mod = parse(LLVM.Module, """
            define i64 @f(i1 %c, i64 %x, ptr %p) {
            entry:
              br i1 %c, label %def, label %join
            def:
              br label %join
            join:
              %v = phi i64 [ %x, %def ], [ undef, %entry ]
              %w = phi ptr [ %p, %def ], [ poison, %entry ]
              %u = phi { i32, float } [ zeroinitializer, %def ], [ undef, %entry ]
              store i64 %v, ptr %w
              ret i64 %v
            }
            """)
        GPUCompiler.define_undef_phi_values!(mod)
        @test isnothing(verify(mod))
        phis = filter(inst -> inst isa LLVM.PHIInst,
                      collect(LLVM.instructions(mod.functions["f"].blocks[3])))
        @test length(phis) == 3
        for phi in phis
            @test !any(op -> op isa Union{UndefValue, PoisonValue}, LLVM.operands(phi))
        end
        dispose(mod)
    end
end

@testset "reproducible output" begin
    # Compiling the same kernel twice in one session has to yield byte-identical AIR: the two
    # compilations see different LLVM wrapper addresses and codegen counters, so any pass that
    # iterates a pointer-hashed collection in an order-sensitive way, or leaks a counter into
    # the bitcode, shows up here (the cross-process variant lives in metal/reproducibility.jl).
    mod = @eval module $(gensym())
        using ..GPUCompiler
        function plain_kernel(ptr, x)
            unsafe_store!(ptr, x * 2f0 + 1f0, 1)
            return
        end

        # several CodeInstances (the `@noinline` callees and the exception constructors
        # they reach), which also links in the runtime library
        @noinline function checked(x)
            x < 0 && throw(ArgumentError("negative"))
            return sqrt(x)
        end
        @noinline function bounded(x)
            x > 100 && throw(BoundsError())
            return x * 2
        end
        function throwing_kernel(ptr, x)
            unsafe_store!(ptr, checked(x) + bounded(x), 1)
            return
        end

        # a relocation-carrying kernel: the Symbol comparison lowers to a table load
        function reloc_kernel(ptr, sym)
            unsafe_store!(ptr, sym === :a ? 1f0 : 2f0, 1)
            return
        end
    end

    compile_twice(compile) = (compile(), compile())
    for (f, tt) in [(mod.plain_kernel,    Tuple{Core.LLVMPtr{Float32,1}, Float32}),
                    (mod.throwing_kernel, Tuple{Core.LLVMPtr{Float32,1}, Float32})]
        air1, air2 = compile_twice(() -> first(Metal.code_execution(f, tt)))
        @test air1 == air2
    end
    if LLVM.version() >= v"17"
        job, _ = Metal.create_table_job(mod.reloc_kernel,
                                        Tuple{Core.LLVMPtr{Float32,1}, Symbol}; kernel=true)
        air1, air2 = compile_twice(() -> JuliaContext() do _
            first(GPUCompiler.compile(:asm, job))
        end)
        @test air1 == air2
    end
end

@testset "arguments of types that extend `sizeof`" begin
    mod = @eval module $(gensym())
        struct Pair
            a::Int64
            b::Int64
        end
        struct Outer
            pair::Pair
            c::Int64
        end
        Base.sizeof(::Type{Pair}) = 0
        Base.sizeof(::Type{Outer}) = 0
        kernel(ptr, x) = (unsafe_store!(ptr, x.pair.a + x.pair.b + x.c); return)
    end
    ir = sprint(io -> Metal.code_llvm(io, mod.kernel, (Core.LLVMPtr{Int64,1}, mod.Outer);
                                      dump_module=true, kernel=true))
    @test occursin("dereferenceable(24)", ir)
    @test occursin("!\"air.buffer_size\", i32 24", ir)
    @test occursin("!\"air.arg_type_size\", i32 24", ir)
    # offset, size and count of the field
    @test occursin("i32 0, i32 16, i32 0, !\"Pair\"", ir)
end

@testset "identity kernel arguments" begin
    # A boxed argument that gets past `check_invocation` has no fields, so it can only be used
    # by identity (`sym === :foo`, whose comparison target is itself a relocation). Metal cannot
    # pass a heap reference, so `add_parameter_address_spaces!` lowers the parameter to a buffer
    # holding the object's bare address word — which the host supplies — and the body turns that
    # word back into the pointer Julia's comparison expects.
    mod = @eval module $(gensym())
        function kernel(ptr, sym::Symbol)
            unsafe_store!(ptr, sym === :identity_arg_probe ? 1 : 2)
            return
        end
    end
    tt = (Core.LLVMPtr{Int,1}, Symbol)

    ir = sprint(io -> Metal.code_llvm(io, mod.kernel, tt; kernel=true))
    # the body loads the word and compares it against the (here: baked) target. On LLVM 20+
    # the comparison against the pointer constant folds down to the bare words (`icmp eq
    # i64`); older LLVM keeps the pointer-typed compare. Both mean the same thing.
    @test occursin("load i64", ir)
    @test occursin(r"icmp eq (i64|ptr|\{\}\*)", ir)
    # nothing is left in a Julia address space, which AIR has no equivalent for
    @test !occursin("addrspace(10)", ir)

    # A `Symbol` has no size of its own, so the AIR metadata must describe the address word.
    air = sprint(io -> Metal.code_native(io, mod.kernel, tt; kernel=true))
    sym_arg = only(filter(l -> occursin("!\"air.arg_name\", !\"sym\"", l), split(air, '\n')))
    @test occursin("!\"air.arg_type_name\", !\"Symbol\"", sym_arg)
    @test occursin("!\"air.arg_type_size\", i32 $(sizeof(UInt))", sym_arg)
    @test occursin("!\"air.arg_type_align_size\", i32 $(sizeof(UInt))", sym_arg)
    # read-only: unlike a data pointer, the slot is never written back through
    @test occursin("!\"air.read\"", sym_arg)
end

@testset "thread pointers loaded from device memory" begin
    # The AGX back-end truncates a thread (AS 0) pointer that is loaded from another address
    # space to 32 bits, breaking e.g. the identity of a `Symbol` stored in an array
    # (Metal.jl#1017). Such pointers are loaded as words instead.
    mod = @eval module $(gensym())
        function kernel(out, ptrs)
            unsafe_store!(out, unsafe_load(ptrs, 1) === unsafe_load(ptrs, 2) ? 1 : 2)
            return
        end
    end
    tt = (Core.LLVMPtr{Int,1}, Core.LLVMPtr{Ptr{Cvoid},1})

    air = sprint(io -> Metal.code_native(io, mod.kernel, tt; kernel=true))
    @test !occursin(r"load (ptr|i8\*), ", air)
    if VERSION >= v"1.12.0-DEV.225"     # older Julia passes `Ptr` as an integer
        @test count("inttoptr i64", air) == 2
    end
end

@testset "odd-width integers" begin
    # The AGX back-end cannot handle integers whose width is not a power of two: arithmetic
    # and underaligned loads crash it, and naturally-aligned stores overwrite the bytes after
    # the value (Metal.jl#1125). Such integers are promoted, and their accesses split into
    # power-of-two pieces.
    p(T) = opaque_ptrs ? "ptr addrspace(1)" : "$T addrspace(1)*"
    accesses = [("i24", 1), ("i24", 4), ("i12", 1), ("i56", 1), ("i72", 8)]
    ir = join(map(enumerate(accesses)) do (i, (T, align))
        """
        define void @f$i($(p(T)) %p, $(p(T)) %q) {
          %v = load $T, $(p(T)) %p, align $align
          store $T %v, $(p(T)) %q, align $align
          ret void
        }
        """
    end, "\n")

    # the expected (offset, width, alignment) of the pieces
    pieces = Dict(
        1 => [(0, 16, 1), (2, 8, 1)],
        2 => [(0, 16, 4), (2, 8, 2)],
        3 => [(0, 16, 1)],
        4 => [(0, 32, 1), (4, 16, 1), (6, 8, 1)],
        5 => [(0, 64, 8), (8, 8, 8)],
    )

    @dispose ctx=Context() begin
        mod = parse(LLVM.Module, ir)
        @test GPUCompiler.legalize_odd_width_integers!(mod)
        @test !GPUCompiler.legalize_odd_width_integers!(mod)
        @test LLVM.verify(mod) === nothing

        piece_offset(ptr) =
            ptr isa LLVM.BitCastInst ? piece_offset(ptr.operands[1]) :
            ptr isa LLVM.GetElementPtrInst ? convert(Int, ptr.operands[2]) : 0
        for (i, expected) in pieces
            insts = collect(only(mod.functions["f$i"].blocks).instructions)
            loads = filter(inst -> inst isa LLVM.LoadInst, insts)
            stores = filter(inst -> inst isa LLVM.StoreInst, insts)
            @test map(loads) do ld
                (piece_offset(ld.pointer_operand), LLVM.width(ld.value_type), ld.alignment)
            end == expected
            @test map(stores) do st
                (piece_offset(st.pointer_operand), LLVM.width(st.value_operand.value_type),
                 st.alignment)
            end == expected
            # a freeze keeps the AGX back-end from narrowing the shifts of an `i128` to the
            # pieces, and it cannot legalize them
            @test !any(inst -> LLVM.opcode(inst) == LLVM.API.LLVMFreeze, insts)
        end
    end

    # operations on odd-width values, including in a loop, with no odd-width value left
    ir = """
    define i64 @f(i64 %x, i64 %y, i64 %n) {
    entry:
      %a = trunc i64 %x to i56
      %b = trunc i64 %y to i56
      br label %loop
    loop:
      %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
      %acc = phi i56 [ %a, %entry ], [ %acc.next, %loop ]
      %sum = add i56 %acc, %b
      %shr = ashr i56 %sum, 3
      %div = udiv i56 %shr, 7
      %big = icmp slt i56 %div, %b
      %acc.next = select i1 %big, i56 %div, i56 %sum
      %i.next = add i64 %i, 1
      %done = icmp eq i64 %i.next, %n
      br i1 %done, label %exit, label %loop
    exit:
      %r = sext i56 %acc.next to i64
      ret i64 %r
    }

    define i32 @g($(p("i24")) %p) {
    entry:
      br label %exit
    dead:
      %v = load i24, $(p("i24")) %p, align 1
      br label %exit
    exit:
      %r = phi i24 [ 0, %entry ], [ %v, %dead ]
      %z = zext i24 %r to i32
      ret i32 %z
    }
    """
    @dispose ctx=Context() begin
        mod = parse(LLVM.Module, ir)
        @test GPUCompiler.legalize_odd_width_integers!(mod)
        @test LLVM.verify(mod) === nothing
        odd(v) = GPUCompiler.is_odd_width(v.value_type)
        @testset "$(LLVM.name(f))" for f in mod.functions
            @test !any(bb -> any(inst -> odd(inst) || any(odd, LLVM.operands(inst)),
                                 LLVM.instructions(bb)),
                       LLVM.blocks(f))
        end
    end

    # ... as part of the AIR lowering
    mod = @eval module $(gensym())
        const ir = $(opaque_ptrs ? """
            define void @entry(ptr addrspace(1) %p) #0 {
              %q = getelementptr i8, ptr addrspace(1) %p, i64 5
              %v = load i24, ptr addrspace(1) %q, align 1
              store i24 %v, ptr addrspace(1) %p, align 4
              ret void
            }
            attributes #0 = { alwaysinline }""" : """
            define void @entry(i8 addrspace(1)* %p) #0 {
              %q = getelementptr i8, i8 addrspace(1)* %p, i64 5
              %qq = bitcast i8 addrspace(1)* %q to i24 addrspace(1)*
              %v = load i24, i24 addrspace(1)* %qq, align 1
              %pp = bitcast i8 addrspace(1)* %p to i24 addrspace(1)*
              store i24 %v, i24 addrspace(1)* %pp, align 4
              ret void
            }
            attributes #0 = { alwaysinline }""")
        function kernel(p::Core.LLVMPtr{UInt8,1})
            Base.llvmcall((ir, "entry"), Nothing, Tuple{Core.LLVMPtr{UInt8,1}}, p)
            return
        end
    end
    air = sprint(io -> Metal.code_native(io, mod.kernel, Tuple{Core.LLVMPtr{UInt8,1}};
                                         kernel=true))
    @test !occursin("i24", air)
end

@testset "odd-width bit and byte reversal" begin
    # InstCombine turns `bitreverse(x << 1)` into a reversal of an `i63`, for which there is no
    # AIR function (use the intrinsic directly: LLVM doesn't do so on every Julia version)
    mod = @eval module $(gensym())
        rev63(x) = Base.llvmcall(("""
            declare i63 @llvm.bitreverse.i63(i63)
            define i64 @entry(i64 %x) #0 {
              %t = trunc i64 %x to i63
              %r = call i63 @llvm.bitreverse.i63(i63 %t)
              %z = zext i63 %r to i64
              ret i64 %z
            }
            attributes #0 = { alwaysinline }""", "entry"), UInt64, Tuple{UInt64}, x)
        nested(x) = bitreverse(bitreverse(x) << 9)
        bswap48(x) = ((x & 0xff) << 40) | ((x & 0xff00) << 24) | ((x & 0xff0000) << 8) |
                     ((x >> 8) & 0xff0000) | ((x >> 24) & 0xff00) | ((x >> 40) & 0xff)
    end
    @test @filecheck begin
        @check_label "define {{.*}} @{{(julia|j)_rev63_[0-9]+}}"
        @check_not "reverse_bits.i63"
        @check "[[REV:%.+]] = call i64 @air.reverse_bits.i64"
        @check "lshr i64 [[REV]], 1"
        Metal.code_native(mod.rev63, Tuple{UInt64})
    end

    # the InstCombine that cleans up the AIR lowering can also form such calls
    @test @filecheck begin
        @check_label "define {{.*}} @{{(julia|j)_nested_[0-9]+}}"
        @check_not "i55"
        Metal.code_native(mod.nested, Tuple{UInt64})
    end

    # it does the same with a hand-written byte swap
    @test @filecheck begin
        @check_label "define {{.*}} @{{(julia|j)_bswap48_[0-9]+}}"
        @check_not "i48"
        @check "call i64 @llvm.bswap.i64"
        Metal.code_native(mod.bswap48, Tuple{UInt64})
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
    end

    for f in (mod.sum1, mod.sum3)
        @test @filecheck begin
            @check_label "define i64"
            @check_not "{{i(6[5-9]|[7-9][0-9]|1[0-2][0-9])[^0-9]}}"
            @check "air.mul_hi.u.i64"
            @check_not "{{i(6[5-9]|[7-9][0-9]|1[0-2][0-9])[^0-9]}}"
            @check "ret i64"
            Metal.code_native(f, Tuple{Int})
        end
    end
end

@testset "boxed constant classification" begin
    JuliaContext() do ctx
        mod = LLVM.Module("boxed-constant-classification")
        T = LLVM.StructType([LLVM.Int64Type(), LLVM.Int64Type()])

        function private_constant(name)
            gv = GlobalVariable(mod, T, name)
            gv.initializer = ConstantStruct(LLVM.Constant[ConstantInt(0), ConstantInt(0)])
            gv.linkage = LLVM.Linkage.Private
            gv.constant = true
            gv.unnamed_addr = LLVM.UnnamedAddr.Global
            return gv
        end

        @test GPUCompiler.is_boxed_constant(private_constant("value_box"))
        @test !GPUCompiler.is_boxed_constant(private_constant("ordinary_constant"))
    end
end

@testset "smalltag boxed union constant demotion" begin
    # A non-relocatable, smalltag-header isbits-`Union` constant is materialized as a private
    # constant box. When its payload address escapes the `{ptr, i8}` union return, the box must
    # be demoted to a stack `alloca` (`demote_boxed_constants!`), or `add_global_address_spaces!`
    # sinks it into addrspace(2), whose payload the kernel then misreads at run time (AIR has
    # no generic address space, so the addrspacecast to AS 0 folded into the returned aggregate
    # makes the load read thread memory). This is independent of relocations — the kernel
    # carries none — and regresses easily since neither the native tests (a different target) nor
    # the other metal tests exercise this exact demotion path.
    mod = @eval module $(gensym())
        @noinline produce(cond::Bool, a::Int32) = cond ? a : Int64(7)
        function kernel(ptr::Core.LLVMPtr{Int64,1}, cond::Bool, a::Int32)
            x = produce(cond, a)
            Base.unsafe_store!(ptr, x isa Int64 ? x : Int64(x))
            return
        end
    end
    # (demotion runs with the library that optimizes the kernel; before 1.11, Julia embeds
    # the box's address instead)
    if GPUCompiler.supports_relocatable_ir() && LLVM.version(gpu_library()) >= v"17"
        # the box must be demoted, leaving a stack alloca rather than an addrspace(2) constant
        air = sprint() do io
            Metal.code_native(io, mod.kernel, (Core.LLVMPtr{Int64,1}, Bool, Int32); kernel=true)
        end
        @test occursin("alloca", air)
        @test !occursin("addrspace(2) constant", air)

        # in the kernel's frame: a copy in `produce` would be returned as a dangling pointer
        ir = sprint() do io
            Metal.code_llvm(io, mod.kernel, (Core.LLVMPtr{Int64,1}, Bool, Int32);
                            dump_module=true, kernel=true)
        end
        @test !occursin(r"define .*@julia_produce", ir)
    elseif GPUCompiler.supports_relocatable_ir()
        # demotion needs LLVM.jl's `convert_users_to_instructions!` (LLVM 17+); the kernel
        # must be rejected rather than silently miscompiled
        @test_throws "require Julia 1.12" begin
            sprint() do io
                Metal.code_native(io, mod.kernel, (Core.LLVMPtr{Int64,1}, Bool, Int32);
                                  kernel=true)
            end
        end
    end
    # on 1.10 codegen embeds the box as a raw host address instead of a module global,
    # so there is nothing to demote (or to reject)
end

# Tuples with a dynamic index are lowered to an addrspace(2) constant plus a
# GEP+load. Without InferAddressSpaces propagating AS 2 through the cast to
# the generic AS introduced during `add_global_address_spaces!`, the load
# would end up in AS 0 and Metal's back-end miscompiles it into zeroes.
@testset "dynamic constant global access" begin
    mod = @eval module $(gensym())
        function kernel(ptr, i)
            t = (1.0f0, 2.0f0, 3.0f0, 4.0f0)
            @inbounds unsafe_store!(ptr, t[i])
            return
        end
    end

    @test @filecheck begin
        @check "@{{.+}} ={{.*}} addrspace(2) constant [4 x float]"
        @check_label "define void @_Z6kernel7LLVMPtrI7Float32Li1EE5Int64"
        # the load must happen in addrspace(2); Metal miscompiles loads of
        # the constant if they occur via an addrspacecast to the generic AS
        @check cond=gpu_opaque_ptrs "load float, ptr addrspace(2)"
        @check cond=gpu_typed_ptrs "load float, float addrspace(2)*"
        Metal.code_llvm(mod.kernel, Tuple{Core.LLVMPtr{Float32,1}, Int};
                        dump_module=true, kernel=true)
    end
end

@testset "generic null select rewrite" begin
    JuliaContext() do ctx
        mod = LLVM.Module("test")
        T_i1 = LLVM.Int1Type()
        T_void = LLVM.VoidType()
        T_p0 = supports_typed_pointers() ? LLVM.PointerType(LLVM.Int8Type(), 0) :
                                           LLVM.PointerType(0)
        T_p1 = supports_typed_pointers() ? LLVM.PointerType(LLVM.Int8Type(), 1) :
                                           LLVM.PointerType(1)
        f = LLVM.Function(mod, "f", LLVM.FunctionType(T_void, [T_p1]))
        @dispose builder=IRBuilder() begin
            entry = BasicBlock(f, "entry")
            position!(builder, LLVM.at_end(entry))
            p0 = addrspacecast!(builder, f.parameters[1], T_p0)
            sel = select!(builder, ConstantInt(T_i1, 1), p0, null(T_p0))
            cmp = icmp!(builder, LLVM.IntPredicate.EQ, sel, null(T_p0))
            ok = BasicBlock(f, "ok")
            fail = BasicBlock(f, "fail")
            br!(builder, cmp, fail, ok)
            position!(builder, LLVM.at_end(ok))
            ret!(builder)
            position!(builder, LLVM.at_end(fail))
            ret!(builder)
        end

        @test GPUCompiler.rewrite_generic_null_selects!(mod)
        ir = string(mod)
        @test occursin(r"icmp eq .*addrspace\(1\).*null", ir)
        @test !occursin(r"icmp eq ptr %.* null", ir)
    end
end

end

@testset "argument address-space narrowing" begin
    # pointer type in address space `as`, typed- and opaque-pointer compatible
    asptr(as) = supports_typed_pointers() ? LLVM.PointerType(LLVM.Int8Type(), as) :
                                            LLVM.PointerType(as)

    ptr_args_lowered_to_int = VERSION < v"1.12.0-DEV.225"

    # build a module with an internal `callee` that loads through a generic (AS 0) pointer
    # parameter, reached from one `caller` per entry in `caller_src_as`, each passing a
    # constant global in that address space cast to generic.
    function narrowing_module(caller_src_as::Vector{Int};
                              callee_linkage=LLVM.Linkage.Internal,
                              recursive=false, address_taken=false)
        mod = LLVM.Module("test")
        i8 = LLVM.Int8Type()
        callee_ft = LLVM.FunctionType(i8, LLVM.LLVMType[asptr(0)])
        callee = LLVM.Function(mod, "callee", callee_ft)
        callee.linkage = callee_linkage
        @dispose builder=IRBuilder() begin
            position!(builder, LLVM.at_end(BasicBlock(callee, "entry")))
            v = load!(builder, i8, callee.parameters[1])
            if recursive
                # a (would-be infinite) self-call passing a constant global, only to
                # exercise the recursion path; not meant to run.
                g = GlobalVariable(mod, i8, "gself", caller_src_as[1])
                g.initializer = ConstantInt(i8, 7); g.constant = true
                call!(builder, callee_ft, callee, [const_addrspacecast(g, asptr(0))])
            end
            ret!(builder, v)
        end
        for (n, as) in enumerate(caller_src_as)
            g = GlobalVariable(mod, i8, "g$n", as)
            g.initializer = ConstantInt(i8, n); g.constant = true
            caller = LLVM.Function(mod, "caller$n", LLVM.FunctionType(i8, LLVM.LLVMType[]))
            caller.linkage = LLVM.Linkage.Internal
            @dispose builder=IRBuilder() begin
                position!(builder, LLVM.at_end(BasicBlock(caller, "entry")))
                ret!(builder, call!(builder, callee_ft, callee,
                                    [const_addrspacecast(g, asptr(0))]))
            end
        end
        if address_taken
            # a non-call use of the callee: stash its address in a global
            GlobalVariable(mod, callee.value_type, "fp").initializer = callee
        end
        return mod
    end

    callee_param_as(mod) = mod.functions["callee"].function_type.parameters[1].addrspace
    function calls_to(mod, fname)
        f = mod.functions[fname]
        [inst for g in mod.functions for bb in g.blocks for inst in bb.instructions
              if inst isa LLVM.CallInst && inst.called_operand == f]
    end

    # all callers agree -> the parameter is narrowed; attributes survive; IR stays valid
    Context() do ctx
        mod = narrowing_module([2, 2])
        callee = mod.functions["callee"]
        push!(callee.parameter_attributes[1], EnumAttribute(:nonnull))
        push!(callee.function_attributes, EnumAttribute(:nounwind))

        @test GPUCompiler.propagate_argument_address_spaces!(mod)
        @test callee_param_as(mod) == 2
        @test all(c -> c.arguments[1].value_type.addrspace == 2, calls_to(mod, "callee"))

        callee = mod.functions["callee"]
        @test haskey(callee.parameter_attributes[1], :nonnull)
        @test haskey(callee.function_attributes, :nounwind)
        @test (verify(mod); true)
    end

    # callers disagree on the source address space -> left alone
    Context() do ctx
        mod = narrowing_module([2, 1])
        @test !GPUCompiler.propagate_argument_address_spaces!(mod)
        @test callee_param_as(mod) == 0
    end

    # the callee's address is taken (a non-call use) -> left alone
    Context() do ctx
        mod = narrowing_module([2]; address_taken=true)
        @test !GPUCompiler.propagate_argument_address_spaces!(mod)
        @test callee_param_as(mod) == 0
    end

    # externally-visible callee -> left alone (its signature may be observed elsewhere)
    Context() do ctx
        mod = narrowing_module([2]; callee_linkage=LLVM.Linkage.External)
        @test !GPUCompiler.propagate_argument_address_spaces!(mod)
        @test callee_param_as(mod) == 0
    end

    # a self-recursive callee is narrowed and the self-call rewritten to stay well-typed:
    # every call to it (recursive included) must now pass the constant-space pointer
    Context() do ctx
        mod = narrowing_module([2]; recursive=true)
        @test GPUCompiler.propagate_argument_address_spaces!(mod)
        @test callee_param_as(mod) == 2
        @test length(calls_to(mod, "callee")) == 2
        @test all(c -> c.arguments[1].value_type.addrspace == 2, calls_to(mod, "callee"))
        @test (verify(mod); true)
    end

    # the source need not be a global: a device pointer (AS 1) threaded through a helper
    # as a generic pointer is narrowed to AS 1 just the same
    Context() do ctx
        mod = LLVM.Module("test")
        i8 = LLVM.Int8Type()
        callee_ft = LLVM.FunctionType(i8, LLVM.LLVMType[asptr(0)])
        callee = LLVM.Function(mod, "callee", callee_ft)
        callee.linkage = LLVM.Linkage.Internal
        @dispose builder=IRBuilder() begin
            position!(builder, LLVM.at_end(BasicBlock(callee, "entry")))
            ret!(builder, load!(builder, i8, callee.parameters[1]))
        end
        caller = LLVM.Function(mod, "caller", LLVM.FunctionType(i8, LLVM.LLVMType[asptr(1)]))
        caller.linkage = LLVM.Linkage.Internal
        @dispose builder=IRBuilder() begin
            position!(builder, LLVM.at_end(BasicBlock(caller, "entry")))
            gen = addrspacecast!(builder, caller.parameters[1], asptr(0))
            ret!(builder, call!(builder, callee_ft, callee, [gen]))
        end

        @test GPUCompiler.propagate_argument_address_spaces!(mod)
        @test callee_param_as(mod) == 1
        @test (verify(mod); true)
    end

    # typed-pointer shim form: a `Ptr` argument crosses the boundary as an integer, so the
    # callee takes an integer it `inttoptr`s and the callers pass `ptrtoint(addrspacecast(
    # <global> -> generic))`. the integer parameter is narrowed to a constant-space pointer just
    # the same, and the call sites pass the bare global. (regression: the pass used to skip
    # integer parameters, leaving a `ptrtoint(addrspacecast(...))` constant that the LLVM-16
    # Metal bitcode downgrade miscompiles -- device exceptions crashed on Julia 1.11.) the shim
    # applies whenever Julia lowers a `Ptr` to an integer (< 1.12.0-DEV.225), independent of
    # LLVM's typed/opaque pointers; once `Ptr` is a pointer the integer parameter is left alone.
    Context() do ctx
        i8 = LLVM.Int8Type()
        i64 = LLVM.Int64Type()
        mod = LLVM.Module("test")
        callee_ft = LLVM.FunctionType(i8, LLVM.LLVMType[i64])
        callee = LLVM.Function(mod, "callee", callee_ft)
        callee.linkage = LLVM.Linkage.Internal
        @dispose builder=IRBuilder() begin
            position!(builder, LLVM.at_end(BasicBlock(callee, "entry")))
            p = inttoptr!(builder, callee.parameters[1], asptr(0))
            ret!(builder, load!(builder, i8, p))
        end
        for n in 1:2
            g = GlobalVariable(mod, i8, "g$n", 2)
            g.initializer = ConstantInt(i8, n); g.constant = true
            caller = LLVM.Function(mod, "caller$n", LLVM.FunctionType(i8, LLVM.LLVMType[]))
            caller.linkage = LLVM.Linkage.Internal
            @dispose builder=IRBuilder() begin
                position!(builder, LLVM.at_end(BasicBlock(caller, "entry")))
                arg = const_ptrtoint(const_addrspacecast(g, asptr(0)), i64)
                ret!(builder, call!(builder, callee_ft, callee, [arg]))
            end
        end

        if ptr_args_lowered_to_int
            @test GPUCompiler.propagate_argument_address_spaces!(mod)
            param = mod.functions["callee"].function_type.parameters[1]
            @test param isa LLVM.PointerType && param.addrspace == 2
            @test all(c -> c.arguments[1].value_type isa LLVM.PointerType &&
                           c.arguments[1].value_type.addrspace == 2, calls_to(mod, "callee"))
        else
            @test !GPUCompiler.propagate_argument_address_spaces!(mod)
            @test mod.functions["callee"].function_type.parameters[1] == i64
        end
        @test (verify(mod); true)
    end

    # typed-pointer shim with an integer-ABI attribute on the boundary: Julia tags the
    # `ptrtoint` image with `zeroext`, which is invalid once the parameter/argument is
    # retargeted to a pointer. the pass must drop it on the parameter *and* the call site, or
    # the module fails verification. (regression: the parameter side was cleaned but the call
    # site kept its `zeroext`, leaving `i8 addrspace(2)* zeroext` and crashing LLVM
    # verification of throwing kernels on Julia 1.10/1.11 -- JuliaGPU/Metal.jl device exceptions.)
    Context() do ctx
        i8 = LLVM.Int8Type()
        i64 = LLVM.Int64Type()
        mod = LLVM.Module("test")
        callee_ft = LLVM.FunctionType(i8, LLVM.LLVMType[i64])
        callee = LLVM.Function(mod, "callee", callee_ft)
        callee.linkage = LLVM.Linkage.Internal
        push!(callee.parameter_attributes[1], EnumAttribute(:zeroext))
        @dispose builder=IRBuilder() begin
            position!(builder, LLVM.at_end(BasicBlock(callee, "entry")))
            p = inttoptr!(builder, callee.parameters[1], asptr(0))
            ret!(builder, load!(builder, i8, p))
        end
        g = GlobalVariable(mod, i8, "g", 2)
        g.initializer = ConstantInt(i8, 1); g.constant = true
        caller = LLVM.Function(mod, "caller", LLVM.FunctionType(i8, LLVM.LLVMType[]))
        caller.linkage = LLVM.Linkage.Internal
        @dispose builder=IRBuilder() begin
            position!(builder, LLVM.at_end(BasicBlock(caller, "entry")))
            arg = const_ptrtoint(const_addrspacecast(g, asptr(0)), i64)
            cs = call!(builder, callee_ft, callee, [arg])
            push!(cs.argument_attributes[1], EnumAttribute(:zeroext))
            ret!(builder, cs)
        end
        @test (verify(mod); true)  # `zeroext` on the i64 boundary is valid pre-narrowing

        if ptr_args_lowered_to_int
            @test GPUCompiler.propagate_argument_address_spaces!(mod)
            # the retargeted pointer must not keep the integer's `zeroext`, on either side
            callee = mod.functions["callee"]
            @test !haskey(callee.parameter_attributes[1], :zeroext)
            @test all(c -> !haskey(c.argument_attributes[1], :zeroext), calls_to(mod, "callee"))
        else
            @test !GPUCompiler.propagate_argument_address_spaces!(mod)
        end
        @test (verify(mod); true)
    end

    # an integer parameter used as more than a pointer image (here also in arithmetic) is
    # left alone: narrowing it would lose the integer's other uses (and under opaque pointers
    # the typed-pointer shim is off, so it is left alone regardless)
    Context() do ctx
        i8 = LLVM.Int8Type()
        i64 = LLVM.Int64Type()
        mod = LLVM.Module("test")
        callee_ft = LLVM.FunctionType(i8, LLVM.LLVMType[i64])
        callee = LLVM.Function(mod, "callee", callee_ft)
        callee.linkage = LLVM.Linkage.Internal
        @dispose builder=IRBuilder() begin
            position!(builder, LLVM.at_end(BasicBlock(callee, "entry")))
            p = inttoptr!(builder, callee.parameters[1], asptr(0))
            v = load!(builder, i8, p)
            # a second, non-`inttoptr` use of the integer parameter
            extra = trunc!(builder, add!(builder, callee.parameters[1], callee.parameters[1]), i8)
            ret!(builder, add!(builder, v, extra))
        end
        g = GlobalVariable(mod, i8, "g", 2)
        g.initializer = ConstantInt(i8, 1); g.constant = true
        caller = LLVM.Function(mod, "caller", LLVM.FunctionType(i8, LLVM.LLVMType[]))
        caller.linkage = LLVM.Linkage.Internal
        @dispose builder=IRBuilder() begin
            position!(builder, LLVM.at_end(BasicBlock(caller, "entry")))
            arg = const_ptrtoint(const_addrspacecast(g, asptr(0)), i64)
            ret!(builder, call!(builder, callee_ft, callee, [arg]))
        end

        @test !GPUCompiler.propagate_argument_address_spaces!(mod)
        @test mod.functions["callee"].function_type.parameters[1] == i64
    end

    # a two-level delegation chain (caller -> mid -> leaf) needs the fixpoint: one sweep
    # narrows `mid` (its caller passes a constant global), which only then exposes `leaf`,
    # since `mid` now forwards an addrspacecast-from-constant. iterate until both narrow.
    Context() do ctx
        mod = LLVM.Module("test")
        i8 = LLVM.Int8Type()
        ft = LLVM.FunctionType(i8, LLVM.LLVMType[asptr(0)])
        param_as(name) = mod.functions[name].function_type.parameters[1].addrspace

        # leaf: loads through its generic pointer parameter
        leaf = LLVM.Function(mod, "leaf", ft)
        leaf.linkage = LLVM.Linkage.Internal
        @dispose builder=IRBuilder() begin
            position!(builder, LLVM.at_end(BasicBlock(leaf, "entry")))
            ret!(builder, load!(builder, i8, leaf.parameters[1]))
        end

        # mid: forwards its generic pointer parameter to leaf
        mid = LLVM.Function(mod, "mid", ft)
        mid.linkage = LLVM.Linkage.Internal
        @dispose builder=IRBuilder() begin
            position!(builder, LLVM.at_end(BasicBlock(mid, "entry")))
            ret!(builder, call!(builder, ft, leaf, [mid.parameters[1]]))
        end

        # caller: passes a constant global (AS 2) cast to generic into mid
        g = GlobalVariable(mod, i8, "g", 2)
        g.initializer = ConstantInt(i8, 1); g.constant = true
        caller = LLVM.Function(mod, "caller", LLVM.FunctionType(i8, LLVM.LLVMType[]))
        caller.linkage = LLVM.Linkage.Internal
        @dispose builder=IRBuilder() begin
            position!(builder, LLVM.at_end(BasicBlock(caller, "entry")))
            ret!(builder, call!(builder, ft, mid, [const_addrspacecast(g, asptr(0))]))
        end

        # a single sweep reaches only `mid`; the fixpoint must then narrow `leaf` too
        @test GPUCompiler.propagate_argument_address_spaces_once!(mod)
        @test param_as("mid") == 2
        @test param_as("leaf") == 0

        @test GPUCompiler.propagate_argument_address_spaces!(mod)
        @test param_as("leaf") == 2
        @test (verify(mod); true)
    end

    # typed-pointer shim: the delegation chain in its integer form (caller -> mid -> leaf, all
    # taking a `Ptr` lowered to an integer). Phase 1 (`convert_intptr_args!`) de-integerizes
    # these back to generic pointers; `mid` only *forwards* its integer to `leaf`, so recognizing a
    # forwarded integer as a pointer image lets the fixpoint de-integerize `mid` first (its caller
    # passes the recognizable `ptrtoint(addrspacecast(<global> -> generic))`), which re-exposes that
    # shape at the call to `leaf` so the next sweep reaches it too. Phase 2 then narrows both to the
    # global's space, exactly as in the all-pointer case above. (regression: with only the leaf
    # form, `mid` never de-integerized and the deduced-name read stayed a generic-space load --
    # device exceptions crashed on Julia 1.11 even though it worked on 1.12, where `Ptr` is
    # already a pointer.)
    Context() do ctx
        i8 = LLVM.Int8Type()
        i64 = LLVM.Int64Type()
        mod = LLVM.Module("test")
        int_ft = LLVM.FunctionType(i8, LLVM.LLVMType[i64])
        param_ty(name) = mod.functions[name].function_type.parameters[1]

        # leaf: inttoptrs its integer parameter and loads through it
        leaf = LLVM.Function(mod, "leaf", int_ft)
        leaf.linkage = LLVM.Linkage.Internal
        @dispose builder=IRBuilder() begin
            position!(builder, LLVM.at_end(BasicBlock(leaf, "entry")))
            p = inttoptr!(builder, leaf.parameters[1], asptr(0))
            ret!(builder, load!(builder, i8, p))
        end

        # mid: forwards its integer parameter on to leaf (no inttoptr of its own)
        mid = LLVM.Function(mod, "mid", int_ft)
        mid.linkage = LLVM.Linkage.Internal
        @dispose builder=IRBuilder() begin
            position!(builder, LLVM.at_end(BasicBlock(mid, "entry")))
            ret!(builder, call!(builder, int_ft, leaf, [mid.parameters[1]]))
        end

        # caller: passes a constant global (AS 2) as ptrtoint(addrspacecast(... -> generic))
        g = GlobalVariable(mod, i8, "g", 2)
        g.initializer = ConstantInt(i8, 1); g.constant = true
        caller = LLVM.Function(mod, "caller", LLVM.FunctionType(i8, LLVM.LLVMType[]))
        caller.linkage = LLVM.Linkage.Internal
        @dispose builder=IRBuilder() begin
            position!(builder, LLVM.at_end(BasicBlock(caller, "entry")))
            arg = const_ptrtoint(const_addrspacecast(g, asptr(0)), i64)
            ret!(builder, call!(builder, int_ft, mid, [arg]))
        end

        if ptr_args_lowered_to_int
            # Phase 1: a single sweep de-integerizes only the forwarding `mid` (to a generic
            # pointer); the fixpoint is needed before `leaf` is exposed
            @test GPUCompiler.convert_intptr_args_once!(mod)
            @test param_ty("mid") isa LLVM.PointerType && param_ty("mid").addrspace == 0
            @test param_ty("leaf") == i64

            # the full pass de-integerizes the rest (Phase 1) and narrows everything to the
            # global's space (Phase 2)
            @test GPUCompiler.propagate_argument_address_spaces!(mod)
            @test param_ty("leaf") isa LLVM.PointerType && param_ty("leaf").addrspace == 2
            # callers end up passing the bare global, not a ptrtoint(addrspacecast(...))
            @test all(c -> c.arguments[1].value_type isa LLVM.PointerType &&
                           c.arguments[1].value_type.addrspace == 2, calls_to(mod, "mid"))
        else
            # shim off once `Ptr` is a pointer (>= 1.12.0-DEV.225): both stay integers, nothing narrows
            @test !GPUCompiler.propagate_argument_address_spaces!(mod)
            @test param_ty("mid") == i64 && param_ty("leaf") == i64
        end
        @test (verify(mod); true)
    end
end

@testset "vector min/max scalarization" begin
    # AIR has no vector floating-point min/max intrinsic, only scalar air.fmin/air.fmax. Julia's
    # NaN-propagating min/max lower to llvm.minimum/llvm.maximum (and llvm.minnum/llvm.maxnum),
    # which LLVM's vectorizers can widen to vector form. Lowering a vector intrinsic directly
    # would emit a nonexistent air.fmin.v4f32-style call (minnum/maxnum) or hit an unsupported-
    # type error (minimum/maximum), so we scalarize into element-wise scalar intrinsic calls.
    is_vec_minmax(i) = i isa LLVM.CallBase && i.value_type isa LLVM.VectorType &&
        i.called_operand isa LLVM.Function &&
        LLVM.isintrinsic(i.called_operand) &&
        LLVM.Intrinsic(i.called_operand) in
            LLVM.Intrinsic.(["llvm.minnum", "llvm.maxnum", "llvm.minimum", "llvm.maximum"])

    Context() do ctx
        ir = """
        declare <4 x float> @llvm.minimum.v4f32(<4 x float>, <4 x float>)
        declare <2 x float> @llvm.maxnum.v2f32(<2 x float>, <2 x float>)
        define <4 x float> @f(<4 x float> %a, <4 x float> %b, <2 x float> %c, <2 x float> %d) {
        entry:
          %mn = call <4 x float> @llvm.minimum.v4f32(<4 x float> %a, <4 x float> %b)
          %mx = call <2 x float> @llvm.maxnum.v2f32(<2 x float> %c, <2 x float> %d)
          %e0 = extractelement <2 x float> %mx, i32 0
          %r = insertelement <4 x float> %mn, float %e0, i32 0
          ret <4 x float> %r
        }
        """
        mod = parse(LLVM.Module, ir)
        f = mod.functions["f"]
        insts() = [i for bb in f.blocks for i in bb.instructions]

        # precondition: a vector minimum (width 4) and a vector maxnum (width 2)
        @test count(is_vec_minmax, insts()) == 2

        @test GPUCompiler.scalarize_vector_minmax!(f)

        # no vector min/max calls survive; each is replaced by per-lane scalar intrinsic calls
        @test count(is_vec_minmax, insts()) == 0
        scalar_calls = filter(insts()) do i
            i isa LLVM.CallBase && i.value_type == LLVM.FloatType() &&
                i.called_operand isa LLVM.Function &&
                LLVM.isintrinsic(i.called_operand)
        end
        @test length(scalar_calls) == 6   # 4 from the v4f32 + 2 from the v2f32
        @test Set(c.called_operand.name for c in scalar_calls) ==
            Set(["llvm.minimum.f32", "llvm.maxnum.f32"])
        @test (verify(mod); true)
    end

    # a scalar min/max is already lowerable and must be left untouched
    Context() do ctx
        ir = """
        declare float @llvm.minimum.f32(float, float)
        define float @g(float %a, float %b) {
          %r = call float @llvm.minimum.f32(float %a, float %b)
          ret float %r
        }
        """
        mod = parse(LLVM.Module, ir)
        @test !GPUCompiler.scalarize_vector_minmax!(mod.functions["g"])
        @test (verify(mod); true)
    end
end

@testset "math intrinsic lowering" begin
    # Front-ends emit plain LLVM math intrinsics; the back-end lowers them to AIR device
    # functions. Precise `air.<op>` by default; the relaxed, f32-only `air.fast_<op>` when the
    # call is `afn`-flagged (set per-op by @fastmath or module-wide by apply_fastmath!). This
    # lets Metal.jl drop its hand-written air.* overrides for these ops. `round` is included
    # via llvm.rint (Julia lowers round-to-even to it).
    function called_names(f)
        names = String[]
        for bb in f.blocks, i in bb.instructions
            i isa LLVM.CallBase || continue
            c = i.called_operand
            c isa LLVM.Function && push!(names, c.name)
        end
        names
    end

    Context() do ctx
        ir = """
        declare float @llvm.sqrt.f32(float)
        declare half  @llvm.sqrt.f16(half)
        declare float @llvm.floor.f32(float)
        declare float @llvm.ceil.f32(float)
        declare float @llvm.trunc.f32(float)
        declare float @llvm.rint.f32(float)
        declare float @llvm.fma.f32(float, float, float)
        declare half  @llvm.fma.f16(half, half, half)
        declare <4 x float> @llvm.sqrt.v4f32(<4 x float>)
        declare float @llvm.sin.f32(float)
        declare half  @llvm.sin.f16(half)
        declare float @llvm.cos.f32(float)
        declare half  @llvm.cos.f16(half)
        define void @f(float %x, half %h, <4 x float> %v) {
          %a = call float @llvm.sqrt.f32(float %x)
          %b = call afn float @llvm.sqrt.f32(float %x)
          %c = call afn half @llvm.sqrt.f16(half %h)
          %d = call float @llvm.floor.f32(float %x)
          %d2 = call afn float @llvm.floor.f32(float %x)
          %e = call float @llvm.ceil.f32(float %x)
          %g = call float @llvm.trunc.f32(float %x)
          %i = call float @llvm.rint.f32(float %x)
          %j = call float @llvm.fma.f32(float %x, float %x, float %x)
          %l = call half @llvm.fma.f16(half %h, half %h, half %h)
          %k = call <4 x float> @llvm.sqrt.v4f32(<4 x float> %v)
          %m = call float @llvm.sin.f32(float %x)
          %m2 = call afn float @llvm.sin.f32(float %x)
          %m3 = call half @llvm.sin.f16(half %h)
          %n = call float @llvm.cos.f32(float %x)
          %n2 = call afn float @llvm.cos.f32(float %x)
          %n3 = call afn half @llvm.cos.f16(half %h)
          ret void
        }
        """
        mod = parse(LLVM.Module, ir)
        f = mod.functions["f"]
        @test GPUCompiler.lower_math_intrinsics!(f)
        names = called_names(f)

        # precise by default; relaxed only for the f32 afn-flagged sqrt
        @test "air.sqrt.f32" in names
        @test "air.fast_sqrt.f32" in names
        # f16 has no fast variant, so afn still maps to the precise op
        @test "air.sqrt.f16" in names
        @test !("air.fast_sqrt.f16" in names)
        # rounding ops have fast f32 variants too (selected for the afn floor)
        @test "air.floor.f32" in names
        @test "air.fast_floor.f32" in names
        @test "air.ceil.f32" in names
        @test "air.trunc.f32" in names
        @test "air.rint.f32" in names      # Julia's round arrives as llvm.rint
        # fma has both f16 and f32 precise forms, and no fast variant
        @test "air.fma.f32" in names
        @test "air.fma.f16" in names
        @test !("air.fast_fma.f32" in names)
        # sin and cos (emitted by Enzyme's derivatives, not by Julia) follow the same rules
        @test "air.sin.f32" in names
        @test "air.fast_sin.f32" in names
        @test "air.sin.f16" in names
        @test "air.cos.f32" in names
        @test "air.fast_cos.f32" in names
        @test "air.cos.f16" in names
        @test !("air.fast_cos.f16" in names)
        # no scalar llvm.* math intrinsics survive; the vector one is left (no air.<op>.v4f32)
        @test !any(n -> startswith(n, "llvm.") && !endswith(n, "v4f32"), names)
        @test "llvm.sqrt.v4f32" in names
        @test (verify(mod); true)
    end

    # apply_fastmath! flags every FP op `afn` (target.fastmath path), so even calls written
    # without @fastmath lower to the relaxed variant.
    Context() do ctx
        ir = """
        declare float @llvm.sqrt.f32(float)
        define float @f(float %x) {
          %a = call float @llvm.sqrt.f32(float %x)
          ret float %a
        }
        """
        mod = parse(LLVM.Module, ir)
        GPUCompiler.apply_fastmath!(mod)
        f = mod.functions["f"]
        @test GPUCompiler.lower_math_intrinsics!(f)
        @test "air.fast_sqrt.f32" in called_names(f)
        @test (verify(mod); true)
    end

    # transcendentals, including those only newer LLVMs have
    ops = [("exp", 1), ("exp2", 1), ("log", 1), ("log10", 1), ("pow", 2)]
    LLVM.version() >= v"18" && push!(ops, ("exp10", 1))
    LLVM.version() >= v"19" && append!(ops, [("tan", 1), ("asin", 1), ("tanh", 1)])
    LLVM.version() >= v"20" && push!(ops, ("atan2", 2))
    Context() do ctx
        ir = IOBuffer()
        for (op, n) in ops, (t, s) in (("float", "f32"), ("half", "f16"))
            args = join(fill(t, n), ", ")
            vals = join(fill("$t %x", n), ", ")
            println(ir, "declare $t @llvm.$op.$s($args)")
            println(ir, "define void @$(op)_$s($t %x) {")
            println(ir, "  %a = call $t @llvm.$op.$s($vals)")
            println(ir, "  %b = call afn $t @llvm.$op.$s($vals)")
            println(ir, "  ret void\n}")
        end
        mod = parse(LLVM.Module, String(take!(ir)))
        for (op, _) in ops
            f = mod.functions["$(op)_f32"]
            @test GPUCompiler.lower_math_intrinsics!(f)
            @test called_names(f) == ["air.$op.f32", "air.fast_$op.f32"]
            f = mod.functions["$(op)_f16"]
            @test GPUCompiler.lower_math_intrinsics!(f)
            @test called_names(f) == ["air.$op.f16", "air.$op.f16"]
        end
        @test (verify(mod); true)
    end
end

@testset "rounding and sincos lowering" begin
    mod = @eval module $(gensym())
        f() = return
    end
    job, _ = Metal.create_job(mod.f, Tuple{})
    function called_names(f)
        [i.called_operand.name for bb in f.blocks for i in bb.instructions if i isa LLVM.CallBase]
    end

    # `air.round` loses the sign of negative results that round to zero, so it is restored
    # unless the call ignores the sign of zero
    Context() do ctx
        ir = """
        declare float @llvm.round.f32(float)
        declare half @llvm.round.f16(half)
        define float @f(float %x) {
          %a = call afn float @llvm.round.f32(float %x)
          ret float %a
        }
        define float @g(float %x) {
          %a = call nsz float @llvm.round.f32(float %x)
          ret float %a
        }
        define half @h(half %x) {
          %a = call half @llvm.round.f16(half %x)
          ret half %a
        }
        """
        mod = parse(LLVM.Module, ir)
        f, g, h = mod.functions["f"], mod.functions["g"], mod.functions["h"]
        foreach(f -> GPUCompiler.lower_llvm_intrinsics!(job, f), (f, g, h))
        @test called_names(f) == ["air.fast_round.f32"]
        @test any(i -> i isa LLVM.OrInst, (i for bb in f.blocks for i in bb.instructions))
        @test called_names(g) == ["air.round.f32"]
        @test !any(i -> i isa LLVM.OrInst, (i for bb in g.blocks for i in bb.instructions))
        @test called_names(h) == ["air.round.f16"]
        @test (verify(mod); true)
    end

    # `air.ldexp` takes an `i32` exponent; wider ones are clamped (LLVM 17+)
    LLVM.version() >= v"17" && Context() do ctx
        ir = """
        declare float @llvm.ldexp.f32.i32(float, i32)
        declare half @llvm.ldexp.f16.i64(half, i64)
        define float @f(float %x, i32 %n) {
          %a = call afn float @llvm.ldexp.f32.i32(float %x, i32 %n)
          ret float %a
        }
        define half @g(half %x, i64 %n) {
          %a = call half @llvm.ldexp.f16.i64(half %x, i64 %n)
          ret half %a
        }
        """
        mod = parse(LLVM.Module, ir)
        f, g = mod.functions["f"], mod.functions["g"]
        foreach(f -> GPUCompiler.lower_llvm_intrinsics!(job, f), (f, g))
        @test called_names(f) == ["air.fast_ldexp.f32"]
        @test called_names(g) == ["air.ldexp.f16"]
        insts = [i for bb in g.blocks for i in bb.instructions]
        @test count(i -> i isa LLVM.SelectInst, insts) == 2     # clamped to the i32 range
        @test any(i -> i isa LLVM.TruncInst, insts)
        @test (verify(mod); true)
    end

    # `air.sincos` returns the cosine through a pointer (LLVM 20+)
    LLVM.version() >= v"20" && Context() do ctx
        ir = """
        declare { float, float } @llvm.sincos.f32(float)
        define float @f(float %x) {
          %a = call afn { float, float } @llvm.sincos.f32(float %x)
          %s = extractvalue { float, float } %a, 0
          %c = extractvalue { float, float } %a, 1
          %r = fadd float %s, %c
          ret float %r
        }
        """
        mod = parse(LLVM.Module, ir)
        f = mod.functions["f"]
        GPUCompiler.lower_llvm_intrinsics!(job, f)
        @test called_names(f) == ["air.fast_sincos.f32"]
        @test (verify(mod); true)
    end
end

@testset "no C library" begin
    # LLVM would rewrite these into calls to `ldexpf`, `exp10f` and `tanf`, which the AIR
    # triple's (Darwin) target library info claims to exist
    mod = @eval module $(gensym())
        pow2(i) = ccall("llvm.pow.f32", llvmcall, Float32, (Float32, Float32), 2f0, Float32(i))
        pow10(x) = ccall("llvm.pow.f32", llvmcall, Float32, (Float32, Float32), 10f0, x)
        tan(x) = @fastmath ccall("llvm.sin.f32", llvmcall, Float32, (Float32,), x) /
                           ccall("llvm.cos.f32", llvmcall, Float32, (Float32,), x)
    end
    for (f, T) in ((mod.pow2, Int32), (mod.pow10, Float32), (mod.tan, Float32))
        ir = sprint(io -> Metal.code_llvm(io, f, Tuple{T}; dump_module=true))
        @test occursin("\"no-builtins\"", ir)
        @test !occursin(r"@_*(ldexpf|exp10f|tanf)\b", ir)
    end
end

@testset "integer power lowering" begin
    # AIR has no integer power, so `llvm.powi` (as emitted for `@fastmath x^n`) is expanded
    # into multiplies: unrolled for a constant exponent, and a loop over its bits otherwise.
    mod = @eval module $(gensym())
        pow_const(x) = @fastmath x^-5
        pow_var(x, n) = @fastmath x^n
        pow_vec(x, n) = ccall("llvm.powi.v2f32.i64", llvmcall, NTuple{2, VecElement{Float32}},
                              (NTuple{2, VecElement{Float32}}, Int64), x, n)
    end

    # x^-5 = 1 / (x * (x^2)^2)
    @test @filecheck begin
        @check_label "define float @{{(julia|j)_pow_const_[0-9]+}}"
        @check_not "@llvm.powi"
        @check_count 3 "fmul float"
        @check "fdiv float 1.000000e+00"
        @check_not "fmul"
        @check "ret float"
        Metal.code_native(mod.pow_const, Tuple{Float32})
    end

    @test @filecheck begin
        @check_label "define float @{{(julia|j)_pow_var_[0-9]+}}"
        @check_not "@llvm.powi"
        @check "phi float"
        @check "fmul float"
        @check "fdiv float 1.000000e+00"
        @check_not "@{{(llvm|air)\\.[a-z_]*pow}}"
        Metal.code_native(mod.pow_var, Tuple{Float32, Int32})
    end

    @test @filecheck begin
        @check_label "define <2 x float> @{{(julia|j)_pow_vec_[0-9]+}}"
        @check_not "@llvm.powi"
        @check "phi <2 x float>"
        @check "fmul <2 x float>"
        @check "fdiv <2 x float>"
        @check_not "@{{(llvm|air)\\.[a-z_]*pow}}"
        Metal.code_native(mod.pow_vec, Tuple{NTuple{2, VecElement{Float32}}, Int64})
    end
end

@testset "multiplication with overflow lowering" begin
    # Apple's back-end can't select 64-bit `llvm.{s,u}mul.with.overflow` (Metal.jl#570), so
    # those check the high half of the product from `air.mul_hi` instead
    mod = @eval module $(gensym())
        mulo(x, y) = Base.Checked.mul_with_overflow(x, y)
        const V = NTuple{2, VecElement{Int64}}
        mulo_vec(x::V, y::V) = Base.llvmcall(("""
            declare {<2 x i64>, <2 x i1>} @llvm.smul.with.overflow.v2i64(<2 x i64>, <2 x i64>)
            define <2 x i64> @entry(<2 x i64> %x, <2 x i64> %y) {
              %r = call {<2 x i64>, <2 x i1>} @llvm.smul.with.overflow.v2i64(<2 x i64> %x, <2 x i64> %y)
              %v = extractvalue {<2 x i64>, <2 x i1>} %r, 0
              %o = extractvalue {<2 x i64>, <2 x i1>} %r, 1
              %z = select <2 x i1> %o, <2 x i64> zeroinitializer, <2 x i64> %v
              ret <2 x i64> %z
            }""", "entry"), V, Tuple{V, V}, x, y)
    end

    @test @filecheck begin
        @check_label "define {{.*}} @{{(julia|j)_mulo_[0-9]+}}"
        @check_not "mul.with.overflow"
        @check "mul i64"
        @check "@air.mul_hi.s.i64"
        @check "ashr i64 {{.*}}, 63"
        Metal.code_native(mod.mulo, Tuple{Int64, Int64})
    end

    @test @filecheck begin
        @check_label "define {{.*}} @{{(julia|j)_mulo_[0-9]+}}"
        @check_not "mul.with.overflow"
        @check "mul i64"
        @check "@air.mul_hi.u.i64"
        @check_not "ashr"
        Metal.code_native(mod.mulo, Tuple{UInt64, UInt64})
    end

    @test @filecheck begin
        @check_label "define {{.*}} @{{(julia|j)_mulo_vec_[0-9]+}}"
        @check_not "mul.with.overflow"
        @check "@air.mul_hi.s.v2i64"
        Metal.code_native(mod.mulo_vec, Tuple{mod.V, mod.V})
    end

    # the expansion must survive the cleanup after lowering, whose InstCombine recognizes a
    # division-based overflow check of a plain `mul` and would turn it back into the intrinsic.
    # an `undef` operand is frozen, so that both halves of the product see the same value.
    Context() do ctx
        ir = parse(LLVM.Module, """
            declare {i64, i1} @llvm.umul.with.overflow.i64(i64, i64)
            declare {i64, i1} @llvm.smul.with.overflow.i64(i64, i64)
            define i1 @div_check(i64 %x, i64 %y) {
              %r = call {i64, i1} @llvm.umul.with.overflow.i64(i64 %x, i64 %y)
              %lo = extractvalue {i64, i1} %r, 0
              %o = extractvalue {i64, i1} %r, 1
              %q = udiv i64 %lo, %x
              %c = icmp ne i64 %q, %y
              %res = or i1 %c, %o
              ret i1 %res
            }
            define i1 @undef_operand() {
              %r = call {i64, i1} @llvm.smul.with.overflow.i64(i64 undef, i64 1)
              %o = extractvalue {i64, i1} %r, 1
              ret i1 %o
            }""")
        job, _ = Metal.create_job(identity, Tuple{Nothing})
        GPUCompiler.lower_air!(job, ir)
        @test (verify(ir); true)
        @test @filecheck begin
            @check_not "mul.with.overflow"
            @check_label "define i1 @div_check"
            @check "@air.mul_hi.u.i64"
            @check_label "define i1 @undef_operand"
            @check "freeze i64 undef"
            string(ir)
        end
    end

    # narrower multiplications are supported by the back-end
    @test @filecheck begin
        @check_label "define {{.*}} @{{(julia|j)_mulo_[0-9]+}}"
        @check "@llvm.smul.with.overflow.i32"
        @check_not "@air.mul_hi"
        Metal.code_native(mod.mulo, Tuple{Int32, Int32})
    end
end

@testset "signed addition and subtraction with overflow lowering" begin
    # Apple's macOS 26 back-end computes the overflow flag of `llvm.s{add,sub}.with.overflow`
    # wrongly, so those check the signs of the operands and the result instead
    mod = @eval module $(gensym())
        addo(x, y) = Base.Checked.add_with_overflow(x, y)
        subo(x, y) = Base.Checked.sub_with_overflow(x, y)
        const V = NTuple{2, VecElement{Int32}}
        addo_vec(x::V, y::V) = Base.llvmcall(("""
            declare {<2 x i32>, <2 x i1>} @llvm.sadd.with.overflow.v2i32(<2 x i32>, <2 x i32>)
            define <2 x i32> @entry(<2 x i32> %x, <2 x i32> %y) {
              %r = call {<2 x i32>, <2 x i1>} @llvm.sadd.with.overflow.v2i32(<2 x i32> %x, <2 x i32> %y)
              %v = extractvalue {<2 x i32>, <2 x i1>} %r, 0
              %o = extractvalue {<2 x i32>, <2 x i1>} %r, 1
              %z = select <2 x i1> %o, <2 x i32> zeroinitializer, <2 x i32> %v
              ret <2 x i32> %z
            }""", "entry"), V, Tuple{V, V}, x, y)
    end

    for (f, op) in ((mod.addo, "add"), (mod.subo, "sub")), T in (Int16, Int64)
        @test @filecheck begin
            @check_label "define {{.*}} @{{(julia|j)_$(op)o_[0-9]+}}"
            @check_not "with.overflow"
            @check "$op i$(8*sizeof(T))"
            @check "xor i$(8*sizeof(T))"
            Metal.code_native(f, Tuple{T, T})
        end
    end

    @test @filecheck begin
        @check_label "define {{.*}} @{{(julia|j)_addo_vec_[0-9]+}}"
        @check_not "with.overflow"
        @check "add <2 x i32>"
        Metal.code_native(mod.addo_vec, Tuple{mod.V, mod.V})
    end

    # the back-end gets unsigned overflow checks right
    @test @filecheck begin
        @check_label "define {{.*}} @{{(julia|j)_addo_[0-9]+}}"
        @check "@llvm.uadd.with.overflow.i64"
        Metal.code_native(mod.addo, Tuple{UInt64, UInt64})
    end

    # the expanded overflow flags fold to Julia's, for the edge cases the back-end gets wrong
    edge = Int16[0, 1, -1, typemax(Int16), typemin(Int16)]
    for (op, ref) in (("sadd", Base.Checked.add_with_overflow),
                      ("ssub", Base.Checked.sub_with_overflow)), x in edge, y in edge
        Context() do ctx
            ir = parse(LLVM.Module, """
                declare {i16, i1} @llvm.$op.with.overflow.i16(i16, i16)
                define i1 @f() {
                  %r = call {i16, i1} @llvm.$op.with.overflow.i16(i16 $x, i16 $y)
                  %o = extractvalue {i16, i1} %r, 1
                  ret i1 %o
                }""")
            f = ir.functions["f"]
            GPUCompiler.expand_signed_add_sub_with_overflow!(f)
            @dispose pb=PassBuilder() begin
                add!(pb, FunctionPassManager()) do fpm
                    add!(fpm, InstSimplifyPass())
                end
                run!(pb, ir)
            end
            ret = only(f.blocks).terminator
            @test !iszero(convert(Int, ret.operands[1])) == ref(x, y)[2]
        end
    end
end

if LLVM.version() >= v"19"
@testset "three-way comparison lowering" begin
    # AIR has no `llvm.{s,u}cmp`, which InstCombine forms from Julia's integer `cmp`
    mod = @eval module $(gensym())
        three_way(x, y) = cmp(x, y)
    end

    @test @filecheck begin
        @check_label "define {{.*}} @{{(julia|j)_three_way_[0-9]+}}"
        @check_not "@llvm.scmp"
        @check "icmp sgt i32"
        @check "icmp slt i32"
        @check "sub i64"
        Metal.code_native(mod.three_way, Tuple{Int32, Int32})
    end

    @test @filecheck begin
        @check_label "define {{.*}} @{{(julia|j)_three_way_[0-9]+}}"
        @check_not "@llvm.ucmp"
        @check "icmp ugt i64"
        @check "icmp ult i64"
        Metal.code_native(mod.three_way, Tuple{UInt64, UInt64})
    end

    # the expansion must survive the cleanup after lowering, whose InstCombine would turn it
    # back into the intrinsic. an `undef` operand is frozen, so that both comparisons see the
    # same value.
    Context() do ctx
        ir = parse(LLVM.Module, """
            declare i64 @llvm.scmp.i64.i32(i32, i32)
            declare <2 x i8> @llvm.ucmp.v2i8.v2i32(<2 x i32>, <2 x i32>)
            define i64 @scalar(i32 %x, i32 %y) {
              %r = call i64 @llvm.scmp.i64.i32(i32 %x, i32 %y)
              ret i64 %r
            }
            define <2 x i8> @vector(<2 x i32> %x, <2 x i32> %y) {
              %r = call <2 x i8> @llvm.ucmp.v2i8.v2i32(<2 x i32> %x, <2 x i32> %y)
              ret <2 x i8> %r
            }
            define i64 @undef_operand(i32 %y) {
              %x = or i32 undef, 1
              %r = call i64 @llvm.scmp.i64.i32(i32 %x, i32 %y)
              ret i64 %r
            }""")
        job, _ = Metal.create_job(identity, Tuple{Nothing})
        GPUCompiler.lower_air!(job, ir)
        @test (verify(ir); true)
        @test @filecheck begin
            @check_not "cmp."
            @check_label "define i64 @scalar"
            @check "icmp sgt i32"
            @check "icmp slt i32"
            @check_label "define <2 x i8> @vector"
            @check "icmp ugt <2 x i32>"
            @check "icmp ult <2 x i32>"
            @check "sub <2 x i8>"
            @check_label "define i64 @undef_operand"
            @check "freeze i32"
            @check "icmp sgt i32"
            string(ir)
        end
    end
end
end

@testset "vector reduction lowering" begin
    # AIR has no vector reductions: each is expanded into a chain of its scalar operation over the
    # lanes, in lane order, and min/max into the scalar intrinsics, which are lowered to AIR.
    km = @eval module $(gensym())
        f() = return
        prod4(v) = ccall("llvm.vector.reduce.mul.v4i64", llvmcall, Int64, (NTuple{4, VecElement{Int64}},), v)
    end
    job, _ = Metal.create_job(km.f, Tuple{})
    ops = ["add", "mul", "and", "or", "xor", "smax", "smin", "umax", "umin", "fadd", "fmul", "fmax", "fmin"]
    LLVM.version() >= v"17" && append!(ops, ["fmaximum", "fminimum"])
    Context() do ctx
        ir = IOBuffer()
        for op in ops, n in (3, 4)
            t, s = op[1] == 'f' ? ("float", "f32") : ("i32", "i32")
            args = op in ("fadd", "fmul") ? "$t %s, <$n x $t> %v" : "<$n x $t> %v"
            flags = op[1] == 'f' && n == 3 ? "nnan " : ""
            println(ir, "declare $t @llvm.vector.reduce.$op.v$n$s($args)")
            println(ir, "define $t @$op$n($args) {\n  %r = call $flags$t @llvm.vector.reduce.$op.v$n$s($args)\n  ret $t %r\n}")
        end
        println(ir, "declare i1 @llvm.vector.reduce.smax.v3i1(<3 x i1>)")
        println(ir, "define i1 @smax_i1(<3 x i1> %v) {\n  %r = call i1 @llvm.vector.reduce.smax.v3i1(<3 x i1> %v)\n  ret i1 %r\n}")
        mod = parse(LLVM.Module, String(take!(ir)))
        insts(f) = [i for bb in f.blocks for i in bb.instructions]
        callees(f) = [i.called_operand.name for i in insts(f) if i isa LLVM.CallBase]
        for f in mod.functions
            isdeclaration(f) && continue
            GPUCompiler.lower_llvm_intrinsics!(job, f)
            @test !any(startswith("llvm."), callees(f))
        end
        # the ordered reduction continues from its start value, with the call's fast-math flags
        f = mod.functions["fadd3"]
        adds = filter(i -> i isa LLVM.FAddInst, insts(f))
        @test length(adds) == 3
        @test first(adds).operands[1] == f.parameters[1]
        @test all(i -> i.fast_math.nnan, adds)
        @test "air.fmin.f32" in callees(mod.functions["fmin4"])
        @test isempty(callees(mod.functions["smax_i1"]))  # `and` on i1 lanes
        @test (verify(mod); true)
    end

    # end to end
    @test @filecheck begin
        @check_label "define i64 @{{(julia|j)_prod4_[0-9]+}}"
        @check_not "@llvm.vector.reduce"
        @check_count 3 "mul i64"
        Metal.code_native(km.prod4, Tuple{NTuple{4, VecElement{Int64}}})
    end
end

@testset "integer intrinsic lowering" begin
    # The integer ops Julia emits as llvm.* are lowered to their AIR builtins, so Metal.jl need
    # not wrap them. Names/signatures verified against Apple's frontend:
    #   llvm.abs (value,i1)  -> air.abs.{s,u}.iN(value)   (the i1 poison flag is dropped)
    #   llvm.{s,u}{min,max}  -> air.{min,max}.{s,u}.iN
    #   llvm.ctlz (v,i1)     -> air.clz.iN(v,i1)          (pure renames, i1 kept)
    #   llvm.cttz (v,i1)     -> air.ctz.iN(v,i1)
    #   llvm.ctpop           -> air.popcount.iN
    #   llvm.bitreverse      -> air.reverse_bits.iN
    km = @eval module $(gensym())
        f() = return
    end
    job, _ = Metal.create_job(km.f, Tuple{})

    Context() do ctx
        ir = """
        declare i32 @llvm.abs.i32(i32, i1)
        declare i32 @llvm.smin.i32(i32, i32)
        declare i32 @llvm.umax.i32(i32, i32)
        declare i32 @llvm.ctlz.i32(i32, i1)
        declare i32 @llvm.cttz.i32(i32, i1)
        declare i32 @llvm.ctpop.i32(i32)
        declare i32 @llvm.bitreverse.i32(i32)
        define void @f(i32 %x, i32 %y) {
          %a = call i32 @llvm.abs.i32(i32 %x, i1 true)
          %b = call i32 @llvm.smin.i32(i32 %x, i32 %y)
          %c = call i32 @llvm.umax.i32(i32 %x, i32 %y)
          %d = call i32 @llvm.ctlz.i32(i32 %x, i1 false)
          %e = call i32 @llvm.cttz.i32(i32 %x, i1 false)
          %g = call i32 @llvm.ctpop.i32(i32 %x)
          %h = call i32 @llvm.bitreverse.i32(i32 %x)
          ret void
        }
        """
        mod = parse(LLVM.Module, ir)
        f = mod.functions["f"]
        GPUCompiler.lower_llvm_intrinsics!(job, f)

        sigs = Dict{String,String}()
        for bb in f.blocks, i in bb.instructions
            i isa LLVM.CallBase || continue
            c = i.called_operand
            c isa LLVM.Function && (sigs[c.name] = string(c.function_type))
        end
        # abs drops the i1 poison operand
        @test haskey(sigs, "air.abs.s.i32") && sigs["air.abs.s.i32"] == "i32 (i32)"
        @test haskey(sigs, "air.min.s.i32") && sigs["air.min.s.i32"] == "i32 (i32, i32)"
        @test haskey(sigs, "air.max.u.i32")
        # clz/ctz keep the i1; popcount/reverse_bits are single-operand
        @test haskey(sigs, "air.clz.i32") && sigs["air.clz.i32"] == "i32 (i32, i1)"
        @test haskey(sigs, "air.ctz.i32") && sigs["air.ctz.i32"] == "i32 (i32, i1)"
        @test haskey(sigs, "air.popcount.i32") && sigs["air.popcount.i32"] == "i32 (i32)"
        @test haskey(sigs, "air.reverse_bits.i32")
        # no llvm.* intrinsics survive
        @test !any(startswith(n, "llvm.") for n in keys(sigs))
        @test (verify(mod); true)
    end
end

@testset "floating-point class lowering" begin
    # LLVM combines floating-point comparisons into llvm.is.fpclass, which AIR lacks, so it is
    # expanded into tests on the value's bits. Check these against Julia's classification by
    # lowering calls on constant values (which the IR builder folds).
    km = @eval module $(gensym())
        f() = return
    end
    job, _ = Metal.create_job(km.f, Tuple{})

    # the `FPClassTest` bit of a value
    function fpclass(x::T) where {T}
        if isnan(x)
            quiet = reinterpret(Unsigned, x) & (Base.significand_mask(T) + 1) >> 1 != 0
            return quiet ? 1 : 0
        end
        bit = isinf(x) ? 9 : iszero(x) ? 6 : issubnormal(x) ? 7 : 8
        return signbit(x) ? 11 - bit : bit
    end

    Context() do ctx
        for (T, typ, suffix) in ((Float16, "half", "f16"), (Float32, "float", "f32"),
                                 (Float64, "double", "f64"))
            snan = reinterpret(T, Base.exponent_mask(T) | one(Base.exponent_mask(T)))
            values = T[0, -0.0, nextfloat(zero(T)), -nextfloat(zero(T)), prevfloat(floatmin(T)),
                       floatmin(T), -floatmin(T), 1, -1, floatmax(T), -floatmax(T),
                       Inf, -Inf, NaN, -T(NaN), snan, -snan]
            for x in values, mask in [0:37:1023; (1 .<< (0:9)); 0x3ff]
                val = "bitcast (i$(8*sizeof(T)) $(reinterpret(Signed, x)) to $typ)"
                ir = """
                    declare i1 @llvm.is.fpclass.$suffix($typ, i32)
                    define i1 @f() {
                      %r = call i1 @llvm.is.fpclass.$suffix($typ $val, i32 $mask)
                      ret i1 %r
                    }"""
                mod = parse(LLVM.Module, ir)
                f = mod.functions["f"]
                GPUCompiler.lower_llvm_intrinsics!(job, f)
                ret = only(filter(i -> i isa LLVM.RetInst, collect(f.entry.instructions)))
                @test convert(Bool, ret.operands[1]) == (mask & (1 << fpclass(x)) != 0)
            end
        end
    end
end

@testset "fast-math min/max lowering" begin
    # Base min/max -> llvm.minimum/maximum lower to a NaN-propagating wrapper
    # (gpucompiler.minimum/maximum, which falls back to air.fmin/fmax). @fastmath/fastmath set
    # `nnan`, so the relaxed air.fast_fmin/fmax (f32) — or bare air.fmin/fmax for f16, which has
    # no fast form — are used.
    km = @eval module $(gensym())
        f() = return
    end
    job, _ = Metal.create_job(km.f, Tuple{})
    names(f) = [i.called_operand.name for bb in f.blocks for i in bb.instructions
                if i isa LLVM.CallBase && i.called_operand isa LLVM.Function]

    Context() do ctx
        ir = """
        declare float @llvm.minimum.f32(float, float)
        declare half  @llvm.maximum.f16(half, half)
        define void @f(float %x, float %y, half %a, half %b) {
          %p = call float @llvm.minimum.f32(float %x, float %y)        ; precise -> wrapper
          %q = call nnan float @llvm.minimum.f32(float %x, float %y)   ; fast -> air.fast_fmin
          %r = call nnan half @llvm.maximum.f16(half %a, half %b)      ; fast f16 -> air.fmax (no fast)
          ret void
        }
        """
        mod = parse(LLVM.Module, ir); f = mod.functions["f"]
        GPUCompiler.lower_llvm_intrinsics!(job, f)
        ns = names(f)
        @test "gpucompiler.minimum.f32" in ns  # precise: NaN-propagating wrapper
        @test "air.fast_fmin.f32" in ns        # @fastmath f32: relaxed
        @test "air.fmax.f16" in ns             # @fastmath f16: no fast form, bare builtin
        @test !("air.fast_fmax.f16" in ns)
        @test !any(startswith(n, "llvm.") for n in ns)
        @test (verify(mod); true)
    end
end

@testset "bfloat intrinsic promotion" begin
    # AIR has no native bfloat fabs/min/max. JuliaGPU/Metal.jl#298: on Julia 1.13+, where
    # `bfloat` is the native IR type, LLVM folds BFloat16s' f32-promoted definitions back into
    # bfloat intrinsics, so the lowering promotes them to float -- fpext the operands, call the
    # f32 AIR builtin, fptrunc the result. (Parses bfloat IR directly, so it is version-agnostic.)
    km = @eval module $(gensym())
        f() = return
    end
    job, _ = Metal.create_job(km.f, Tuple{})
    names(f) = [i.called_operand.name for bb in f.blocks for i in bb.instructions
                if i isa LLVM.CallBase && i.called_operand isa LLVM.Function]
    air_calls(f) = [i for bb in f.blocks for i in bb.instructions
                    if i isa LLVM.CallBase && i.called_operand isa LLVM.Function &&
                       startswith(i.called_operand.name, "air.")]
    has(f, T) = any(i -> i isa T, (i for bb in f.blocks for i in bb.instructions))

    # the value intrinsics (fabs/minnum/maxnum) map to air.*.f32 around fpext/fptrunc
    Context() do ctx
        ir = """
        declare bfloat @llvm.fabs.bf16(bfloat)
        declare bfloat @llvm.minnum.bf16(bfloat, bfloat)
        declare bfloat @llvm.maxnum.bf16(bfloat, bfloat)
        define bfloat @f(bfloat %a, bfloat %b) {
          %x = call bfloat @llvm.fabs.bf16(bfloat %a)
          %y = call bfloat @llvm.minnum.bf16(bfloat %x, bfloat %b)
          %z = call bfloat @llvm.maxnum.bf16(bfloat %y, bfloat %b)
          ret bfloat %z
        }
        """
        mod = parse(LLVM.Module, ir); f = mod.functions["f"]
        GPUCompiler.lower_llvm_intrinsics!(job, f)
        ns = names(f)
        @test "air.fabs.f32" in ns
        @test "air.fmin.f32" in ns
        @test "air.fmax.f32" in ns
        @test !any(startswith(n, "llvm.") for n in ns)
        # the AIR calls operate on float; the bfloat lives only in the fpext/fptrunc bridges
        @test all(c -> c.value_type == LLVM.FloatType(), air_calls(f))
        @test has(f, LLVM.FPExtInst) && has(f, LLVM.FPTruncInst)
        @test (verify(mod); true)
    end

    # the NaN-propagating min/max (llvm.minimum/maximum, what Base.min/max emit) go through the
    # f32 wrapper, also via fpext/fptrunc -- not the f16 wrapper bfloat's 16-bit width would pick
    Context() do ctx
        ir = """
        declare bfloat @llvm.minimum.bf16(bfloat, bfloat)
        declare bfloat @llvm.maximum.bf16(bfloat, bfloat)
        define bfloat @g(bfloat %a, bfloat %b) {
          %y = call bfloat @llvm.minimum.bf16(bfloat %a, bfloat %b)
          %z = call bfloat @llvm.maximum.bf16(bfloat %y, bfloat %b)
          ret bfloat %z
        }
        """
        mod = parse(LLVM.Module, ir); f = mod.functions["g"]
        GPUCompiler.lower_llvm_intrinsics!(job, f)
        ns = names(f)
        @test "gpucompiler.minimum.f32" in ns
        @test "gpucompiler.maximum.f32" in ns
        @test !("gpucompiler.minimum.f16" in ns)
        @test all(c -> c.value_type == LLVM.FloatType(), air_calls(f))
        @test has(f, LLVM.FPExtInst) && has(f, LLVM.FPTruncInst)
        @test (verify(mod); true)
    end

    # @fastmath bfloat min (nnan) skips the wrapper for the relaxed f32 builtin
    Context() do ctx
        ir = """
        declare bfloat @llvm.minimum.bf16(bfloat, bfloat)
        define bfloat @h(bfloat %a, bfloat %b) {
          %y = call nnan bfloat @llvm.minimum.bf16(bfloat %a, bfloat %b)
          ret bfloat %y
        }
        """
        mod = parse(LLVM.Module, ir); f = mod.functions["h"]
        GPUCompiler.lower_llvm_intrinsics!(job, f)
        @test "air.fast_fmin.f32" in names(f)
        @test (verify(mod); true)
    end
end

@testset "integer min/max fusion" begin
    # chained integer min/max (e.g. min(a,b,c) reduced to nested 2-arg calls) is fused to AGX's
    # 3-way air.{min,max}3 builtin, but only when the inner result feeds just the outer and both
    # are the same builtin.
    names(f) = [i.called_operand.name for bb in f.blocks for i in bb.instructions
                if i isa LLVM.CallBase && i.called_operand isa LLVM.Function]
    Context() do ctx
        ir = """
        declare i32 @air.min.s.i32(i32, i32)
        declare i32 @air.max.u.i32(i32, i32)
        define i32 @fold(i32 %a, i32 %b, i32 %c) {
          %i = call i32 @air.min.s.i32(i32 %a, i32 %b)
          %o = call i32 @air.min.s.i32(i32 %i, i32 %c)
          ret i32 %o
        }
        define i32 @fold_arg2(i32 %a, i32 %b, i32 %c) {
          %i = call i32 @air.max.u.i32(i32 %a, i32 %b)
          %o = call i32 @air.max.u.i32(i32 %c, i32 %i)
          ret i32 %o
        }
        define i32 @multiuse(i32 %a, i32 %b, i32 %c, i32* %p) {
          %i = call i32 @air.min.s.i32(i32 %a, i32 %b)
          %o = call i32 @air.min.s.i32(i32 %i, i32 %c)
          store i32 %i, i32* %p
          ret i32 %o
        }
        define i32 @mixed(i32 %a, i32 %b, i32 %c) {
          %i = call i32 @air.max.u.i32(i32 %a, i32 %b)
          %o = call i32 @air.min.s.i32(i32 %i, i32 %c)
          ret i32 %o
        }
        """
        mod = parse(LLVM.Module, ir)
        @test GPUCompiler.fuse_minmax3!(mod.functions["fold"])
        @test names(mod.functions["fold"]) == ["air.min3.s.i32"]
        @test GPUCompiler.fuse_minmax3!(mod.functions["fold_arg2"])
        @test names(mod.functions["fold_arg2"]) == ["air.max3.u.i32"]
        # inner feeds a store too -> not fused
        @test !GPUCompiler.fuse_minmax3!(mod.functions["multiuse"])
        # min of a max -> not the same builtin, not fused
        @test !GPUCompiler.fuse_minmax3!(mod.functions["mixed"])
        @test (verify(mod); true)
    end
end

@testset "aggregate load splitting" begin
    # JuliaGPU/Metal.jl#792: Julia emits a single by-value `load` of a large, deeply-nested
    # aggregate (an Oceananigans `RectilinearGrid` passed by reference) feeding several
    # `extractvalue`s, and Apple's AGX back-end crashes lowering that wide load. The pass
    # rewrites each `extractvalue (load p), idxs` into a narrow field load
    # `load (inbounds_gep p, 0, idxs)` and deletes the wide load. InstCombine does the same
    # fold but only for single-use loads, so a multiply-used aggregate load reaches the
    # back-end intact. (The typed-pointer syntax below parses to opaque pointers too, so this
    # covers both pointer regimes.)
    is_aggregate_load(i) = i isa LLVM.LoadInst &&
        (i.value_type isa LLVM.StructType || i.value_type isa LLVM.ArrayType)

    # a multiply-used load, with both a top-level (`,0`) and a nested (`,2,0`) index
    Context() do ctx
        ir = """
        define void @f({ i64, float, { float, i64 } }* %p, i64* %o1, float* %o2) {
        entry:
          %agg = load { i64, float, { float, i64 } }, { i64, float, { float, i64 } }* %p, align 8
          %a = extractvalue { i64, float, { float, i64 } } %agg, 0
          %b = extractvalue { i64, float, { float, i64 } } %agg, 2, 0
          store i64 %a, i64* %o1, align 8
          store float %b, float* %o2, align 4
          ret void
        }
        """
        mod = parse(LLVM.Module, ir)
        insts() = [i for f in mod.functions for bb in f.blocks for i in bb.instructions]

        # precondition: exactly one aggregate-typed load (used by the two extractvalues)
        @test count(is_aggregate_load, insts()) == 1

        @test GPUCompiler.split_aggregate_loads!(mod)

        # the wide aggregate load and every extractvalue are gone, replaced by narrow loads
        @test count(is_aggregate_load, insts()) == 0
        @test !any(i -> i isa LLVM.ExtractValueInst, insts())
        loads = filter(i -> i isa LLVM.LoadInst, insts())
        @test length(loads) == 2
        @test Set(string(l.value_type) for l in loads) == Set(["i64", "float"])
        # each field load is fed by an inbounds GEP off the original pointer
        @test all(l -> l.pointer_operand isa LLVM.GetElementPtrInst, loads)
        @test (verify(mod); true)
    end

    # a load with a non-extractvalue use can't be fully eliminated, so it is left alone
    Context() do ctx
        ir = """
        define void @g({ i64, i64 }* %p, { i64, i64 }* %q, i64* %o) {
        entry:
          %agg = load { i64, i64 }, { i64, i64 }* %p, align 8
          %a = extractvalue { i64, i64 } %agg, 0
          store { i64, i64 } %agg, { i64, i64 }* %q, align 8
          store i64 %a, i64* %o, align 8
          ret void
        }
        """
        mod = parse(LLVM.Module, ir)
        insts() = [i for f in mod.functions for bb in f.blocks for i in bb.instructions]
        @test !GPUCompiler.split_aggregate_loads!(mod)
        @test count(is_aggregate_load, insts()) == 1
        @test (verify(mod); true)
    end
end

@testset "small typeof table relocation" begin
    # Julia codegen references small-tagged datatypes like `Bool` through a constant offset
    # into `jl_small_typeof`. The relocation must resolve to the actual type pointer, not to
    # the table's (null) first word. `pointer_from_objref` lowers inline, keeping the load
    # live in the kernel without any allocation or exception machinery.
    function kernel(a::Core.LLVMPtr{UInt,1})
        unsafe_store!(a, UInt(pointer_from_objref(Bool)))
        return
    end
    source = methodinstance(typeof(kernel), Tuple{Core.LLVMPtr{UInt,1}},
                            Base.get_world_counter())
    target = MetalCompilerTarget(; macos=v"12.2", metal=v"3.0", air=v"3.0")
    config = CompilerConfig(target, Metal.CompilerParams(); kernel=true)
    job = CompilerJob(source, config)

    # Julia 1.10 still emits small-tagged types as literal pointers.
    if VERSION >= v"1.11-"
        # precondition: the unoptimized IR loads the tag through a nonzero table offset
        ir = sprint(io->GPUCompiler.code_llvm(io, job; dump_module=true, optimize=false))
        @test occursin(r"getelementptr[^(]*\(i8, [^@]*@jl_small_typeof, i64 [1-9]\d*\)", ir)

        air = sprint(io->GPUCompiler.code_native(io, job; dump_module=true))
        @test occursin(Regex("store i64 $(UInt(pointer_from_objref(Bool))),"), air)
        @test !occursin("jl_small_typeof", air)
        @test !occursin(r"store i64 0,", air)
    end
end

@testset "exception allocations" begin
    # a thrown exception's construction is dead once `throw` is lowered, but it used to survive
    # (e.g. as an un-inlined constructor call), allocating through the device allocator, with
    # Julia's GC orderings on the stores into it (`unordered`, `release`) that AIR cannot
    # express (#904, Metal.jl#955)
    mod = @eval module $(gensym())
        using ..GPUCompiler
        import ..ExternalAllocatorRuntime
        struct Params <: GPUCompiler.AbstractCompilerParams end
        GPUCompiler.runtime_module(::CompilerJob{<:Any,Params}) = ExternalAllocatorRuntime
        GPUCompiler.isintrinsic(job::CompilerJob{MetalCompilerTarget,Params}, fn::String) =
            fn == "test_malloc" ||
            @invoke GPUCompiler.isintrinsic(job::CompilerJob{MetalCompilerTarget}, fn::String)

        # `InexactError` boxes its arguments in a tuple (#904)
        function bool(out, x)
            unsafe_store!(out, Bool(x))
            return
        end

        # `DomainError` with a lazily-built message (Metal.jl#955)
        function domain(out, x)
            x < 0 && throw(DomainError(x, LazyString("log1p was called with ", x)))
            unsafe_store!(out, x)
            return
        end

        # throws emitted by codegen
        function tuple_index(out, t, i)
            unsafe_store!(out, t[i])
            return
        end
    end

    for (f, tt) in ((mod.bool, Tuple{Core.LLVMPtr{Bool,1},Int}),
                    (mod.domain, Tuple{Core.LLVMPtr{Float32,1},Float32}),
                    (mod.tuple_index, Tuple{Core.LLVMPtr{Int,1},NTuple{3,Int},Int}))
        source = methodinstance(typeof(f), tt, Base.get_world_counter())
        target = MetalCompilerTarget(; macos=v"12.2", metal=v"3.0", air=v"3.0")
        job = CompilerJob(source, CompilerConfig(target, mod.Params(); kernel=true))

        @test @filecheck implicit_check_not=["{{(load|store) atomic|atomicrmw|cmpxchg}}", "call {{.*}}@test_malloc"] begin
            @check "define void @_Z"
            @check "call void @llvm.trap()"
            GPUCompiler.code_llvm(stdout, job; dump_module=true)
        end
    end
end

@testset "unsupported allocations" begin
    # without a garbage collector, device code can only allocate objects that do not
    # reference other objects
    mod = @eval module $(gensym())
        using ..GPUCompiler
        import ..ExternalAllocatorRuntime, ..Metal
        struct Params <: GPUCompiler.AbstractCompilerParams
            table::Bool     # use the `:table` relocation strategy, as Metal.jl does
        end
        GPUCompiler.runtime_module(::CompilerJob{<:Any,Params}) = ExternalAllocatorRuntime
        GPUCompiler.relocation_lowering(job::CompilerJob{<:Any,Params}) =
            job.config.params.table ? (:table) : (:bake)
        GPUCompiler.kernel_state_type(job::CompilerJob{<:Any,Params}) =
            job.config.params.table ? Metal.TableKernelState : Nothing
        GPUCompiler.isintrinsic(job::CompilerJob{MetalCompilerTarget,Params}, fn::String) =
            fn == "test_malloc" ||
            @invoke GPUCompiler.isintrinsic(job::CompilerJob{MetalCompilerTarget}, fn::String)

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

        # one whose type codegen refers to by its small tag instead of its address
        @noinline svec_length(s::Core.SimpleVector) = length(s)
        function svec(out, x)
            s = Core.svec(x)
            unsafe_store!(out, svec_length(s))
            return
        end
    end
    function compile(f, table)
        source = methodinstance(typeof(f), Tuple{Core.LLVMPtr{Int,1},Int},
                                Base.get_world_counter())
        target = MetalCompilerTarget(; macos=v"12.2", metal=v"3.0", air=v"3.0")
        job = CompilerJob(source, CompilerConfig(target, mod.Params(table); kernel=true))
        JuliaContext() do ctx
            GPUCompiler.compile(:llvm, job)
        end
    end

    # the allocated type is found through relocations of either strategy
    for table in (false, true)
        @test compile(mod.plain, table) isa Tuple
        @test_throws_message(InvalidIRError, compile(mod.nested, table)) do msg
            occursin("unsupported allocation of an object with references", msg) &&
            occursin("Holder)", msg) && occursin("[2] nested", msg)
        end
        # older versions call `jl_f_svec` instead of allocating inline
        if VERSION >= v"1.12"
            @test_throws_message(InvalidIRError, compile(mod.svec, table)) do msg
                occursin("unsupported allocation of an object with references", msg) &&
                occursin("(Core.SimpleVector)", msg) && occursin("[1] svec", msg)
            end
        end
    end

    # small tags are resolved on every version, while addresses only when they are the
    # address of a value that was resolved into the IR (or on Julia 1.10, which embeds
    # addresses without relocations)
    Context() do ctx
        relocs = GPUCompiler.Relocations()
        ref(addr) = GPUCompiler.referenced_object(
            const_inttoptr(ConstantInt(UInt64(addr)), LLVM.PointerType(LLVM.Int8Type())),
            relocs)
        # the header of an object holds its type's small tag
        obj = Core.svec(1, 2)
        ptr = ccall(:jl_value_ptr, Ptr{UInt}, (Any,), obj)
        tag = GC.@preserve obj unsafe_load(ptr - sizeof(UInt)) & ~UInt(15)
        @test tag < 64 << 4
        @test something(ref(tag)) === Core.SimpleVector
        @test ref(63 << 4) === nothing  # unused tag
        addr = UInt(ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), Core.SimpleVector))
        if GPUCompiler.supports_relocatable_ir()
            @test ref(addr) === nothing
            relocs.resolved[addr] = Core.SimpleVector
        end
        @test something(ref(addr)) === Core.SimpleVector
    end
end

@testset "type tag loads" begin
    # Julia reads type tags with volatile atomic loads, which are meaningless without a GC
    # and used to keep dead loads of boxed constants alive (JuliaGPU/CUDA.jl#3694)
    mod = @eval module $(gensym())
        function kernel(y, x)
            unsafe_store!(y, ifelse(unsafe_load(x) > 0.5f0, 1f0, Int32(2)))
            return
        end
    end
    # before LLVM 17, Metal kernels cannot embed boxed constants
    if LLVM.version() >= v"17"
        @test @filecheck begin
            @check_label "define void @{{.*}}kernel"
            @check_not "load atomic"
            @check_not "load volatile"
            Metal.code_llvm(mod.kernel,
                            Tuple{Core.LLVMPtr{Float32,1},Core.LLVMPtr{Float32,1}}; kernel=true)
        end
    end
end

@testset "LLVM atomics" begin
    # atomics in user code (e.g. UnsafeAtomics' `load`/`store!`) keep their ordering, while
    # Julia's `unordered` heap-reference accesses, which AIR cannot express when they are of
    # pointers or outside device and threadgroup memory, become plain ones
    function kernel(p::Core.LLVMPtr{Int32,1}, q::Core.LLVMPtr{Int32,1})
        r = reinterpret(Ptr{Ptr{Int32}}, p)
        y = Core.Intrinsics.atomic_pointerref(r, :unordered)
        Core.Intrinsics.atomic_pointerset(reinterpret(Ptr{Ptr{Int32}}, q), y, :unordered)
        x = Core.Intrinsics.atomic_pointerref(reinterpret(Ptr{Int32}, p), :acquire)
        Core.Intrinsics.atomic_pointerset(reinterpret(Ptr{Int32}, q), x, :release)
        return
    end
    source = methodinstance(typeof(kernel), Tuple{Core.LLVMPtr{Int32,1}, Core.LLVMPtr{Int32,1}},
                            Base.get_world_counter())
    target = MetalCompilerTarget(; macos=v"27", metal=v"4.1", air=v"2.9")
    job = CompilerJob(source, CompilerConfig(target, Metal.CompilerParams(); kernel=true))

    @test @filecheck begin
        @check_not "unordered"
        @check "load atomic i32"
        @check_same "acquire"
        @check "store atomic i32"
        @check_same "release"
        @check_not "unordered"
        GPUCompiler.code_llvm(job; dump_module=true)
    end
    @test @filecheck begin
        @check "call i32 @air.atomic.global.load.i32({{.+}}, i32 2, i32 2, i32 3, i1 true)"
        @check "call void @air.atomic.global.store.i32({{.+}}, i32 3, i32 2, i32 3, i1 false)"
        GPUCompiler.code_native(job; dump_module=true)
    end
end

# lower the atomics (and fences) of textual IR for a Metal target, like `lower_air!`
function lower_metal_atomics(ir::String; metal, air)
    source = methodinstance(typeof(identity), Tuple{Int}, Base.get_world_counter())
    target = MetalCompilerTarget(; macos=v"27", metal, air)
    job = CompilerJob(source, CompilerConfig(target, Metal.CompilerParams(); kernel=true))
    Context(; opaque_pointers=true) do ctx
        mod = parse(LLVM.Module, ir)
        errors = GPUCompiler.validate_ir(job, mod)
        isempty(errors) || return join(first.(errors), "\n")
        GPUCompiler.lower_atomics!(job, mod)
        GPUCompiler.lower_fences!(job, mod)
        @dispose pb=PassBuilder() begin
            add!(pb, AlwaysInlinerPass())
            add!(pb, StripDeadPrototypesPass())
            run!(pb, mod)
        end
        verify(mod)
        string(mod)
    end
end

@testset "atomic lowering" begin
    kernel(body; args="ptr addrspace(1) %p, ptr addrspace(3) %t") = """
        define void @f($args) {
        $body
          ret void
        }
        """
    targets = ((v"3.2", v"2.7"), (v"4.0", v"2.8"), (v"4.0", v"2.9"), (v"4.1", v"2.9"))

    @testset "orderings (Metal $metal, AIR $air)" for (metal, air) in targets
        # MSL 4.1 has ordered atomics that order device and threadgroup memory (flags=3),
        # but sequentially-consistent stores need a trailing fence; before that, a relaxed
        # atomic is bracketed by (sequentially-consistent) fences
        ordered = metal >= v"4.1"
        args(order, flags, volatile) = air >= v"2.9" ?
            "i32 $order, i32 2, i32 $flags, i1 $volatile" : "i32 $order, i32 2, i1 $volatile"
        # loads and read-modify-writes are always volatile (see `select_atomic!`)
        op(order; volatile=false) =
            ordered ? args(order, order == 0 ? 0 : 3, volatile) : args(0, 0, true)
        rmw(order) = op(order; volatile=true)
        fence = "call void @air.atomic.fence(i32 3, i32 5, i32 2)"
        ir = lower_metal_atomics(kernel("""
            %a = atomicrmw add ptr addrspace(1) %p, i32 1 seq_cst, align 4
            %b = load atomic i32, ptr addrspace(1) %p acquire, align 4
            store atomic i32 %b, ptr addrspace(1) %p release, align 4
            %c = cmpxchg ptr addrspace(1) %p, i32 1, i32 2 monotonic acquire, align 4
            %d = atomicrmw add ptr addrspace(1) %p, i32 1 monotonic, align 4
            store atomic i32 %d, ptr addrspace(1) %p seq_cst, align 4
            """); metal, air)
        @test @filecheck begin
            @check_label "define void @f"
            @check cond=!ordered fence
            @check_next cond=!ordered "call i32 @air.atomic.global.add.s.i32(ptr addrspace(1) %p, i32 1, $(rmw(5)))"
            @check cond=ordered "call i32 @air.atomic.global.add.s.i32(ptr addrspace(1) %p, i32 1, $(rmw(5)))"
            @check_next cond=!ordered fence
            @check cond=!ordered "call i32 @air.atomic.global.load.i32(ptr addrspace(1) %p, $(rmw(2)))"
            @check_next cond=ordered "call i32 @air.atomic.global.load.i32(ptr addrspace(1) %p, $(rmw(2)))"
            @check_next cond=!ordered fence
            @check_next cond=!ordered fence
            @check_next "call void @air.atomic.global.store.i32(ptr addrspace(1) %p, i32 {{%.+}}, $(op(3)))"
            @check "call i32 @air.atomic.global.cmpxchg.weak.i32(ptr addrspace(1) %p, ptr {{%.+}}, i32 2, i32 0, $(ordered ? args(2, 3, false) : args(0, 0, true)))"
            @check_next "icmp eq i32 {{%.+}}, 1"
            @check cond=!ordered fence
            @check "call i32 @air.atomic.global.add.s.i32(ptr addrspace(1) %p, i32 1, $(rmw(0)))"
            @check_next cond=!ordered fence
            @check_next "call void @air.atomic.global.store.i32(ptr addrspace(1) %p, i32 {{%.+}}, $(op(5)))"
            @check_next fence
            @check_not "call void @air.atomic.fence"
            ir
        end
        @test !occursin(r"(atomicrmw|cmpxchg|load atomic|store atomic) |^\s*fence "m, ir)
    end

    @testset "relaxed loads (Metal $metal, AIR $air)" for (metal, air) in targets
        # relaxed loads of device memory at device scope are acquire loads, so that they
        # eventually see other threadgroups' stores; others aren't affected (and relaxed loads
        # of device memory are selected at device scope regardless, like MSL does)
        ir = lower_metal_atomics(kernel("""
            %a = load atomic i32, ptr addrspace(1) %p monotonic, align 4
            %b = load atomic i32, ptr addrspace(1) %p syncscope("workgroup") monotonic, align 4
            %c = load atomic i32, ptr addrspace(3) %t monotonic, align 4
            """); metal, air)
        ordered = metal >= v"4.1"
        args(order, flags) = air >= v"2.9" ?
            "i32 $order, i32 2, i32 $flags, i1 true" : "i32 $order, i32 2, i1 true"
        relaxed(scope) = air >= v"2.9" ? "i32 0, i32 $scope, i32 0, i1 true" : "i32 0, i32 $scope, i1 true"
        @test @filecheck begin
            @check "call i32 @air.atomic.global.load.i32(ptr addrspace(1) %p, $(ordered ? args(2, 3) : args(0, 0)))"
            @check_next cond=!ordered "call void @air.atomic.fence(i32 3, i32 5, i32 2)"
            @check_next "call i32 @air.atomic.global.load.i32(ptr addrspace(1) %p, $(relaxed(2)))"
            @check_next "call i32 @air.atomic.local.load.i32(ptr addrspace(3) %t, $(relaxed(1)))"
            ir
        end
    end

    @testset "sequentially-consistent stores" begin
        # from MSL 4.1, only sequentially-consistent stores get a (trailing) fence, with the
        # store's scope: other orderings and operations don't need one
        ir = lower_metal_atomics(kernel("""
            store atomic i32 1, ptr addrspace(1) %p seq_cst, align 4
            store atomic i32 1, ptr addrspace(3) %t syncscope("workgroup") seq_cst, align 4
            store atomic float 1.0, ptr addrspace(1) %p seq_cst, align 4
            store atomic i32 1, ptr addrspace(1) %p release, align 4
            %a = load atomic i32, ptr addrspace(1) %p seq_cst, align 4
            %b = atomicrmw xchg ptr addrspace(1) %p, i32 1 seq_cst, align 4
            %c = cmpxchg ptr addrspace(1) %p, i32 1, i32 2 seq_cst seq_cst, align 4
            """); metal=v"4.1", air=v"2.9")
        @test @filecheck begin
            @check "call void @air.atomic.global.store.i32(ptr addrspace(1) %p, i32 1, i32 5, i32 2, i32 3, i1 false)"
            @check_next "call void @air.atomic.fence(i32 3, i32 5, i32 2)"
            @check_next "call void @air.atomic.local.store.i32(ptr addrspace(3) %t, i32 1, i32 5, i32 1, i32 3, i1 false)"
            @check_next "call void @air.atomic.fence(i32 3, i32 5, i32 1)"
            @check_next "call void @air.atomic.global.store.i32(ptr addrspace(1) %p, i32 1065353216, i32 5, i32 2, i32 3, i1 false)"
            @check_next "call void @air.atomic.fence(i32 3, i32 5, i32 2)"
            @check_next "call void @air.atomic.global.store.i32(ptr addrspace(1) %p, i32 1, i32 3, i32 2, i32 3, i1 false)"
            @check_not "call void @air.atomic.fence"
            ir
        end
    end

    @testset "scopes" begin
        ir = lower_metal_atomics(kernel("""
            %a = atomicrmw add ptr addrspace(1) %p, i32 1 syncscope("singlethread") monotonic, align 4
            %b = atomicrmw add ptr addrspace(1) %p, i32 1 syncscope("subgroup") monotonic, align 4
            %c = atomicrmw add ptr addrspace(1) %p, i32 1 syncscope("workgroup") monotonic, align 4
            %d = atomicrmw add ptr addrspace(1) %p, i32 1 syncscope("device") monotonic, align 4
            %e = atomicrmw add ptr addrspace(1) %p, i32 1 monotonic, align 4
            %f = atomicrmw add ptr addrspace(3) %t, i32 1 monotonic, align 4
            %g = atomicrmw add ptr addrspace(3) %t, i32 1 syncscope("device") monotonic, align 4
            %h = atomicrmw add ptr addrspace(3) %t, i32 1 syncscope("subgroup") monotonic, align 4
            fence syncscope("workgroup") release
            fence syncscope("subgroup") acquire
            fence seq_cst
            """); metal=v"4.1", air=v"2.9")
        @test @filecheck begin
            @check "@air.atomic.global.add.s.i32(ptr addrspace(1) %p, i32 1, i32 0, i32 0, i32 0, i1 true)"
            @check "@air.atomic.global.add.s.i32(ptr addrspace(1) %p, i32 1, i32 0, i32 4, i32 0, i1 true)"
            @check "@air.atomic.global.add.s.i32(ptr addrspace(1) %p, i32 1, i32 0, i32 1, i32 0, i1 true)"
            @check "@air.atomic.global.add.s.i32(ptr addrspace(1) %p, i32 1, i32 0, i32 2, i32 0, i1 true)"
            @check "@air.atomic.global.add.s.i32(ptr addrspace(1) %p, i32 1, i32 0, i32 2, i32 0, i1 true)"
            @check "@air.atomic.local.add.s.i32(ptr addrspace(3) %t, i32 1, i32 0, i32 1, i32 0, i1 true)"
            @check "@air.atomic.local.add.s.i32(ptr addrspace(3) %t, i32 1, i32 0, i32 1, i32 0, i1 true)"
            @check "@air.atomic.local.add.s.i32(ptr addrspace(3) %t, i32 1, i32 0, i32 4, i32 0, i1 true)"
            @check "call void @air.atomic.fence(i32 3, i32 3, i32 1)"
            @check "call void @air.atomic.fence(i32 3, i32 2, i32 4)"
            @check "call void @air.atomic.fence(i32 3, i32 5, i32 2)"
            ir
        end
    end

    @testset "memory (Metal $metal, AIR $air)" for (metal, air) in targets
        # the scope names the memory an ordered operation or fence orders, which becomes the
        # flags of the operation or, before MSL 4.1, of the fences around it
        ir = lower_metal_atomics(kernel("""
            %a = atomicrmw add ptr addrspace(1) %p, i32 1 syncscope("device-mem-global") release, align 4
            %b = load atomic i32, ptr addrspace(3) %t syncscope("workgroup-mem-local+image") acquire, align 4
            %c = atomicrmw add ptr addrspace(1) %p, i32 1 syncscope("device-mem-none") monotonic, align 4
            fence syncscope("device-mem-image+imageblock") seq_cst
            %d = load atomic i32, ptr addrspace(1) %p syncscope("device-mem-local") monotonic, align 4
            """); metal, air)
        ordered = metal >= v"4.1"
        args(order, scope, flags) = air >= v"2.9" ?
            "i32 $order, i32 $scope, i32 $flags, i1 true" : "i32 $order, i32 $scope, i1 true"
        op(order, scope, flags) = ordered ? args(order, scope, flags) : args(0, scope, 0)
        fence(flags, order, scope) = "call void @air.atomic.fence(i32 $flags, i32 $(ordered ? order : 5), i32 $scope)"
        @test @filecheck begin
            @check_label "define void @f"
            @check_next cond=!ordered fence(1, 3, 2)
            @check_next "call i32 @air.atomic.global.add.s.i32(ptr addrspace(1) %p, i32 1, $(op(3, 2, 1)))"
            @check_next "call i32 @air.atomic.local.load.i32(ptr addrspace(3) %t, $(op(2, 1, 6)))"
            @check_next cond=!ordered fence(6, 2, 1)
            # (relaxed operations don't order memory)
            @check_next "call i32 @air.atomic.global.add.s.i32(ptr addrspace(1) %p, i32 1, $(args(0, 2, 0)))"
            @check_next fence(12, 5, 2)
            # a relaxed load that is strengthened to an acquire one covers the memory it loads
            @check_next "call i32 @air.atomic.global.load.i32(ptr addrspace(1) %p, $(op(2, 2, 3)))"
            @check_next cond=!ordered fence(3, 2, 2)
            ir
        end
    end

    @testset "operations" begin
        ir = lower_metal_atomics(kernel("""
            %xchg = atomicrmw xchg ptr addrspace(1) %p, i32 1 monotonic, align 4
            %add = atomicrmw add ptr addrspace(1) %p, i32 1 monotonic, align 4
            %sub = atomicrmw sub ptr addrspace(1) %p, i32 1 monotonic, align 4
            %and = atomicrmw and ptr addrspace(1) %p, i32 1 monotonic, align 4
            %or = atomicrmw or ptr addrspace(1) %p, i32 1 monotonic, align 4
            %xor = atomicrmw xor ptr addrspace(1) %p, i32 1 monotonic, align 4
            %max = atomicrmw max ptr addrspace(1) %p, i32 1 monotonic, align 4
            %min = atomicrmw min ptr addrspace(1) %p, i32 1 monotonic, align 4
            %umax = atomicrmw umax ptr addrspace(1) %p, i32 1 monotonic, align 4
            %umin = atomicrmw umin ptr addrspace(1) %p, i32 1 monotonic, align 4
            %fadd = atomicrmw fadd ptr addrspace(1) %p, float 1.0 monotonic, align 4
            %fsub = atomicrmw fsub ptr addrspace(3) %t, float 1.0 monotonic, align 4
            store atomic i32 1, ptr addrspace(1) %p monotonic, align 4
            store atomic volatile i32 1, ptr addrspace(1) %p monotonic, align 4
            """); metal=v"4.1", air=v"2.9")
        # loads and read-modify-writes are always volatile, stores only when LLVM's are
        trailer = "i32 0, i32 2, i32 0, i1 true)"
        @test @filecheck begin
            @check "call i32 @air.atomic.global.xchg.i32(ptr addrspace(1) %p, i32 1, $trailer"
            @check "call i32 @air.atomic.global.add.s.i32(ptr addrspace(1) %p, i32 1, $trailer"
            @check "call i32 @air.atomic.global.sub.s.i32(ptr addrspace(1) %p, i32 1, $trailer"
            @check "call i32 @air.atomic.global.and.s.i32(ptr addrspace(1) %p, i32 1, $trailer"
            @check "call i32 @air.atomic.global.or.s.i32(ptr addrspace(1) %p, i32 1, $trailer"
            @check "call i32 @air.atomic.global.xor.s.i32(ptr addrspace(1) %p, i32 1, $trailer"
            @check "call i32 @air.atomic.global.max.s.i32(ptr addrspace(1) %p, i32 1, $trailer"
            @check "call i32 @air.atomic.global.min.s.i32(ptr addrspace(1) %p, i32 1, $trailer"
            @check "call i32 @air.atomic.global.max.u.i32(ptr addrspace(1) %p, i32 1, $trailer"
            @check "call i32 @air.atomic.global.min.u.i32(ptr addrspace(1) %p, i32 1, $trailer"
            @check "call float @air.atomic.global.add.f32(ptr addrspace(1) %p, float 1.000000e+00, $trailer"
            @check "call float @air.atomic.local.sub.f32(ptr addrspace(3) %t, float 1.000000e+00, i32 0, i32 1, i32 0, i1 true)"
            @check "call void @air.atomic.global.store.i32(ptr addrspace(1) %p, i32 1, i32 0, i32 2, i32 0, i1 false)"
            @check "call void @air.atomic.global.store.i32(ptr addrspace(1) %p, i32 1, i32 0, i32 2, i32 0, i1 true)"
            # declared like Apple does, with element types for the typed-pointer downgrader
            @check "declare !arg_eltypes [[I32:![0-9]+]] i32 @air.atomic.global.xchg.i32(ptr addrspace(1), i32, i32, i32, i32, i1) [[ATTRS:#[0-9]+]]"
            @check "declare !arg_eltypes [[F32:![0-9]+]] float @air.atomic.global.add.f32"
            @check "attributes [[ATTRS]] = { mustprogress nounwind willreturn }"
            @check "[[I32]] = !{i32 0, i32 0}"
            @check "[[F32]] = !{i32 0, float 0.000000e+00}"
            ir
        end
    end

    @testset "compare-exchange" begin
        # AIR's compare-exchange takes the expected value by reference and returns the old
        # value; like MSL, the success flag compares that with the expected value
        ir = lower_metal_atomics(kernel("""
            %pair = cmpxchg ptr addrspace(1) %p, i32 1, i32 2 acq_rel acquire, align 4
            %weak = cmpxchg weak ptr addrspace(3) %t, i32 1, i32 2 monotonic monotonic, align 4
            %ok = extractvalue { i32, i1 } %pair, 1
            %okw = extractvalue { i32, i1 } %weak, 1
            %both = and i1 %ok, %okw
            store i1 %both, ptr addrspace(1) %p
            """); metal=v"4.1", air=v"2.9")
        @test @filecheck begin
            @check "store i32 1, ptr [[EXP:%.+]], align 4"
            @check_next "[[OLD:%.+]] = call i32 @air.atomic.global.cmpxchg.weak.i32(ptr addrspace(1) %p, ptr [[EXP]], i32 2, i32 4, i32 2, i32 2, i32 3, i1 false)"
            @check_next "icmp eq i32 [[OLD]], 1"
            @check "call i32 @air.atomic.local.cmpxchg.weak.i32(ptr addrspace(3) %t, ptr {{%.+}}, i32 2, i32 0, i32 0, i32 1, i32 0, i1 false)"
            @check "declare !arg_eltypes [[MD:![0-9]+]] i32 @air.atomic.global.cmpxchg.weak.i32(ptr addrspace(1), ptr, i32, i32, i32, i32, i32, i1)"
            @check "[[MD]] = !{i32 0, i32 0, i32 1, i32 0}"
            ir
        end
    end

    @testset "expansions (Metal $metal, AIR $air)" for (metal, air) in targets
        # operations AIR lacks become compare-exchange loops, 8- and 16-bit ones masked
        # operations on the containing 32-bit word
        ir = lower_metal_atomics(kernel("""
            %nand = atomicrmw nand ptr addrspace(1) %p, i32 1 monotonic, align 4
            %fmax = atomicrmw fmax ptr addrspace(1) %p, float 1.0 monotonic, align 4
            %fload = load atomic float, ptr addrspace(1) %p monotonic, align 4
            store atomic float %fload, ptr addrspace(3) %t monotonic, align 4
            %fxchg = atomicrmw xchg ptr addrspace(1) %p, float 1.0 monotonic, align 4
            %tgfadd = atomicrmw fadd ptr addrspace(3) %t, float 1.0 monotonic, align 4
            """); metal, air)
        @test @filecheck begin
            @check_label "define void @f"
            # nand: a loop around a compare-exchange of the computed value
            @check "atomic.global.load.i32"
            @check "atomicrmw.start"
            @check "and i32"
            @check_next "xor i32 {{.+}}, -1"
            @check "atomic.global.cmpxchg.weak.i32"
            # fmax
            @check "atomicrmw.start"
            @check "call float @llvm.maxnum.f32"
            @check "atomic.global.cmpxchg.weak.i32"
            # floating-point loads, stores and exchanges on integers
            @check "atomic.global.load.i32"
            @check_next "bitcast i32 {{.+}} to float"
            @check "bitcast float {{.+}} to i32"
            @check_next "atomic.local.store.i32"
            @check "atomic.global.xchg.i32(ptr addrspace(1) %p, i32 1065353216"
            # threadgroup fadd needs MSL 4.1
            @check cond=(metal >= v"4.1") "call float @air.atomic.local.add.f32"
            @check cond=(metal < v"4.1") "atomic.local.cmpxchg.weak.i32"
            @check_not "atomicrmw {{[a-z]+}} ptr"
            ir
        end

        ir = lower_metal_atomics(kernel("""
            %add8 = atomicrmw add ptr addrspace(1) %p, i8 1 monotonic, align 1
            %or8 = atomicrmw or ptr addrspace(1) %p, i8 1 monotonic, align 1
            %l8 = load atomic i8, ptr addrspace(3) %t monotonic, align 1
            store atomic i16 1, ptr addrspace(1) %p monotonic, align 2
            %c16 = cmpxchg ptr addrspace(1) %p, i16 1, i16 2 monotonic monotonic, align 2
            %h = atomicrmw fadd ptr addrspace(1) %p, half 1.0 monotonic, align 2
            store atomic i8 1, ptr addrspace(3) %t unordered, align 1
            """); metal, air)
        @test @filecheck begin
            @check_label "define void @f"
            # add: masked compare-exchange loop on the containing word, whose address is
            # computed with pointer arithmetic (AIR has no `llvm.ptrmask`)
            @check "ptrtoint ptr addrspace(1) %p to i64"
            @check "and i64 {{.+}}, 3"
            @check "getelementptr i8, ptr addrspace(1) %p, i64 {{%.+}}"
            @check "atomicrmw.start"
            @check "atomic.global.cmpxchg.weak.i32"
            # or: a word-sized or, with the value shifted into place
            @check "[[V:%.+]] = shl i32 1, {{%.+}}"
            @check_next "call i32 @air.atomic.global.or.s.i32(ptr addrspace(1) {{%.+}}, i32 [[V]],"
            # load: a word-sized load, shifted
            @check "call i32 @air.atomic.local.load.i32"
            @check_next "lshr i32"
            @check_next "trunc i32 {{.+}} to i8"
            # store and compare-exchange
            @check "atomic.global.cmpxchg.weak.i32"
            @check "partword.cmpxchg.loop"
            @check "atomic.global.cmpxchg.weak.i32"
            # half-precision add
            @check "fadd half"
            @check "atomic.global.cmpxchg.weak.i32"
            # an unordered store, which becomes a (monotonic) compare-exchange loop
            @check "atomic.local.cmpxchg.weak.i32"
            @check_not "atomicrmw {{[a-z]+}} ptr"
            ir
        end
        @test !occursin(r"ptrmask|inttoptr", ir)
    end

    @testset "64-bit min/max (Metal $metal, AIR $air)" for (metal, air) in targets
        ir = lower_metal_atomics(kernel("""
            %a = atomicrmw umax ptr addrspace(1) %p, i64 1 monotonic, align 8
            %b = atomicrmw umin ptr addrspace(1) %p, i64 1 release, align 8
            """); metal, air)
        trailer(order, flags, volatile) = air >= v"2.9" ?
            "i32 $order, i32 2, i32 $flags, i1 $volatile" : "i32 $order, i32 2, i1 $volatile"
        ordered = metal >= v"4.1"
        @test @filecheck begin
            @check "call void @air.atomic.global.max.u.i64(ptr addrspace(1) %p, i64 1, $(trailer(0, 0, true)))"
            @check cond=!ordered "call void @air.atomic.fence(i32 3, i32 5, i32 2)"
            @check "call void @air.atomic.global.min.u.i64(ptr addrspace(1) %p, i64 1, $(ordered ? trailer(3, 3, true) : trailer(0, 0, true)))"
            ir
        end
    end

    @testset "thread-private memory" begin
        # atomics on the thread's stack (e.g. from `AllocOpt`) become plain accesses, whatever
        # their ordering, operation or size (GPUCompiler.jl#934)
        ir = lower_metal_atomics(kernel("""
            %slot = alloca i64, align 8
            %hi = getelementptr inbounds i32, ptr %slot, i64 1
            store i32 0, ptr %slot, align 4
            %pair = cmpxchg ptr %slot, i32 0, i32 1 seq_cst monotonic, align 4
            %fadd = atomicrmw fadd ptr %hi, float 1.0 seq_cst, align 4
            %sel = select i1 %c, ptr %slot, ptr %hi
            %umax = atomicrmw umax ptr %sel, i32 2 acquire, align 4
            %wide = load atomic i64, ptr %slot seq_cst, align 8
            store atomic volatile i64 %wide, ptr %slot release, align 8
            %old = extractvalue { i32, i1 } %pair, 0
            store i32 %old, ptr addrspace(1) %p
            """; args="ptr addrspace(1) %p, i1 %c"); metal=v"3.2", air=v"2.7")
        @test @filecheck begin
            @check_label "define void @f"
            # compare-exchange
            @check "[[OLD:%.+]] = load i32, ptr %slot, align 4"
            @check_next "[[OK:%.+]] = icmp eq i32 [[OLD]], 0"
            @check_next "[[NEW:%.+]] = select i1 [[OK]], i32 1, i32 [[OLD]]"
            @check_next "store i32 [[NEW]], ptr %slot, align 4"
            # read-modify-write, also through a select of stack pointers
            @check "load float, ptr %hi, align 4"
            @check_next "fadd float"
            @check_next "store float"
            @check "load i32, ptr %sel, align 4"
            @check_next "icmp ugt i32"
            @check_next "select i1"
            @check_next "store i32"
            # 64-bit loads and stores
            @check "load i64, ptr %slot, align 8"
            @check_next "store volatile i64 {{%.+}}, ptr %slot, align 8"
            @check_not "air.atomic"
            ir
        end

        # also through phis of stack pointers
        ir = lower_metal_atomics(kernel("""
            %a = alloca i32, align 4
            %b = alloca i32, align 4
            br i1 %c, label %l, label %r
          l:
            br label %m
          r:
            br label %m
          m:
            %phi = phi ptr [ %a, %l ], [ %b, %r ]
            %x = atomicrmw add ptr %phi, i32 1 monotonic, align 4
            """; args="i1 %c"); metal=v"4.1", air=v"2.9")
        @test occursin("load i32, ptr %phi", ir)
        @test !occursin("air.atomic", ir)
    end

    @testset "unsupported atomics" begin
        for (body, reason) in (
                ("%a = atomicrmw add ptr %g, i32 1 monotonic, align 4",
                 "atomic operation in address space 0"),
                ("%a = atomicrmw add ptr addrspace(2) %c, i32 1 monotonic, align 4",
                 "atomic operation in address space 2"),
                ("%a = atomicrmw add ptr addrspace(1) %p, i64 1 monotonic, align 8",
                 "64-bit atomic operation"),
                ("%a = atomicrmw umax ptr addrspace(1) %p, i64 1 monotonic, align 8\nstore i64 %a, ptr addrspace(1) %p",
                 "64-bit atomic operation"),
                ("%a = load atomic i64, ptr addrspace(1) %p monotonic, align 8",
                 "64-bit atomic operation"),
                ("%a = load atomic ptr, ptr addrspace(1) %p acquire, align 8",
                 "64-bit atomic operation"),
                ("%a = atomicrmw fadd ptr addrspace(1) %p, double 1.0 monotonic, align 8",
                 "64-bit atomic operation"),
                ("%a = atomicrmw add ptr addrspace(3) %t, i64 1 monotonic, align 8",
                 "64-bit atomic operation"),
                ("%a = atomicrmw add ptr addrspace(1) %p, i32 1 monotonic, align 2",
                 "misaligned atomic operation"),
                ("%a = atomicrmw add ptr addrspace(1) %p, i32 1 syncscope(\"agent\") monotonic, align 4",
                 "synchronization scope \"agent\""),
                # memory that is unknown, repeated or out of order
                ("%a = atomicrmw add ptr addrspace(1) %p, i32 1 syncscope(\"device-mem-texture\") release, align 4",
                 "synchronization scope \"device-mem-texture\""),
                ("%a = atomicrmw add ptr addrspace(1) %p, i32 1 syncscope(\"device-mem-global+global\") release, align 4",
                 "synchronization scope \"device-mem-global+global\""),
                ("fence syncscope(\"workgroup-mem-local+global\") release",
                 "synchronization scope \"workgroup-mem-local+global\""),
                ("fence syncscope(\"device-mem-none+global\") release",
                 "synchronization scope \"device-mem-none+global\""),
                ("fence syncscope(\"agent-mem-global\") release",
                 "synchronization scope \"agent-mem-global\""),
                # a pointer that may not be on the stack
                ("%s = alloca i32, align 4\n%m = select i1 %b, ptr %s, ptr %g\n%a = atomicrmw add ptr %m, i32 1 monotonic, align 4",
                 "atomic operation in address space 0"),
            )
            errors = lower_metal_atomics(kernel(body; args="ptr addrspace(1) %p, ptr addrspace(3) %t, ptr %g, ptr addrspace(2) %c, i1 %b");
                                         metal=v"4.1", air=v"2.9")
            @test occursin(reason, errors)
        end
        # without fences, ordered atomics need MSL 4.1; with them, MSL 3.2
        @test occursin("ordered atomic operation",
                       lower_metal_atomics(kernel("%a = atomicrmw add ptr addrspace(1) %p, i32 1 seq_cst, align 4");
                                           metal=v"3.1", air=v"2.6"))
        # and so do fences that order specific memory
        @test occursin("fence that orders specific memory",
                       lower_metal_atomics(kernel("fence syncscope(\"device-mem-global\") seq_cst");
                                           metal=v"3.1", air=v"2.6"))
        @test !occursin("fence that orders specific memory",
                        lower_metal_atomics(kernel("fence syncscope(\"device\") seq_cst");
                                            metal=v"3.1", air=v"2.6"))
    end

    @testset "unsupported atomics without validation" begin
        # the lowering reports them too, instead of selecting AIR intrinsics that don't exist
        source = methodinstance(typeof(identity), Tuple{Int}, Base.get_world_counter())
        target = MetalCompilerTarget(; macos=v"27", metal=v"4.1", air=v"2.9")
        job = CompilerJob(source, CompilerConfig(target, Metal.CompilerParams(); kernel=true))
        Context(; opaque_pointers=true) do ctx
            mod = parse(LLVM.Module, kernel("""
                %a = atomicrmw add ptr addrspace(1) %p, i64 1 monotonic, align 8
                %b = atomicrmw add ptr addrspace(1) %p, i32 1 monotonic, align 4
                """))
            err = try
                GPUCompiler.lower_atomics!(job, mod)
                nothing
            catch err
                err
            end
            @test err isa GPUCompiler.InvalidIRError
            @test startswith(only(err.errors)[1], "64-bit atomic operation")
        end

        # e.g. when reflecting, which compiles without validation
        function kernel64(p::Core.LLVMPtr{Int64,1})
            Core.Intrinsics.atomic_pointerset(reinterpret(Ptr{Int64}, p), 1, :monotonic)
            return
        end
        source = methodinstance(typeof(kernel64), Tuple{Core.LLVMPtr{Int64,1}},
                                Base.get_world_counter())
        job = CompilerJob(source, CompilerConfig(target, Metal.CompilerParams(); kernel=true))
        @test occursin("store atomic i64", sprint(io -> GPUCompiler.code_llvm(io, job)))
        @test_throws GPUCompiler.InvalidIRError GPUCompiler.code_native(devnull, job)
    end

    # end-to-end, from Julia code emitting LLVM atomics (like UnsafeAtomics does), which also
    # exercises typed pointers on Julia versions that still use them
    mod = @eval module $(gensym())
        using LLVM, LLVM.IR, LLVM.Build, LLVM.Interop
        @llvmgenerated builder function atomic_rmw(ptr::Core.LLVMPtr{T,A}, val::T,
                                                   ::Val{op})::T where {T,A,op}
            T_val = convert(LLVMType, T)
            typed_ptr = bitcast!(builder, ptr, LLVM.PointerType(T_val, A))
            atomic_rmw!(builder, op, typed_ptr, val,
                        LLVM.AtomicOrdering.SequentiallyConsistent,
                        SyncScope("device"))
        end
        function kernel(p::Core.LLVMPtr{Int32,1}, b::Core.LLVMPtr{UInt8,1},
                        f::Core.LLVMPtr{Float32,1})
            x = atomic_rmw(p, Int32(1), Val(LLVM.AtomicRMWBinOp.Add))
            y = atomic_rmw(b, UInt8(1), Val(LLVM.AtomicRMWBinOp.Add))
            z = atomic_rmw(f, 1f0, Val(LLVM.AtomicRMWBinOp.FMax))
            unsafe_store!(p, x + y + reinterpret(Int32, z))
            return
        end
    end
    @testset "end-to-end (Metal $metal, AIR $air)" for (metal, air) in targets
        source = methodinstance(typeof(mod.kernel),
                                Tuple{Core.LLVMPtr{Int32,1},Core.LLVMPtr{UInt8,1},
                                      Core.LLVMPtr{Float32,1}},
                                Base.get_world_counter())
        target = MetalCompilerTarget(; macos=v"27", metal, air)
        job = CompilerJob(source, CompilerConfig(target, Metal.CompilerParams(); kernel=true))
        llvm = sprint(io -> GPUCompiler.code_llvm(io, job; dump_module=true))
        @test occursin("atomicrmw add", llvm)
        @test occursin("atomicrmw fmax", llvm)
        asm = sprint(io -> GPUCompiler.code_native(io, job; dump_module=true))
        @test occursin("@air.atomic.global.add.s.i32", asm)
        @test occursin("@air.atomic.global.cmpxchg.weak.i32", asm)
        @test occursin("@air.atomic.fence", asm) == (metal < v"4.1")
        @test !occursin(r"(atomicrmw|cmpxchg|load atomic|store atomic) ", asm)
    end
end

@testset "atomics on thread-private objects" begin
    # GPUCompiler.jl#934: `AllocOpt` moves a non-escaping object with `@atomic` fields to the
    # stack, keeping its compare-exchange loops, which Metal cannot express. From Julia 1.13,
    # `@atomic` modifications are calls to `julia.atomicmodify`, which `AllocOpt` treats as
    # an escape, so the object stays on the heap (the "thread-private memory" testset covers
    # the lowering on every version).
    @static if VERSION < v"1.13-"
        mod = @eval module $(gensym())
            mutable struct Acc
                @atomic n::Int32
                @atomic x::Float32
            end
            function kernel(out::Core.LLVMPtr{Float32,1}, x::Float32)
                acc = Acc(0, 0f0)
                @atomic acc.n += Int32(1)
                @atomic acc.x += x
                unsafe_store!(out, (@atomic acc.n) + (@atomic acc.x))
                return
            end
        end
        source = methodinstance(typeof(mod.kernel), Tuple{Core.LLVMPtr{Float32,1}, Float32},
                                Base.get_world_counter())
        target = MetalCompilerTarget(; macos=v"15", metal=v"3.2", air=v"2.7")
        job = CompilerJob(source, CompilerConfig(target, Metal.CompilerParams(); kernel=true))
        # (JuliaIR's port of `AllocOpt` removes the object altogether)
        @test @filecheck begin
            @check cond=!llvmgpu "alloca"
            @check cond=!llvmgpu "cmpxchg"
            @check_not cond=llvmgpu "cmpxchg"
            GPUCompiler.code_llvm(job; dump_module=true)
        end
        @test @filecheck begin
            @check_not "cmpxchg"
            @check_not "air.atomic"
            GPUCompiler.code_native(job; dump_module=true)
        end
    end
end

@testset "fence lowering" begin
    orders = [("acquire", 2), ("release", 3), ("acq_rel", 4), ("seq_cst", 5)]
    scopes = [("", 2), ("syncscope(\"singlethread\") ", 0),
              ("syncscope(\"workgroup\") ", 1),
              (raw"syncscope(\"fence acquire\22\5C\0A\") ", 2)]
    metadata = ("", ", !dbg !3, !annotation !4")
    fences_ir = join(["fence $scope$order$md" for (order, _) in orders
                     for (scope, _) in scopes for md in metadata], "\n")
    ir = """
        define void @f() !dbg !2 {\n$fences_ir\nret void\n}
        !llvm.dbg.cu = !{!0}
        !llvm.module.flags = !{!5}
        !0 = distinct !DICompileUnit(language: DW_LANG_C, file: !1, producer: "GPUCompiler", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
        !1 = !DIFile(filename: "fence.jl", directory: "/")
        !2 = distinct !DISubprogram(name: "f", scope: !1, file: !1, line: 1, type: !6, spFlags: DISPFlagDefinition, unit: !0)
        !3 = !DILocation(line: 2, column: 1, scope: !2)
        !4 = !{!"fence seq_cst"}
        !5 = !{i32 2, !"Debug Info Version", i32 3}
        !6 = !DISubroutineType(types: !7)
        !7 = !{}
        """
    fence_job(metal) = let
        source = methodinstance(typeof(identity), Tuple{Int}, Base.get_world_counter())
        target = MetalCompilerTarget(; macos=v"27", metal, air=v"2.9")
        CompilerJob(source, CompilerConfig(target, Metal.CompilerParams(); kernel=true))
    end
    fences(mod) = [i for f in mod.functions for bb in f.blocks for i in bb.instructions
                   if i isa LLVM.FenceInst]

    @testset "Metal $metal, existing declaration: $declared" for
            metal in (v"3.1", v"3.2", v"4.0", v"4.1"), declared in (false, true)
        Context() do ctx
            decl = declared ? "declare void @air.atomic.fence(i32, i32, i32)\n" : ""
            mod = parse(LLVM.Module, decl * ir)
            original = string(mod)
            @test length(fences(mod)) == length(orders) * length(scopes) * length(metadata)
            @test GPUCompiler.lower_fences!(fence_job(metal), mod) == (metal >= v"3.2")
            @test (verify(mod); true)
            if metal < v"3.2"
                @test string(mod) == original
            else
                @test isempty(fences(mod))
                calls = [m.match for m in eachmatch(r"call void @air.atomic.fence\([^\n]+\)", string(mod))]
                expected = ["call void @air.atomic.fence(i32 3, i32 $(metal < v"4.1" ? 5 : order), i32 $scope)"
                            for (_, order) in orders for (_, scope) in scopes for _ in metadata]
                @test calls == expected
                @test count("declare void @air.atomic.fence(", string(mod)) == 1
            end
            @test !GPUCompiler.lower_fences!(fence_job(metal), mod)
        end
    end

    # scopes without an MSL equivalent are rejected, not guessed
    Context() do ctx
        mod = parse(LLVM.Module, """
            define void @f() {
              fence syncscope("block") seq_cst
              ret void
            }
            """)
        errors = GPUCompiler.validate_ir(fence_job(v"4.1"), mod)
        @test only(errors)[1] == "fence with synchronization scope \"block\""
    end

    # end-to-end: Julia's `atomic_fence` intrinsic must not reach the AIR as a bare `fence`
    # (Julia 1.14 added a syncscope argument to the intrinsic, JuliaLang/julia#60311)
    function kernel(p::Core.LLVMPtr{Int32,1})
        Core.Intrinsics.atomic_pointerset(reinterpret(Ptr{Int32}, p), Int32(1), :monotonic)
        @static if VERSION >= v"1.14.0-DEV.1371"
            Core.Intrinsics.atomic_fence(:release, :system)
        else
            Core.Intrinsics.atomic_fence(:release)
        end
        return
    end
    source = methodinstance(typeof(kernel), Tuple{Core.LLVMPtr{Int32,1}}, Base.get_world_counter())
    target = MetalCompilerTarget(; macos=v"27", metal=v"4.1", air=v"2.9")
    config = CompilerConfig(target, Metal.CompilerParams(); kernel=true)
    job = CompilerJob(source, config)

    llvm_ir = sprint(io->GPUCompiler.code_llvm(io, job; dump_module=true))
    @test occursin("fence release", llvm_ir)

    air = sprint(io->GPUCompiler.code_native(io, job; dump_module=true))
    @test !occursin(r"^\s*fence "m, air)
    @test occursin("call void @air.atomic.fence(i32 3, i32 3, i32 2)", air)
end

@testset "floating-point atomics on Apple10" begin
    # the macOS 26 compiler for Apple10 GPUs crashes on a floating-point add or subtract on
    # device memory that a release fence precedes, like the fences that implement ordered
    # operations below MSL 4.1, so those become compare-exchange loops there (see
    # `metal_atomic_action`)
    ir(op, order; fence="") = """
        define void @f(float addrspace(1)* %p, float %v) {
          $fence
          %old = atomicrmw $op float addrspace(1)* %p, float %v $order, align 4
          ret void
        }
        """
    function lower(macos, metal, apple_family, fastmath, ir)
        Context() do ctx
            mod = parse(LLVM.Module, ir)
            source = methodinstance(typeof(identity), Tuple{Int}, Base.get_world_counter())
            air = metal >= v"4.1" ? v"2.9" : v"2.8"
            target = MetalCompilerTarget(; macos, metal, air, apple_family, fastmath)
            job = CompilerJob(source, CompilerConfig(target, Metal.CompilerParams(); kernel=true))
            @test GPUCompiler.lower_atomics!(job, mod)
            @test (verify(mod); true)
            string(mod)
        end
    end
    native(op) = "@air.atomic.global.$(op == "fadd" ? "add" : "sub").f32("
    cas = "@air.atomic.global.cmpxchg.weak.i32("

    @testset "$op $order" for op in ("fadd", "fsub"),
                              order in ("monotonic", "acquire", "release", "acq_rel", "seq_cst")
        # Apple10 and unknown GPUs on macOS 26: compare-exchange loops, whatever the ordering
        # (a fence from elsewhere may precede a relaxed operation)
        for apple_family in (10, nothing)
            air = lower(v"26", v"4.0", apple_family, false, ir(op, order))
            @test !occursin(native(op), air)
            @test occursin(cas, air)
        end
        # other GPUs, fast math, and the macOS 27 compiler (also when it compiles for an older
        # MSL, with fences) keep the native operation
        for (macos, metal, apple_family, fastmath) in ((v"26", v"4.0", 9, false),
                                                       (v"26", v"4.0", 10, true),
                                                       (v"27", v"4.1", 10, false),
                                                       (v"27", v"4.0", 10, false))
            air = lower(macos, metal, apple_family, fastmath, ir(op, order))
            @test occursin(native(op), air)
            @test !occursin(cas, air)
        end
    end

    # the fence that triggers the crash can precede a relaxed operation
    air = lower(v"26", v"4.0", 10, false, ir("fadd", "monotonic"; fence="fence release"))
    @test occursin("fence release", air)   # `lower_fences!` turns it into a call later
    @test occursin(cas, air)
    @test !occursin(native("fadd"), air)
end

# byval lowering must strip the (non-IPO-safe) Julia const-region metadata off loads derived
# from the materialized argument; check the helper walks gep/addrspacecast chains and removes it.
@testset "const-region metadata stripping for materialized args" begin
    Context() do ctx
        ir = """
        define i64 @f([3 x i64] addrspace(11)* %arg, i64 addrspace(11)* %other) {
        entry:
          %arg.gep = getelementptr inbounds [3 x i64], [3 x i64] addrspace(11)* %arg, i64 0, i64 0
          %arg.load = load i64, i64 addrspace(11)* %arg.gep, align 8, !tbaa !0, !invariant.load !3, !alias.scope !4, !noalias !7
          %other.load = load i64, i64 addrspace(11)* %other, align 8, !tbaa !0, !invariant.load !3, !alias.scope !4, !noalias !7
          %sum = add i64 %arg.load, %other.load
          ret i64 %sum
        }

        !0 = !{!1, !1, i64 0}
        !1 = !{!"jtbaa_const", !2, i64 0}
        !2 = !{!"jtbaa"}
        !3 = !{}
        !4 = !{!5}
        !5 = !{!"jnoalias_const", !6}
        !6 = !{!"jnoalias"}
        !7 = !{!8}
        !8 = !{!"jnoalias_stack", !6}
        """
        mod = parse(LLVM.Module, ir)
        insts() = [i for f in mod.functions for bb in f.blocks for i in bb.instructions]
        load(name) = only(i for i in insts() if i isa LLVM.LoadInst && i.name == name)

        f = only(mod.functions)
        arg_load = load("arg.load")
        other_load = load("other.load")
        stripped_metadata = (LLVM.MD_invariant_load, LLVM.MD_tbaa,
                             LLVM.MD_alias_scope, LLVM.MD_noalias)

        @test all(kind -> haskey(arg_load.metadata, kind), stripped_metadata)

        # strip uses derived from the first argument only
        GPUCompiler.strip_julia_const_region_metadata_from_derived_uses!(f.parameters[1])

        @test all(kind -> !haskey(arg_load.metadata, kind), stripped_metadata)
        @test all(kind -> haskey(other_load.metadata, kind), stripped_metadata)
        @test (verify(mod); true)
    end
end

end

@testset "Int128 layout" begin
    # Metal has no Int128 values, but kernels can index arrays of structs that contain one,
    # which need the host's stride (Julia aligns Int128 to 16 bytes since 1.12)
    mod = @eval module $(gensym())
        struct S
            a::Int8
            b::Int128
        end
    end
    target = MetalCompilerTarget(; macos=v"12.2", metal=v"3.0", air=v"3.0")
    @dispose ctx=Context() dl=LLVM.DataLayout(GPUCompiler.llvm_datalayout(target)) begin
        @testset "$T" for T in (Int128, mod.S, Tuple{Int32,Int128}, NTuple{2,mod.S})
            @test host_layout(dl, T)
        end
    end
end
