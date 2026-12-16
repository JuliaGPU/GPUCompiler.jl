# Jobs that declare a `compiler_world` run the compiler in that world, ignoring methods added
# to the compiler later, while the code they compile is still looked up in `job.world`.

module WorldBackend
    using GPUCompiler

    # a back-end whose compiler runs in the world it was loaded in, and one without
    struct FrozenParams <: AbstractCompilerParams end
    struct AmbientParams <: AbstractCompilerParams end
    const FrozenJob = CompilerJob{NativeCompilerTarget,FrozenParams}
    const AmbientJob = CompilerJob{NativeCompilerTarget,AmbientParams}
    const AnyJob = CompilerJob{NativeCompilerTarget,<:Union{FrozenParams,AmbientParams}}

    const world = GPUCompiler.FrozenWorld()
    GPUCompiler.compiler_world(@nospecialize(job::FrozenJob)) = world

    # on macOS and Windows, a safepoint loads the GC stack through a call that the IR
    # validation of `compile` rejects
    GPUCompiler.can_safepoint(@nospecialize(job::AnyJob)) = false

    module Runtime end
    GPUCompiler.runtime_module(@nospecialize(job::AnyJob)) = Runtime

    import ..GPUCompiler: deferred_codegen
    child(p) = (unsafe_store!(p, 1); return)
    function parent(p)
        unsafe_store!(Ptr{Ptr{Cvoid}}(p), deferred_codegen(Val(typeof(child)), Val(Tuple{Ptr{Int}})))
        return
    end

    # a request for a job that a back-end registered
    const registered_id = typemin(Int) + 4242
    registered(p) = (unsafe_store!(p, ccall("extern deferred_codegen", llvmcall, Ptr{Cvoid},
                                            (Int,), registered_id)); return)

    echo(job, x; y) = (job, x, y)

    # a compiler stage calling a method of the compiler, which is extended later
    hook(job) = 1
    stage(job) = hook(job) + 1
    launch(job) = GPUCompiler.invoke_compiler(stage, job)::Int
    # like GPUCompiler's own entry points, which don't specialize on the job
    launch_any(@nospecialize(job::CompilerJob)) = GPUCompiler.invoke_compiler(stage, job)::Int
    launch_ref(r::Ref{CompilerJob}) = GPUCompiler.invoke_compiler(stage, r[])::Int

    function create_job(Params, f, tt; jlruntime=true, kwargs...)
        config = CompilerConfig(NativeCompilerTarget(; jlruntime), Params();
                                kernel=false, kwargs...)
        CompilerJob(methodinstance(typeof(f), tt), config)
    end
end

GPUCompiler.freeze!(WorldBackend.world)

function specialization(f, tt)
    sig = Tuple{typeof(f), tt.parameters...}
    for mi in Base.specializations(only(methods(f)))
        mi.specTypes == sig && return mi
    end
    error("no specialization of $f for $tt")
end

# a caller of the compiler that is compiled while few back-ends declare a compiler world, so
# that inference could have taken all their methods into account
const launch_any_ci = let job = WorldBackend.create_job(WorldBackend.FrozenParams, identity,
                                                        Tuple{Int})
    WorldBackend.launch_any(job)
    specialization(WorldBackend.launch_any, Tuple{CompilerJob}).cache
end

# a back-end that is used before it is frozen, like in a precompilation workload
module LazyBackend
    using GPUCompiler
    struct Params <: AbstractCompilerParams end
    const Job = CompilerJob{NativeCompilerTarget,Params}
    const world = GPUCompiler.FrozenWorld()
    GPUCompiler.compiler_world(@nospecialize(job::Job)) = world
    @inline stage(job) = Int(job.world) + 1
    launch(job) = GPUCompiler.invoke_compiler(stage, job)::Int
end

# methods added to the compiler after that world, by other packages or with Revise
const late_calls = Ref(0)
const late_config_calls = Ref(0)
function GPUCompiler.get_interpreter(@nospecialize(job::WorldBackend.AnyJob))
    late_calls[] += 1
    @invoke GPUCompiler.get_interpreter(job::CompilerJob)
end
function GPUCompiler.cache_owner(target::NativeCompilerTarget,
                                 params::Union{WorldBackend.FrozenParams,WorldBackend.AmbientParams},
                                 always_inline::Bool)
    late_config_calls[] += 1
    @invoke GPUCompiler.cache_owner(target::GPUCompiler.AbstractCompilerTarget,
                                    params::GPUCompiler.AbstractCompilerParams,
                                    always_inline::Bool)
end
function GPUCompiler.finish_ir!(@nospecialize(job::WorldBackend.AnyJob), mod::LLVM.Module,
                                entry::LLVM.Function)
    late_calls[] += 1
    @invoke GPUCompiler.finish_ir!(job::CompilerJob, mod::LLVM.Module, entry::LLVM.Function)
end

# a back-end loaded later, with a compiler world of its own, which compiles deferred jobs
module LateBackend
    using GPUCompiler, LLVM
    struct Params <: AbstractCompilerParams end
    const Job = CompilerJob{NativeCompilerTarget,Params}
    const world = GPUCompiler.FrozenWorld()
    GPUCompiler.compiler_world(@nospecialize(job::Job)) = world
    const prepared = Ref(0)
    const finished = Ref(0)
    GPUCompiler.prepare_job!(@nospecialize(job::Job)) = (prepared[] += 1; return)
    function GPUCompiler.finish_ir!(@nospecialize(job::Job), mod::LLVM.Module,
                                    entry::LLVM.Function)
        finished[] += 1
        @invoke GPUCompiler.finish_ir!(job::CompilerJob, mod::LLVM.Module, entry::LLVM.Function)
    end
end
GPUCompiler.freeze!(LateBackend.world)

# a back-end whose kernels get a kernel state argument only from a method defined after its
# compiler world. GPUCompiler adds that argument in custom LLVM passes, which LLVM.jl calls
# from C, and which therefore have to run in the compiler world too.
module StateBackend
    using GPUCompiler
    struct FrozenParams <: AbstractCompilerParams end
    struct AmbientParams <: AbstractCompilerParams end
    const FrozenJob = CompilerJob{NativeCompilerTarget,FrozenParams}
    const AnyJob = CompilerJob{NativeCompilerTarget,<:Union{FrozenParams,AmbientParams}}
    const world = GPUCompiler.FrozenWorld()
    GPUCompiler.compiler_world(@nospecialize(job::FrozenJob)) = world
    GPUCompiler.can_safepoint(@nospecialize(job::AnyJob)) = false
    kernel(p) = (unsafe_store!(p, 1); return)
    function create_job(Params)
        config = CompilerConfig(NativeCompilerTarget(; jlruntime=true), Params(); kernel=true)
        CompilerJob(methodinstance(typeof(kernel), Tuple{Ptr{Int}}), config)
    end
end
GPUCompiler.freeze!(StateBackend.world)
GPUCompiler.kernel_state_type(@nospecialize(job::StateBackend.AnyJob)) = Int32

# types defined after the compiler world, whose printing needs late methods too
@enum Flavor Vanilla Chocolate
struct Cone{F}
    scoops::Vector{Float32}
end
cone_kernel(c) = nothing
flavor_kernel() = Val(Chocolate)
flavor_global = identity
flavor_call() = (flavor_global(Val(Vanilla)); return)

# an IO type defined after the compiler world
struct LateIO <: IO
    buf::IOBuffer
end
Base.unsafe_write(io::LateIO, p::Ptr{UInt8}, n::UInt) = unsafe_write(io.buf, p, n)
Base.write(io::LateIO, x::UInt8) = write(io.buf, x)

# the number of calls to late methods while calling `f`. deferred jobs are nested in the
# latest world, which constructs their config there, so that can be left out.
function count_late(f; config::Bool=true)
    late_calls[] = 0
    late_config_calls[] = 0
    f()
    late_calls[] + (config ? late_config_calls[] : 0)
end

const entry_points = [
    "compile" => job -> JuliaContext(ctx -> GPUCompiler.compile(:asm, job)),
    "precompile" => job -> precompile(job),
    "code_typed" => job -> GPUCompiler.code_typed(job),
    "code_warntype" => job -> GPUCompiler.code_warntype(devnull, job),
    "code_llvm" => job -> GPUCompiler.code_llvm(devnull, job),
    "code_native" => job -> GPUCompiler.code_native(devnull, job),
    "@device_code_llvm" => job -> (GPUCompiler.@device_code_llvm io=devnull begin
        JuliaContext(ctx -> GPUCompiler.compile(:llvm, job))
    end),
]

@testset "compiler world" begin
    f(x) = x + 1
    frozen = WorldBackend.create_job(WorldBackend.FrozenParams, f, Tuple{Int})
    ambient = WorldBackend.create_job(WorldBackend.AmbientParams, f, Tuple{Int})

    @testset "$name" for (name, entry) in entry_points
        @test count_late(() -> entry(frozen)) == 0
        @test count_late(() -> entry(ambient)) > 0
    end

    @testset "printing to a late IO" begin
        for code in (GPUCompiler.code_llvm, GPUCompiler.code_native,
                     GPUCompiler.code_warntype)
            io = LateIO(IOBuffer())
            code(io, frozen)
            @test !isempty(take!(io.buf))
        end
    end

    @testset "user code is compiled in the job's world" begin
        g(x) = x * 3
        job = WorldBackend.create_job(WorldBackend.FrozenParams, g, Tuple{Int})
        @test occursin("mul i$(Sys.WORD_SIZE)", sprint(io -> GPUCompiler.code_llvm(io, job)))
        @test only(GPUCompiler.code_typed(job)).second == Int
    end

    @testset "deferred jobs" begin
        # a child of the same back-end
        for (Params, frozen) in ((WorldBackend.FrozenParams, true),
                                 (WorldBackend.AmbientParams, false))
            job = WorldBackend.create_job(Params, WorldBackend.parent, Tuple{Ptr{Int}};
                                          kernel=true)
            ir = ""
            calls = count_late(; config=false) do
                ir = sprint(io -> GPUCompiler.code_llvm(io, job; dump_module=true, debuginfo=:none))
            end
            @test !occursin("deferred_codegen", ir)
            @test (calls == 0) == frozen
        end

        # a child kernel of a back-end that was loaded later: its compiler is looked up in
        # the latest world, and runs in its own world
        child = WorldBackend.create_job(LateBackend.Params, WorldBackend.child, Tuple{Ptr{Int}};
                                        kernel=true)
        GPUCompiler.deferred_codegen_jobs[WorldBackend.registered_id] = child
        try
            job = WorldBackend.create_job(WorldBackend.FrozenParams, WorldBackend.registered,
                                          Tuple{Ptr{Ptr{Cvoid}}})
            ir = sprint(io -> GPUCompiler.code_llvm(io, job; dump_module=true, debuginfo=:none))
            @test !occursin("deferred_codegen", ir)
            @test LateBackend.prepared[] > 0
            @test LateBackend.finished[] > 0
        finally
            delete!(GPUCompiler.deferred_codegen_jobs, WorldBackend.registered_id)
        end
    end

    # errors about user code are formatted in the latest world
    @testset "error messages" begin
        job = WorldBackend.create_job(WorldBackend.FrozenParams, cone_kernel,
                                      Tuple{Cone{Vanilla}}; kernel=true)
        err = try
            JuliaContext(ctx -> GPUCompiler.compile(:llvm, job))
        catch err
            err
        end
        @test err isa GPUCompiler.KernelError
        @test occursin(r"Cone{.*Vanilla}", err.help)

        job = WorldBackend.create_job(WorldBackend.FrozenParams, flavor_kernel, Tuple{};
                                      kernel=true)
        err = try
            JuliaContext(ctx -> GPUCompiler.compile(:llvm, job))
        catch err
            err
        end
        @test err isa GPUCompiler.KernelError
        @test occursin(r"Val{.*Chocolate}", err.message)

        # the explanation of an IR error refers to the user's code
        job = WorldBackend.create_job(WorldBackend.FrozenParams, flavor_call, Tuple{};
                                      kernel=true, jlruntime=false)
        err = try
            JuliaContext(ctx -> GPUCompiler.compile(:llvm, job))
        catch err
            err
        end
        @test err isa GPUCompiler.InvalidIRError
        @test any(e -> contains(first(e), r"Val{.*Vanilla}"), values(err.explanations))
    end

    @testset "invoke_compiler" begin
        @test GPUCompiler.invoke_compiler(WorldBackend.echo, frozen, 1; y=2) ==
              (frozen, 1, 2)
        # functions defined later don't exist in the compiler world
        late_echo(job) = job
        @test_throws MethodError GPUCompiler.invoke_compiler(late_echo, frozen)
        @test GPUCompiler.invoke_compiler(late_echo, ambient) === ambient
    end

    @testset "invoke_frozen" begin
        @test GPUCompiler.invoke_frozen(WorldBackend.echo, WorldBackend.world, nothing, 1;
                                        y=2) == (nothing, 1, 2)
        late_echo(x) = x
        @test_throws MethodError GPUCompiler.invoke_frozen(late_echo, WorldBackend.world, 1)
        # a world that isn't frozen yet is the caller's
        @test GPUCompiler.invoke_frozen(late_echo, GPUCompiler.FrozenWorld(), 1) == 1
    end

    # callers of the compiler must not depend on it through inference, or methods added to
    # the compiler later would invalidate them
    @testset "invalidation" begin
        @test WorldBackend.launch(frozen) == 2
        @test WorldBackend.launch(ambient) == 2
        @test WorldBackend.launch_any(frozen) == 2
        @test WorldBackend.launch_ref(Ref{CompilerJob}(frozen)) == 2
        cis = [specialization(WorldBackend.launch, Tuple{typeof(frozen)}).cache,
               specialization(WorldBackend.launch, Tuple{typeof(ambient)}).cache,
               specialization(WorldBackend.launch_any, Tuple{CompilerJob}).cache,
               launch_any_ci,
               specialization(WorldBackend.launch_ref, Tuple{Base.RefValue{CompilerJob}}).cache]
        old_world = Base.get_world_counter()
        @eval WorldBackend hook(@nospecialize(job::AnyJob)) = 2
        # and neither must another back-end that declares its compiler world
        @eval begin
            struct LateParams <: AbstractCompilerParams end
            GPUCompiler.compiler_world(
                @nospecialize(job::CompilerJob{NativeCompilerTarget,LateParams})) =
                WorldBackend.world
        end
        for ci in cis
            @test ci.max_world == typemax(UInt)
        end
        @test Base.invokelatest(WorldBackend.launch, frozen) == 2
        @test Base.invokelatest(WorldBackend.launch, ambient) == 3
        # without a compiler world, the compiler runs in the caller's world, also if that
        # is older than the latest one
        @test Base.invoke_in_world(old_world, WorldBackend.launch, ambient) == 2
    end

    # the compiler is called the same way before and after the world is frozen, so code
    # compiled before, e.g. by a precompilation workload, is used afterwards
    @testset "compiled before freezing" begin
        lazy = WorldBackend.create_job(LazyBackend.Params, f, Tuple{Int})
        LazyBackend.launch(lazy)
        mi = specialization(LazyBackend.stage, Tuple{typeof(lazy)})
        entry = mi.cache.invoke
        @test entry != C_NULL
        GPUCompiler.freeze!(LazyBackend.world)
        LazyBackend.launch(lazy)
        @test mi.cache.invoke == entry
    end

    @testset "LLVM passes" begin
        entry_params(job) = JuliaContext() do ctx
            ir, meta = GPUCompiler.compile(:llvm, job)
            string.(LLVM.value_type.(LLVM.parameters(meta.entry)))
        end
        frozen_kernel = StateBackend.create_job(StateBackend.FrozenParams)
        ambient_kernel = StateBackend.create_job(StateBackend.AmbientParams)
        @test !("i32" in entry_params(frozen_kernel))
        @test "i32" in entry_params(ambient_kernel)
    end

    @testset "unfreeze_compiler!" begin
        try
            GPUCompiler.unfreeze_compiler!()
            @test count_late(() -> GPUCompiler.code_llvm(devnull, frozen)) > 0
            @test Base.invokelatest(WorldBackend.launch, frozen) == 3
            # also for worlds that are frozen afterwards
            world = GPUCompiler.freeze!(GPUCompiler.FrozenWorld())
            late_echo = @eval x -> x
            @test Base.invokelatest(GPUCompiler.invoke_frozen, late_echo, world, 1) == 1
        finally
            # unfreezing can't be undone, but other tests may run in this process
            GPUCompiler.compiler_frozen[] = true
        end
    end
end
