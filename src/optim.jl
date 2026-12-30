# LLVM IR optimization

"""
    apply_fastmath!(mod::LLVM.Module)

Apply fast-math semantics to every function definition in `mod` — as if every
floating-point operation were wrapped in `@fastmath`. Sets `unsafe-fp-math="true"`
as a function attribute and turns on all fast-math flags on eligible FP
instructions.

Back-ends should call this from `prepare_device_ir!` when their target has
fast math enabled. Set both the function attribute and the per-instruction
flags: not every codegen hook reads both (e.g. LLVM 18's NVPTX
`usePrecSqrtF32` only consults `TargetMachine.Options.UnsafeFPMath`, which
isn't reachable through LLVM.jl, so flagging the instructions is the
portable path), and flagging both leaves no path that silently keeps the
slow lowering.
"""
function apply_fastmath!(mod::LLVM.Module)
    for f in mod.functions
        isdeclaration(f) && continue
        push!(f.function_attributes, StringAttribute("unsafe-fp-math", "true"))
        for bb in f.blocks, inst in bb.instructions
            if supports_fast_math(inst)
                inst.fast_math = (; fast=true)
            end
        end
    end
    return
end

"""
    mark_convergent!(job::CompilerJob, mod::LLVM.Module)

Mark every function in `mod` that can execute a convergent operation, like a barrier or a
sub-group vote, as `convergent`. The result of such an operation depends on which threads
execute it together, so LLVM must not change the control flow it depends on. LLVM knows that
about the operation, but when it transforms a call to a function that hasn't been inlined,
it only looks at the attributes of the call and of that function, not at the code in it.

LLVM never adds the attribute to a function, but leaves that to the front-end. Clang marks all
device code, and has LLVM remove the attribute from functions that don't need it. We don't run
the pass that does so, and it wouldn't be sufficient: it ignores calls through a pointer that
aren't marked themselves, and doesn't remove the `nomerge` that we need before LLVM 17.

Call this before optimizing a module, once the functions it calls have been linked. It is
safe to repeat.
"""
function mark_convergent!(@nospecialize(job::CompilerJob), mod::LLVM.Module)
    # before LLVM 17, SimplifyCFG merges convergent calls, unless they are `nomerge`.
    # EarlyCSE and GVN merge those that only read memory, which no attribute prevents.
    attrs = [EnumAttribute("convergent")]
    LLVM.version(Dynamic.llvm_library(job.config.target)) < v"17" &&
        push!(attrs, EnumAttribute("nomerge"))

    marked = Set{LLVM.Function}()
    worklist = LLVM.Value[]
    function mark!(f::LLVM.Function)
        f in marked && return
        append!(f.function_attributes, attrs)
        push!(marked, f)
        push!(worklist, f)
    end

    # find the convergent operations: functions, typically intrinsics, and individual calls,
    # e.g., of inline assembly. a call through a pointer can end up in any function.
    has_threads = !(job.config.target isa Union{NativeCompilerTarget,BPFCompilerTarget})
    for f in mod.functions
        haskey(f.function_attributes, :convergent) && mark!(f)
        for bb in f.blocks, inst in bb.instructions
            inst isa LLVM.CallBase || continue
            if haskey(inst.function_attributes, :convergent) ||
               (has_threads && !(inst.called_operand isa LLVM.Constant))
                append!(inst.function_attributes, attrs)
                mark!(f)
            end
        end
    end

    # propagate to the callers
    while !isempty(worklist)
        callee = pop!(worklist)
        for use in callee.uses
            user = use.user
            if user isa LLVM.CallBase && user.called_operand == callee
                # LLVM only looks for attributes on a function that is called directly
                callee isa LLVM.Function || append!(user.function_attributes, attrs)
                mark!(user.parent.parent)
            elseif user isa Union{ConstantExpr,LLVM.GlobalAlias}
                # an alias, or a cast of the function to another type
                push!(worklist, user)
            end
        end
    end
    return
end

# Pick the peephole pass according to the `instcombine` optimization option. Defaults to
# `InstCombinePass` to match LLVM's standard pipeline; `InstSimplifyPass` is the fallback
# for back-ends that need only the simplification subset.
function instcombine_pass(@nospecialize(job::CompilerJob))
    if optimization_option(job, :instcombine, true)
        InstCombinePass()
    else
        InstSimplifyPass()
    end
end

# Pick the peephole pass according to the `aggressiveinstcombine` optimization option.
function aggressiveinstcombine_pass(@nospecialize(job::CompilerJob))
    if optimization_option(job, :aggressiveinstcombine, true)
        AggressiveInstCombinePass()
    else
        InstSimplifyPass()
    end
end

function optimize!(@nospecialize(job::CompilerJob), mod::LLVM.Module,
                   relocs::Relocations; opt_level=2)
    optimize_julia_ir!(job, mod, relocs; opt_level)

    # The optimizer can introduce new operations to legalize. Import their implementations
    # while we can still lower any allocations they contain.
    simplify_imports = job.config.libraries && legalize_and_link!(job, mod, relocs)

    run_pipeline!(job, mod, relocs) do mpm
        buildLoweringPipeline(mpm, job, opt_level; simplify_imports)
    end
    with_llvm_machine(job.config.target) do tm
        Dynamic.optimize_module!(job, mod)
        run!(DeadArgumentEliminationPass(), mod, tm)
    end
    return
end

# Late imports run the same optimization passes as the caller before legalization.
optimize_julia_ir!(@nospecialize(job::CompilerJob), mod::LLVM.Module, relocs::Relocations;
                   opt_level) =
    run_pipeline!(mpm -> buildOptimizerPipeline(mpm, job, opt_level), job, mod, relocs)

function run_pipeline!(build, @nospecialize(job::CompilerJob), mod::LLVM.Module,
                       relocs::Relocations)
    tti = Dynamic.llvm_targetinfo(job.config.target)
    with_llvm_machine(job.config.target) do tm
        @dispose pb=PassBuilder() begin
            tti === nothing || LLVM.target_transform_info!(pb, tti)

            # `JuliaIR.AllocOptPass()` etc. are Julia's own C++ passes in Julia's LLVM, and
            # ports of them in other libraries (see `llvm_library`)
            JuliaIR.register!(pb)
            register!(pb, GPULowerCPUFeaturesPass(job))
            register!(pb, GPULowerPTLSPass(job))
            register!(pb, GPULowerGCFramePass(job, relocs))
            register!(pb, DemoteTagLoadsPass())
            register!(pb, GPUInternalizeRuntimePass(job))
            register!(pb, GPULinkLibrariesPass(job))
            register!(pb, GPUFinishRuntimeIntrinsicsPass(job))
            register!(pb, AddKernelStatePass(job))
            register!(pb, LowerKernelStatePass(job))
            register!(pb, CleanupKernelStatePass(job))
            register!(pb, IRCEWithCleanupPass(job))
            register!(pb, AnnotateThrowBranchesPass())
            register!(pb, GPULowerJuliaAddrspacesPass(job))

            add!(build, pb, ModulePassManager())
            run!(pb, mod, tm)
        end
    end
    return
end

# Reactant.jl and StaticRuntime.jl call this from pass pipelines of their own, which don't
# legalize device operations.
function buildNewPMPipeline!(mpm, @nospecialize(job::CompilerJob), opt_level)
    buildOptimizerPipeline(mpm, job, opt_level)
    buildLoweringPipeline(mpm, job, opt_level)
end

function buildOptimizerPipeline(mpm, @nospecialize(job::CompilerJob), opt_level)
    buildEarlySimplificationPipeline(mpm, job, opt_level)
    add!(mpm, AlwaysInlinerPass())
    buildEarlyOptimizerPipeline(mpm, job, opt_level)
    add!(mpm, FunctionPassManager()) do fpm
        buildLoopOptimizerPipeline(fpm, job, opt_level)
        buildScalarOptimizerPipeline(fpm, job, opt_level)
        if opt_level >= 2
            add!(fpm, Float2IntPass())
            add!(fpm, LowerConstantIntrinsicsPass())
        end
        if (Dynamic.can_vectorize(job)) && opt_level >= 2
            buildVectorPipeline(fpm, job, opt_level)
        end
        if isdebug(:optim)
            add!(fpm, WarnMissedTransformationsPass())
        end
    end
end

function buildLoweringPipeline(mpm, @nospecialize(job::CompilerJob), opt_level;
                               simplify_imports::Bool=false)
    buildIntrinsicLoweringPipeline(mpm, job, opt_level)
    # After inlining, the caller's arguments can simplify a late import further.
    if simplify_imports && opt_level >= 1
        add!(mpm, FunctionPassManager()) do fpm
            add!(fpm, SROAPass())
            add!(fpm, instcombine_pass(job))
            add!(fpm, simplifycfg_pass(job, BasicSimplifyCFGOptions))
            add!(fpm, opt_level >= 2 ? GVNPass() : EarlyCSEPass())
            add!(fpm, DCEPass())
        end
    end
    buildCleanupPipeline(mpm, job, opt_level)
end

const BasicSimplifyCFGOptions =
    (; switch_range_to_icmp=true,
       switch_to_lookup=true,
       forward_switch_cond=true,
    )
const AggressiveSimplifyCFGOptions =
    (; switch_range_to_icmp=true,
       switch_to_lookup=true,
       forward_switch_cond=true,
       # These mess with loop rotation, so only do them after that
       hoist_common_insts=true,
       # Causes an SRET assertion error in late-gc-lowering
       #sink_common_insts=true
    )

# Build a SimplifyCFG pass with `options`, letting the `switch_to_lookup` optimization option
# disable the conversion of switches to lookup tables.
function simplifycfg_pass(@nospecialize(job::CompilerJob), options)
    switch_to_lookup = optimization_option(job, :switch_to_lookup, true)
    SimplifyCFGPass(; options..., switch_to_lookup)
end

function buildEarlySimplificationPipeline(mpm, @nospecialize(job::CompilerJob), opt_level)
    if should_verify()
        add!(mpm, FunctionPassManager()) do fpm
            add!(fpm, JuliaIR.GCInvariantVerifierPass())
        end
        add!(mpm, VerifierPass())
    end
    add!(mpm, ForceFunctionAttrsPass())
    if LLVM.version() >= v"17"
        add!(mpm, PipelineStartCallbacks(; opt_level))
    end
    add!(mpm, Annotation2MetadataPass())
    add!(mpm, ConstantMergePass())
    add!(mpm, FunctionPassManager()) do fpm
        add!(fpm, LowerExpectIntrinsicPass())
        add!(fpm, AnnotateThrowBranchesPass())
        if opt_level >= 2
            add!(fpm, JuliaIR.PropagateJuliaAddrspacesPass())
        end
        # DCE must come before simplifycfg: codegen can generate unused
        # statements that would otherwise alter how simplifycfg optimizes the CFG.
        add!(fpm, DCEPass())
        add!(fpm, simplifycfg_pass(job, BasicSimplifyCFGOptions))
        if opt_level >= 1
            add!(fpm, SROAPass())
            add!(fpm, EarlyCSEPass())
        end
    end
    if opt_level >= 1
        add!(mpm, GlobalOptPass())
        add!(mpm, FunctionPassManager()) do fpm
            add!(fpm, PromotePass())
            add!(fpm, instcombine_pass(job))
        end
    end
    if LLVM.version() >= v"17"
        add!(mpm, PipelineEarlySimplificationCallbacks(; opt_level))
    end
end

function buildEarlyOptimizerPipeline(mpm, @nospecialize(job::CompilerJob), opt_level)
    if LLVM.version() >= v"17"
        add!(mpm, OptimizerEarlyCallbacks(; opt_level))
    end
    add!(mpm, CGSCCPassManager()) do cgpm
        if LLVM.version() >= v"17"
            add!(cgpm, CGSCCOptimizerLateCallbacks(; opt_level))
        end
        if opt_level >= 2
            add!(cgpm, FunctionPassManager()) do fpm
                add!(fpm, JuliaIR.AllocOptPass())
            end
        end
    end
    add!(mpm, GPULowerCPUFeaturesPass(job))
    if opt_level >= 1
        add!(mpm, FunctionPassManager()) do fpm
            if opt_level >= 2
                add!(fpm, SROAPass())
                add!(fpm, EarlyCSEPass(; memssa=true))
                add!(fpm, instcombine_pass(job))
                add!(fpm, aggressiveinstcombine_pass(job))
                add!(fpm, JumpThreadingPass())
                add!(fpm, CorrelatedValuePropagationPass())
                # (Julia no longer runs this, but it helps PTX code that calls libdevice)
                add!(fpm, LibCallsShrinkWrapPass())
                add!(fpm, ReassociatePass())
                add!(fpm, ConstraintEliminationPass())
                add!(fpm, JuliaIR.AllocOptPass())
            else
                add!(fpm, EarlyCSEPass())
                add!(fpm, instcombine_pass(job))
            end
            if LLVM.version() >= v"17"
                add!(fpm, PeepholeCallbacks(; opt_level))
            end
        end
    end
    add!(mpm, GlobalOptPass())
    add!(mpm, GlobalDCEPass())
end

# IRCE, followed by the SimplifyCFG + InstCombine cleanup its output needs, but only if it
# changed the function, so that functions IRCE leaves alone see the same passes as without
# it (as in Julia's pipeline)
function irce_with_cleanup!(job, f::LLVM.Function, am::LLVM.FunctionAnalysisManager)
    preserved = run!(IRCEPass(), f, am)
    preserved == PreservedAnalyses(AllAnalyses) && return preserved
    @dispose pb=PassBuilder() begin
        add!(pb, simplifycfg_pass(job, BasicSimplifyCFGOptions))
        add!(pb, instcombine_pass(job))
        return intersect(preserved, run!(pb, f, am))
    end
end
IRCEWithCleanupPass(job) =
    FunctionPass("GPUIRCEWithCleanup", (f, am) -> irce_with_cleanup!(job, f, am); analyses=true)

# Julia only weighs the branches of the checks its codegen emits itself; the ones written in
# Julia (e.g. `checkbounds` calling `throw_boundserror`) reach LLVM without weights. passes that
# only look at `!prof` metadata then don't know these branches are unlikely, e.g. the runtime
# unroller, which (since LLVM 23) can unroll a loop with a side exit if that exit is cold.
# give every conditional branch into code from which all paths lead to `unreachable` the
# weights Julia uses for its own bounds checks.
function annotate_throw_branches!(f::LLVM.Function)
    # blocks from which all paths lead to `unreachable`, found backwards from those blocks
    throws = Set{BasicBlock}()
    worklist = BasicBlock[]
    for bb in f.blocks
        if LLVM.terminator(bb) isa LLVM.UnreachableInst
            push!(throws, bb)
            push!(worklist, bb)
        end
    end
    isempty(throws) && return false
    remaining = Dict{BasicBlock,Int}()  # successors not known to lead to `unreachable` yet
    while !isempty(worklist)
        bb = pop!(worklist)
        for pred in unique(LLVM.predecessors(bb))
            pred in throws && continue
            n = get!(() -> length(unique(LLVM.successors(LLVM.terminator(pred)))),
                     remaining, pred) - 1
            remaining[pred] = n
            if n == 0
                push!(throws, pred)
                push!(worklist, pred)
            end
        end
    end

    changed = false
    for bb in f.blocks
        bb in throws && continue
        term = LLVM.terminator(bb)
        (term isa LLVM.BrInst && LLVM.isconditional(term)) || continue
        haskey(LLVM.metadata(term), LLVM.MD_prof) && continue
        taken, not_taken = LLVM.successors(term)
        (taken in throws) == (not_taken in throws) && continue
        weights = taken in throws ? (1, 2000) : (2000, 1)
        LLVM.metadata(term)[LLVM.MD_prof] = MDNode([MDString("branch_weights"),
                                                    ConstantInt(Int32(weights[1])),
                                                    ConstantInt(Int32(weights[2]))])
        changed = true
    end
    return changed
end
AnnotateThrowBranchesPass() = FunctionPass("GPUAnnotateThrowBranches", annotate_throw_branches!)

function buildLoopOptimizerPipeline(fpm, @nospecialize(job::CompilerJob), opt_level)
    add!(fpm, LoopPassManager(; use_memory_ssa=true)) do lpm
        add!(lpm, JuliaIR.LowerSIMDLoopPass())
        if opt_level >= 2
            add!(lpm, LoopInstSimplifyPass())
            add!(lpm, LoopSimplifyCFGPass())
            # run LICM with AllowSpeculation=false before rotation to avoid
            # speculating loads that rotation can hoist more precisely.
            add!(lpm, LICMPass(; allowspeculation=false))
            add!(lpm, JuliaIR.JuliaLICMPass())
            add!(lpm, LoopRotatePass())
            add!(lpm, LICMPass())
            add!(lpm, JuliaIR.JuliaLICMPass())
            add!(lpm, SimpleLoopUnswitchPass(nontrivial=true, trivial=true))
        end
        if LLVM.version() >= v"17"
            add!(lpm, LateLoopOptimizationsCallbacks(; opt_level))
        end
    end
    if opt_level >= 2
        # IRCE judges a loop by its estimated trip count, so it also splits short loops
        # with a constant trip count into pre-, main and post-loops, which can then no
        # longer be unrolled. Unroll those first. On Metal, where every bounds check is a
        # loop exit, the split loops made the back-end take seconds to compile, or hang
        # (Metal.jl#1127).
        add!(fpm, LoopPassManager()) do lpm
            add!(lpm, LoopFullUnrollPass())
        end
        # Forward stores into the loads LICM just hoisted (the sizes of an array allocated
        # before the loop), so IndVarSimplify sees the loop bound and a bounds check as the
        # same value; GVN only runs after it. MemorySSA is built afresh: a load LICM hoisted
        # keeps the clobber it was given inside the loop, which can stop at an unrelated
        # store before the loop.
        add!(fpm, "invalidate<memoryssa>")
        add!(fpm, EarlyCSEPass(; memssa=true))
    end
    add!(fpm, simplifycfg_pass(job, BasicSimplifyCFGOptions))
    add!(fpm, instcombine_pass(job))
    if opt_level >= 2
        # IRCE needs the loops cleaned up to recognize their checks, and has to come before
        # IndVarSimplify, whose LFTR can turn the latch into an equality test it doesn't handle
        add!(fpm, IRCEWithCleanupPass(job))
    end
    add!(fpm, LoopPassManager()) do lpm
        if opt_level >= 2
            add!(lpm, LoopIdiomRecognizePass())
            add!(lpm, IndVarSimplifyPass())
            add!(lpm, SimpleLoopUnswitchPass(nontrivial=true, trivial=true))
            add!(lpm, LoopDeletionPass())
            add!(lpm, LoopFullUnrollPass())
        end
        if LLVM.version() >= v"17"
            add!(lpm, LoopOptimizerEndCallbacks(; opt_level))
        end
    end
end

function buildScalarOptimizerPipeline(fpm, @nospecialize(job::CompilerJob), opt_level)
    if opt_level >= 2
        add!(fpm, JuliaIR.AllocOptPass())
        add!(fpm, SROAPass())
        if Dynamic.can_vectorize(job)
            add!(fpm, VectorCombinePass())
        end
        add!(fpm, MergedLoadStoreMotionPass())
        add!(fpm, GVNPass())
        add!(fpm, SCCPPass())
        add!(fpm, BDCEPass())
        add!(fpm, instcombine_pass(job))
        add!(fpm, CorrelatedValuePropagationPass())
        add!(fpm, ADCEPass())
        add!(fpm, MemCpyOptPass())
        add!(fpm, DSEPass())
        add!(fpm, IRCEPass())
        add!(fpm, JumpThreadingPass())
        add!(fpm, ConstraintEliminationPass())
    elseif opt_level >= 1
        add!(fpm, JuliaIR.AllocOptPass())
        add!(fpm, SROAPass())
        add!(fpm, MemCpyOptPass())
        add!(fpm, SCCPPass())
        add!(fpm, BDCEPass())
        add!(fpm, instcombine_pass(job))
        add!(fpm, ADCEPass())
    end
    if opt_level >= 2
        if LLVM.version() >= v"17"
            add!(fpm, PeepholeCallbacks(; opt_level))
        end
        add!(fpm, simplifycfg_pass(job, AggressiveSimplifyCFGOptions))
        add!(fpm, JuliaIR.AllocOptPass())
        add!(fpm, LoopPassManager(; use_memory_ssa=true)) do lpm
            add!(lpm, LICMPass())
            add!(lpm, JuliaIR.JuliaLICMPass())
        end
        add!(fpm, simplifycfg_pass(job, AggressiveSimplifyCFGOptions))
        add!(fpm, instcombine_pass(job))
    elseif opt_level >= 1
        add!(fpm, simplifycfg_pass(job, AggressiveSimplifyCFGOptions))
    end
    if LLVM.version() >= v"17"
        add!(fpm, ScalarOptimizerLateCallbacks(; opt_level))
    end
end

function buildVectorPipeline(fpm, @nospecialize(job::CompilerJob), opt_level)
    # re-rotate loops that might have been unrotated in the simplification above
    add!(fpm, LoopPassManager()) do lpm
        add!(lpm, LoopRotatePass())
        add!(lpm, LoopDeletionPass())
    end
    add!(fpm, LoopDistributePass())
    add!(fpm, InjectTLIMappings())
    add!(fpm, LoopVectorizePass())
    if LLVM.version() >= v"18"
        add!(fpm, "infer-alignment")
    end
    add!(fpm, LoopLoadEliminationPass())
    add!(fpm, simplifycfg_pass(job, AggressiveSimplifyCFGOptions))
    add!(fpm, LoopPassManager(; use_memory_ssa=true)) do lpm
        add!(lpm, LICMPass())
    end
    add!(fpm, EarlyCSEPass())
    add!(fpm, CorrelatedValuePropagationPass())
    add!(fpm, instcombine_pass(job))
    # CVP can fold branch conditions here (e.g. bounds checks made redundant by the loop
    # passes); fold those branches and hoist the code they guarded before SLP looks at it
    add!(fpm, simplifycfg_pass(job, AggressiveSimplifyCFGOptions))
    add!(fpm, SLPVectorizerPass())
    add!(fpm, VectorCombinePass())
    if LLVM.version() >= v"17"
        add!(fpm, VectorizerStartCallbacks(; opt_level))
    end
    add!(fpm, LoopUnrollPass(; opt_level))
    if LLVM.version() >= v"21"
        add!(fpm, VectorizerEndCallbacks(; opt_level))
    end
    if LLVM.version() >= v"16"
        add!(fpm, SROAPass(; preserve_cfg=true))
    else
        add!(fpm, SROAPass())
    end
    if LLVM.version() >= v"18"
        add!(fpm, "infer-alignment")
    end
    add!(fpm, InstSimplifyPass())
end

function buildIntrinsicLoweringPipeline(mpm, @nospecialize(job::CompilerJob), opt_level)
    add!(mpm, JuliaIR.RemoveNIPass())

    # lower GC intrinsics
    if !Dynamic.uses_julia_runtime(job)
        add!(mpm, FunctionPassManager()) do fpm
            # Use the registered pass because it owns `relocs`.
            add!(fpm, "GPULowerGCFrame")
        end
        if job.config.libraries
            add!(mpm, GPUInternalizeRuntimePass(job))
            add!(mpm, GPULinkLibrariesPass(job))
            add!(mpm, GPUFinishRuntimeIntrinsicsPass(job))
        end
    end

    # lower kernel state intrinsics
    # NOTE: we can only do so here, as GC lowering can introduce calls to the runtime,
    #       and thus additional uses of the kernel state intrinsics.
    if job.config.kernel
        # TODO: now that all kernel state-related passes are being run here, merge some?
        add!(mpm, AddKernelStatePass(job))
        add!(mpm, FunctionPassManager()) do fpm
            add!(fpm, LowerKernelStatePass(job))
        end
        add!(mpm, CleanupKernelStatePass(job))
    end

    if !Dynamic.uses_julia_runtime(job)
        # remove dead uses of ptls
        add!(mpm, FunctionPassManager()) do fpm
            add!(fpm, ADCEPass())
        end
        add!(mpm, GPULowerPTLSPass(job))
    end

    add!(mpm, FunctionPassManager()) do fpm
        # lower exception handling
        if Dynamic.uses_julia_runtime(job) && VERSION < v"1.13.0-DEV.36"
            add!(fpm, JuliaIR.LowerExcHandlersPass())
        end
        add!(fpm, JuliaIR.GCInvariantVerifierPass())
        add!(fpm, JuliaIR.LateLowerGCPass())
        if !Dynamic.uses_julia_runtime(job) &&
           job.config.target isa Union{PTXCompilerTarget,GCNCompilerTarget,
                                       MetalCompilerTarget,SPIRVCompilerTarget}
            add!(fpm, DemoteTagLoadsPass())
        end
        # FinalLowerGCPass moved from a module pass to a function pass in
        # JuliaLang/julia#51081 (1.11.0-DEV.208).
        if Dynamic.uses_julia_runtime(job) && VERSION >= v"1.11.0-DEV.208"
            add!(fpm, JuliaIR.FinalLowerGCPass(; kind=:function))
        end
        # codegen emits atomic modifications (e.g. `@atomic x.f += 1`) as calls to the
        # `julia.atomicmodify` pseudo-intrinsic, which Julia expands after GC lowering
        # (JuliaLang/julia#57010)
        @static if VERSION >= v"1.13.0-DEV.321"
            add!(fpm, JuliaIR.ExpandAtomicModifyPass())
        end
    end
    if Dynamic.uses_julia_runtime(job) && VERSION < v"1.11.0-DEV.208"
        add!(mpm, JuliaIR.FinalLowerGCPass(; kind=:module))
    end

    if opt_level >= 2
        add!(mpm, FunctionPassManager()) do fpm
            add!(fpm, DSEPass())
            add!(fpm, EarlyCSEPass(; memssa=true))
            add!(fpm, SCCPPass())
            add!(fpm, DCEPass())
        end
    end

    # lower PTLS intrinsics
    if Dynamic.uses_julia_runtime(job)
        add!(mpm, JuliaIR.LowerPTLSPass())
    end

    if opt_level >= 1
        add!(mpm, FunctionPassManager()) do fpm
            add!(fpm, instcombine_pass(job))
            add!(fpm, simplifycfg_pass(job, AggressiveSimplifyCFGOptions))
            # raise the alignment of memory accesses to what can be proven, e.g., from the
            # alignment of a shared memory global. back-ends only look at the alignment of
            # each access, e.g., to vectorize them. Julia's own pipeline does the same since
            # JuliaLang/julia#64020.
            if LLVM.version() >= v"17"
                add!(fpm, "infer-alignment")
            end
        end
    end

    # remove Julia address spaces
    if Dynamic.julia_reference_addrspace(job) == 0
        add!(mpm, JuliaIR.RemoveJuliaAddrspacesPass())
    else
        add!(mpm, GPULowerJuliaAddrspacesPass(job))
    end

    # Julia's operand bundles confuse the inliner, so repeat here now they are gone.
    # FIXME: we should fix the inliner so that inlined code gets optimized early-on
    add!(mpm, AlwaysInlinerPass())
end

function buildCleanupPipeline(mpm, @nospecialize(job::CompilerJob), opt_level)
    # propagate `norecurse` from kernels to the functions they call, after the runtime
    # has been linked and the last inliner has run
    add!(mpm, ReversePostOrderFunctionAttrsPass())
    if opt_level >= 2
        add!(mpm, FunctionPassManager()) do fpm
            if VERSION < v"1.12.0-DEV.1390"
                add!(fpm, JuliaIR.CombineMulAddPass())
            end
            add!(fpm, DivRemPairsPass())
        end
    end
    if LLVM.version() >= v"17"
        add!(mpm, OptimizerLastCallbacks(; opt_level))
    end
    add!(mpm, FunctionPassManager()) do fpm
        add!(fpm, AnnotationRemarksPass())
    end
    add!(mpm, FunctionPassManager()) do fpm
        add!(fpm, JuliaIR.DemoteFloat16Pass())
    end
end



## custom passes

# lowering intrinsics
struct CPUFeatures
    job::CompilerJob
end
function (self::CPUFeatures)(mod::LLVM.Module)
    changed = false

    argtyps = Dict(
        "f32" => Float32,
        "f64" => Float64,
    )

    # have_fma
    for f in mod.functions
        ft = f.function_type
        fn = f.name
        startswith(fn, "julia.cpu.have_fma.") || continue
        typnam = fn[20:end]

        # determine whether this back-end supports FMA on this type
        has_fma = if haskey(argtyps, typnam)
            typ = argtyps[typnam]
            Dynamic.have_fma(self.job.config.target, typ)
        else
            # warn?
            false
        end
        has_fma = ConstantInt(ft.return_type, has_fma)

        # substitute all uses of the intrinsic with a constant
        materialized = LLVM.Value[]
        for use in f.uses
            val = use.user
            replace_uses!(val, has_fma)
            push!(materialized, val)
        end

        # remove the intrinsic and its uses
        for val in materialized
            @assert isempty(val.uses)
            erase!(val)
        end
        @assert isempty(f.uses)
        erase!(f)
        changed = true
    end

    return changed
end
GPULowerCPUFeaturesPass(job) = ModulePass("GPULowerCPUFeatures", CPUFeatures(job))

# GC lowering calls `gc_pool_alloc` by name. `finalize_exception_sites!` also needs to
# find every call to `exception_site` by name. Keep a single definition of each with a
# stable ABI across both rounds of imports. `emit_llvm` leaves them external until
# `GPUInternalizeRuntimePass` runs after GC lowering.
function late_runtime_functions(@nospecialize(job::CompilerJob), mod::LLVM.Module)
    rts = DeviceLibraryMethod[]
    if job.config.optimize && !Dynamic.uses_julia_runtime(job) &&
       haskey(mod.functions, "julia.gc_alloc_obj")
        push!(rts, Runtime.get(:gc_pool_alloc))
    end
    haskey(mod.functions, Runtime.get(:exception_site).llvm_name) &&
        push!(rts, Runtime.get(:exception_site))
    return rts
end

function declare_late_runtime_functions!(@nospecialize(job::CompilerJob), mod::LLVM.Module)
    for rt in late_runtime_functions(job, mod)
        declare!(mod, rt.llvm_name, runtime_function_type(job, rt))
    end
    return
end

function internalize_late_runtime_functions!(mod::LLVM.Module)
    changed = false
    for name in (:gc_pool_alloc, :exception_site)
        f = get(mod.functions, Runtime.get(name).llvm_name, nothing)
        (f === nothing || isdeclaration(f) || f.linkage == LLVM.Linkage.Internal) && continue
        f.linkage = LLVM.Linkage.Internal
        changed = true
    end
    return changed
end

struct InternalizeRuntime
    job::CompilerJob
end
(self::InternalizeRuntime)(mod::LLVM.Module) =
    self.job.config.toplevel && internalize_late_runtime_functions!(mod)
GPUInternalizeRuntimePass(job) = ModulePass("GPUInternalizeRuntime", InternalizeRuntime(job))

struct LinkLibraries
    job::CompilerJob
end
function (self::LinkLibraries)(mod::LLVM.Module)
    self.job.config.libraries || return false

    # The optimizer and imported code can introduce calls that only the back-end's
    # legacy linker knows how to resolve.
    Dynamic.link_libraries!(self.job, mod)
    return true
end
GPULinkLibrariesPass(job) = ModulePass("GPULinkLibraries", LinkLibraries(job))

struct FinishRuntimeIntrinsics
    job::CompilerJob
end
function (self::FinishRuntimeIntrinsics)(mod::LLVM.Module)
    return finish_runtime_intrinsics!(self.job, mod)
end
GPUFinishRuntimeIntrinsicsPass(job) =
    ModulePass("GPUFinishRuntimeIntrinsics", FinishRuntimeIntrinsics(job))

# lower object allocations to to PTX malloc
#
# this is a PoC implementation that is very simple: allocate, and never free. it also runs
# _before_ Julia's GC lowering passes, so we don't get to use the results of its analyses.
# when we ever implement a more potent GC, we will need those results, but the relevant pass
# is currently very architecture/CPU specific: hard-coded pool sizes, TLS references, etc.
# such IR is hard to clean-up, so we probably will need to have the GC lowering pass emit
# lower-level intrinsics which then can be lowered to architecture-specific code.
struct LowerGCFrame
    job::CompilerJob
    relocs::Relocations
end
function (self::LowerGCFrame)(fun::LLVM.Function)
    mod = fun.parent
    changed = false

    # plain alloc
    alloc_obj = get(mod.functions, "julia.gc_alloc_obj", nothing)
    if alloc_obj !== nothing
        alloc_obj_ft = alloc_obj.function_type
        T_prjlvalue = alloc_obj_ft.return_type
        T_pjlvalue = convert(LLVMType, Any; allow_boxed=true)

        for use in collect(alloc_obj.uses)
            call = use.user::LLVM.CallInst
            call.parent.parent == fun || continue

            # decode the call
            ops = call.arguments
            sz = ops[2]
            typ = ops[3]

            # replace with PTX alloc_obj
            @dispose builder=IRBuilder() begin
                position!(builder, LLVM.before(call))
                builder.debug_location = call.debug_location
                check_allocation!(builder, typ, self.relocs)
                ptr = call!(builder, Runtime.get(:gc_pool_alloc), LLVM.Value[sz])
                replace_uses!(call, ptr)
            end

            erase!(call)

            changed = true
        end
    end

    # we don't care about write barriers. Julia 1.14 replaced `julia.write_barrier` with
    # object and field-aware variants, the latter specialized on the slot address space.
    for name in ("julia.write_barrier", "julia.object_write_barrier",
                 "julia.field_write_barrier.p11", "julia.field_write_barrier.p13")
        barrier = get(mod.functions, name, nothing)
        barrier === nothing && continue

        for use in collect(barrier.uses)
            call = use.user::LLVM.CallInst
            call.parent.parent == fun || continue
            erase!(call)
            changed = true
        end
    end

    return changed
end
GPULowerGCFramePass(job, relocs::Relocations) =
    FunctionPass("GPULowerGCFrame", LowerGCFrame(job, relocs); required=true)

# Julia reads the type tag of an object with an `unordered` atomic load, and since
# JuliaLang/julia#59559 a volatile one, because the GC changes the mark bits in the same
# word. GPUs have no GC, and nothing writes the tag of an object once it has been created,
# so make these plain loads. That lets the optimizer remove the dead ones, e.g., the type
# checks on boxed constants, and keeps back-ends from seeing atomic loads of constant
# globals, which the NVPTX back-end and libNVVM crash on (JuliaGPU/CUDA.jl#3694). CPU
# targets are left alone, as their code may read objects that the host's GC is marking.
function demote_tag_loads!(f::LLVM.Function)
    changed = false
    for bb in f.blocks, inst in bb.instructions
        inst isa LLVM.LoadInst || continue
        isatomic(inst) && inst.ordering == LLVM.AtomicOrdering.Unordered || continue
        tbaa_type(inst) == "jtbaa_tag" || continue
        inst.volatile = false
        inst.ordering = LLVM.AtomicOrdering.NotAtomic
        changed = true
    end
    return changed
end
DemoteTagLoadsPass() = FunctionPass("GPUDemoteTagLoads", demote_tag_loads!; required=true)

# only allocations of objects without references to other heap objects are supported.
#
# there is no garbage collector on the device, and `gc_pool_alloc` only provides the object's
# memory (without the header Julia's runtime expects, e.g., for `typeof`), so what works is a
# statically-typed use of an object that holds plain data (an escaping `Ref{Int}`, a mutable
# struct with bits fields, a boxed bits value). references are a different matter: Julia puts
# GC orderings on their loads and stores, which not every back-end can express, and they
# typically come from code that isn't GPU compatible, e.g., closures boxing captured variables.
# allocations that the optimizer could not remove are checked here, after Julia's `AllocOpt`,
# marking the unsupported ones for `check_ir` to report with a backtrace.
const UNSUPPORTED_ALLOCATION_MARKER = "gpu_unsupported_allocation"
function check_allocation!(builder::IRBuilder, typ::LLVM.Value, relocs::Relocations)
    ref = referenced_object(typ, relocs)
    ref === nothing && return
    T = something(ref)
    (T isa DataType && isconcretetype(T)) || return
    Base.datatype_pointerfree(T) && return

    # emit a call to a marker, passing the name of the type
    bb = builder.insert_block
    mod = bb.parent.parent
    name = globalstring_ptr!(builder, latest_string(T), "allocated_type")
    marker_type = LLVM.FunctionType(LLVM.VoidType(), [name.value_type])
    marker = get!(mod.functions, UNSUPPORTED_ALLOCATION_MARKER) do
        LLVM.Function(mod, UNSUPPORTED_ALLOCATION_MARKER, marker_type)
    end
    call!(builder, marker_type, marker, [name])
    return
end

# lower the `julia.ptls_states` intrinsic by removing it, since it is GPU incompatible.
#
# this assumes and checks that the TLS is unused, which should be the case for most GPU code
# after lowering the GC intrinsics to TLS-less code and having run DCE.
#
# TODO: maybe don't have Julia emit actual uses of the TLS, but use intrinsics instead,
#       making it easier to remove or reimplement that functionality here.
struct LowerPTLS
    job::CompilerJob
end
function (self::LowerPTLS)(mod::LLVM.Module)
    changed = false

    intrinsic = "julia.get_pgcstack"

    ptls_getter = get(mod.functions, intrinsic, nothing)
    if ptls_getter !== nothing

        for use in collect(ptls_getter.uses)
            val = use.user
            if isempty(val.uses)
                erase!(val)
                changed = true
            else
                # the validator will detect this
            end
        end
     end

    return changed
end
GPULowerPTLSPass(job) = ModulePass("GPULowerPTLS", LowerPTLS(job))
