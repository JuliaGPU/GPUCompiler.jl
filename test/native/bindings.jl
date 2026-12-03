import GPUToolbox
using GPUToolbox.Overlays: @binding_overlay

# LLVM IR for `f`, compiled like a back-end does: inference results are cached, and code
# that uses a host global or object is invalid
function device_ir(f, types=(); method_table, kwargs...)
    job, _ = Native.create_job(f, types; method_table, kwargs...)
    JuliaContext() do ctx
        ir, meta = GPUCompiler.compile(:llvm, job)
        string(ir)
    end
end
returns(ir, val) = occursin(Regex("ret i64 $val\\b"), ir)
function invalid(f, types=(); method_table)
    try
        device_ir(f, types; method_table)
        return false
    catch err
        err isa GPUCompiler.InvalidIRError || rethrow()
        return true
    end
end

@testset "binding overlays" begin

mod = @eval module $(gensym())
    using GPUToolbox.Overlays: @binding_overlay
    Base.Experimental.@MethodTable(method_table)
    Base.Experimental.@MethodTable(other_table)

    module Host
        global G::Int = 1
        const VEC = [1, 2, 3, 4]
        const BIG = collect(1:300)
        const LATE = [1, 2, 3]
        const OLDER = [1, 2, 3]
        global LATEG::Int = 1
        global UNASSIGNED::Int
        own() = G
        own_big(i) = BIG[i]
        export G, VEC
    end
    module Outer; import ..Host; end
    module Using; using ..Host; g() = G; vec() = VEC[2]; end
    module Importing; import ..Host: G, VEC; g() = G; vec() = VEC[2]; end
    module Alias; import ..Host; const T = Host.VEC; vec() = T[2]; end

    @binding_overlay method_table Host.G = 100
    @binding_overlay method_table Host.VEC = (10, 20, 30, 40)
    @binding_overlay method_table Host.BIG = Tuple(10 .* Host.BIG)

    qualified() = Host.G
    nested() = Outer.Host.G
    builtin() = getglobal(Host, :G)
    builtin_qualified() = Core.getglobal(Host, :G)
    property_qualified() = Base.getproperty(Host, :G)
    @inline pick(flag::Bool) = flag ? Host.G : 0
    propagated() = pick(true)
    dynamic(m::Module) = getglobal(m, :G)
    dynamic() = dynamic(Host)
    ordered() = getglobal(Host, :G, :monotonic)
    defined() = isdefined(Host, :G) ? 1 : 0
    store() = (Host.G = 2; Host.G)

    vec() = Host.VEC[2]
    vec_qualified() = Core.getglobal(Host, :VEC)[2]
    vec(i) = Host.VEC[i]
    big(i) = Host.BIG[i]
    Base.@assume_effects :foldable @noinline folded(i) = Host.VEC[i]
    evaluated() = folded(2)

    late() = Host.LATE isa Tuple ? 1 : 0
    lateg() = Host.LATEG
    unassigned() = Host.UNASSIGNED
    older() = Host.OLDER isa Tuple ? 1 : 0

    # a global that holds a module, which an overlay replaces by another module
    module A; const v = [1]; end
    module B; const v = [2]; module N; const v = [3]; end; end
    global M::Module = A
    @binding_overlay method_table B.v = (20,)
    @binding_overlay method_table B.N.v = (30,)
    through_overlay() = M.v[1]
    through_overlay_nested() = M.N.v[1]
    through_overlay_builtin() = getglobal(getglobal(M, :N), :v)[1]
    explicit_field() = getfield(Host, :G)
end
mt = mod.method_table

@testset "globals" begin
    # the binding is read by its name, through imports, and qualified
    for f in (mod.Host.own, mod.Using.g, mod.Importing.g, mod.qualified, mod.nested,
              mod.builtin, mod.builtin_qualified, mod.property_qualified, mod.propagated)
        @test returns(device_ir(f; method_table=mt), 100)
    end

    # a module that is passed as a value reads the host binding, also when inference
    # knows which module it is; so do reads with a memory order
    @test invalid(mod.dynamic; method_table=mt)
    @test invalid(mod.ordered; method_table=mt)
    @test invalid(mod.explicit_field; method_table=mt)
    # ... as does a read through a module that an overlay provides
    @eval mod @binding_overlay method_table $(mod).M = B
    @test invalid(mod.through_overlay; method_table=mt)
    @test invalid(mod.through_overlay_nested; method_table=mt)
    @test invalid(mod.through_overlay_builtin; method_table=mt)
    # so do stores and `isdefined`
    @test invalid(mod.store; method_table=mt)
    if VERSION >= v"1.11-"
        # (a check that isn't folded, of the host binding)
        ci, _ = only(Native.code_typed(mod.defined, (); method_table=mt))
        @test occursin(r"Host(\.|, :)G\b", sprint(show, ci))
    else
        @test returns(device_ir(mod.defined; method_table=mt), 1)
    end

    # code compiled without the table, or by Julia, is unaffected
    @test invalid(mod.qualified; method_table=mod.other_table)
    @test mod.qualified() == 1
    @test only(Base.return_types(mod.qualified, ())) == Int
end

@testset "constants" begin
    # every name that is bound to the object reads the overlay
    for f in (mod.vec, mod.vec_qualified, mod.Using.vec, mod.Importing.vec, mod.Alias.vec)
        @test returns(device_ir(f; method_table=mt), 20)
    end
    # the tuple is a constant that is indexed at run time (the bounds check isn't valid
    # device code for this target)
    @test occursin("[4 x i64] [i64 10, i64 20, i64 30, i64 40]",
                   device_ir(mod.vec, (Int,); method_table=mt, validate=false))
    # ... also when it is too large to be inlined as a constant
    @test occursin("[300 x i64]", device_ir(mod.big, (Int,); method_table=mt, validate=false))
    @test occursin("[300 x i64]",
                   device_ir(mod.Host.own_big, (Int,); method_table=mt, validate=false))

    # code that reads an overlay is not evaluated by running the host's
    @test returns(device_ir(mod.evaluated; method_table=mt), 20)
    @test mod.evaluated() == 2
end

@testset "reflection" begin
    # the value
    returned(ci) = let val = (ci.code[end]::Core.ReturnNode).val
        val isa QuoteNode ? val.value : val
    end
    ci, rt = only(Native.code_typed(mod.qualified, (); method_table=mt))
    @test rt === Int
    @test returned(ci) == 100
    ci, rt = only(Native.code_typed(mod.vec, (); method_table=mt))
    @test rt === Int
    @test returned(ci) == 20
end

@testset "stacked tables" begin
    tables = (mod.other_table, mt)
    @test returns(device_ir(mod.qualified; method_table=tables), 100)
    # the first table that has an overlay for a binding provides it
    @eval mod @binding_overlay other_table Host.G = 200
    @test returns(device_ir(mod.qualified; method_table=tables), 200)
    @test returns(device_ir(mod.qualified; method_table=(mt, mod.other_table)), 100)
    @test returns(device_ir(mod.qualified; method_table=mt), 100)
end

@testset "declaring again" begin
    # a declaration is the same however the table and the binding are written
    @eval mod const alias = method_table
    @eval mod const H = Host
    @eval mod @binding_overlay alias H.G = 100
    @test returns(device_ir(mod.qualified; method_table=mt), 100)
    @eval mod @binding_overlay alias H.G = 300
    @test returns(device_ir(mod.qualified; method_table=mt), 300)
    @eval mod @binding_overlay method_table Host.G = 100
    @test returns(device_ir(mod.qualified; method_table=mt), 100)
end

@testset "declaring an overlay invalidates code" begin
    late, lateg = mod.late, mod.lateg
    @test returns(device_ir(late; method_table=mt), 0)
    @test invalid(lateg; method_table=mt)
    @eval mod @binding_overlay method_table Host.LATE = Tuple(Host.LATE)
    @eval mod @binding_overlay method_table Host.LATEG = 100
    @test returns(device_ir(late; method_table=mt), 1)
    @test returns(device_ir(lateg; method_table=mt), 100)

    # ... also for a global that wasn't assigned when the code was compiled
    unassigned = mod.unassigned
    @test invalid(unassigned; method_table=mt)
    @eval mod.Host UNASSIGNED = 3
    @eval mod @binding_overlay method_table Host.UNASSIGNED = 300
    @test returns(device_ir(unassigned; method_table=mt), 300)

    # ... as does declaring it again, with another value
    @eval mod @binding_overlay method_table Host.LATEG = 200
    @test returns(device_ir(lateg; method_table=mt), 200)

    # code that is compiled for a world from before a declaration isn't used after it
    old_job, _ = Native.create_job(mod.older, (); method_table=mt)
    @eval mod @binding_overlay method_table Host.OLDER = (1, 2, 3)
    JuliaContext() do ctx
        @test returns(string(GPUCompiler.compile(:llvm, old_job)[1]), 0)
    end
    @test returns(device_ir(mod.older; method_table=mt), 1)
end

@testset "deleting an overlay invalidates code" begin
    mod = @eval module $(gensym())
        using GPUToolbox.Overlays: @binding_overlay
        Base.Experimental.@MethodTable(method_table)
        Base.Experimental.@MethodTable(fallback_table)
        module Host
            const VEC = [1, 2, 3]
            global G::Int = 1
        end
        @binding_overlay method_table Host.VEC = (10, 20, 30)
        @binding_overlay fallback_table Host.VEC = (40, 50, 60)
        @binding_overlay method_table Host.G = 100
        vec() = Host.VEC[2]
        g() = Host.G
    end
    mt, tables = mod.method_table, (mod.method_table, mod.fallback_table)
    function declaration(table, source)
        sig = GPUToolbox.Overlays.binding_overlay_signature(table)
        matches = Base._methods_by_ftype(sig, table, -1, Base.get_world_counter())
        only(m.method for m in matches
             if first(GPUToolbox.Overlays.binding_overlay_declaration(m.method)) == source)
    end

    @test returns(device_ir(mod.vec; method_table=tables), 20)
    @test returns(device_ir(mod.g; method_table=mt), 100)
    @static if VERSION >= v"1.12-"
        # deleting a declaration that replaced another restores that one, with its value
        @eval mod @binding_overlay method_table Host.G = 200
        @test returns(device_ir(mod.g; method_table=mt), 200)
        Base.delete_method(declaration(mt, GlobalRef(mod.Host, :G)))
        @test returns(Base.invokelatest(device_ir, mod.g; method_table=mt), 100)
    end
    old_job, _ = Native.create_job(mod.vec, (); method_table=tables)
    Base.delete_method(declaration(mt, GlobalRef(mod.Host, :VEC)))
    Base.delete_method(declaration(mt, GlobalRef(mod.Host, :G)))
    # the next table's overlay applies, or none
    @test returns(device_ir(mod.vec; method_table=tables), 50)
    @test invalid(mod.g; method_table=mt)
    # ... but not to code compiled for a world from before the deletion
    JuliaContext() do ctx
        @test returns(string(GPUCompiler.compile(:llvm, old_job)[1]), 20)
    end
end

# code inferred with one table doesn't depend on the declarations in another
VERSION >= v"1.11-" && @testset "declarations in other tables" begin
    mod = @eval module $(gensym())
        using GPUToolbox.Overlays: @binding_overlay
        Base.Experimental.@MethodTable(method_table)
        Base.Experimental.@MethodTable(other_table)
        module Host
            const VEC = [1, 2, 3]
            const OTHER = [1, 2, 3]
        end
        @binding_overlay method_table Host.VEC = (10, 20, 30)
        vec() = Host.VEC[2]
    end
    @test returns(device_ir(mod.vec; method_table=mod.method_table), 20)
    job, _ = Native.create_job(mod.vec, (); method_table=mod.method_table)
    @test check_presence(job.source, GPUCompiler.cache_owner(job))
    @eval mod @binding_overlay other_table Host.OTHER = (4, 5, 6)
    @test check_presence(job.source, GPUCompiler.cache_owner(job))
    @eval mod @binding_overlay method_table Host.OTHER = (4, 5, 6)
    @test !check_presence(job.source, GPUCompiler.cache_owner(job))
end

# GPUToolbox's overlays for the lookup tables of Base and Random
@testset "lookup tables" begin
    mod = @eval module $(gensym())
        Base.Experimental.@MethodTable(method_table)
        digits(x) = Base.bit_ndigits0z(x % UInt64)
    end
    tables = (mod.method_table, GPUToolbox.Overlays.lookup_table_overrides)
    @test invalid(mod.digits, (Int,); method_table=mod.method_table)
    @test occursin("[20 x i64]", device_ir(mod.digits, (Int,); method_table=tables))
end

# before Julia 1.12, code doesn't depend on bindings
VERSION >= v"1.12-" && @testset "rebinding invalidates code" begin
    mod = @eval module $(gensym())
        using GPUToolbox.Overlays: @binding_overlay
        Base.Experimental.@MethodTable(method_table)
        module Host
            global G::Int = 1
            const VEC = [1, 2, 3]
            const A = [1]
            const RETYPED = [1]
            export G, VEC
        end
        module Other; global G::Int = 7; end
        module Shadow; using ..Host; g() = G; end
        module Reimport; using ..Host; g() = G; end
        module ShadowConst; using ..Host; vec() = VEC[2]; end
        module Alias; import ..Host; const T = Host.VEC; vec() = T[2]; end
        module Qualified; using ..Host; end
        qualified() = Qualified.G
        module Getters; const get = Core.getglobal; end
        through_getter() = Getters.get(Host, :G)
        const B = [1, 2]
        other() = B isa Tuple ? 1 : 0
        direct() = Host.VEC[2]

        @binding_overlay method_table Host.G = 100
        @binding_overlay method_table Host.VEC = (10, 20, 30)
        @binding_overlay method_table Host.RETYPED = (9,)
    end
    mt = mod.method_table

    # a name that referred to an overlaid global becomes a global of its own
    @test returns(device_ir(mod.Shadow.g; method_table=mt), 100)
    @eval mod.Shadow global G::Int = 5
    @test invalid(mod.Shadow.g; method_table=mt)
    # ... also when it was read as `M.name`, which names no binding in the source
    @test returns(device_ir(mod.qualified; method_table=mt), 100)
    @eval mod.Qualified global G::Int = 5
    @test invalid(mod.qualified; method_table=mt)
    # ... and the function that reads it is named likewise, and becomes another one
    @test returns(device_ir(mod.through_getter; method_table=mt), 100)
    @eval mod.Getters const get = (m, name) -> 7
    @test returns(device_ir(mod.through_getter; method_table=mt), 7)

    # ... or is imported from elsewhere. Julia 1.12 and 1.13 don't invalidate code for that,
    # compiled by Julia or by us (JuliaLang/julia#62452).
    @test returns(device_ir(mod.Reimport.g; method_table=mt), 100)
    @eval mod.Reimport import ..Other: G
    @test invalid(mod.Reimport.g; method_table=mt) broken=(VERSION < v"1.14-")

    # a name that was bound to an overlaid object is bound to the same object otherwise
    @test returns(device_ir(mod.ShadowConst.vec; method_table=mt), 20)
    @eval mod.ShadowConst const VEC = $(mod.Host.VEC)
    @test returns(device_ir(mod.ShadowConst.vec; method_table=mt), 20)
    # ... or to another one
    @eval mod.ShadowConst const VEC = [7, 8, 9]
    @test invalid(mod.ShadowConst.vec; method_table=mt)

    # the source is bound to another object
    @test returns(device_ir(mod.Alias.vec; method_table=mt), 20)
    @eval mod.Host const VEC = [4, 5, 6]
    @test invalid(mod.Alias.vec; method_table=mt)
    @test returns(device_ir(mod.direct; method_table=mt), 20)

    # ... also when the declaration didn't apply to anything before that
    @eval mod @binding_overlay method_table Host.A = (100,)
    @eval mod.Host const A = 0
    @test returns(device_ir(mod.other; method_table=mt), 0)
    @eval mod.Host const A = $(mod.B)
    @test returns(device_ir(mod.other; method_table=mt), 1)

    # ... or becomes a global of a type the overlay's value doesn't have
    if isdefined(Base, :delete_binding)
        Base.delete_binding(mod.Host, :RETYPED)
        @eval mod.Host global RETYPED::Int = 1
        @eval mod retyped() = Host.RETYPED
        @test invalid(mod.retyped; method_table=mt)
    end
end

@testset "ambiguous overlays" begin
    mod = @eval module $(gensym())
        using GPUToolbox.Overlays: @binding_overlay
        Base.Experimental.@MethodTable(method_table)
        module Host
            const A = [1]
            const B = A
        end
        @binding_overlay method_table Host.A = (1,)
        @binding_overlay method_table Host.B = (2,)
        f() = Host.A[1]
    end
    # (naming the table, rather than showing it with all its methods)
    @test_throws "Binding overlays in $(mod).method_table apply to the same reads" device_ir(mod.f; method_table=mod.method_table)
end

end

# binding overlays, and code that was compiled with them, in package images
VERSION >= v"1.11" && precompile_test_harness("binding overlays in package images") do load_path
    create_standalone(load_path, "BindingsCompiler", "native.jl")

    write(joinpath(load_path, "BindingsBackend.jl"), :(
        module BindingsBackend
        import BindingsCompiler
        using GPUToolbox.Overlays: @binding_overlay

        Base.Experimental.@MethodTable(method_table)
        module Host
            global G::Int = 1
            const VEC = [1, 2, 3]
            const LATE = [1, 2, 3]
        end
        @binding_overlay method_table Host.G = 100
        @binding_overlay method_table Host.VEC = (10, 20, 30)

        g() = Host.G
        vec() = Host.VEC[2]
        late() = Host.LATE isa Tuple ? 1 : 0

        for f in (g, vec, late)
            job, _ = BindingsCompiler.Native.create_job(f, (); method_table)
            precompile(job)
        end
        end) |> string)
    Base.compilecache(Base.PkgId("BindingsBackend"), stderr, stdout)

    # a package that adds an overlay to another package's table
    write(joinpath(load_path, "BindingsExtension.jl"), :(
        module BindingsExtension
        import BindingsBackend
        using GPUToolbox.Overlays: @binding_overlay
        @binding_overlay BindingsBackend.method_table BindingsBackend.Host.LATE = (1, 2, 3)
        end) |> string)
    Base.compilecache(Base.PkgId("BindingsExtension"), stderr, stdout)

    @eval let
        import BindingsCompiler, BindingsBackend
        method_table = BindingsBackend.method_table
        function ir(f)
            job, _ = BindingsCompiler.Native.create_job(f, (); method_table)
            JuliaContext() do ctx
                string(GPUCompiler.compile(:llvm, job)[1])
            end
        end
        cached(f) = let (job, _) = BindingsCompiler.Native.create_job(f, (); method_table)
            check_presence(job.source, GPUCompiler.cache_owner(job))
        end
        function cached_instance(f)
            job, _ = BindingsCompiler.Native.create_job(f, (); method_table)
            ci = isdefined(job.source, :cache) ? job.source.cache : nothing
            while ci !== nothing
                ci.owner === GPUCompiler.cache_owner(job) && ci.max_world == typemax(UInt) &&
                    return ci
                ci = isdefined(ci, :next) ? ci.next : nothing
            end
        end

        # the overlays apply, and the code that was inferred with them is still valid
        # (Julia 1.11 doesn't revalidate code without edges whose validity starts at the world
        #  of a declaration, like `late`, which reads no overlay; it is inferred again)
        @test cached(BindingsBackend.g)
        @test cached(BindingsBackend.vec)
        @test cached(BindingsBackend.late) broken=(VERSION < v"1.12-")
        restored = cached_instance(BindingsBackend.vec)
        @test returns(ir(BindingsBackend.g), 100)
        @test returns(ir(BindingsBackend.vec), 20)
        @test returns(ir(BindingsBackend.late), 0)
        # ... also to code that is compiled now
        @eval BindingsBackend fresh() = Host.G + 1
        @test returns(Base.invokelatest(ir, BindingsBackend.fresh), 101)

        # deleting a declaration that replaced one from the image restores that one
        sig = GPUToolbox.Overlays.binding_overlay_signature(method_table)
        declaration(source) =
            only(m.method for m in Base._methods_by_ftype(sig, method_table, -1,
                                                          Base.get_world_counter())
                 if first(GPUToolbox.Overlays.binding_overlay_declaration(m.method)) == source)
        if VERSION >= v"1.12-"
            @eval BindingsBackend @binding_overlay method_table Host.G = 200
            @test returns(Base.invokelatest(ir, BindingsBackend.g), 200)
            Base.delete_method(declaration(GlobalRef(BindingsBackend.Host, :G)))
            @test returns(Base.invokelatest(ir, BindingsBackend.g), 100)
        end

        # deleting a declaration that code from the image read invalidates that code
        Base.delete_method(declaration(GlobalRef(BindingsBackend.Host, :VEC)))
        @test restored.max_world < typemax(UInt)
        @test_throws GPUCompiler.InvalidIRError Base.invokelatest(ir, BindingsBackend.vec)

        # loading a package that declares an overlay invalidates the code it applies to
        import BindingsExtension
        @test !cached(BindingsBackend.late)
        @test returns(ir(BindingsBackend.late), 1)
        @test returns(ir(BindingsBackend.g), 100)
    end
end
