using Test

@testset "Runtime code generation preference" begin
    for enabled in (false, true)
        mktempdir() do dir
            # Overlay preferences without changing the test environment or its manifest.
            write(joinpath(dir, "Project.toml"), """
                [extras]
                GPUCompiler = "61eb1bfa-7361-4325-ad38-22787b887f55"
                """)
            if !enabled
                write(joinpath(dir, "LocalPreferences.toml"), """
                    [GPUCompiler]
                    runtime_codegen = false
                    """)
            end
            code = """
                using Test, GPUCompiler, LLVM
                @test GPUCompiler.RUNTIME_CODEGEN == $enabled
                @test GPUCompiler.llvm_initialized() == $enabled
                if isdefined(Base, :ispublic)
                    @test Base.ispublic(GPUCompiler, :RUNTIME_CODEGEN)
                end
                struct Params <: GPUCompiler.AbstractCompilerParams end
                kernel() = nothing
                source = GPUCompiler.methodinstance(typeof(kernel), Tuple{})
                config = GPUCompiler.CompilerConfig(GPUCompiler.NativeCompilerTarget(),
                                                    Params(); libraries=false)
                job = GPUCompiler.CompilerJob(source, config)
                if $enabled
                    @test GPUCompiler.check_runtime_codegen() === nothing
                    GPUCompiler.compile(:llvm, job) do ir, meta
                        @test ir isa LLVM.Module
                    end
                else
                    message = "GPUCompiler runtime code generation is disabled. " *
                              "Set the runtime_codegen preference to true and restart Julia to compile kernels."
                    @test_throws message GPUCompiler.compile(:llvm, job)
                    @test_throws message GPUCompiler.compile(identity, :llvm, job)
                    @test_throws message GPUCompiler.compile_unhooked(:llvm, job)
                    @test_throws message GPUCompiler.emit_llvm(job)
                    @test_throws message GPUCompiler.with_llvm_machine(identity, config.target)
                    @test_throws message GPUCompiler.deferred_codegen(Val(typeof(sin)), Val(Tuple{Float64}))
                    @test !GPUCompiler.llvm_initialized()
                end
                """
            load_path = join([dir; Base.load_path()], Sys.iswindows() ? ';' : ':')
            cmd = addenv(`$(Base.julia_cmd()) --startup-file=no -e $code`,
                         "JULIA_LOAD_PATH" => load_path)
            proc = run(pipeline(cmd; stdout, stderr); wait=false)
            try
                # A missing deferred-codegen symbol can hang Julia's JIT indefinitely.
                @test timedwait(() -> process_exited(proc), 300) === :ok
            finally
                process_running(proc) && kill(proc, Base.SIGKILL)
                wait(proc)
            end
            @test success(proc)
        end
    end

    mktempdir() do dir
        write(joinpath(dir, "Project.toml"), """
            [extras]
            GPUCompiler = "61eb1bfa-7361-4325-ad38-22787b887f55"
            """)
        write(joinpath(dir, "LocalPreferences.toml"), """
            [GPUCompiler]
            runtime_codegen = "false"
            """)
        invalid_message = "runtime_codegen must be true or false (Boolean), got \"false\"."
        code = """
            using Test
            @test_throws $(repr(invalid_message)) @eval using GPUCompiler
            """
        load_path = join([dir; Base.load_path()], Sys.iswindows() ? ';' : ':')
        cmd = addenv(`$(Base.julia_cmd()) --startup-file=no --compiled-modules=no -e $code`,
                     "JULIA_LOAD_PATH" => load_path)
        err = IOBuffer()
        ok = success(pipeline(cmd; stdout, stderr=err))
        ok || print(stderr, String(take!(err)))
        @test ok
    end
end
