# captured variables that get boxed (`Core.Box`) lose their type
if isdefined(Test, :detect_closure_boxes)
    @test Test.detect_closure_boxes(GPUCompiler, GPUCompiler.Runtime) == []
else
    @test_skip "requires Test.detect_closure_boxes"
end
