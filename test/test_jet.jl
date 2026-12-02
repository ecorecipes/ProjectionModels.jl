using JET
using StructuredPopulationCore
using Test

@testset "JET static analysis" begin
    JET.test_package(
        StructuredPopulationCore;
        target_modules = (StructuredPopulationCore,),
        toplevel_logger = nothing,
    )
end
