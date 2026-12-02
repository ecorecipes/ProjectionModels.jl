using Aqua
using StructuredPopulationCore
using Test

@testset "Aqua quality assurance" begin
    Aqua.test_all(StructuredPopulationCore)
end
