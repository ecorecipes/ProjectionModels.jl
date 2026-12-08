using Test
using StructuredPopulationCore
using LinearAlgebra

@testset "StructuredPopulationCore" begin
    @testset "Types" begin
        @test DensityIndependent() isa AbstractDensityDependence
        @test DensityDependent() isa AbstractDensityDependence
        @test Deterministic() isa AbstractStochasticity
        @test StochasticKernelResampled() isa AbstractStochasticity
        @test StochasticParameterResampled() isa AbstractStochasticity
        @test DirectIteration() isa DirectIteration
        @test EigenAnalysis() isa EigenAnalysis
        @test DelayGeneratorTerm(1.0, zeros(2, 2)) isa DelayGeneratorTerm
        @test_throws ArgumentError DelayGeneratorTerm(0.0, zeros(1, 1))
    end

    # Test matrix: Leslie-style 3x3
    A = [
        0.0 3.0 1.0;
        0.5 0.0 0.0;
        0.0 0.3 0.0
    ]

    @testset "eigenanalysis_power" begin
        ea = eigenanalysis_power(A)
        @test ea.lambda > 0
        @test length(ea.stable_dist) == 3
        @test sum(ea.stable_dist) ≈ 1.0 atol = 1.0e-6
        @test all(ea.stable_dist .>= 0)
        @test dot(ea.repro_value, ea.stable_dist) ≈ 1.0 atol = 1.0e-6
    end

    @testset "eigenanalysis_full" begin
        ea = eigenanalysis_full(A)
        @test ea.lambda > 0
        @test sum(ea.stable_dist) ≈ 1.0 atol = 1.0e-6
        @test dot(ea.repro_value, ea.stable_dist) ≈ 1.0 atol = 1.0e-6
    end

    @testset "eigenanalysis agreement" begin
        ea_p = eigenanalysis_power(A)
        ea_f = eigenanalysis_full(A)
        @test ea_p.lambda ≈ ea_f.lambda atol = 1.0e-8
    end

    @testset "eigenanalysis_power on an imprimitive (periodic) matrix" begin
        # Classic period-3 Leslie-style example: only the last stage reproduces,
        # so the only cycle length is 3 and the dominant eigenvalue is tied in
        # magnitude with two complex conjugates (the cube roots of s1*s2*F).
        # Plain power iteration cannot converge here; eigenanalysis_power must
        # fall back to eigenanalysis_full instead of silently returning a
        # non-converged, arbitrary result.
        s1, s2, F = 0.6, 0.5, 4.0
        Aperiodic = [
            0.0 0.0 F;
            s1 0.0 0.0;
            0.0 s2 0.0
        ]
        @test is_primitive(Aperiodic) == false

        λ_known = cbrt(s1 * s2 * F)
        ea_p = eigenanalysis_power(Aperiodic)
        ea_f = eigenanalysis_full(Aperiodic)
        @test ea_p.lambda ≈ λ_known atol = 1.0e-8
        @test ea_p.lambda ≈ ea_f.lambda atol = 1.0e-8
        @test sum(ea_p.stable_dist) ≈ 1.0 atol = 1.0e-8
        @test all(ea_p.stable_dist .>= 0)
        @test dot(ea_p.repro_value, ea_p.stable_dist) ≈ 1.0 atol = 1.0e-6
    end

    @testset "lambda (matrix)" begin
        λ = lambda(A)
        @test λ ≈ eigenanalysis_full(A).lambda atol = 1.0e-10
        # Known: for [0 3; 0.5 0], λ = sqrt(1.5) ≈ 1.2247
        A2 = [0.0 3.0; 0.5 0.0]
        @test lambda(A2) ≈ sqrt(1.5) atol = 1.0e-10
    end

    @testset "stable_distribution (matrix)" begin
        w = stable_distribution(A)
        @test length(w) == 3
        @test sum(w) ≈ 1.0 atol = 1.0e-10
        @test all(w .>= 0)
    end

    @testset "reproductive_value (matrix)" begin
        v = reproductive_value(A)
        w = stable_distribution(A)
        @test length(v) == 3
        @test dot(v, w) ≈ 1.0 atol = 1.0e-6
    end

    @testset "sensitivity (matrix)" begin
        S = sensitivity(A)
        @test size(S) == (3, 3)
        @test all(S .>= -1.0e-10)
    end

    @testset "elasticity (matrix)" begin
        E = elasticity(A)
        @test size(E) == (3, 3)
        @test sum(E) ≈ 1.0 atol = 0.01
    end

    @testset "damping_ratio (matrix)" begin
        ρ = damping_ratio(A)
        @test ρ > 1.0  # dominant should exceed subdominant
        @test isfinite(ρ)
    end

    @testset "is_irreducible" begin
        @test is_irreducible(A) == true
        # Reducible: block diagonal
        B = [1.0 0.0; 0.0 1.0]
        @test is_irreducible(B) == false
    end

    @testset "is_primitive" begin
        @test is_primitive(A) == true
        # Periodic (imprimitive): permutation matrix
        P = [0.0 1.0; 1.0 0.0]
        @test is_primitive(P) == false
    end

    @testset "is_ergodic" begin
        @test is_ergodic(A) == true
    end

    @testset "area_under_curve" begin
        x = [0.0, 1.0, 2.0]
        y = [0.0, 1.0, 0.0]
        @test area_under_curve(x, y) ≈ 1.0
        # Single point
        @test area_under_curve([1.0], [2.0]) == 0.0
    end

    include("test_shared_continuous.jl")
    include("test_categorical.jl")
    include("test_state_blocks.jl")
    include("test_time_lag.jl")
    include("test_ltre.jl")
    include("test_quasi_extinction.jl")
    include("test_demographic.jl")
    include("test_demographic_exact.jl")
    include("test_individual_samplers.jl")
    include("test_coupled_systems.jl")
    include("test_coupled_stepping.jl")
    include("test_b5_features.jl")
    include("test_aqua.jl")
    include("test_jet.jl")
end
