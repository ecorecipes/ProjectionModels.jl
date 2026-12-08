using Test
using StructuredPopulationCore
using Random

struct _TestProjSol{T <: Real} <: AbstractProjectionSolution
    t::Vector{T}
    u::Vector{Vector{Float64}}
    kernel_matrices::Vector{Matrix{Float64}}
    eigenanalysis::Nothing
    retcode::Symbol
    lambdas::Vector{Float64}
end

function _make_test_sol(t::AbstractVector{<:Real}, totals::AbstractVector{<:Real})
    ts = collect(t)
    us = [[Float64(x)] for x in totals]
    return _TestProjSol(ts, us, Matrix{Float64}[], nothing, :Success, Float64[])
end

@testset "Quasi-extinction semantics" begin
    @testset "0-based elapsed-time indexing and initial-state edge case" begin
        # Row 1 is elapsed time t = 0; already below threshold -> hit time = 0.0
        traj_init_extinct = reshape([0.5, 0.2, 0.0], 3, 1)
        qe0 = quasi_extinction(traj_init_extinct; threshold = 1.0)
        @test qe0.threshold == 1.0
        @test qe0.prob_extinct == 1.0
        @test qe0.extinction_times == [0.0]
        @test qe0.mean_time_to_extinction == 0.0
        @test qe0.cumulative_risk == [1.0, 1.0, 1.0]

        # Crossing at row 2 (after 1 elapsed step) -> hit time = 1.0
        traj_step1 = reshape([10.0, 0.0, 0.0], 3, 1)
        qe1 = quasi_extinction(traj_step1; threshold = 1.0)
        @test qe1.prob_extinct == 1.0
        @test qe1.extinction_times == [1.0]
        @test qe1.mean_time_to_extinction == 1.0
        @test qe1.cumulative_risk == [0.0, 1.0, 1.0]

        # Mixed replicates: initial extinct (t=0), extinct at step 3 (row 4), never extinct
        trajs = [
            0.0  10.0  10.0;
            0.0   5.0  10.0;
            0.0   2.0   8.0;
            0.0   0.5   6.0;
            0.0   0.0   5.0
        ]
        qe_mix = quasi_extinction(trajs; threshold = 1.0)
        @test qe_mix.prob_extinct ≈ 2 / 3
        @test qe_mix.extinction_times == [0.0, 3.0, Inf]
        @test qe_mix.mean_time_to_extinction ≈ 1.5
        @test qe_mix.cumulative_risk ≈ [1 / 3, 1 / 3, 1 / 3, 2 / 3, 2 / 3]

        # None extinct
        traj_safe = [10.0 5.0; 8.0 4.0; 6.0 3.0]
        qe_safe = quasi_extinction(traj_safe; threshold = 1.0)
        @test qe_safe.prob_extinct == 0.0
        @test isnan(qe_safe.mean_time_to_extinction)
        @test all(isinf, qe_safe.extinction_times)
        @test qe_safe.cumulative_risk == [0.0, 0.0, 0.0]
    end

    @testset "Strict < threshold boundary convention" begin
        # Touching threshold exactly does NOT trigger quasi-extinction (strict <)
        trajs = [
            5  5  5;
            1  1  1;
            1  0  2
        ]
        qe = quasi_extinction(trajs; threshold = 1.0)
        @test qe.extinction_times == [Inf, 2.0, Inf]
        @test qe.prob_extinct ≈ 1 / 3
        @test qe.mean_time_to_extinction == 2.0
        @test qe.cumulative_risk ≈ [0.0, 0.0, 1 / 3]

        # Initial count equal to threshold (1 == 1.0) is NOT extinct at t = 0
        qe_eq = quasi_extinction(reshape([1, 1, 1], 3, 1); threshold = 1.0)
        @test qe_eq.prob_extinct == 0.0
        @test isnan(qe_eq.mean_time_to_extinction)
        @test qe_eq.cumulative_risk == [0.0, 0.0, 0.0]
    end

    @testset "Explicit times vector & pop_sizes dispatch" begin
        trajs = [
            10.0  0.5;
            5.0   0.2;
            0.8   0.0;
            0.0   0.0
        ]
        ts = [0.0, 0.5, 1.5, 3.0]
        qe = quasi_extinction(trajs; threshold = 1.0, times = ts)
        @test qe.extinction_times == [1.5, 0.0]
        @test qe.mean_time_to_extinction == 0.75
        @test qe.cumulative_risk == [0.5, 0.5, 1.0, 1.0]

        # Non-zero starting time
        qe_shift = quasi_extinction(trajs; threshold = 1.0, times = [10.0, 10.5, 11.5, 13.0])
        @test qe_shift.extinction_times == [11.5, 10.0]
        @test qe_shift.mean_time_to_extinction == 10.75

        # Vector-of-vectors with shorter padded trajectory
        pop_sizes = [[10.0, 0.5], [10.0, 5.0, 2.0, 0.2]]
        qe_vec = quasi_extinction(pop_sizes; threshold = 1.0)
        @test qe_vec.extinction_times == [1.0, 3.0]
        @test qe_vec.mean_time_to_extinction == 2.0
        @test qe_vec.cumulative_risk == [0.0, 0.5, 0.5, 1.0]

        qe_vec_t = quasi_extinction(pop_sizes; threshold = 1.0, times = ts)
        @test qe_vec_t.extinction_times == [0.5, 3.0]
        @test qe_vec_t.mean_time_to_extinction == 1.75
    end

    @testset "AbstractProjectionSolution elapsed-time alignment" begin
        # Shifted calendar years: elapsed time is sol.t .- sol.t[1]
        sol1 = _make_test_sol(2000:2004, [10.0, 5.0, 0.5, 0.0, 0.0])
        qe1 = quasi_extinction(sol1; threshold = 1.0)
        @test qe1.extinction_times == [2.0]
        @test qe1.mean_time_to_extinction == 2.0
        @test qe1.cumulative_risk == [0.0, 0.0, 1.0, 1.0, 1.0]

        # Non-uniform continuous time grid
        sol_cont = _make_test_sol([1.0, 1.25, 1.75, 3.0], [10.0, 2.0, 0.4, 0.1])
        qe_cont = quasi_extinction(sol_cont; threshold = 1.0)
        @test qe_cont.extinction_times == [0.75]
        @test qe_cont.mean_time_to_extinction == 0.75

        # Already below threshold at initial time
        sol_init = _make_test_sol(2000:2002, [0.5, 0.1, 0.0])
        qe_init = quasi_extinction(sol_init; threshold = 1.0)
        @test qe_init.extinction_times == [0.0]
        @test qe_init.mean_time_to_extinction == 0.0
        @test qe_init.cumulative_risk == [1.0, 1.0, 1.0]

        # Ensemble of solutions sharing a common elapsed time grid
        sol2 = _make_test_sol(2000:2004, [10.0, 8.0, 6.0, 0.2, 0.0])
        qe_ens = quasi_extinction([sol1, sol2]; threshold = 1.0)
        @test qe_ens.extinction_times == [2.0, 3.0]
        @test qe_ens.mean_time_to_extinction == 2.5
        @test qe_ens.cumulative_risk == [0.0, 0.0, 0.5, 1.0, 1.0]

        # Non-uniform shared grid across solutions
        sol_c2 = _make_test_sol([1.0, 1.25, 1.75, 3.0], [0.5, 0.2, 0.1, 0.0])
        qe_cens = quasi_extinction([sol_cont, sol_c2]; threshold = 1.0)
        @test qe_cens.extinction_times == [0.75, 0.0]
        @test qe_cens.mean_time_to_extinction == 0.375

        # Heterogeneous lengths fall back to padded 0-based step indices
        sol_short = _make_test_sol([0.0, 1.0], [10.0, 0.0])
        qe_het = quasi_extinction([sol_short, sol2]; threshold = 1.0)
        @test qe_het.extinction_times == [1.0, 3.0]
        @test qe_het.mean_time_to_extinction == 2.0
    end

    @testset "Markov projection alignment" begin
        env1 = MarkovEnvironment(reshape([1.0], 1, 1))
        A_zero = zeros(2, 2)
        qe_die1 = quasi_extinction(
            [A_zero], env1, [5.0, 5.0], 4;
            threshold = 1.0, n_reps = 5, rng = Xoshiro(1)
        )
        @test qe_die1.prob_extinct == 1.0
        @test qe_die1.mean_time_to_extinction == 1.0
        @test qe_die1.cumulative_risk == [0.0, 1.0, 1.0, 1.0, 1.0]

        qe_die0 = quasi_extinction(
            [A_zero], env1, [0.0, 0.0], 4;
            threshold = 1.0, n_reps = 5, rng = Xoshiro(1)
        )
        @test qe_die0.prob_extinct == 1.0
        @test qe_die0.mean_time_to_extinction == 0.0
        @test qe_die0.cumulative_risk == ones(5)
    end

    @testset "Input validation" begin
        @test_throws ArgumentError quasi_extinction(zeros(0, 2))
        @test_throws ArgumentError quasi_extinction(zeros(2, 0))
        @test_throws ArgumentError quasi_extinction(ones(3, 2); threshold = NaN)
        @test_throws DimensionMismatch quasi_extinction(ones(3, 2); times = [0.0, 1.0])
        @test_throws ArgumentError quasi_extinction(ones(3, 2); times = [0.0, 2.0, 1.0])
        @test_throws ArgumentError quasi_extinction(ones(3, 2); times = [0.0, NaN, 2.0])
        @test_throws ArgumentError quasi_extinction(Vector{Float64}[])
        @test_throws ArgumentError quasi_extinction([Float64[], [1.0, 2.0]])
        @test_throws ArgumentError quasi_extinction(_TestProjSol{Float64}[])
    end
end
