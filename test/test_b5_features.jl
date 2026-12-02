using Test
using StructuredPopulationCore
using LinearAlgebra
using Random

@testset "Track B.5 core features" begin
    @testset "ProductDomain" begin
        d1 = ContinuousDomain(0.0, 10.0, 5)
        d2 = ContinuousDomain(-2.0, 4.0, 3)
        pd = ProductDomain(d1, d2)
        @test pd isa AbstractStateDomain
        @test ndims(pd) == 2
        @test ndims(typeof(pd)) == 2
        @test ndims(d1) == 1
        @test ndims(DiscreteDomain([:a, :b])) == 1
        @test size(pd) == (5, 3)
        @test size(pd, 1) == 5
        @test size(pd, 2) == 3
        @test length(pd) == 15
        @test n_states(pd) == 15
        @test nstates(pd) == 15
        @test nstates(d1) == 5
        @test pd[1] === d1
        @test pd[2] === d2

        dx, dy = step_size(pd)
        @test dx ≈ 2.0
        @test dy ≈ 2.0
        @test cell_measure(pd) ≈ dx * dy
        @test cell_measure(d1) ≈ dx
        @test cell_measure(DiscreteDomain([:a, :b])) == 1.0

        w = meshweights(pd)
        @test length(w) == 15
        @test all(x -> x ≈ dx * dy, w)
        @test sum(w) ≈ (d1.upper - d1.lower) * (d2.upper - d2.lower)
        @test meshweights(d1) ≈ fill(dx, 5)
        @test meshweights(DiscreteDomain([:a, :b])) == [1.0, 1.0]

        pts = meshpoints(pd)
        xs, ys = axis_meshpoints(pd)
        @test length(pts) == 15
        @test meshpoints(pd, 1) == xs
        @test meshpoints(pd, 2) == ys
        @test bounds(pd) == (bounds(d1), bounds(d2))

        # Column-major ordering: first axis fastest
        for j in 1:3, i in 1:5
            lin = cartesian_to_linear(pd, i, j)
            @test lin == i + (j - 1) * 5
            ci = linear_to_cartesian(pd, lin)
            @test ci == CartesianIndex(i, j)
            @test cartesian_to_linear(pd, ci) == lin
            @test pts[lin] == (xs[i], ys[j])
        end
        @test_throws BoundsError linear_to_cartesian(pd, 0)
        @test_throws BoundsError linear_to_cartesian(pd, 16)

        # Reshape and marginals
        v = collect(1.0:15.0)
        M = reshape_state(pd, v)
        @test size(M) == (5, 3)
        @test M[2, 3] == v[cartesian_to_linear(pd, 2, 3)]
        @test marginal(pd, v, 1) ≈ vec(sum(M; dims = 2))
        @test marginal(pd, v, 2) ≈ vec(sum(M; dims = 1))
        @test sum(marginal(pd, v, 1)) ≈ sum(v)
        @test sum(marginal(pd, v, 2)) ≈ sum(v)
        @test_throws ArgumentError marginal(pd, v, 3)
        @test_throws DimensionMismatch reshape_state(pd, ones(10))

        # 3D product domain
        d3 = ContinuousDomain(0.0, 2.0, 2)
        pd3 = ProductDomain((d1, d2, d3))
        @test ndims(pd3) == 3
        @test nstates(pd3) == 30
        @test cell_measure(pd3) ≈ dx * dy * step_size(d3)
        @test length(meshpoints(pd3)) == 30
        @test occursin("ProductDomain{2}", repr(pd))
    end

    @testset "RNG-threaded MarkovEnvironment" begin
        P = [0.7 0.3; 0.4 0.6]
        env = MarkovEnvironment(P)
        @test env.n_environments == 2
        @test env.stationary_distribution ≈ [4 / 7, 3 / 7] atol = 1.0e-10
        @test env.state_names == [:env_1, :env_2]
        @test_throws ArgumentError MarkovEnvironment([-0.1 1.1; 0.5 0.5])
        @test_throws ArgumentError MarkovEnvironment([0.5 0.4; 0.5 0.5])

        # Custom state_names (Symbol, String, mixed) and validation errors
        env_sym = MarkovEnvironment(P; state_names = [:good, :bad])
        @test env_sym.state_names == [:good, :bad]
        env_str = MarkovEnvironment(P; state_names = ["good", "bad"])
        @test env_str.state_names == [:good, :bad]
        env_mix = MarkovEnvironment(P; state_names = Union{Symbol, String}[:good, "bad"])
        @test env_mix.state_names == [:good, :bad]

        @test_throws ArgumentError MarkovEnvironment(P; state_names = [:only_one])
        @test_throws ArgumentError MarkovEnvironment(P; state_names = [:a, :b, :c])
        @test_throws ArgumentError MarkovEnvironment(P; state_names = [:dup, :dup])
        @test_throws ArgumentError MarkovEnvironment(P; state_names = ["dup", "dup"])
        @test_throws ArgumentError MarkovEnvironment(
            P;
            state_names = Union{Symbol, String}[
                :dup,
                "dup",
            ]
        )

        # Exact reproducibility with explicit RNG
        rng1 = Xoshiro(1234)
        rng2 = Xoshiro(1234)
        seq1 = simulate_environments(rng1, env, 50; initial_state = 1)
        seq2 = simulate_environments(env, 50; initial_state = 1, rng = rng2)
        @test seq1 == seq2
        @test seq1[1] == 1
        @test all(s -> s in (1, 2), seq1)
        @test simulate_environments(Xoshiro(1), env, 0) == Int[]

        # Symbol state lookup preserves exact RNG equivalence with Int indices
        @test sample_next(Xoshiro(99), env_sym, :good) ==
            sample_next(Xoshiro(99), env_sym, 1)
        @test sample_next(env_sym, :bad; rng = Xoshiro(99)) ==
            sample_next(env_sym, 2; rng = Xoshiro(99))
        @test simulate_environments(Xoshiro(1234), env_sym, 50; initial_state = :good) ==
            seq1
        @test simulate_environments(env_sym, 50; initial_state = :bad, rng = Xoshiro(4321)) ==
            simulate_environments(env_sym, 50; initial_state = 2, rng = Xoshiro(4321))
        @test simulate_environments(Xoshiro(1), env_sym, 0; initial_state = :good) == Int[]

        # sample_next and sample_initial reproducibility
        @test sample_initial(Xoshiro(99), env) == sample_initial(env; rng = Xoshiro(99))
        @test sample_next(Xoshiro(99), env, 1) == sample_next(env, 1; rng = Xoshiro(99))

        # project_markov & project & stoch_lambda & quasi_extinction
        A_good = [0.0 3.0; 0.6 0.2]
        A_bad = [0.0 0.8; 0.3 0.1]
        n0 = [10.0, 10.0]

        res1 = project_markov([A_good, A_bad], env, n0, 20; n_reps = 5, rng = Xoshiro(7))
        res2 = project([A_good, A_bad], env, n0, 20; n_reps = 5, rng = Xoshiro(7))
        @test res1.trajectories == res2.trajectories
        @test res1.env_sequences == res2.env_sequences
        @test size(res1.trajectories) == (21, 5)
        @test size(res1.env_sequences) == (20, 5)

        res_sym = project_markov(
            [A_good, A_bad], env_sym, n0, 15; n_reps = 4,
            initial_state = :bad, rng = Xoshiro(17)
        )
        res_int = project_markov(
            [A_good, A_bad], env_sym, n0, 15; n_reps = 4,
            initial_state = 2, rng = Xoshiro(17)
        )
        @test res_sym.trajectories == res_int.trajectories
        @test res_sym.env_sequences == res_int.env_sequences
        @test all(==(2), res_sym.env_sequences[1, :])

        proj_sym = project(
            [A_good, A_bad], env_sym, n0, 15; n_reps = 4,
            initial_state = :bad, rng = Xoshiro(17)
        )
        @test proj_sym.trajectories == res_int.trajectories
        @test proj_sym.env_sequences == res_int.env_sequences

        λs1 = stoch_lambda([A_good, A_bad], env; n_steps = 2000, burn_in = 200, rng = Xoshiro(42))
        λs2 = stochastic_growth_rate(
            [A_good, A_bad], env; n_steps = 2000, burn_in = 200,
            rng = Xoshiro(42)
        )
        @test λs1 == λs2
        @test lambda(A_bad) < λs1 < lambda(A_good)

        @test stochastic_growth_rate(
            [A_good, A_bad], env_sym; n_steps = 500, burn_in = 50,
            initial_state = :bad, rng = Xoshiro(5)
        ) ==
            stochastic_growth_rate(
            [A_good, A_bad], env_sym; n_steps = 500, burn_in = 50,
            initial_state = 2, rng = Xoshiro(5)
        )

        # Deterministic single-matrix project
        det_res = project(A_good, n0, 10)
        @test length(det_res.t) == 11
        @test det_res.totals[1] ≈ 20.0
        @test det_res.u[2] ≈ A_good * n0

        # Quasi-extinction on Markov matrices
        qe1 = quasi_extinction(
            [A_good, A_bad], env, [2.0, 2.0], 25;
            threshold = 1.0, n_reps = 30, rng = Xoshiro(11)
        )
        qe2 = quasi_extinction(
            [A_good, A_bad], env, [2.0, 2.0], 25;
            threshold = 1.0, n_reps = 30, rng = Xoshiro(11)
        )
        @test qe1.prob_extinct == qe2.prob_extinct
        @test qe1.cumulative_risk == qe2.cumulative_risk
        @test 0.0 <= qe1.prob_extinct <= 1.0

        qe_sym = quasi_extinction(
            [A_good, A_bad], env_sym, [2.0, 2.0], 25;
            threshold = 1.0, n_reps = 20, initial_state = :bad,
            rng = Xoshiro(19)
        )
        qe_int = quasi_extinction(
            [A_good, A_bad], env_sym, [2.0, 2.0], 25;
            threshold = 1.0, n_reps = 20, initial_state = 2,
            rng = Xoshiro(19)
        )
        @test qe_sym.prob_extinct == qe_int.prob_extinct
        @test qe_sym.cumulative_risk == qe_int.cumulative_risk

        # Unknown Symbol / out-of-range Int state validation
        @test_throws ArgumentError sample_next(Xoshiro(1), env_sym, :unknown)
        @test_throws ArgumentError sample_next(env_sym, :unknown; rng = Xoshiro(1))
        @test_throws ArgumentError sample_next(Xoshiro(1), env_sym, 0)
        @test_throws ArgumentError sample_next(Xoshiro(1), env_sym, 3)
        @test_throws ArgumentError simulate_environments(
            Xoshiro(1), env_sym, 10;
            initial_state = :unknown
        )
        @test_throws ArgumentError simulate_environments(
            Xoshiro(1), env_sym, 0;
            initial_state = :unknown
        )
        @test_throws ArgumentError simulate_environments(
            Xoshiro(1), env_sym, 10;
            initial_state = 3
        )
        @test_throws ArgumentError project_markov(
            [A_good, A_bad], env_sym, n0, 10;
            initial_state = :unknown
        )
        @test_throws ArgumentError project_markov(
            [A_good, A_bad], env_sym, n0, 10;
            initial_state = 0
        )
    end

    @testset "periodic_monodromy" begin
        A1 = [0.2 2.5; 0.4 0.1]
        A2 = [0.5 0.0; 0.3 0.7]
        A3 = [0.8 0.4; 0.2 0.5]
        B1 = periodic_monodromy([A1, A2, A3], 1)
        B2 = periodic_monodromy([A1, A2, A3], 2)
        B3 = periodic_monodromy([A1, A2, A3], 3)
        @test B1 ≈ A3 * A2 * A1
        @test B2 ≈ A1 * A3 * A2
        @test B3 ≈ A2 * A1 * A3
        @test lambda(B1) ≈ lambda(B2) atol = 1.0e-10
        @test lambda(B1) ≈ lambda(B3) atol = 1.0e-10
        @test_throws ArgumentError periodic_monodromy([A1, A2], 3)
    end

    @testset "Transient attenuation & inertia (Stott et al. 2011)" begin
        # Primitive 3-stage Lefkovitch matrix
        A = [
            0.1 0.5 4.0;
            0.6 0.2 0.0;
            0.0 0.5 0.3
        ]

        rho1_up = first_step_amplification(A)
        rho1_lo = first_step_attenuation(A)
        rmax_lo, t_att = max_attenuation(A; return_time = true)
        up_in = upper_inertia(A)
        lo_in = lower_inertia(A)
        ts = transient_summary(A)

        @test rmax_lo == max_attenuation(A)
        @test 0.0 <= rmax_lo <= rho1_lo <= 1.0 <= rho1_up <= ts.max_amplification
        @test 0.0 <= rmax_lo <= lo_in <= 1.0 <= up_in <= ts.max_amplification
        @test attenuation_envelope(A, 0) == 1.0
        @test attenuation_envelope(A, 1) ≈ rho1_lo
        @test t_att >= 0

        # Case-specific metrics
        w = stable_distribution(A)
        @test case_inertia(A, w) ≈ 1.0 atol = 1.0e-10
        @test case_attenuation(A, w) ≈ 1.0 atol = 1.0e-10

        for n0 in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.2, 0.5, 0.3])
            ci = case_inertia(A, n0)
            ca = case_attenuation(A, n0)
            @test lo_in - 1.0e-12 <= ci <= up_in + 1.0e-12
            @test rmax_lo - 1.0e-12 <= ca <= 1.0 + 1.0e-12
        end

        # Scaling invariance: transients are invariant to A -> c * A
        A2 = 3.7 .* A
        @test first_step_attenuation(A2) ≈ rho1_lo
        @test max_attenuation(A2) ≈ rmax_lo
        @test upper_inertia(A2) ≈ up_in
        @test lower_inertia(A2) ≈ lo_in

        # Identity matrix edge case (multi-dimensional dominant eigenspace)
        Id = Matrix{Float64}(I, 3, 3)
        @test first_step_attenuation(Id) ≈ 1.0
        @test max_attenuation(Id) ≈ 1.0
        @test upper_inertia(Id) ≈ 1.0
        @test lower_inertia(Id) ≈ 1.0
        @test case_inertia(Id, [0.2, 0.3, 0.5]) ≈ 1.0

        # Summary with n0
        ts_n0 = transient_summary(A, [1.0, 0.0, 0.0])
        @test ts_n0.case_inertia ≈ case_inertia(A, [1.0, 0.0, 0.0])
        @test ts_n0.case_attenuation ≈ case_attenuation(A, [1.0, 0.0, 0.0])
    end

    @testset "Shared net_repro_rate and parameter LTRE" begin
        U = [0.2 0.0; 0.5 0.4]
        R = [0.0 2.0; 0.0 0.0]
        r0_default = net_repro_rate(U, R)
        r0_gen = net_repro_rate(U, R; method = :generation, lx_crit = 1.0e-12)
        r0_fun = net_repro_rate(U, R; method = :fundamental)
        @test r0_default == r0_fun
        @test r0_gen ≈ r0_fun atol = 1.0e-10
        @test r0_default > 1.0

        # Default :fundamental is exact while opt-in :generation truncates at lx_crit
        U2 = [0.0 0.0; 0.3 0.5]
        F2 = [0.0 3.6; 0.0 0.0]
        @test net_repro_rate(U2, F2) ≈ 2.16 atol = 1.0e-12
        @test net_repro_rate(U2, F2; method = :generation, lx_crit = 0.01) ≈ 2.16 * (1 - 0.5^6)
        @test net_repro_rate(U2, F2; method = :generation, lx_crit = 0.0, xmax = 3) ≈
            3.6 * (0.3 + 0.15 + 0.075)
        @test net_repro_rate(U2, F2; method = :generation, xmax = 0) == 0.0

        # Long-lived Type-III canopy tree (Quercus robur): exact default vs truncated :generation
        U_oak = [
            0.0 0.0 0.0 0.0;
            0.18 0.3 0.0 0.0;
            0.0 0.048 0.86 0.0;
            0.0 0.0 0.06 0.985
        ]
        F_oak = [
            0.0 0.0 0.0 4.5;
            0.0 0.0 0.0 0.0;
            0.0 0.0 0.0 0.0;
            0.0 0.0 0.0 0.0
        ]
        @test net_repro_rate(U_oak, F_oak) ≈ 1.586938775510204 atol = 1.0e-12
        @test net_repro_rate(U_oak, F_oak; method = :generation, lx_crit = 0.01) < 0.1

        # Input guards
        @test_throws ArgumentError net_repro_rate(U2, F2; method = :bogus)
        @test_throws ArgumentError net_repro_rate(U2, F2; method = :generation, xmax = -1)
        @test_throws ArgumentError net_repro_rate(U2, F2; method = :generation, lx_crit = -0.1)
        @test_throws ArgumentError net_repro_rate(U2, F2; start = 0)
        @test_throws DimensionMismatch net_repro_rate(ones(2, 3), ones(2, 3))
        @test_throws DimensionMismatch net_repro_rate(U2, ones(3, 3))

        builder(p) = [0.1 p.f; p.s 0.3]
        p_ref = (s = 0.4, f = 1.5)
        p_treat = (s = 0.6, f = 2.2)
        res = ltre(builder, p_treat, p_ref)
        @test res.delta_lambda ≈ lambda(builder(p_treat)) - lambda(builder(p_ref))
        @test sum(values(res.contributions)) ≈ res.delta_lambda rtol = 0.05

        samples = [(s = 0.35, f = 1.4), (s = 0.5, f = 1.8), (s = 0.65, f = 2.1)]
        rres = ltre_random(builder, samples)
        @test rres.var_lambda > 0.0
        @test sum(rres.contributions) > 0.0
    end
end
