using Test
using StructuredPopulationCore
using LinearAlgebra
using Random
using Statistics

@testset "Exact demographic operators" begin
    @testset "extinction_pgf analytic fixtures (spec §4.3)" begin
        # 1. Pure Bernoulli survival: q(τ) = (1 - s^τ)^n
        s = 0.7
        U_surv = reshape([s], 1, 1)
        F_zero = reshape([0.0], 1, 1)
        q1 = extinction_pgf(U_surv, F_zero, [1], 10)
        @test length(q1) == 11
        @test q1[1] == 0.0
        for τ in 0:10
            @test q1[τ + 1] ≈ 1.0 - s^τ atol = 1.0e-14
        end
        q4 = extinction_pgf(U_surv, F_zero, [4], 10)
        for τ in 0:10
            @test q4[τ + 1] ≈ (1.0 - s^τ)^4 atol = 1.0e-14
        end

        # 2. Pure Poisson m = 0: immediate extinction at step 1
        U_zero = reshape([0.0], 1, 1)
        q_dead = extinction_pgf(U_zero, F_zero, [3], 5)
        @test q_dead == [0.0, 1.0, 1.0, 1.0, 1.0, 1.0]

        # 3. Deterministic 1 descendant (U colsums = 1, F = 0): zero extinction for n > 0
        U_one = reshape([1.0], 1, 1)
        q_immortal = extinction_pgf(U_one, F_zero, [5], 8)
        @test q_immortal == zeros(9)
        # Zero initial population is already extinct at τ = 0
        @test extinction_pgf(U_one, F_zero, [0], 8) == ones(9)

        # 2-stage conservative survival (colsums == 1, F == 0)
        U_cons = [0.4 0.3; 0.6 0.7]
        F_cons = zeros(2, 2)
        @test extinction_pgf(U_cons, F_cons, [2, 3], 10) == zeros(11)
        @test extinction_pgf(U_cons, F_cons, [0, 0], 10) == ones(11)

        # 4. Poisson m = 0.8, T = 2: q(2) = exp(0.8 * (exp(-0.8) - 1)), and q^2 for 2 founders
        m = 0.8
        F_pois = reshape([m], 1, 1)
        q_p1 = extinction_pgf(U_zero, F_pois, [1], 2)
        q_p2 = extinction_pgf(U_zero, F_pois, [2], 2)
        expected_q1 = exp(-m)
        expected_q2 = exp(m * (exp(-m) - 1.0))
        @test q_p1[1] == 0.0
        @test q_p1[2] ≈ expected_q1 atol = 1.0e-14
        @test q_p1[3] ≈ expected_q2 atol = 1.0e-14
        @test q_p2[1] == 0.0
        @test q_p2[2] ≈ expected_q1^2 atol = 1.0e-14
        @test q_p2[3] ≈ expected_q2^2 atol = 1.0e-14

        # 5. Time-varying backward composition order: (f_1 ∘ f_2)(0) != (f_2 ∘ f_1)(0)
        m1, m2 = 0.2, 2.0
        Us_tv = [U_zero, U_zero]
        Fs_12 = [reshape([m1], 1, 1), reshape([m2], 1, 1)]
        Fs_21 = [reshape([m2], 1, 1), reshape([m1], 1, 1)]
        q_12 = extinction_pgf(Us_tv, Fs_12, [1])
        q_21 = extinction_pgf(Us_tv, Fs_21, [1])
        @test q_12[1] == 0.0
        @test q_12[2] ≈ exp(-m1) atol = 1.0e-14
        @test q_12[3] ≈ exp(m1 * (exp(-m2) - 1.0)) atol = 1.0e-14
        @test q_21[2] ≈ exp(-m2) atol = 1.0e-14
        @test q_21[3] ≈ exp(m2 * (exp(-m1) - 1.0)) atol = 1.0e-14
        @test abs(q_12[3] - q_21[3]) > 0.1

        # Catastrophe at step 1 followed by perfect survival at step 2 -> extinct at τ = 1 and 2
        q_cat = extinction_pgf([U_zero, U_one], [F_zero, F_zero], [1])
        @test q_cat == [0.0, 1.0, 1.0]
        # Perfect survival at step 1 followed by catastrophe at step 2 -> extinct only at τ = 2
        q_rev = extinction_pgf([U_one, U_zero], [F_zero, F_zero], [1])
        @test q_rev == [0.0, 0.0, 1.0]

        # 6. Exact 2-state random environment enumeration: E[q(E)^n] > (E[q(E)])^n
        U_envs = [reshape([0.2], 1, 1), reshape([0.85], 1, 1)]
        F_envs = [reshape([0.15], 1, 1), reshape([0.9], 1, 1)]
        P = [0.7 0.3; 0.4 0.6]
        env = MarkovEnvironment(P)
        π0 = env.stationary_distribution
        H = 4
        n_founders = 3
        total_prob = 0.0
        eq1 = 0.0
        eqn = 0.0
        for e1 in 1:2, e2 in 1:2, e3 in 1:2, e4 in 1:2
            seq = (e1, e2, e3, e4)
            p_seq = π0[e1] * P[e1, e2] * P[e2, e3] * P[e3, e4]
            total_prob += p_seq
            Us_e = [U_envs[e] for e in seq]
            Fs_e = [F_envs[e] for e in seq]
            q_single = extinction_pgf(Us_e, Fs_e, [1])[end]
            q_multi = extinction_pgf(Us_e, Fs_e, [n_founders])[end]
            @test q_multi ≈ q_single^n_founders atol = 1.0e-13
            eq1 += p_seq * q_single
            eqn += p_seq * q_multi
        end
        @test total_prob ≈ 1.0 atol = 1.0e-14
        # Strict Jensen inequality due to shared environmental fate across founders
        @test eqn > eq1^n_founders + 1.0e-3
    end

    @testset "extinction_pgf numerical stability, equivalence, and edge cases" begin
        # Large n0 with s0 near 1 and with s0 == 0 guarded cleanly
        U_hi = [0.2 0.1; 0.5 0.6]
        F_hi = [0.4 0.7; 0.0 0.0]
        q_large = extinction_pgf(U_hi, F_hi, [10_000, 10_000], 5)
        @test all(x -> isfinite(x) && 0.0 <= x <= 1.0, q_large)
        @test issorted(q_large)

        # Stage 1 deterministic survival (s0[1] == 0), stage 2 mortal (s0[2] == 0.8)
        U_mix = [1.0 0.0; 0.0 0.2]
        F_mix = zeros(2, 2)
        # With stage 1 present, extinction probability is strictly 0
        @test extinction_pgf(U_mix, F_mix, [1, 5], 3) == zeros(4)
        # With n0[1] == 0, s0[1] == 0 must NOT zero out the product
        q_s2 = extinction_pgf(U_mix, F_mix, [0, 5], 3)
        @test q_s2[1] == 0.0
        @test q_s2[2] ≈ 0.8^5 atol = 1.0e-14
        @test q_s2[3] ≈ (1.0 - 0.2^2)^5 atol = 1.0e-14

        # Stationary fast-path vs distinct copies agreement
        q_stat = extinction_pgf(U_hi, F_hi, [2, 3], 6)
        q_fill = extinction_pgf(fill(U_hi, 6), fill(F_hi, 6), [2, 3])
        q_copy = extinction_pgf([copy(U_hi) for _ in 1:6], [copy(F_hi) for _ in 1:6], [2, 3])
        @test q_stat == q_fill
        @test q_stat ≈ q_copy atol = 1.0e-14

        # Zero horizon & empty sequence
        @test extinction_pgf(U_hi, F_hi, [2, 3], 0) == [0.0]
        @test extinction_pgf(U_hi, F_hi, [0, 0], 0) == [1.0]
        @test extinction_pgf(Matrix{Float64}[], Matrix{Float64}[], [2, 3]) == [0.0]
        @test extinction_pgf(Matrix{Float64}[], Matrix{Float64}[], [0, 0]) == [1.0]

        # Column sum = 1 + 5e-13 (within tolerance) clamped safely
        U_eps = [0.5 + 2.5e-13 0.0; 0.5 + 2.5e-13 1.0]
        @test extinction_pgf(U_eps, zeros(2, 2), [3, 2], 4) == zeros(5)
    end

    @testset "demographic_step_covariance & demographic_moments fixtures (spec §5.1)" begin
        n = [2, 3]
        U = [0.2 0.1; 0.5 0.6]
        F = [0.4 0.7; 0.0 0.0]

        V1 = demographic_step_covariance(U, F, 1)
        V2 = demographic_step_covariance(U, F, 2)
        @test V1 ≈ [0.56 -0.1; -0.1 0.25] atol = 1.0e-13
        @test V2 ≈ [0.79 -0.06; -0.06 0.24] atol = 1.0e-13
        @test V1 == V1'
        @test V2 == V2'
        # Negative multinomial off-diagonals preserved
        @test V1[1, 2] < 0.0
        @test V2[1, 2] < 0.0

        step1 = demographic_moments(U, F, n, zeros(2, 2))
        @test step1.mean ≈ [3.6, 2.8] atol = 1.0e-13
        @test step1.cov ≈ [3.49 -0.38; -0.38 1.22] atol = 1.0e-13
        @test step1.cov == step1.cov'
        @test step1.cov[1, 2] < 0.0

        # Deterministic 3-arg convenience agrees
        step1_det = demographic_moments(U, F, n)
        @test step1_det.mean == step1.mean
        @test step1_det.cov == step1.cov

        # Pure survival scalar: Var(N_T) = n * s^T * (1 - s^T)
        s = 0.75
        n0_s = 12
        traj_s = demographic_moments(
            reshape([s], 1, 1), reshape([0.0], 1, 1), [n0_s], zeros(1, 1), 10
        )
        @test length(traj_s.means) == 11
        @test length(traj_s.covs) == 11
        for τ in 0:10
            @test traj_s.means[τ + 1][1] ≈ n0_s * s^τ atol = 1.0e-12
            @test traj_s.covs[τ + 1][1, 1] ≈ n0_s * s^τ * (1.0 - s^τ) atol = 1.0e-12
        end

        # Uncertain initial state Σ0 != 0
        Σ0 = [1.5 0.3; 0.3 2.0]
        A = U .+ F
        step_unc = demographic_moments(U, F, n, Σ0)
        @test step_unc.mean ≈ A * n atol = 1.0e-13
        @test step_unc.cov ≈ A * Σ0 * A' .+ 2.0 .* V1 .+ 3.0 .* V2 atol = 1.0e-13
        @test step_unc.cov == step_unc.cov'

        # Independent immigration (both key orders and multi-step)
        imm = (mean = [1.2, 0.4], cov = [1.2 0.1; 0.1 0.5])
        imm_rev = (cov = [1.2 0.1; 0.1 0.5], mean = [1.2, 0.4])
        step_imm = demographic_moments(U, F, n, Σ0; immigration = imm)
        step_imm_rev = demographic_moments(U, F, n, Σ0; immigration = imm_rev)
        @test step_imm.mean ≈ step_unc.mean .+ imm.mean atol = 1.0e-13
        @test step_imm.cov ≈ step_unc.cov .+ imm.cov atol = 1.0e-13
        @test step_imm_rev.mean == step_imm.mean
        @test step_imm_rev.cov == step_imm.cov

        # Multi-step with constant and time-varying immigration matches manual chaining
        imm2 = (mean = [0.5, 0.8], cov = [0.6 0.0; 0.0 0.8])
        traj_imm_const = demographic_moments(U, F, n, Σ0, 3; immigration = imm)
        @test length(traj_imm_const.means) == 4
        @test traj_imm_const.means[1] == Float64.(n)
        @test traj_imm_const.covs[1] == Σ0
        μ_m, Σ_m = Float64.(n), copy(Σ0)
        for t in 1:3
            st = demographic_moments(U, F, μ_m, Σ_m; immigration = imm)
            μ_m, Σ_m = st.mean, st.cov
            @test traj_imm_const.means[t + 1] ≈ μ_m atol = 1.0e-13
            @test traj_imm_const.covs[t + 1] ≈ Σ_m atol = 1.0e-13
        end

        U2 = [0.3 0.05; 0.4 0.5]
        F2 = [0.2 0.9; 0.0 0.0]
        traj_tv = demographic_moments(
            [U, U2], [F, F2], n, Σ0; immigration = [imm, imm2]
        )
        st1 = demographic_moments(U, F, n, Σ0; immigration = imm)
        st2 = demographic_moments(U2, F2, st1.mean, st1.cov; immigration = imm2)
        @test traj_tv.means[2] ≈ st1.mean atol = 1.0e-13
        @test traj_tv.covs[2] ≈ st1.cov atol = 1.0e-13
        @test traj_tv.means[3] ≈ st2.mean atol = 1.0e-13
        @test traj_tv.covs[3] ≈ st2.cov atol = 1.0e-13

        # Symmetry & PSD across 20 steps including conservative U and higher S = 8
        traj20 = demographic_moments(U, F, n, Σ0, 20)
        for k in 1:21
            Σk = traj20.covs[k]
            @test Σk == Σk'
            @test eigmin(Symmetric(Σk)) >= -1.0e-12
        end

        S = 8
        U8 = zeros(S, S)
        F8 = zeros(S, S)
        for j in 1:S
            U8[j, j] = 0.4
            if j < S
                U8[j + 1, j] = 0.45
            end
            F8[1, j] = 0.1 * j
        end
        traj8 = demographic_moments(U8, F8, fill(5.0, S), 15)
        for k in 1:16
            Σk = traj8.covs[k]
            @test Σk == Σk'
            @test eigmin(Symmetric(Σk)) >= -1.0e-11
        end

        # Zero-horizon and empty sequence
        traj0 = demographic_moments(U, F, n, Σ0, 0)
        @test length(traj0.means) == 1 && traj0.means[1] == Float64.(n)
        @test length(traj0.covs) == 1 && traj0.covs[1] == Σ0
        traj_empty = demographic_moments(Matrix{Float64}[], Matrix{Float64}[], n, Σ0)
        @test traj_empty.means == traj0.means && traj_empty.covs == traj0.covs
    end

    @testset "Monte Carlo cross-check against demographic_step! (exact-sampler regime)" begin
        rng = Xoshiro(20261208)

        # 1. Moment cross-check on spec §5.1 matrices (all component means < 30 -> exact sampler)
        U = [0.2 0.1; 0.5 0.6]
        F = [0.4 0.7; 0.0 0.0]
        n0 = [2, 3]
        H = 3
        exact_m = demographic_moments(U, F, n0, H)

        reps = 40_000
        samples = [Matrix{Float64}(undef, 2, reps) for _ in 1:(H + 1)]
        cur = Vector{Int}(undef, 2)
        nxt = Vector{Int}(undef, 2)
        for r in 1:reps
            cur .= n0
            samples[1][:, r] .= cur
            for t in 1:H
                demographic_step!(rng, nxt, cur, U, F)
                cur, nxt = nxt, cur
                samples[t + 1][:, r] .= cur
            end
        end

        for τ in 1:H
            X = samples[τ + 1]
            emp_mean = vec(mean(X; dims = 2))
            emp_cov = cov(X; dims = 2)
            @test isapprox(emp_mean, exact_m.means[τ + 1]; rtol = 0.03, atol = 0.05)
            @test isapprox(emp_cov, exact_m.covs[τ + 1]; rtol = 0.05, atol = 0.08)
        end
        # Negative multinomial covariance verified empirically at step 1
        @test cov(samples[2]; dims = 2)[1, 2] < -0.25

        # 2. Extinction PGF cross-check against quasi_extinction(totals; threshold = 1.0)
        U_sub = [0.15 0.0; 0.35 0.25]
        F_sub = [0.0 0.55; 0.0 0.0]
        n0_sub = [2, 2]
        H_sub = 8
        exact_q = extinction_pgf(U_sub, F_sub, n0_sub, H_sub)

        reps_q = 40_000
        totals = Matrix{Float64}(undef, H_sub + 1, reps_q)
        for r in 1:reps_q
            cur .= n0_sub
            totals[1, r] = sum(cur)
            for t in 1:H_sub
                demographic_step!(rng, nxt, cur, U_sub, F_sub)
                cur, nxt = nxt, cur
                totals[t + 1, r] = sum(cur)
            end
        end
        qe = quasi_extinction(totals; threshold = 1.0)
        @test length(qe.cumulative_risk) == length(exact_q)
        @test qe.cumulative_risk[1] == 0.0 && exact_q[1] == 0.0
        for τ in 0:H_sub
            @test isapprox(qe.cumulative_risk[τ + 1], exact_q[τ + 1]; atol = 0.012)
        end
    end

    @testset "Documented large-count Normal-approximation variance offset (mean >= 30)" begin
        # In the large-count regime (n > 64, n*p >= 30, n*(1-p) >= 30), rand_binomial uses
        # a rounded Normal approximation whose Sheppard quantization adds ≈ +1/12 variance
        # relative to the exact nominal Multinomial+Poisson covariance from demographic_moments.
        rng = Xoshiro(314159)
        n = 65
        p = 31 / 65
        U_lg = reshape([p], 1, 1)
        F_lg = reshape([0.0], 1, 1)
        exact = demographic_moments(U_lg, F_lg, [n])
        exact_var = exact.cov[1, 1]
        @test exact_var ≈ n * p * (1.0 - p) atol = 1.0e-13

        reps = 1_500_000
        nn = zeros(Int, 1)
        n_vec = [n]
        s1 = 0.0
        s2 = 0.0
        for _ in 1:reps
            demographic_step!(rng, nn, n_vec, U_lg, F_lg)
            x = Float64(nn[1])
            s1 += x
            s2 += x * x
        end
        emp_mean = s1 / reps
        emp_var = (s2 - reps * emp_mean^2) / (reps - 1)
        offset = emp_var - exact_var
        @test isapprox(emp_mean, exact.mean[1]; atol = 0.03)
        # Positive Sheppard rounding offset of ≈ +1/12 (0.0833) is clearly present
        @test offset > 0.03
        @test isapprox(offset, 1 / 12; atol = 0.05)
    end

    @testset "Strict input validation" begin
        U = [0.2 0.1; 0.5 0.6]
        F = [0.4 0.7; 0.0 0.0]
        n0 = [2, 3]
        Σ0 = zeros(2, 2)

        # U / F validation
        @test_throws ArgumentError demographic_step_covariance(zeros(0, 0), zeros(0, 0), 1)
        @test_throws DimensionMismatch demographic_step_covariance(ones(2, 3), ones(2, 3), 1)
        @test_throws DimensionMismatch demographic_step_covariance(U, zeros(3, 3), 1)
        @test_throws ArgumentError demographic_step_covariance([-0.1 0.1; 0.5 0.6], F, 1)
        @test_throws ArgumentError demographic_step_covariance(U, [-0.1 0.7; 0.0 0.0], 1)
        @test_throws ArgumentError demographic_step_covariance([0.6 0.1; 0.5 0.6], F, 1)
        @test_throws ArgumentError demographic_step_covariance([NaN 0.1; 0.5 0.6], F, 1)
        @test_throws ArgumentError demographic_step_covariance(U, F, 0)
        @test_throws ArgumentError demographic_step_covariance(U, F, 3)

        # demographic_moments validation
        @test_throws DimensionMismatch demographic_moments(U, F, [1.0], Σ0)
        @test_throws ArgumentError demographic_moments(U, F, [-1.0, 2.0], Σ0)
        @test_throws DimensionMismatch demographic_moments(U, F, n0, zeros(3, 3))
        @test_throws ArgumentError demographic_moments(U, F, n0, [1.0 0.5; 0.0 1.0])
        @test_throws ArgumentError demographic_moments(U, F, n0, [-1.0 0.0; 0.0 1.0])
        @test_throws ArgumentError demographic_moments(U, F, n0, Σ0, -1)
        @test_throws DimensionMismatch demographic_moments([U], [F, F], n0, Σ0)
        @test_throws DimensionMismatch demographic_moments(
            [U, zeros(3, 3)], [F, zeros(3, 3)], n0, Σ0
        )
        @test_throws ArgumentError demographic_moments(
            U, F, n0, Σ0; immigration = (mean = [1.0, 1.0],)
        )
        @test_throws DimensionMismatch demographic_moments(
            U, F, n0, Σ0; immigration = (mean = [1.0], cov = zeros(2, 2))
        )
        @test_throws DimensionMismatch demographic_moments(
            U, F, n0, Σ0, 2; immigration = [(mean = [0.0, 0.0], cov = zeros(2, 2))]
        )

        # extinction_pgf validation
        @test_throws ArgumentError extinction_pgf([0.6 0.1; 0.5 0.6], F, n0, 3)
        @test_throws ArgumentError extinction_pgf([-0.1 0.1; 0.5 0.6], F, n0, 3)
        @test_throws ArgumentError extinction_pgf(U, [-0.1 0.7; 0.0 0.0], n0, 3)
        @test_throws ArgumentError extinction_pgf(U, F, [-1, 2], 3)
        @test_throws DimensionMismatch extinction_pgf(U, F, [1, 2, 3], 3)
        @test_throws ArgumentError extinction_pgf(U, F, n0, -1)
        @test_throws DimensionMismatch extinction_pgf([U], [F, F], n0)
        @test_throws DimensionMismatch extinction_pgf(
            [U, zeros(3, 3)], [F, zeros(3, 3)], n0
        )
    end
end
