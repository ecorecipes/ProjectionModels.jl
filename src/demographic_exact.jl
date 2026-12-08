"""
Exact analytical demographic-stochasticity operators for discrete-time multitype
branching (Multinomial survival/transition + Poisson fecundity) models.

These operators describe the exact nominal Multinomial + Poisson branching law
(without the large-mean Normal rounding approximation used by `rand_poisson` and
`rand_binomial` in `demographic_step!` when component means exceed 30).
"""

const _COLSUM_TOL = 1.0e-12
const _SYM_TOL = 1.0e-10

function _validate_and_convert_uf(U::AbstractMatrix, F::AbstractMatrix)
    S = size(U, 1)
    S >= 1 || throw(ArgumentError("transition matrix U must be non-empty, got size $(size(U))"))
    size(U, 2) == S ||
        throw(DimensionMismatch("transition matrix U must be square, got size $(size(U))"))
    size(F) == (S, S) ||
        throw(
        DimensionMismatch(
            "fecundity matrix F size $(size(F)) must match U size $(size(U))"
        )
    )
    Uf = Matrix{Float64}(U)
    Ff = Matrix{Float64}(F)
    @inbounds for j in 1:S
        cs = 0.0
        for i in 1:S
            uij = Uf[i, j]
            isfinite(uij) || throw(ArgumentError("U[$i, $j] must be finite, got $uij"))
            uij >= 0.0 || throw(ArgumentError("U[$i, $j] must be non-negative, got $uij"))
            fij = Ff[i, j]
            isfinite(fij) || throw(ArgumentError("F[$i, $j] must be finite, got $fij"))
            fij >= 0.0 || throw(ArgumentError("F[$i, $j] must be non-negative, got $fij"))
            cs += uij
        end
        cs <= 1.0 + _COLSUM_TOL || throw(
            ArgumentError(
                "column $j of transition matrix U sums to $cs > 1; survival/transition probabilities must be sub-stochastic"
            )
        )
    end
    return Uf, Ff
end

function _validate_nonneg_vector(v::AbstractVector{<:Real}, S::Int, name::String)
    length(v) == S ||
        throw(DimensionMismatch("$name length ($(length(v))) must match stage count $S"))
    vf = Vector{Float64}(undef, S)
    @inbounds for i in 1:S
        vi = Float64(v[i])
        isfinite(vi) || throw(ArgumentError("$name[$i] must be finite, got $vi"))
        vi >= 0.0 || throw(ArgumentError("$name[$i] must be non-negative, got $vi"))
        vf[i] = vi
    end
    return vf
end

function _validate_covariance(Σ::AbstractMatrix{<:Real}, S::Int, name::String)
    size(Σ) == (S, S) ||
        throw(DimensionMismatch("$name size $(size(Σ)) must be ($S, $S)"))
    Σf = Matrix{Float64}(Σ)
    @inbounds for j in 1:S
        for i in 1:S
            isfinite(Σf[i, j]) ||
                throw(ArgumentError("$name[$i, $j] must be finite, got $(Σf[i, j])"))
        end
        Σf[j, j] >= -_COLSUM_TOL ||
            throw(
            ArgumentError(
                "$name diagonal entry ($j, $j) must be non-negative, got $(Σf[j, j])"
            )
        )
    end
    @inbounds for j in 1:S
        for i in (j + 1):S
            a = Σf[i, j]
            b = Σf[j, i]
            scale = max(1.0, abs(a), abs(b))
            abs(a - b) <= _SYM_TOL * scale || throw(
                ArgumentError(
                    "$name must be symmetric; entries ($i, $j) = $a and ($j, $i) = $b differ"
                )
            )
            avg = 0.5 * (a + b)
            Σf[i, j] = avg
            Σf[j, i] = avg
        end
    end
    return Σf
end

function _symmetrize_inplace!(M::Matrix{Float64})
    S = size(M, 1)
    @inbounds for j in 1:S
        for i in (j + 1):S
            avg = 0.5 * (M[i, j] + M[j, i])
            M[i, j] = avg
            M[j, i] = avg
        end
    end
    return M
end

const _ImmigrationInput = Union{
    NamedTuple{(:mean, :cov), <:Tuple{AbstractVector{<:Real}, AbstractMatrix{<:Real}}},
    NamedTuple{(:cov, :mean), <:Tuple{AbstractMatrix{<:Real}, AbstractVector{<:Real}}},
}

const _NormImmigration = NamedTuple{(:mean, :cov), Tuple{Vector{Float64}, Matrix{Float64}}}

_extract_immigration(::Nothing, ::Int) = nothing

function _extract_immigration(imm::_ImmigrationInput, S::Int)
    m = _validate_nonneg_vector(imm.mean, S, "immigration.mean")
    C = _validate_covariance(imm.cov, S, "immigration.cov")
    return (mean = m, cov = C)
end

function _extract_immigration(imm, ::Int)
    return throw(
        ArgumentError(
            "immigration must be `nothing` or a NamedTuple `(mean = ..., cov = ...)` with real vector/matrix fields, got $(typeof(imm))"
        )
    )
end

_normalize_immigration_seq(::Nothing, ::Int, ::Int) = nothing

function _normalize_immigration_seq(imm::_ImmigrationInput, H::Int, S::Int)
    norm_imm = _extract_immigration(imm, S)
    return fill(norm_imm, H)
end

function _normalize_immigration_seq(
        imms::AbstractVector{<:_ImmigrationInput}, H::Int, S::Int
    )
    length(imms) == H || throw(
        DimensionMismatch(
            "immigration sequence length ($(length(imms))) must match horizon ($H)"
        )
    )
    out = Vector{_NormImmigration}(undef, H)
    @inbounds for t in 1:H
        out[t] = _extract_immigration(imms[t], S)
    end
    return out
end

function _normalize_immigration_seq(imm, ::Int, ::Int)
    return throw(
        ArgumentError(
            "immigration must be `nothing`, a NamedTuple `(mean = ..., cov = ...)`, or a vector of such NamedTuples, got $(typeof(imm))"
        )
    )
end

# ----------------------------------------------------------------------------
# Exact per-individual one-step covariance V_j
# ----------------------------------------------------------------------------

"""
    demographic_step_covariance(U::AbstractMatrix{<:Real}, F::AbstractMatrix{<:Real}, j::Integer)

Compute the exact `S × S` one-step offspring and survivor covariance matrix ``V_j`` for a
single individual starting in stage `j` under the Multinomial survival/transition (`U`) plus
independent Poisson fecundity (`F`) branching law:

```math
V_j = \\mathrm{diag}(U_{\\cdot j}) - U_{\\cdot j} U_{\\cdot j}^\\top + \\mathrm{diag}(F_{\\cdot j}).
```

Off-diagonal entries are ``-U_{ij} U_{kj} \\le 0`` (capturing the negative multinomial
covariance between mutually exclusive survival destinations of a single individual), and
diagonal entries are ``U_{ij}(1 - U_{ij}) + F_{ij}``.

# Validation
Requires square, matching `S × S` matrices with finite non-negative entries, sub-stochastic
columns of `U` (``\\sum_i U_{ij} \\le 1 + 10^{-12}``), and `1 <= j <= S`.
"""
function demographic_step_covariance(
        U::AbstractMatrix{<:Real}, F::AbstractMatrix{<:Real}, j::Integer
    )
    Uf, Ff = _validate_and_convert_uf(U, F)
    S = size(Uf, 1)
    1 <= j <= S ||
        throw(ArgumentError("source stage index j ($j) must lie in 1:$S"))
    ji = Int(j)
    V = Matrix{Float64}(undef, S, S)
    @inbounds for col in 1:S
        uc = Uf[col, ji]
        for row in 1:S
            ur = Uf[row, ji]
            if row == col
                V[row, col] = ur * (1.0 - ur) + Ff[row, ji]
            else
                V[row, col] = -ur * uc
            end
        end
    end
    return V
end

# Compute one step of (μ_next, Σ_next) using preallocated scratch buffers.
function _demographic_moment_step!(
        A::Matrix{Float64},
        tmp::Matrix{Float64},
        U_scaled::Matrix{Float64},
        D::Matrix{Float64},
        Uf::Matrix{Float64},
        Ff::Matrix{Float64},
        μ::Vector{Float64},
        Σ::Matrix{Float64},
        imm::Union{Nothing, _NormImmigration}
    )
    S = length(μ)
    @. A = Uf + Ff
    μ_next = A * μ

    # Propagated covariance: A * Σ * A'
    mul!(tmp, A, Σ)
    Σ_next = Matrix{Float64}(undef, S, S)
    mul!(Σ_next, tmp, transpose(A))

    # Demographic innovation covariance: Σ_j μ_j V_j
    # Off-diagonals: -(U * diag(μ) * U')
    # Diagonals:     Σ_j μ_j * (U_{ij} * (1 - U_{ij}) + F_{ij})  (cancellation-free near U_{ij}=1)
    @inbounds for j in 1:S
        μj = μ[j]
        for i in 1:S
            U_scaled[i, j] = Uf[i, j] * μj
        end
    end
    mul!(D, U_scaled, transpose(Uf))
    @inbounds for j in 1:S
        for i in 1:S
            i == j && continue
            Σ_next[i, j] -= D[i, j]
        end
    end
    @inbounds for i in 1:S
        diag_d = 0.0
        for j in 1:S
            uij = Uf[i, j]
            diag_d += μ[j] * (uij * (1.0 - uij) + Ff[i, j])
        end
        Σ_next[i, i] += diag_d
    end

    if imm !== nothing
        μ_next .+= imm.mean
        Σ_next .+= imm.cov
    end

    _symmetrize_inplace!(Σ_next)
    return μ_next, Σ_next
end

# ----------------------------------------------------------------------------
# Exact demographic moment recursion
# ----------------------------------------------------------------------------

"""
    demographic_moments(U, F, μ, Σ; immigration = nothing)
    demographic_moments(U, F, n0; immigration = nothing)
    demographic_moments(U, F, μ0, Σ0, horizon; immigration = nothing)
    demographic_moments(U, F, n0, horizon; immigration = nothing)
    demographic_moments(Us, Fs, μ0, Σ0; immigration = nothing)
    demographic_moments(Us, Fs, n0; immigration = nothing)

Propagate the exact mean vector and covariance matrix of a discrete-time multitype
branching population with Multinomial survival/transition matrices `U` and independent
Poisson fecundity matrices `F`.

For a single step from ``(\\mu_t, \\Sigma_t)``:

```math
\\mu_{t+1} = (U + F)\\mu_t + \\mu_{\\text{imm}},
```
```math
\\Sigma_{t+1} = (U + F)\\Sigma_t (U + F)^\\top + \\sum_{j=1}^S \\mu_{j,t} V_j + \\Sigma_{\\text{imm}},
```

where ``V_j = \\mathrm{diag}(U_{\\cdot j}) - U_{\\cdot j} U_{\\cdot j}^\\top + \\mathrm{diag}(F_{\\cdot j})``
is [`demographic_step_covariance`](@ref). Exact symmetry `0.5 * (Σ + Σ')` is enforced on
every step.

# Arguments
- `U`, `F` (or vectors `Us`, `Fs` of length `horizon`): Square `S × S` sub-stochastic
  survival/transition and non-negative fecundity matrices.
- `μ`, `Σ` (or `μ0`, `Σ0`): Mean vector (length `S`, non-negative) and symmetric `S × S`
  covariance matrix of the state. When `Σ` / `Σ0` is omitted, a deterministic initial state
  `n0` with zero covariance is assumed.
- `horizon::Integer`: Non-negative number of projection steps for stationary `(U, F)`.
- `immigration`: Optional independent immigration contribution specified as `nothing`, a
  `NamedTuple` `(mean = ..., cov = ...)` applied at every step, or (for multi-step calls) a
  vector of `horizon` such `NamedTuple`s.

# Returns
- Single-step methods return `(mean = μ_next, cov = Σ_next)`.
- Multi-step methods return `(means, covs)` where `means[τ + 1]` and `covs[τ + 1]` give the
  exact mean vector and covariance matrix at time `τ ∈ 0:horizon` (length `horizon + 1`).

# Scaling Note
Each step performs dense `S × S` matrix multiplications, so a trajectory of length `H`
scales as ``O(H S^3)`` time and ``O(H S^2)`` memory. This is instantaneous for typical
stage-structured MPMs (`S ≤ 25`), but use caution on dense IPM meshes (`S > 35`), where
coarsening or Monte Carlo ensembles may be preferable.

# Note on Sampler Comparison
These moments describe the exact nominal Multinomial + Poisson law. In contrast,
[`demographic_step!`](@ref) switches [`rand_poisson`](@ref) and [`rand_binomial`](@ref) to
rounded Normal approximations at component means / `n * min(p, 1 - p) >= 30`, introducing a
small `≈ +1/12` Sheppard rounding variance offset per rounded component at large counts.
"""
function demographic_moments(
        U::AbstractMatrix{<:Real},
        F::AbstractMatrix{<:Real},
        μ::AbstractVector{<:Real},
        Σ::AbstractMatrix{<:Real};
        immigration = nothing
    )
    Uf, Ff = _validate_and_convert_uf(U, F)
    S = size(Uf, 1)
    μf = _validate_nonneg_vector(μ, S, "μ")
    Σf = _validate_covariance(Σ, S, "Σ")
    imm = _extract_immigration(immigration, S)

    A = Matrix{Float64}(undef, S, S)
    tmp = Matrix{Float64}(undef, S, S)
    U_scaled = Matrix{Float64}(undef, S, S)
    D = Matrix{Float64}(undef, S, S)
    μ_next, Σ_next = _demographic_moment_step!(A, tmp, U_scaled, D, Uf, Ff, μf, Σf, imm)
    return (mean = μ_next, cov = Σ_next)
end

function demographic_moments(
        U::AbstractMatrix{<:Real},
        F::AbstractMatrix{<:Real},
        n0::AbstractVector{<:Real};
        immigration = nothing
    )
    S = length(n0)
    return demographic_moments(U, F, n0, zeros(Float64, S, S); immigration = immigration)
end

function demographic_moments(
        U::AbstractMatrix{<:Real},
        F::AbstractMatrix{<:Real},
        μ0::AbstractVector{<:Real},
        Σ0::AbstractMatrix{<:Real},
        horizon::Integer;
        immigration = nothing
    )
    horizon >= 0 || throw(ArgumentError("horizon must be non-negative, got $horizon"))
    H = Int(horizon)
    Uf, Ff = _validate_and_convert_uf(U, F)
    S = size(Uf, 1)
    μ_cur = _validate_nonneg_vector(μ0, S, "μ0")
    Σ_cur = _validate_covariance(Σ0, S, "Σ0")
    imms = _normalize_immigration_seq(immigration, H, S)

    means = Vector{Vector{Float64}}(undef, H + 1)
    covs = Vector{Matrix{Float64}}(undef, H + 1)
    means[1] = μ_cur
    covs[1] = Σ_cur
    H == 0 && return (means = means, covs = covs)

    A = Matrix{Float64}(undef, S, S)
    tmp = Matrix{Float64}(undef, S, S)
    U_scaled = Matrix{Float64}(undef, S, S)
    D = Matrix{Float64}(undef, S, S)

    @inbounds for t in 1:H
        imm_t = imms === nothing ? nothing : imms[t]
        μ_cur, Σ_cur = _demographic_moment_step!(
            A, tmp, U_scaled, D, Uf, Ff, μ_cur, Σ_cur, imm_t
        )
        means[t + 1] = μ_cur
        covs[t + 1] = Σ_cur
    end
    return (means = means, covs = covs)
end

function demographic_moments(
        U::AbstractMatrix{<:Real},
        F::AbstractMatrix{<:Real},
        n0::AbstractVector{<:Real},
        horizon::Integer;
        immigration = nothing
    )
    S = length(n0)
    return demographic_moments(
        U, F, n0, zeros(Float64, S, S), horizon; immigration = immigration
    )
end

function demographic_moments(
        Us::AbstractVector{<:AbstractMatrix},
        Fs::AbstractVector{<:AbstractMatrix},
        μ0::AbstractVector{<:Real},
        Σ0::AbstractMatrix{<:Real};
        immigration = nothing
    )
    H = length(Us)
    length(Fs) == H ||
        throw(DimensionMismatch("Us length ($H) must match Fs length ($(length(Fs)))"))
    if H == 0
        S = length(μ0)
        S >= 1 || throw(ArgumentError("μ0 must be non-empty"))
        μ_cur = _validate_nonneg_vector(μ0, S, "μ0")
        Σ_cur = _validate_covariance(Σ0, S, "Σ0")
        _normalize_immigration_seq(immigration, 0, S)
        return (means = [μ_cur], covs = [Σ_cur])
    end

    Uf1, Ff1 = _validate_and_convert_uf(Us[1], Fs[1])
    S = size(Uf1, 1)
    μ_cur = _validate_nonneg_vector(μ0, S, "μ0")
    Σ_cur = _validate_covariance(Σ0, S, "Σ0")
    imms = _normalize_immigration_seq(immigration, H, S)

    Ufs = Vector{Matrix{Float64}}(undef, H)
    Ffs = Vector{Matrix{Float64}}(undef, H)
    Ufs[1] = Uf1
    Ffs[1] = Ff1
    @inbounds for t in 2:H
        Uft, Fft = _validate_and_convert_uf(Us[t], Fs[t])
        size(Uft, 1) == S || throw(
            DimensionMismatch(
                "matrix pair at step $t has size $(size(Uft)), expected ($S, $S)"
            )
        )
        Ufs[t] = Uft
        Ffs[t] = Fft
    end

    means = Vector{Vector{Float64}}(undef, H + 1)
    covs = Vector{Matrix{Float64}}(undef, H + 1)
    means[1] = μ_cur
    covs[1] = Σ_cur

    A = Matrix{Float64}(undef, S, S)
    tmp = Matrix{Float64}(undef, S, S)
    U_scaled = Matrix{Float64}(undef, S, S)
    D = Matrix{Float64}(undef, S, S)

    @inbounds for t in 1:H
        imm_t = imms === nothing ? nothing : imms[t]
        μ_cur, Σ_cur = _demographic_moment_step!(
            A, tmp, U_scaled, D, Ufs[t], Ffs[t], μ_cur, Σ_cur, imm_t
        )
        means[t + 1] = μ_cur
        covs[t + 1] = Σ_cur
    end
    return (means = means, covs = covs)
end

function demographic_moments(
        Us::AbstractVector{<:AbstractMatrix},
        Fs::AbstractVector{<:AbstractMatrix},
        n0::AbstractVector{<:Real};
        immigration = nothing
    )
    S = length(n0)
    return demographic_moments(Us, Fs, n0, zeros(Float64, S, S); immigration = immigration)
end

# ----------------------------------------------------------------------------
# Exact multitype Galton-Watson extinction PGF recursion
# ----------------------------------------------------------------------------

function _pgf_backward_step!(
        s_prev::Vector{Float64},
        U::Matrix{Float64},
        F::Matrix{Float64},
        colsums::Vector{Float64},
        s_cur::Vector{Float64}
    )
    S = length(s_cur)
    @inbounds for j in 1:S
        surv_loss = 0.0
        fec_loss = 0.0
        for i in 1:S
            om = 1.0 - s_cur[i]
            surv_loss += U[i, j] * om
            fec_loss += F[i, j] * om
        end
        surv_factor = if surv_loss < 0.5
            clamp(1.0 - surv_loss, 0.0, 1.0)
        else
            surv_stay = 0.0
            for i in 1:S
                surv_stay += U[i, j] * s_cur[i]
            end
            clamp(max(0.0, 1.0 - colsums[j]) + surv_stay, 0.0, 1.0)
        end
        s_prev[j] = clamp(surv_factor * exp(-fec_loss), 0.0, 1.0)
    end
    return s_prev
end

function _eval_extinction_prob(s0::Vector{Float64}, n0::Vector{Float64})
    log_q = 0.0
    @inbounds for j in eachindex(s0, n0)
        nj = n0[j]
        nj == 0.0 && continue
        sj = s0[j]
        if sj <= 0.0
            return 0.0
        elseif sj < 1.0
            log_q += nj * log(sj)
        end
    end
    return exp(log_q)
end

"""
    extinction_pgf(U::AbstractMatrix{<:Real}, F::AbstractMatrix{<:Real},
                   n0::AbstractVector{<:Real}, horizon::Integer)
    extinction_pgf(Us::AbstractVector{<:AbstractMatrix},
                   Fs::AbstractVector{<:AbstractMatrix},
                   n0::AbstractVector{<:Real})

Compute the exact absorbing extinction probability curve
``q(\\tau) = \\mathbb{P}(N_\\tau = \\mathbf{0} \\mid E)`` for ``\\tau = 0, 1, \\dots, H``
under the multitype Galton–Watson branching process with Multinomial survival/transition
matrices `U` and independent Poisson fecundity matrices `F`.

For each horizon ``\\tau``, the backward probability generating function (PGF) recursion
starts at ``s_{\\tau} = \\mathbf{0}`` and steps backward ``t = \\tau, \\dots, 1`` via:

```math
s_{t-1,j} = \\left(1 - \\sum_{i=1}^S U_{t,ij}(1 - s_{t,i})\\right)
            \\exp\\!\\left(-\\sum_{i=1}^S F_{t,ij}(1 - s_{t,i})\\right),
```

giving ``\\mathbb{P}(N_\\tau = \\mathbf{0} \\mid E) = \\prod_{j=1}^S s_{0,j}^{n_{0,j}}``,
evaluated stably in log space (`sum(n0[j] * log(s0[j]))`) with an explicit guard returning
`0.0` whenever any `s0[j] == 0` with `n0[j] > 0`.

# Arguments
- `U`, `F` (or vectors `Us`, `Fs` of length `H`): Square `S × S` sub-stochastic
  survival/transition and non-negative fecundity matrices.
- `n0`: Non-negative initial stage abundance vector of length `S`.
- `horizon`: Non-negative integer horizon `H` for the stationary method.

# Returns
A `Vector{Float64}` of length `H + 1` where entry `τ + 1` equals
``\\mathbb{P}(N_\\tau = \\mathbf{0} \\mid E)`` for ``\\tau = 0, 1, \\dots, H``. In
particular, entry `1` (`τ = 0`) is `1.0` if `all(==(0), n0)` and `0.0` otherwise, and the
returned curve is monotone non-decreasing in `[0, 1]`.

# Complexity
The stationary method runs in ``O(H S^2)`` time (a single pass over ``\\tau = 1:H``). For
general time-varying sequences `(Us, Fs)`, each horizon ``\\tau`` evaluates the exact
composition ``(f_1 \\circ \\dots \\circ f_\\tau)(\\mathbf{0})`` via its ``O(\\tau S^2)``
backward recursion (``O(H^2 S^2)`` for the full curve; sequences of identical references
automatically take the ``O(H S^2)`` stationary path).

# Note on Sampler Comparison
This recursion gives exact extinction probabilities for the nominal Multinomial + Poisson
law. Because [`demographic_step!`](@ref) switches to rounded Normal approximations when
component means / `n * min(p, 1 - p) >= 30`, Monte Carlo ensembles match `extinction_pgf`
exactly in the small/moderate count regime where extinction dynamics predominantly occur.
"""
function extinction_pgf(
        U::AbstractMatrix{<:Real},
        F::AbstractMatrix{<:Real},
        n0::AbstractVector{<:Real},
        horizon::Integer
    )
    horizon >= 0 || throw(ArgumentError("horizon must be non-negative, got $horizon"))
    H = Int(horizon)
    Uf, Ff = _validate_and_convert_uf(U, F)
    S = size(Uf, 1)
    n0f = _validate_nonneg_vector(n0, S, "n0")

    colsums = Float64[sum(@view Uf[:, j]) for j in 1:S]
    curve = Vector{Float64}(undef, H + 1)
    s_cur = zeros(Float64, S)
    s_prev = Vector{Float64}(undef, S)
    curve[1] = _eval_extinction_prob(s_cur, n0f)

    @inbounds for τ in 1:H
        _pgf_backward_step!(s_prev, Uf, Ff, colsums, s_cur)
        s_cur, s_prev = s_prev, s_cur
        curve[τ + 1] = _eval_extinction_prob(s_cur, n0f)
    end
    return curve
end

function extinction_pgf(
        Us::AbstractVector{<:AbstractMatrix},
        Fs::AbstractVector{<:AbstractMatrix},
        n0::AbstractVector{<:Real}
    )
    H = length(Us)
    length(Fs) == H ||
        throw(DimensionMismatch("Us length ($H) must match Fs length ($(length(Fs)))"))
    if H == 0
        S = length(n0)
        S >= 1 || throw(ArgumentError("n0 must be non-empty"))
        n0f = _validate_nonneg_vector(n0, S, "n0")
        return Float64[_eval_extinction_prob(zeros(Float64, S), n0f)]
    end

    # Stationary fast path when all steps reference identical matrices
    if H > 1
        all_same = true
        @inbounds for t in 2:H
            if !(Us[t] === Us[1] && Fs[t] === Fs[1])
                all_same = false
                break
            end
        end
        if all_same
            U1, F1 = _validate_and_convert_uf(Us[1], Fs[1])
            return extinction_pgf(U1, F1, n0, H)
        end
    end

    Uf1, Ff1 = _validate_and_convert_uf(Us[1], Fs[1])
    S = size(Uf1, 1)
    n0f = _validate_nonneg_vector(n0, S, "n0")

    Ufs = Vector{Matrix{Float64}}(undef, H)
    Ffs = Vector{Matrix{Float64}}(undef, H)
    colsums_seq = Vector{Vector{Float64}}(undef, H)
    Ufs[1] = Uf1
    Ffs[1] = Ff1
    colsums_seq[1] = Float64[sum(@view Uf1[:, j]) for j in 1:S]

    @inbounds for t in 2:H
        Uft, Fft = _validate_and_convert_uf(Us[t], Fs[t])
        size(Uft, 1) == S || throw(
            DimensionMismatch(
                "matrix pair at step $t has size $(size(Uft)), expected ($S, $S)"
            )
        )
        Ufs[t] = Uft
        Ffs[t] = Fft
        colsums_seq[t] = Float64[sum(@view Uft[:, j]) for j in 1:S]
    end

    curve = Vector{Float64}(undef, H + 1)
    s_cur = zeros(Float64, S)
    s_prev = Vector{Float64}(undef, S)
    curve[1] = _eval_extinction_prob(s_cur, n0f)

    @inbounds for τ in 1:H
        fill!(s_cur, 0.0)
        for t in τ:-1:1
            _pgf_backward_step!(s_prev, Ufs[t], Ffs[t], colsums_seq[t], s_cur)
            s_cur, s_prev = s_prev, s_cur
        end
        curve[τ + 1] = _eval_extinction_prob(s_cur, n0f)
    end
    return curve
end
