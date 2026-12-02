"""
Transient dynamics metrics for structured population models (Stott et al. 2011).

Computes standardised population amplification, attenuation, and asymptotic
inertia bounds as well as case-specific transient metrics for arbitrary initial
stage or size distributions.

Reference:
- Stott, I., Townley, S. & Hodgson, D. J. (2011). A framework for studying
  transient dynamics of population projection matrix models. Ecology Letters
  14: 959–970.
"""

# Dominant spectral projector P_1 of a standardised matrix A_hat = A / λ_1.
# When λ_1 is simple (the standard Perron-Frobenius case), P_1 = w * v' with
# sum(w) = 1 and dot(v, w) = 1. When λ_1 has geometric multiplicity > 1 (e.g.
# block-diagonal or identity matrices), sums over the λ = λ_1 eigenspace so
# that P_1 = I for the identity matrix.
function _dominant_projector(A_hat::Matrix{Float64}, is_nonneg::Bool)
    n = size(A_hat, 1)
    F = eigen(A_hat)
    vals = F.values
    λ_max = maximum(real, vals)
    tol = 1.0e-10 * max(1.0, abs(λ_max))
    dom_idx = findall(v -> abs(v - λ_max) <= tol, vals)

    if length(dom_idx) == 1
        ea = eigenanalysis_full(A_hat)
        w = copy(ea.stable_dist)
        v = copy(ea.repro_value)
        if is_nonneg
            w .= ifelse.(abs.(w) .< 1.0e-12, 0.0, w)
            v .= ifelse.(abs.(v) .< 1.0e-12, 0.0, v)
            ws = sum(w)
            ws > 0 && (w ./= ws)
            vw = dot(v, w)
            abs(vw) > eps(Float64) && (v ./= vw)
        end
        P1 = w * transpose(v)
        return P1
    end

    # Multi-dimensional dominant eigenspace: attempt full biorthogonal projection
    V = F.vectors
    luV = lu(V; check = false)
    if issuccess(luV)
        Vinv = inv(luV)
        P1 = real.(V[:, dom_idx] * Vinv[dom_idx, :])
        if is_nonneg
            P1 .= ifelse.(abs.(P1) .< 1.0e-12, 0.0, P1)
        end
        return P1
    end

    # Defective fallback
    ea = eigenanalysis_full(A_hat)
    return ea.stable_dist * transpose(ea.repro_value)
end

function _standardise_projection(A::AbstractMatrix)
    size(A, 1) == size(A, 2) || throw(DimensionMismatch("Projection matrix must be square"))
    size(A, 1) >= 1 || throw(ArgumentError("Projection matrix must be non-empty"))
    Af = Matrix{Float64}(A)
    λ = lambda(Af)
    λ > 0 || throw(ArgumentError("Dominant eigenvalue must be positive, got $λ"))
    A_hat = Af ./ λ
    is_nonneg = all(>=(0.0), Af)
    return A_hat, λ, is_nonneg
end

function _validate_initial_vector(n0::AbstractVector, n::Int)
    length(n0) == n ||
        throw(DimensionMismatch("Initial vector length ($(length(n0))) must match matrix size ($n)"))
    n0f = Float64.(n0)
    s = norm(n0f, 1)
    s > 0 || throw(ArgumentError("Initial population vector must have positive 1-norm"))
    return n0f ./ s
end

_min_col_sum(M::AbstractMatrix) = minimum(sum(M; dims = 1))
_max_col_sum(M::AbstractMatrix) = maximum(sum(abs, M; dims = 1))

"""
    first_step_amplification(A::AbstractMatrix)
    first_step_amplification(sol::AbstractProjectionSolution)

Upper bound on first-step transient amplification ``\\overline{\\rho}_1``
(Stott et al. 2011): the 1-norm of the standardised projection matrix
``\\hat{A} = A / \\lambda_1``, equal to its largest column sum.

Satisfies ``\\overline{\\rho}_1 \\ge 1``.
"""
function first_step_amplification(A::AbstractMatrix)
    A_hat, _, _ = _standardise_projection(A)
    return opnorm(A_hat, 1)
end

function first_step_amplification(sol::AbstractProjectionSolution)
    return first_step_amplification(_get_single_kernel(sol))
end

"""
    attenuation_envelope(A::AbstractMatrix, t::Integer)
    attenuation_envelope(sol::AbstractProjectionSolution, t::Integer)

Lower transient envelope ``\\underline{\\rho}_t`` at discrete step `t >= 0`
for a non-negative projection matrix `A`: the minimum column sum of
``\\hat{A}^t = (A / \\lambda_1)^t``, giving the smallest possible standardised
population size at time `t` over all unit-norm non-negative initial vectors.
"""
function attenuation_envelope(A::AbstractMatrix, t::Integer)
    t >= 0 || throw(ArgumentError("t must be non-negative, got $t"))
    A_hat, _, _ = _standardise_projection(A)
    t == 0 && return 1.0
    return Float64(_min_col_sum(A_hat^t))
end

function attenuation_envelope(sol::AbstractProjectionSolution, t::Integer)
    return attenuation_envelope(_get_single_kernel(sol), t)
end

"""
    first_step_attenuation(A::AbstractMatrix)
    first_step_attenuation(sol::AbstractProjectionSolution)

First-step transient attenuation ``\\underline{\\rho}_1`` (Stott et al. 2011):
the minimum column sum of the standardised projection matrix
``\\hat{A} = A / \\lambda_1``.

Satisfies ``0 \\le \\underline{\\rho}_1 \\le 1``.
"""
function first_step_attenuation(A::AbstractMatrix)
    A_hat, _, _ = _standardise_projection(A)
    return Float64(_min_col_sum(A_hat))
end

function first_step_attenuation(sol::AbstractProjectionSolution)
    return first_step_attenuation(_get_single_kernel(sol))
end

"""
    upper_inertia(A::AbstractMatrix)
    upper_inertia(sol::AbstractProjectionSolution)

Asymptotic upper bound on transient inertia ``\\overline{\\rho}_\\infty``
(Stott et al. 2011): the maximum long-term standardised population size over all
non-negative initial stage distributions, equal to ``\\max_j v_j`` when the
stable stage distribution `w` satisfies ``\\|w\\|_1 = 1`` and reproductive value
`v` satisfies ``v^\\top w = 1``.

Satisfies ``\\overline{\\rho}_\\infty \\ge 1``.
"""
function upper_inertia(A::AbstractMatrix)
    A_hat, _, is_nonneg = _standardise_projection(A)
    P1 = _dominant_projector(A_hat, is_nonneg)
    return opnorm(P1, 1)
end

upper_inertia(sol::AbstractProjectionSolution) = upper_inertia(_get_single_kernel(sol))

"""
    lower_inertia(A::AbstractMatrix)
    lower_inertia(sol::AbstractProjectionSolution)

Asymptotic lower bound on transient inertia ``\\underline{\\rho}_\\infty``
(Stott et al. 2011): the minimum long-term standardised population size over all
non-negative initial stage distributions, equal to ``\\min_j v_j`` when
``\\|w\\|_1 = 1`` and ``v^\\top w = 1``.

Satisfies ``0 \\le \\underline{\\rho}_\\infty \\le 1``.
"""
function lower_inertia(A::AbstractMatrix)
    A_hat, _, is_nonneg = _standardise_projection(A)
    P1 = _dominant_projector(A_hat, is_nonneg)
    return max(0.0, Float64(_min_col_sum(P1)))
end

lower_inertia(sol::AbstractProjectionSolution) = lower_inertia(_get_single_kernel(sol))

"""
    max_attenuation(A::AbstractMatrix; tmax = 1000, tol = 1e-8, return_time = false)
    max_attenuation(sol::AbstractProjectionSolution; kwargs...)

Maximum transient attenuation ``\\underline{\\rho}_{\\max}`` (Stott et al. 2011):
the smallest value of the lower envelope ``\\underline{\\rho}_t`` across all
time steps ``t \\ge 0``.

Returns a scalar `Float64` by default, or `(value, t_min)` when
`return_time = true`. Satisfies
``0 \\le \\underline{\\rho}_{\\max} \\le \\underline{\\rho}_1 \\le 1`` and
``\\underline{\\rho}_{\\max} \\le \\underline{\\rho}_\\infty``.
"""
function max_attenuation(
        A::AbstractMatrix; tmax::Integer = 1000, tol::Real = 1.0e-8,
        return_time::Bool = false
    )
    tmax >= 1 || throw(ArgumentError("tmax must be at least 1, got $tmax"))
    A_hat, _, is_nonneg = _standardise_projection(A)
    P1 = _dominant_projector(A_hat, is_nonneg)
    p1_norm = max(1.0, opnorm(P1, 1))
    lim = max(0.0, Float64(_min_col_sum(P1)))

    best = 1.0
    t_best = 0
    Φ = copy(A_hat)
    converged = false
    for k in 1:tmax
        val = Float64(_min_col_sum(Φ))
        if val < best
            best = val
            t_best = k
        end
        if opnorm(Φ - P1, 1) < tol * p1_norm
            converged = true
            break
        end
        Φ = Φ * A_hat
    end
    if converged && lim < best
        best = lim
    end
    best = max(0.0, best)
    return return_time ? (best, t_best) : best
end

function max_attenuation(sol::AbstractProjectionSolution; kwargs...)
    return max_attenuation(_get_single_kernel(sol); kwargs...)
end

"""
    case_inertia(A::AbstractMatrix, n0::AbstractVector)
    case_inertia(sol::AbstractProjectionSolution, n0::AbstractVector)

Case-specific asymptotic transient inertia ``\\rho_\\infty(n_0)`` (Stott et al. 2011)
for a specific initial population vector `n0`: the asymptotic standardised
population size ``\\lim_{t \\to \\infty} \\|\\hat{A}^t \\hat{n}_0\\|_1``.

Satisfies ``\\underline{\\rho}_\\infty \\le \\rho_\\infty(n_0) \\le \\overline{\\rho}_\\infty``
for any non-negative `n0`.
"""
function case_inertia(A::AbstractMatrix, n0::AbstractVector)
    A_hat, _, is_nonneg = _standardise_projection(A)
    n0_hat = _validate_initial_vector(n0, size(A_hat, 1))
    P1 = _dominant_projector(A_hat, is_nonneg)
    return norm(P1 * n0_hat, 1)
end

function case_inertia(sol::AbstractProjectionSolution, n0::AbstractVector)
    return case_inertia(_get_single_kernel(sol), n0)
end

"""
    case_attenuation(A::AbstractMatrix, n0::AbstractVector;
                     tmax = 1000, tol = 1e-8, return_time = false)
    case_attenuation(sol::AbstractProjectionSolution, n0::AbstractVector; kwargs...)

Case-specific maximum transient attenuation for initial population vector `n0`:
the minimum standardised population size ``\\min_{t \\ge 0} \\|\\hat{A}^t \\hat{n}_0\\|_1``.

Returns a scalar `Float64` by default, or `(value, t_min)` when
`return_time = true`. Satisfies
``\\underline{\\rho}_{\\max} \\le \\text{case\\_attenuation}(A, n_0) \\le 1``.
"""
function case_attenuation(
        A::AbstractMatrix, n0::AbstractVector;
        tmax::Integer = 1000, tol::Real = 1.0e-8,
        return_time::Bool = false
    )
    tmax >= 1 || throw(ArgumentError("tmax must be at least 1, got $tmax"))
    A_hat, _, is_nonneg = _standardise_projection(A)
    u = _validate_initial_vector(n0, size(A_hat, 1))
    P1 = _dominant_projector(A_hat, is_nonneg)
    u_lim = P1 * u
    lim = norm(u_lim, 1)
    lim_scale = max(1.0, lim)

    best = 1.0
    t_best = 0
    converged = false
    for k in 1:tmax
        u = A_hat * u
        val = norm(u, 1)
        if val < best
            best = val
            t_best = k
        end
        if norm(u - u_lim, 1) < tol * lim_scale
            converged = true
            break
        end
    end
    if converged && lim < best
        best = lim
    end
    return return_time ? (best, t_best) : best
end

function case_attenuation(sol::AbstractProjectionSolution, n0::AbstractVector; kwargs...)
    return case_attenuation(_get_single_kernel(sol), n0; kwargs...)
end

"""
    transient_summary(A::AbstractMatrix, n0 = nothing; tmax = 1000, tol = 1e-8)
    transient_summary(sol::AbstractProjectionSolution, n0 = nothing; kwargs...)

Compute a `NamedTuple` summarising the Stott et al. (2011) transient bounds for
`A`: `first_step_amplification`, `max_amplification`, `max_amplification_time`,
`first_step_attenuation`, `max_attenuation`, `max_attenuation_time`,
`upper_inertia`, and `lower_inertia`.

When an initial vector `n0` is provided, also includes `case_attenuation`,
`case_attenuation_time`, and `case_inertia`.
"""
function transient_summary(
        A::AbstractMatrix, n0::Union{AbstractVector, Nothing} = nothing;
        tmax::Integer = 1000, tol::Real = 1.0e-8
    )
    A_hat, _, is_nonneg = _standardise_projection(A)
    P1 = _dominant_projector(A_hat, is_nonneg)
    p1_norm = max(1.0, opnorm(P1, 1))

    rho1_up = opnorm(A_hat, 1)
    rho1_lo = Float64(_min_col_sum(A_hat))
    up_in = opnorm(P1, 1)
    lo_in = max(0.0, Float64(_min_col_sum(P1)))

    best_up, t_up = 1.0, 0
    best_lo, t_lo = 1.0, 0
    Φ = copy(A_hat)
    converged = false
    for k in 1:tmax
        v_up = opnorm(Φ, 1)
        v_lo = Float64(_min_col_sum(Φ))
        if v_up > best_up
            best_up = v_up
            t_up = k
        end
        if v_lo < best_lo
            best_lo = v_lo
            t_lo = k
        end
        if opnorm(Φ - P1, 1) < tol * p1_norm
            converged = true
            break
        end
        Φ = Φ * A_hat
    end
    if converged
        up_in > best_up && (best_up = up_in)
        lo_in < best_lo && (best_lo = lo_in)
    end
    best_lo = max(0.0, best_lo)

    base_nt = (
        first_step_amplification = rho1_up,
        max_amplification = best_up,
        max_amplification_time = t_up,
        first_step_attenuation = rho1_lo,
        max_attenuation = best_lo,
        max_attenuation_time = t_lo,
        upper_inertia = up_in,
        lower_inertia = lo_in,
    )

    if n0 === nothing
        return base_nt
    end

    c_att, c_t = case_attenuation(A, n0; tmax = tmax, tol = tol, return_time = true)
    c_in = case_inertia(A, n0)
    return merge(
        base_nt,
        (
            case_attenuation = c_att,
            case_attenuation_time = c_t,
            case_inertia = c_in,
        )
    )
end

function transient_summary(
        sol::AbstractProjectionSolution,
        n0::Union{AbstractVector, Nothing} = nothing; kwargs...
    )
    return transient_summary(_get_single_kernel(sol), n0; kwargs...)
end
