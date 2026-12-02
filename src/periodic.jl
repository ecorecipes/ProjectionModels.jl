"""
Periodic projection helpers shared across matrix and integral projection models.

Follows Caswell (2001) Section 13.1 for periodic (seasonal) matrix products:
starting at phase `k` in a `p`-phase cycle `[A_1, ..., A_p]`, one complete
cycle advances the population via the monodromy matrix
`B_k = A_{k-1} * ... * A_1 * A_p * ... * A_k`.
"""

function _validate_periodic_matrices(matrices::AbstractVector{<:AbstractMatrix})
    isempty(matrices) &&
        throw(ArgumentError("Periodic sequence must contain at least one matrix"))
    n = size(matrices[1], 1)
    size(matrices[1], 2) == n ||
        throw(DimensionMismatch("Periodic matrices must be square"))
    for (k, M) in enumerate(matrices)
        size(M) == (n, n) ||
            throw(DimensionMismatch("Matrix $k has size $(size(M)), expected ($n, $n)"))
    end
    return n
end

"""
    periodic_monodromy(matrices::AbstractVector{<:AbstractMatrix}, phase::Int = 1)

Compute the annual monodromy matrix starting at `phase` for a periodic sequence
`[A_1, ..., A_p]`:

```math
B_k = A_{k-1} \\cdots A_1 A_p \\cdots A_{k+1} A_k
```

For `phase = 1`, `B_1 = A_p * ... * A_2 * A_1`. All phase monodromy matrices
share the same dominant eigenvalue ``\\lambda_{\\text{annual}} = \\rho(B_k)``.
"""
function periodic_monodromy(matrices::AbstractVector{<:AbstractMatrix}, phase::Int = 1)
    _validate_periodic_matrices(matrices)
    p = length(matrices)
    1 <= phase <= p || throw(ArgumentError("phase ($phase) must lie in 1:$p"))
    B = Matrix{Float64}(matrices[phase])
    for offset in 1:(p - 1)
        idx = mod1(phase + offset, p)
        B = Matrix{Float64}(matrices[idx]) * B
    end
    return B
end

# Complement product C_k = A_{k-1} ... A_1 A_p ... A_{k+1}, so that B_k = C_k * A_k.
function _periodic_complement(matrices::AbstractVector{<:AbstractMatrix}, phase::Int)
    n = _validate_periodic_matrices(matrices)
    p = length(matrices)
    1 <= phase <= p || throw(ArgumentError("phase ($phase) must lie in 1:$p"))
    p == 1 && return Matrix{Float64}(I, n, n)
    C = Matrix{Float64}(matrices[mod1(phase + 1, p)])
    for offset in 2:(p - 1)
        idx = mod1(phase + offset, p)
        C = Matrix{Float64}(matrices[idx]) * C
    end
    return C
end

# Caswell (2001) eq. 13.15: ∂λ_annual / ∂A_k = (C_k' * v^(k)) * (w^(k))'
# where v^(k), w^(k) are the left and right eigenvectors of B_k with dot(v^(k), w^(k)) = 1.
function _periodic_phase_sensitivity(matrices::AbstractVector{<:AbstractMatrix}, phase::Int)
    B_k = periodic_monodromy(matrices, phase)
    ea = eigenanalysis_full(B_k)
    C_k = _periodic_complement(matrices, phase)
    v_eff = transpose(C_k) * ea.repro_value
    return v_eff * transpose(ea.stable_dist)
end

function _periodic_phase_elasticity(matrices::AbstractVector{<:AbstractMatrix}, phase::Int)
    B_k = periodic_monodromy(matrices, phase)
    ea = eigenanalysis_full(B_k)
    C_k = _periodic_complement(matrices, phase)
    S_k = (transpose(C_k) * ea.repro_value) * transpose(ea.stable_dist)
    return (Matrix{Float64}(matrices[phase]) .* S_k) ./ ea.lambda
end
