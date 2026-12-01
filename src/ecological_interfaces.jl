"""
Shared demographic effective population size helper (Hill 1972; Felsenstein 1971;
Engen, Lande & Sæther 2005) and EcologicalInterfaces adapter hooks.
"""

# Compute exact demographic generation time T (Bienvenu & Legendre 2015) and
# reproductive-value demographic variance σ_d² (Engen, Lande & Sæther 2005)
# from a survival/growth matrix U and reproduction matrix R = F + C.
function _demographic_ne_quantities(U::AbstractMatrix, R::AbstractMatrix;
                                    repro_variance_ratio::Real=1.0)
    repro_variance_ratio >= 0 ||
        throw(ArgumentError("repro_variance_ratio must be non-negative, got $repro_variance_ratio"))
    size(U) == size(R) ||
        throw(DimensionMismatch("U $(size(U)) and R $(size(R)) must have matching dimensions"))
    Uf = Matrix{Float64}(U)
    Rf = Matrix{Float64}(R)
    A = Uf .+ Rf
    ea = eigenanalysis_full(A)
    λ = ea.lambda
    w = abs.(ea.stable_dist)
    ws = sum(w)
    ws > 0 && (w ./= ws)
    v = abs.(ea.repro_value)
    vw = dot(v, w)
    abs(vw) > eps(Float64) && (v ./= vw)

    repro_flux = dot(v, Rf * w)
    T_gen = repro_flux > eps(Float64) ? λ / repro_flux : NaN

    # Stage-specific variance in individual reproductive value contribution W_j
    n = size(A, 1)
    φ = Float64(repro_variance_ratio)
    v2 = v .^ 2
    σ2_d = 0.0
    for j in 1:n
        mean_u = 0.0
        sec_u = 0.0
        sec_r = 0.0
        @inbounds for i in 1:n
            uij = Uf[i, j]
            rij = Rf[i, j]
            mean_u += v[i] * uij
            sec_u += v2[i] * uij
            sec_r += v2[i] * rij
        end
        var_u = max(0.0, sec_u - mean_u^2)
        var_r = max(0.0, φ * sec_r)
        σ2_d += w[j] * (var_u + var_r)
    end

    return (lambda=λ, generation_time=T_gen, sigma_d2=σ2_d)
end

function _demographic_effective_size(def::EcologicalInterfaces.ProportionalEffectiveSize,
                                     N::Real; scope::Symbol=:local, ploidy::Int=2)
    return EcologicalInterfaces.effective_size(def, N; scope=scope, ploidy=ploidy)
end

function _demographic_effective_size(def::EcologicalInterfaces.VarianceEffectiveSize,
                                     U::AbstractMatrix, R::AbstractMatrix, N::Real;
                                     repro_variance_ratio::Real=1.0,
                                     scope::Symbol=:local, ploidy::Int=2)
    Nf = Float64(N)
    Nf > 0 || throw(ArgumentError("census size N must be positive, got $N"))
    q = _demographic_ne_quantities(U, R; repro_variance_ratio=repro_variance_ratio)
    if !isfinite(q.generation_time) || q.generation_time <= 0
        return EcologicalInterfaces.EffectiveSizeEstimate(NaN, NaN, def; scope=scope,
                                                          timescale=:contemporary,
                                                          source=:analytical, ploidy=ploidy,
                                                          notes="reproductive flux is zero; demographic N_{e,V} undefined")
    end
    if q.sigma_d2 <= 0
        return EcologicalInterfaces.EffectiveSizeEstimate(Inf, 1.0, def; scope=scope,
                                                          timescale=:contemporary,
                                                          source=:analytical, ploidy=ploidy,
                                                          notes="zero demographic variance; N_{e,V} is infinite")
    end
    ne = (q.lambda^2 * Nf) / (q.sigma_d2 * q.generation_time)
    ret = max(0.0, 1.0 - 1.0 / (ploidy * ne))
    notes = "Engen-Lande-Saether demographic variance Ne (lambda=$(round(q.lambda; digits=4)), T=$(round(q.generation_time; digits=4)), sigma_d2=$(round(q.sigma_d2; digits=4)), N=$Nf)"
    return EcologicalInterfaces.EffectiveSizeEstimate(ne, ret, def; scope=scope,
                                                      timescale=:contemporary,
                                                      source=:analytical, ploidy=ploidy,
                                                      notes=notes)
end

function _demographic_effective_size(def::EcologicalInterfaces.InbreedingEffectiveSize,
                                     U::AbstractMatrix, R::AbstractMatrix, N::Real;
                                     repro_variance_ratio::Real=1.0,
                                     scope::Symbol=:local, ploidy::Int=2)
    Nf = Float64(N)
    Nf > 0 || throw(ArgumentError("census size N must be positive, got $N"))
    q = _demographic_ne_quantities(U, R; repro_variance_ratio=repro_variance_ratio)
    if !isfinite(q.generation_time) || q.generation_time <= 0
        return EcologicalInterfaces.EffectiveSizeEstimate(NaN, NaN, def; scope=scope,
                                                          timescale=:contemporary,
                                                          source=:analytical, ploidy=ploidy,
                                                          notes="reproductive flux is zero; demographic N_{e,I} undefined")
    end
    if q.sigma_d2 <= 0
        return EcologicalInterfaces.EffectiveSizeEstimate(Inf, 1.0, def; scope=scope,
                                                          timescale=:contemporary,
                                                          source=:analytical, ploidy=ploidy,
                                                          notes="zero demographic variance; N_{e,I} is infinite")
    end
    ne = (q.lambda * Nf) / (q.sigma_d2 * q.generation_time)
    ret = max(0.0, 1.0 - 1.0 / (ploidy * ne))
    notes = "Hill-Crow-Engen demographic inbreeding Ne (lambda=$(round(q.lambda; digits=4)), T=$(round(q.generation_time; digits=4)), sigma_d2=$(round(q.sigma_d2; digits=4)), N=$Nf)"
    return EcologicalInterfaces.EffectiveSizeEstimate(ne, ret, def; scope=scope,
                                                      timescale=:contemporary,
                                                      source=:analytical, ploidy=ploidy,
                                                      notes=notes)
end

function _demographic_effective_size(def::EcologicalInterfaces.EigenvalueEffectiveSize,
                                     U::AbstractMatrix, R::AbstractMatrix, N::Real;
                                     repro_variance_ratio::Real=1.0,
                                     scope::Symbol=:local, ploidy::Int=2)
    Nf = Float64(N)
    Nf > 0 || throw(ArgumentError("census size N must be positive, got $N"))
    q = _demographic_ne_quantities(U, R; repro_variance_ratio=repro_variance_ratio)
    if !isfinite(q.generation_time) || q.generation_time <= 0
        return EcologicalInterfaces.EffectiveSizeEstimate(NaN, NaN, def; scope=scope,
                                                          timescale=:multi_generation,
                                                          source=:analytical, ploidy=ploidy,
                                                          notes="reproductive flux is zero; demographic N_{e,lambda} undefined")
    end
    if q.sigma_d2 <= 0
        return EcologicalInterfaces.EffectiveSizeEstimate(Inf, 1.0, def; scope=scope,
                                                          timescale=:multi_generation,
                                                          source=:analytical, ploidy=ploidy,
                                                          notes="zero demographic variance; N_{e,lambda} is infinite")
    end
    ne = (q.lambda^2 * Nf) / (q.sigma_d2 * q.generation_time)
    ret = max(0.0, 1.0 - 1.0 / (ploidy * ne))
    notes = "Hill-Felsenstein-Engen asymptotic demographic eigenvalue Ne (lambda=$(round(q.lambda; digits=4)), T=$(round(q.generation_time; digits=4)), sigma_d2=$(round(q.sigma_d2; digits=4)), N=$Nf)"
    return EcologicalInterfaces.EffectiveSizeEstimate(ne, ret, def; scope=scope,
                                                      timescale=:multi_generation,
                                                      source=:analytical, ploidy=ploidy,
                                                      notes=notes)
end

# Solution-level resilience adapter methods shared by MPMSolution and IPMSolution
function EcologicalInterfaces.evaluate_resilience(def::EcologicalInterfaces.AsymptoticResilience,
                                                  sol::AbstractProjectionSolution)
    val = log(damping_ratio(_get_single_kernel(sol)))
    return EcologicalInterfaces.ResilienceEstimate(val, def, :asymptotic_return_rate)
end

function EcologicalInterfaces.evaluate_resilience(def::EcologicalInterfaces.TransientReactivity,
                                                  sol::AbstractProjectionSolution)
    rho1 = first_step_amplification(sol)
    return EcologicalInterfaces.ResilienceEstimate(log(rho1), def, :transient_reactivity;
                                                   metadata=(;
                                                             first_step_amplification=rho1))
end

function EcologicalInterfaces.evaluate_resilience(def::EcologicalInterfaces.TransientAttenuation,
                                                  sol::AbstractProjectionSolution;
                                                  kwargs...)
    rho1 = first_step_attenuation(sol)
    rmax = max_attenuation(sol; kwargs...)
    return EcologicalInterfaces.ResilienceEstimate(rho1, def, :transient_attenuation;
                                                   metadata=(; max_attenuation=rmax))
end

function EcologicalInterfaces.evaluate_resilience(def::EcologicalInterfaces.TransientInertia,
                                                  sol::AbstractProjectionSolution;
                                                  x0::Union{AbstractVector,Nothing}=nothing)
    if def.mode == :upper
        return EcologicalInterfaces.ResilienceEstimate(upper_inertia(sol), def,
                                                       :transient_inertia_upper)
    elseif def.mode == :lower
        return EcologicalInterfaces.ResilienceEstimate(lower_inertia(sol), def,
                                                       :transient_inertia_lower)
    else
        v0 = x0 === nothing ? sol.u[1] : x0
        return EcologicalInterfaces.ResilienceEstimate(case_inertia(sol, v0), def,
                                                       :transient_inertia_case)
    end
end

function EcologicalInterfaces.evaluate_resilience(def::EcologicalInterfaces.PersistenceResilience,
                                                  sol::AbstractProjectionSolution)
    qe = quasi_extinction(sol; threshold=def.threshold)
    return EcologicalInterfaces.ResilienceEstimate(1.0 - qe.prob_extinct, def,
                                                   :persistence_probability;
                                                   horizon=Float64(sol.t[end] - sol.t[1]),
                                                   metadata=(; prob_extinct=qe.prob_extinct,
                                                             mean_time_to_extinction=qe.mean_time_to_extinction,
                                                             threshold=def.threshold))
end
