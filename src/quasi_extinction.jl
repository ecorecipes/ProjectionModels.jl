"""
Quasi-extinction analysis for stochastic population projections.

Computes extinction risk metrics from stochastic simulation results.

Reference: Morris & Doak (2002) Quantitative Conservation Biology.
"""

"""
    QuasiExtinctionResult

Result of quasi-extinction analysis.

# Fields
- `threshold`: Population size threshold for quasi-extinction
- `prob_extinct`: Probability of reaching below threshold by end of simulation
- `mean_time_to_extinction`: Mean time to first crossing below threshold (NaN if never)
- `extinction_times`: Vector of extinction times per replicate (Inf if survived)
- `cumulative_risk`: Cumulative probability of extinction at each time step
"""
struct QuasiExtinctionResult{T<:Real}
    threshold::T
    prob_extinct::T
    mean_time_to_extinction::T
    extinction_times::Vector{T}
    cumulative_risk::Vector{T}
end

"""
    quasi_extinction(trajectories::AbstractMatrix; threshold = 1.0)
    quasi_extinction(pop_sizes::AbstractVector{<:AbstractVector}; threshold = 1.0)
    quasi_extinction(sol::AbstractProjectionSolution; threshold = 1.0)
    quasi_extinction(sols::AbstractVector{<:AbstractProjectionSolution}; threshold = 1.0)
    quasi_extinction(kernels::AbstractVector{<:AbstractMatrix}, env::MarkovEnvironment,
                     n0::AbstractVector, tspan::Int;
                     threshold = 1.0, n_reps = 100, initial_state = nothing,
                     rng = Random.default_rng())

Analyse quasi-extinction risk from population trajectories, projection solutions,
or a Markov-switching set of projection matrices.

# Arguments
- `trajectories`: Matrix of size `(n_time × n_reps)` with total population sizes
- `threshold`: Population size below which quasi-extinction is declared

# Returns
A [`QuasiExtinctionResult`](@ref) with extinction probability, mean time to
extinction, replicate extinction times, and cumulative extinction risk curve.
"""
function quasi_extinction(trajectories::AbstractMatrix; threshold::Real=1.0)
    n_time, n_reps = size(trajectories)
    n_time >= 1 && n_reps >= 1 ||
        throw(ArgumentError("trajectories must be non-empty, got size $(size(trajectories))"))
    T = Float64

    # Find first extinction time for each replicate
    ext_times = fill(Inf, n_reps)
    for rep in 1:n_reps
        for t in 1:n_time
            if trajectories[t, rep] < threshold
                ext_times[rep] = T(t)
                break
            end
        end
    end

    # Probability of extinction by end
    n_extinct = count(isfinite, ext_times)
    prob_extinct = n_extinct / n_reps

    # Mean time to extinction (only for those that went extinct)
    finite_times = filter(isfinite, ext_times)
    mean_ext_time = isempty(finite_times) ? T(NaN) : mean(finite_times)

    # Cumulative risk curve
    cumulative = zeros(T, n_time)
    for t in 1:n_time
        cumulative[t] = count(x -> x <= t, ext_times) / n_reps
    end

    return QuasiExtinctionResult{T}(T(threshold), prob_extinct,
                                    mean_ext_time, ext_times, cumulative)
end

function quasi_extinction(pop_sizes::AbstractVector{<:AbstractVector}; threshold::Real=1.0)
    isempty(pop_sizes) && throw(ArgumentError("pop_sizes must not be empty"))
    n_reps = length(pop_sizes)
    n_time = maximum(length, pop_sizes)

    # Pad shorter trajectories with their last value
    trajectories = zeros(Float64, n_time, n_reps)
    for (rep, traj) in enumerate(pop_sizes)
        for t in 1:length(traj)
            trajectories[t, rep] = traj[t]
        end
        for t in (length(traj) + 1):n_time
            trajectories[t, rep] = traj[end]
        end
    end

    return quasi_extinction(trajectories; threshold=threshold)
end

function quasi_extinction(sol::AbstractProjectionSolution; threshold::Real=1.0)
    totals = reshape([Float64(sum(u)) for u in sol.u], :, 1)
    return quasi_extinction(totals; threshold=threshold)
end

function quasi_extinction(sols::AbstractVector{<:AbstractProjectionSolution};
                          threshold::Real=1.0)
    isempty(sols) && throw(ArgumentError("sols must not be empty"))
    pop_sizes = [[Float64(sum(u)) for u in s.u] for s in sols]
    return quasi_extinction(pop_sizes; threshold=threshold)
end

function quasi_extinction(kernels::AbstractVector{<:AbstractMatrix},
                          env::MarkovEnvironment, n0::AbstractVector, tspan::Int;
                          threshold::Real=1.0, n_reps::Int=100,
                          initial_state::Union{Int,Symbol,Nothing}=nothing,
                          rng::AbstractRNG=Random.default_rng())
    res = project_markov(rng, kernels, env, n0, tspan;
                         n_reps=n_reps, initial_state=initial_state)
    return quasi_extinction(res.trajectories; threshold=threshold)
end
