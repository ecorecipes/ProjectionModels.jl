"""
Quasi-extinction analysis for stochastic population projections.

Computes extinction risk metrics from stochastic simulation results.

Reference: Morris & Doak (2002) Quantitative Conservation Biology.
"""

"""
    QuasiExtinctionResult

Result of quasi-extinction analysis.

# Fields
- `threshold`: Population size threshold for quasi-extinction (strict `< threshold` crossing)
- `prob_extinct`: Probability of reaching strictly below `threshold` by end of simulation
- `mean_time_to_extinction`: Mean elapsed time to first crossing strictly below `threshold`
  (`NaN` if no replicate crossed)
- `extinction_times`: Vector of elapsed first-crossing times per replicate (`Inf` if never
  crossed; `0.0` or `times[1]` if initially below `threshold`)
- `cumulative_risk`: Cumulative probability of having crossed strictly below `threshold` at
  each time point
"""
struct QuasiExtinctionResult{T <: Real}
    threshold::T
    prob_extinct::T
    mean_time_to_extinction::T
    extinction_times::Vector{T}
    cumulative_risk::Vector{T}
end

"""
    quasi_extinction(trajectories::AbstractMatrix; threshold = 1.0, times = nothing)
    quasi_extinction(pop_sizes::AbstractVector{<:AbstractVector}; threshold = 1.0, times = nothing)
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
- `threshold`: Population size strictly below which quasi-extinction is declared
- `times`: Optional non-decreasing vector of length `n_time` giving the time coordinate of
  each row. When omitted (`nothing`), row `k` (`1 <= k <= n_time`) is assigned 0-based
  elapsed time `k - 1` (`0, 1, ..., n_time - 1`), matching [`project_markov`](@ref) and
  [`demographic_ensemble`](@ref) where row `1` stores the initial population at `t = 0`.
  For [`AbstractProjectionSolution`](@ref) inputs, elapsed times `sol.t .- sol.t[1]` are
  used automatically whenever all solutions share a common time grid.

# Boundary and Time-Indexing Conventions
- **Strict inequality (`< threshold`)**: A replicate is declared quasi-extinct at the first
  time point with total population strictly less than `threshold`. For integer-valued
  counts, `threshold = 1.0` therefore coincides with exact absorbing extinction (`N == 0`).
  Note that this strict `<` convention differs from `PopulationViability.jl`, which uses
  the non-strict `<= nx` threshold convention.
- **Initial state below threshold**: If a replicate starts strictly below `threshold` at
  row `1`, its first-crossing time is `0.0` (or `times[1]` when `times` is supplied), and
  `cumulative_risk[1]` includes it.

# Returns
A [`QuasiExtinctionResult`](@ref) with extinction probability, mean elapsed time to
extinction, replicate extinction times, and cumulative extinction risk curve.
"""
function quasi_extinction(
        trajectories::AbstractMatrix;
        threshold::Real = 1.0,
        times::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    n_time, n_reps = size(trajectories)
    n_time >= 1 && n_reps >= 1 ||
        throw(ArgumentError("trajectories must be non-empty, got size $(size(trajectories))"))
    isnan(threshold) && throw(ArgumentError("threshold must not be NaN"))
    T = Float64
    thr = T(threshold)

    ts = if times === nothing
        T[T(k - 1) for k in 1:n_time]
    else
        length(times) == n_time ||
            throw(
            DimensionMismatch(
                "times length ($(length(times))) must match number of time rows ($n_time)"
            )
        )
        v = Vector{T}(undef, n_time)
        @inbounds for k in 1:n_time
            tk = T(times[k])
            isfinite(tk) ||
                throw(ArgumentError("times must be finite, got $(times[k]) at index $k"))
            if k > 1 && tk < v[k - 1]
                throw(
                    ArgumentError(
                        "times must be non-decreasing, got $(v[k - 1]) followed by $tk"
                    )
                )
            end
            v[k] = tk
        end
        v
    end

    # Find first elapsed extinction time for each replicate (strict < threshold)
    ext_times = fill(Inf, n_reps)
    @inbounds for rep in 1:n_reps
        for k in 1:n_time
            if trajectories[k, rep] < thr
                ext_times[rep] = ts[k]
                break
            end
        end
    end

    # Probability of extinction by end and conditional mean time to extinction
    n_extinct = 0
    sum_ext_times = 0.0
    @inbounds for rep in 1:n_reps
        et = ext_times[rep]
        if isfinite(et)
            n_extinct += 1
            sum_ext_times += et
        end
    end
    prob_extinct = n_extinct / n_reps
    mean_ext_time = n_extinct == 0 ? T(NaN) : sum_ext_times / n_extinct

    # Cumulative risk curve aligned with ts[1:n_time]
    cumulative = zeros(T, n_time)
    @inbounds for k in 1:n_time
        tk = ts[k]
        c = 0
        for rep in 1:n_reps
            ext_times[rep] <= tk && (c += 1)
        end
        cumulative[k] = c / n_reps
    end

    return QuasiExtinctionResult{T}(
        thr, prob_extinct,
        mean_ext_time, ext_times, cumulative
    )
end

function quasi_extinction(
        pop_sizes::AbstractVector{<:AbstractVector};
        threshold::Real = 1.0,
        times::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    isempty(pop_sizes) && throw(ArgumentError("pop_sizes must not be empty"))
    all(!isempty, pop_sizes) ||
        throw(ArgumentError("trajectories in pop_sizes must be non-empty"))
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

    return quasi_extinction(trajectories; threshold = threshold, times = times)
end

function _common_elapsed_times(sols::AbstractVector{<:AbstractProjectionSolution})
    first_sol = sols[1]
    n_u = length(first_sol.u)
    (n_u >= 1 && length(first_sol.t) == n_u) || return nothing
    t0_first = first_sol.t[1]
    ref_times = Float64[Float64(first_sol.t[k] - t0_first) for k in 1:n_u]
    for i in 2:length(sols)
        s = sols[i]
        (length(s.u) == n_u && length(s.t) == n_u) || return nothing
        t0 = s.t[1]
        for k in 1:n_u
            Float64(s.t[k] - t0) == ref_times[k] || return nothing
        end
    end
    return ref_times
end

function quasi_extinction(sol::AbstractProjectionSolution; threshold::Real = 1.0)
    isempty(sol.u) && throw(ArgumentError("solution must contain at least one time point"))
    totals = reshape(Float64[Float64(sum(u)) for u in sol.u], :, 1)
    times = if length(sol.t) == length(sol.u)
        t0 = sol.t[1]
        Float64[Float64(ti - t0) for ti in sol.t]
    else
        nothing
    end
    return quasi_extinction(totals; threshold = threshold, times = times)
end

function quasi_extinction(
        sols::AbstractVector{<:AbstractProjectionSolution};
        threshold::Real = 1.0
    )
    isempty(sols) && throw(ArgumentError("sols must not be empty"))
    pop_sizes = [Float64[Float64(sum(u)) for u in s.u] for s in sols]
    times = _common_elapsed_times(sols)
    return quasi_extinction(pop_sizes; threshold = threshold, times = times)
end

function quasi_extinction(
        kernels::AbstractVector{<:AbstractMatrix},
        env::MarkovEnvironment, n0::AbstractVector, tspan::Int;
        threshold::Real = 1.0, n_reps::Int = 100,
        initial_state::Union{Int, Symbol, Nothing} = nothing,
        rng::AbstractRNG = Random.default_rng()
    )
    res = project_markov(
        rng, kernels, env, n0, tspan;
        n_reps = n_reps, initial_state = initial_state
    )
    return quasi_extinction(res.trajectories; threshold = threshold)
end
