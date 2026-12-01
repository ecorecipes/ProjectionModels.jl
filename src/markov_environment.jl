"""
Markov environment switching for stochastic population models.

Supports first-order Markov-structured environmental stochasticity where
the probability of choosing the next environmental state depends on the
current state (environment transition matrix).

Reference: Caswell (2001) Ch. 14; Tuljapurkar (1990).
"""

"""
    MarkovEnvironment{T<:Real, M<:AbstractMatrix}

First-order Markov environment for stochastic projections.

The environment switches between discrete states according to a transition
matrix `P` where `P[i, j]` is the probability of moving to state `j` given
currently in state `i`.

# Fields
- `transition_matrix`: Row-stochastic matrix of environment transitions
- `n_environments`: Number of discrete environment states
- `stationary_distribution`: Equilibrium distribution of environments

# Example
```julia
# Two environments: good years (state 1) and bad years (state 2)
# Good years tend to persist, bad years likely followed by good
P = [0.7 0.3; 0.6 0.4]
env = MarkovEnvironment(P)
```
"""
struct MarkovEnvironment{T<:Real,M<:AbstractMatrix{T}}
    transition_matrix::M
    n_environments::Int
    stationary_distribution::Vector{T}

    function MarkovEnvironment(P::AbstractMatrix{T}) where {T<:Real}
        n = size(P, 1)
        n >= 1 || throw(ArgumentError("Transition matrix must be non-empty"))
        size(P, 2) == n || throw(DimensionMismatch("Transition matrix must be square"))

        # Validate non-negative and row-stochastic
        all(>=(zero(T)), P) ||
            throw(ArgumentError("Transition matrix entries must be non-negative"))
        for i in 1:n
            row_sum = sum(@view P[i, :])
            abs(row_sum - one(T)) < 1e-10 ||
                throw(ArgumentError("Row $i sums to $row_sum, not 1.0. Transition matrix must be row-stochastic."))
        end

        # Compute stationary distribution (left eigenvector of P, i.e. right eigenvector of P')
        F = eigen(Matrix{Float64}(P'))
        idx = argmax(real.(F.values))
        π = abs.(real.(F.vectors[:, idx]))
        π ./= sum(π)

        Tf = float(T)
        return new{Tf,Matrix{Tf}}(Matrix{Tf}(P), n, Vector{Tf}(π))
    end
end

"""
    sample_next(rng::AbstractRNG, env::MarkovEnvironment, current_state::Int)
    sample_next(env::MarkovEnvironment, current_state::Int; rng = Random.default_rng())

Sample the next environment state given `current_state`, using `rng`.
"""
function sample_next(rng::AbstractRNG, env::MarkovEnvironment, current_state::Int)
    1 <= current_state <= env.n_environments ||
        throw(ArgumentError("current_state ($current_state) must lie in 1:$(env.n_environments)"))
    r = rand(rng)
    acc = 0.0
    @inbounds for j in 1:env.n_environments
        acc += env.transition_matrix[current_state, j]
        if r <= acc
            return j
        end
    end
    return env.n_environments
end

function sample_next(env::MarkovEnvironment, current_state::Int;
                     rng::AbstractRNG=Random.default_rng())
    return sample_next(rng, env, current_state)
end

"""
    sample_initial(rng::AbstractRNG, env::MarkovEnvironment)
    sample_initial(env::MarkovEnvironment; rng = Random.default_rng())

Sample an initial environment state from the stationary distribution of `env`.
"""
function sample_initial(rng::AbstractRNG, env::MarkovEnvironment)
    r = rand(rng)
    acc = 0.0
    @inbounds for j in 1:env.n_environments
        acc += env.stationary_distribution[j]
        if r <= acc
            return j
        end
    end
    return env.n_environments
end

function sample_initial(env::MarkovEnvironment; rng::AbstractRNG=Random.default_rng())
    return sample_initial(rng, env)
end

"""
    simulate_environments(rng::AbstractRNG, env::MarkovEnvironment, n_steps::Int;
                          initial_state = nothing)
    simulate_environments(env::MarkovEnvironment, n_steps::Int;
                          initial_state = nothing, rng = Random.default_rng())

Generate a length-`n_steps` sequence of environment states from `env`.
"""
function simulate_environments(rng::AbstractRNG, env::MarkovEnvironment, n_steps::Int;
                               initial_state::Union{Int,Nothing}=nothing)
    n_steps >= 0 || throw(ArgumentError("n_steps must be non-negative, got $n_steps"))
    n_steps == 0 && return Int[]
    if initial_state !== nothing
        1 <= initial_state <= env.n_environments ||
            throw(ArgumentError("initial_state ($initial_state) must lie in 1:$(env.n_environments)"))
    end
    states = Vector{Int}(undef, n_steps)
    states[1] = initial_state !== nothing ? initial_state : sample_initial(rng, env)
    for t in 2:n_steps
        states[t] = sample_next(rng, env, states[t - 1])
    end
    return states
end

function simulate_environments(env::MarkovEnvironment, n_steps::Int;
                               initial_state::Union{Int,Nothing}=nothing,
                               rng::AbstractRNG=Random.default_rng())
    return simulate_environments(rng, env, n_steps; initial_state=initial_state)
end

"""
    project_markov(kernels::AbstractVector{<:AbstractMatrix},
                   env::MarkovEnvironment, n0::AbstractVector, tspan::Int;
                   n_reps = 1, initial_state = nothing, rng = Random.default_rng())
    project_markov(rng::AbstractRNG, kernels::AbstractVector{<:AbstractMatrix},
                   env::MarkovEnvironment, n0::AbstractVector, tspan::Int;
                   n_reps = 1, initial_state = nothing)

Project a structured population forward using a Markov-switching environment.

# Arguments
- `kernels`: Vector of projection matrices, one per environment state
- `env`: [`MarkovEnvironment`](@ref) defining the switching dynamics
- `n0`: Initial population vector
- `tspan`: Number of time steps
- `n_reps`: Number of stochastic replicates
- `initial_state`: Optional fixed initial environment state (defaults to sampling
  from the stationary distribution for each replicate)
- `rng`: Random number generator for reproducibility

# Returns
Named tuple `(trajectories, env_sequences)` where `trajectories` is
`(tspan + 1) × n_reps` of total population sizes and `env_sequences` is
`tspan × n_reps` of environment indices.
"""
function project_markov(rng::AbstractRNG, kernels::AbstractVector{<:AbstractMatrix},
                        env::MarkovEnvironment, n0::AbstractVector, tspan::Int;
                        n_reps::Int=1, initial_state::Union{Int,Nothing}=nothing)
    length(kernels) == env.n_environments ||
        throw(ArgumentError("Number of kernels ($(length(kernels))) must match number of environments ($(env.n_environments))"))
    tspan >= 0 || throw(ArgumentError("tspan must be non-negative, got $tspan"))
    n_reps >= 1 || throw(ArgumentError("n_reps must be positive, got $n_reps"))
    if initial_state !== nothing
        1 <= initial_state <= env.n_environments ||
            throw(ArgumentError("initial_state ($initial_state) must lie in 1:$(env.n_environments)"))
    end

    trajectories = zeros(Float64, tspan + 1, n_reps)
    env_sequences = zeros(Int, tspan, n_reps)

    for rep in 1:n_reps
        pop = Float64.(n0)
        trajectories[1, rep] = sum(pop)

        if tspan > 0
            seq = simulate_environments(rng, env, tspan; initial_state=initial_state)
            @inbounds for t in 1:tspan
                state = seq[t]
                env_sequences[t, rep] = state
                pop = kernels[state] * pop
                trajectories[t + 1, rep] = sum(pop)
            end
        end
    end

    return (trajectories=trajectories, env_sequences=env_sequences)
end

function project_markov(kernels::AbstractVector{<:AbstractMatrix},
                        env::MarkovEnvironment, n0::AbstractVector, tspan::Int;
                        n_reps::Int=1, initial_state::Union{Int,Nothing}=nothing,
                        rng::AbstractRNG=Random.default_rng())
    return project_markov(rng, kernels, env, n0, tspan;
                          n_reps=n_reps, initial_state=initial_state)
end

"""
    stochastic_growth_rate(kernels::AbstractVector{<:AbstractMatrix},
                           env::MarkovEnvironment;
                           n_steps = 10000, burn_in = 1000,
                           initial_state = nothing, rng = Random.default_rng())
    stochastic_growth_rate(kernels::AbstractVector{<:AbstractMatrix};
                           n_steps = 10000, burn_in = 1000,
                           rng = Random.default_rng())

Estimate the long-run stochastic growth rate ``\\lambda_s = \\exp(r_s)`` for a
set of environment-specific projection matrices driven either by a
[`MarkovEnvironment`](@ref) or by uniform i.i.d. resampling.
"""
function stochastic_growth_rate(kernels::AbstractVector{<:AbstractMatrix},
                                env::MarkovEnvironment;
                                n_steps::Int=10000, burn_in::Int=1000,
                                initial_state::Union{Int,Nothing}=nothing,
                                rng::AbstractRNG=Random.default_rng())
    length(kernels) == env.n_environments ||
        throw(ArgumentError("Number of kernels ($(length(kernels))) must match number of environments ($(env.n_environments))"))
    0 <= burn_in < n_steps ||
        throw(ArgumentError("burn_in ($burn_in) must satisfy 0 <= burn_in < n_steps ($n_steps)"))
    seq = simulate_environments(rng, env, n_steps; initial_state=initial_state)
    return _stochastic_lambda_from_sequence(kernels, seq; burn_in=burn_in)
end

function stochastic_growth_rate(kernels::AbstractVector{<:AbstractMatrix};
                                n_steps::Int=10000, burn_in::Int=1000,
                                rng::AbstractRNG=Random.default_rng())
    isempty(kernels) && throw(ArgumentError("kernels must not be empty"))
    0 <= burn_in < n_steps ||
        throw(ArgumentError("burn_in ($burn_in) must satisfy 0 <= burn_in < n_steps ($n_steps)"))
    seq = rand(rng, 1:length(kernels), n_steps)
    return _stochastic_lambda_from_sequence(kernels, seq; burn_in=burn_in)
end

function _stochastic_lambda_from_sequence(kernels::AbstractVector{<:AbstractMatrix},
                                          seq::AbstractVector{Int};
                                          burn_in::Int=0)
    n_steps = length(seq)
    n = size(kernels[1], 1)
    u = fill(1.0 / n, n)
    u_new = Vector{Float64}(undef, n)
    log_sum = 0.0
    count_valid = 0
    for t in 1:n_steps
        mul!(u_new, kernels[seq[t]], u)
        tot = sum(u_new)
        if tot <= 0.0
            return 0.0
        end
        if t > burn_in
            log_sum += log(tot)
            count_valid += 1
        end
        @. u = u_new / tot
    end
    return count_valid > 0 ? exp(log_sum / count_valid) : NaN
end
