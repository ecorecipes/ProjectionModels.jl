"""
Functions that several model packages implement, each for its own problem type.

They are declared here, without methods, so that every package adds methods to the same
function instead of defining a separate function of the same name. The names can then be
used unqualified whichever packages are loaded together. (`remake` is shared in the same
way, through `SciMLBase.remake`.)
"""

"""
    demographic_ensemble(prob; n_reps = 100, rng = Random.default_rng(), ...)

Run `n_reps` independent realizations of `prob` with demographic stochasticity and return
`(totals, sols)`: `totals` is an `(n_time × n_reps)` matrix of total population sizes,
directly consumable by [`quasi_extinction`](@ref), and `sols` the individual solutions.

Each model package adds the method for its own problem type (`MPMProblem`, `IPMProblem`,
continuous-state and finite-state problems).
"""
function demographic_ensemble end

"""
    to_discrete_problem(prob)

Convert a discrete-time projection problem to a `SciMLBase.DiscreteProblem`, for use with
discrete solvers from the SciML ecosystem.

Each model package adds the method for its own problem type (`MPMProblem`,
`CoupledMPMProblem`, `IPMProblem`).
"""
function to_discrete_problem end

"""
    to_ode_problem(prob)

Convert a continuous-time problem to a `SciMLBase.ODEProblem`.

Each package adds the method for its own problem type (continuous-state generator and
transport problems, finite-state generator problems).
"""
function to_ode_problem end

"""
    to_dde_problem(prob)

Convert a continuous-time problem with delays to a `SciMLBase.DDEProblem`.

Each package adds the method for its own problem type (continuous-state and finite-state
problems with delay terms).
"""
function to_dde_problem end

"""
    net_repro_rate(matU::AbstractMatrix, matR::AbstractMatrix;
                   start = 1, method = :fundamental, xmax = 1000, lx_crit = 0.01)

Net reproductive rate ``R_0``: expected lifetime reproductive output per individual.

# Methods
- `:fundamental` (default): exact next-generation spectral radius
  ``R_0 = \\rho(R (I - U)^{-1})`` (Caswell 2001). Exact for all absorbing survival
  matrices, including long-lived Type-III species and models with multi-stage
  recruitment.
- `:generation`: opt-in life-table approximation computing
  ``R_0 = \\sum_{x=0}^{x_{\\max}} l_x m_x`` from the stage-to-age cohort schedule
  starting at `start`, truncated once survivorship drops below `lx_crit` or at age
  `xmax`. Note that for long-lived Type-III species with high juvenile mortality,
  the default `lx_crit = 0.01` can truncate the cohort before reproductive maturity;
  use the default `method = :fundamental` or pass a smaller `lx_crit` with a
  sufficiently large `xmax`.

Model packages extend `net_repro_rate` for their own model and kernel types.
"""
function net_repro_rate(
        matU::AbstractMatrix, matR::AbstractMatrix; start::Int = 1,
        method::Symbol = :fundamental, xmax::Int = 1000,
        lx_crit::Real = 0.01
    )
    n = size(matU, 1)
    size(matU, 2) == n || throw(DimensionMismatch("matU must be square"))
    size(matR) == (n, n) ||
        throw(DimensionMismatch("matR $(size(matR)) must match matU ($n, $n)"))
    1 <= start <= n || throw(ArgumentError("start ($start) must be between 1 and $n"))

    if method == :fundamental
        Uf = Matrix{Float64}(matU)
        Rf = Matrix{Float64}(matR)
        ImU = Matrix{Float64}(I, n, n) - Uf
        F_lu = lu(ImU; check = false)
        issuccess(F_lu) || return Inf
        N = inv(F_lu)
        all(isfinite, N) || return Inf
        R0_mat = Rf * N
        all(isfinite, R0_mat) || return NaN
        return maximum(abs, eigvals(R0_mat))
    elseif method == :generation
        xmax >= 0 || throw(ArgumentError("xmax ($xmax) must be non-negative"))
        lx_crit >= 0 || throw(ArgumentError("lx_crit ($lx_crit) must be non-negative"))
        Uf = Matrix{Float64}(matU)
        Rf = Matrix{Float64}(matR)
        n_vec = zeros(Float64, n)
        n_vec[start] = 1.0
        tmp = similar(n_vec)
        r_vec = similar(n_vec)
        r0 = 0.0
        # Age 0 reproduction (lx = 1.0)
        mul!(r_vec, Rf, n_vec)
        r0 += sum(r_vec)
        for _ in 1:xmax
            mul!(tmp, Uf, n_vec)
            n_vec, tmp = tmp, n_vec
            surv = sum(n_vec)
            mul!(r_vec, Rf, n_vec)
            r0 += sum(r_vec)
            surv < lx_crit && break
        end
        return r0
    else
        throw(ArgumentError("method must be :fundamental or :generation"))
    end
end

"""
    period(x)

Number of phases or sub-steps in one cycle of a periodic model or operator.

Declared in `StructuredPopulationCore` so that `ResilienceCore.PeriodicOperator`,
`MatrixProjectionModels.PeriodicMPM`, and `IntegralProjectionModels.PeriodicIPM`
share a single generic.
"""
function period end

"""
    stoch_lambda(args...; kwargs...)

Compute the long-run stochastic growth rate ``\\lambda_s = \\exp(r_s)``.

Delegates directly to [`stochastic_growth_rate`](@ref), providing a uniform short
verb across projection matrices, Markov environments, MPMs, and IPMs.
"""
stoch_lambda(args...; kwargs...) = stochastic_growth_rate(args...; kwargs...)

"""
    project(A::AbstractMatrix, n0::AbstractVector, n_steps::Int; normalize = false)
    project(kernels::AbstractVector{<:AbstractMatrix}, env::MarkovEnvironment,
            n0::AbstractVector, tspan::Int; n_reps = 1, initial_state = nothing,
            rng = Random.default_rng())

Project a structured population forward in time.

- For a single projection matrix `A`, returns a `NamedTuple`
  `(t, u, totals, lambdas)` over `0:n_steps`.
- For a vector of matrices and a [`MarkovEnvironment`](@ref), delegates to
  [`project_markov`](@ref).

Model packages extend `project` for their own problem, model, kernel, and
periodic types.
"""
function project(
        A::AbstractMatrix, n0::AbstractVector, n_steps::Int;
        normalize::Bool = false
    )
    size(A, 1) == size(A, 2) || throw(DimensionMismatch("Projection matrix must be square"))
    length(n0) == size(A, 1) ||
        throw(DimensionMismatch("Initial state length ($(length(n0))) must match matrix size ($(size(A, 1)))"))
    n_steps >= 0 || throw(ArgumentError("n_steps must be non-negative, got $n_steps"))

    u = Vector{Vector{Float64}}(undef, n_steps + 1)
    u[1] = Float64.(n0)
    totals = Vector{Float64}(undef, n_steps + 1)
    totals[1] = sum(u[1])
    lambdas = Vector{Float64}(undef, n_steps)

    for t in 1:n_steps
        u_next = A * u[t]
        tot = sum(u_next)
        prev = totals[t]
        lambdas[t] = prev > 0 ? tot / prev : 0.0
        if normalize && tot > 0
            u_next ./= tot
            tot = 1.0
        end
        u[t + 1] = u_next
        totals[t + 1] = tot
    end

    return (t = collect(0:n_steps), u = u, totals = totals, lambdas = lambdas)
end

function project(
        kernels::AbstractVector{<:AbstractMatrix}, env::MarkovEnvironment,
        n0::AbstractVector, tspan::Int; n_reps::Int = 1,
        initial_state::Union{Int, Symbol, Nothing} = nothing,
        rng::AbstractRNG = Random.default_rng()
    )
    return project_markov(
        rng, kernels, env, n0, tspan;
        n_reps = n_reps, initial_state = initial_state
    )
end

"""
    set_state!(system, name, value)
    set_state!(...)

Set a piece of the state that a model carries.

`set_state!(system, name, value)` sets the named auxiliary state of a
[`PopulationSystem`](@ref StructuredPopulationCore.PopulationSystem). If the entry is an
[`AbstractStateVariable`](@ref StructuredPopulationCore.AbstractStateVariable) the call is
passed on to `set_state!(variable, value)`; otherwise the entry is replaced, or created.
FiniteStatePopulationDynamics.jl adds `set_state!(integrator, domain, label, value)` for
use in events.

Declared here so that these are one function. It is not exported from the core package:
the packages that use it export it.
"""
function set_state! end
