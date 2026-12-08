module StructuredPopulationCore

using LinearAlgebra
using Statistics
using Random
using EcologicalInterfaces: EcologicalInterfaces

# Types and traits
include("types.jl")
export AbstractProjectionStructure
export AbstractContinuousStateStructure, AbstractIPMStructure
export SimpleIPM, GeneralIPM
export SimpleContinuousState, GeneralContinuousState
export AbstractTimeSemantics, DiscreteTime, ContinuousTime
export AbstractStateSemantics, FiniteState, ContinuousState
export AbstractDensityDependence, DensityIndependent, DensityDependent
export AbstractStochasticity, Deterministic, StochasticKernelResampled,
    StochasticParameterResampled
export Demographic
export DirectIteration, EigenAnalysis
export DelayGeneratorTerm

# Shared domains
include("domains.jl")
export AbstractStateDomain, ContinuousDomain, DiscreteDomain, ProductDomain
export meshpoints, axis_meshpoints, meshweights, step_size, cell_measure, bounds
export n_states, nstates
export linear_to_cartesian, cartesian_to_linear, reshape_state, marginal

# Kernels to matrices and back, stratification, coarsening (shared with the model packages)
include("categorical.jl")
export left_kan_extension, right_kan_extension, stratify, coarsen, compose_from_uwd

# Coupled population systems: components, systems, events, rules and observables shared by
# MatrixProjectionModels.jl and PhysiologicallyBasedDemographicModels.jl. Not exported from
# here: those packages import the names and export them.
include("coupled_systems.jl")

# The engine that steps a coupled system one time step at a time: substeps, rule effects, and
# the loop over time steps. Shared by MatrixProjectionModels.jl and IntegralProjectionModels.jl,
# which supply how a component is stepped. Not exported from here either.
include("coupled_stepping.jl")

# Solution interface
include("solution.jl")
export AbstractProjectionSolution

# Eigenanalysis
include("eigenanalysis.jl")
export eigenanalysis_power, eigenanalysis_full

# Analysis functions
include("analysis.jl")
export lambda, stable_distribution, reproductive_value
export sensitivity, elasticity, damping_ratio
export stochastic_growth_rate, mean_kernel

# Periodic monodromy & seasonal sensitivity helpers
include("periodic.jl")
export periodic_monodromy

# Transient dynamics (Stott et al. 2011)
include("transient.jl")
export first_step_amplification, attenuation_envelope
export first_step_attenuation, max_attenuation
export upper_inertia, lower_inertia
export case_attenuation, case_inertia
export transient_summary

# LTRE analysis
include("ltre.jl")
export LTREResult, StochasticLTREResult, SNALTREResult
export ExactLTREResult, RandomLTREResult
export ltre, stochastic_ltre, sna_ltre
export ltre_random, exact_ltre, gmatrix

# Matrix properties
include("properties.jl")
export is_irreducible, is_primitive, is_ergodic

# Utilities
include("utils.jl")
export area_under_curve

# State block layouts
include("state_blocks.jl")
export StateBlockLayout
export blocknames, blockrange, blockranges
export split_state, combine_state

# Time-lag support
include("time_lag.jl")
export TimeLagStructure
export expand_lag_matrix, extract_lag_components
export augment_population, extract_population
export net_repro_rate_lagged, generation_time_lagged

# Markov environment switching
include("markov_environment.jl")
export MarkovEnvironment, sample_next, sample_initial
export simulate_environments, project_markov

# Quasi-extinction analysis
include("quasi_extinction.jl")
export QuasiExtinctionResult, quasi_extinction

# Verbs that each model package implements for its own problem type
include("shared_verbs.jl")
export demographic_ensemble, to_discrete_problem, to_ode_problem, to_dde_problem
export net_repro_rate, period, project, stoch_lambda

# Demographic stochasticity primitives + reaction IR
include("demographic.jl")
export rand_poisson, rand_binomial, demographic_step, demographic_step!
export DemographicReaction, DemographicReactionSystem
export propensities!, total_propensity, apply_reaction!, gillespie
export generator_reactions, num_reactions, cle_drift!, cle_noise!

# Exact analytical demographic-stochasticity operators (moments + PGF extinction)
include("demographic_exact.jl")
export demographic_step_covariance, demographic_moments, extinction_pgf

# Individual-level vital-rate samplers (for individual-based / ECS realizations)
include("individual_samplers.jl")
export sample_survives, sample_growth, sample_recruit
export expected_offspring, offspring_count, sample_from_density

# EcologicalInterfaces adapter hooks & shared demographic Ne helper
include("ecological_interfaces.jl")

end # module StructuredPopulationCore
