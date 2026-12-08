# Analysis

Functions for analysing structured population projection models, including asymptotic
growth rates, stable distributions, periodic monodromy, transient dynamics, life table
response experiments (LTRE), Markov environments, quasi-extinction, and demographic
stochasticity primitives.

## Asymptotic analysis

```@docs
lambda
stable_distribution
reproductive_value
sensitivity
elasticity
damping_ratio
stochastic_growth_rate
mean_kernel
periodic_monodromy
```

## Transient attenuation and inertia

```@docs
first_step_amplification
attenuation_envelope
first_step_attenuation
max_attenuation
upper_inertia
lower_inertia
case_attenuation
case_inertia
transient_summary
```

## Life Table Response Experiments (LTRE)

```@docs
LTREResult
StochasticLTREResult
SNALTREResult
ExactLTREResult
RandomLTREResult
ltre
stochastic_ltre
sna_ltre
ltre_random
exact_ltre
gmatrix
```

## Markov environments

```@docs
MarkovEnvironment
sample_next
sample_initial
simulate_environments
project_markov
```

## Quasi-extinction

Extinction risk from the population sizes of stochastic projections.

```@docs
quasi_extinction
QuasiExtinctionResult
```

## Exact demographic operators

Exact analytical moments and absorbing extinction probabilities for discrete-time
multitype branching (Multinomial survival/transition + Poisson fecundity) models.

```@docs
demographic_step_covariance
demographic_moments
extinction_pgf
```

## Demographic stochasticity and individual samplers

```@docs
rand_poisson
rand_binomial
demographic_step
demographic_step!
DemographicReaction
DemographicReactionSystem
propensities!
total_propensity
apply_reaction!
gillespie
generator_reactions
num_reactions
cle_drift!
cle_noise!
sample_survives
sample_growth
sample_recruit
expected_offspring
offspring_count
sample_from_density
```
