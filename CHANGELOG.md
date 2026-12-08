# Changelog

All notable changes to `StructuredPopulationCore` (`ProjectionModels.jl`) are documented in this file.

## [0.1.6] - 2026-12-08

### Added
- Exact analytical demographic-stochasticity operators in `src/demographic_exact.jl`:
  - `demographic_step_covariance(U, F, j)` for the exact per-individual Multinomial survival/transition plus independent Poisson fecundity covariance matrix $V_j = \mathrm{diag}(U_{\cdot j}) - U_{\cdot j} U_{\cdot j}^\top + \mathrm{diag}(F_{\cdot j})$.
  - `demographic_moments` (single-step, stationary horizon, and time-varying sequences) propagating exact mean vectors and symmetrically enforced covariance matrices with optional independent `(mean = ..., cov = ...)` immigration.
  - `extinction_pgf` (stationary and time-varying) implementing the exact backward multitype Galton–Watson PGF recursion for the absorbing extinction probability curve $\mathbb{P}(N_\tau = \mathbf{0} \mid E)$ over $\tau = 0, \dots, H$.
- Optional `times` keyword argument on `quasi_extinction(trajectories; threshold, times)` and `quasi_extinction(pop_sizes; threshold, times)` for explicit time-grid alignment.

### Fixed
- Fixed a `+1` off-by-one bug in `quasi_extinction` where 1-based row indices were recorded as extinction times even though row `1` stores the initial state at elapsed time `t = 0`. `quasi_extinction` now reports 0-based elapsed times (`0, 1, ..., n_time - 1`) by default (so replicates starting below `threshold` have extinction time `0.0`), and uses elapsed times `sol.t .- sol.t[1]` for `AbstractProjectionSolution` inputs sharing a common time grid.

### Documentation
- Explicitly documented the strict `< threshold` quasi-extinction boundary convention (where `threshold = 1.0` equals absorbing extinction `N == 0` on integer counts, in contrast to `PopulationViability.jl`'s `<= nx` convention).
- Documented that `rand_poisson` and `rand_binomial` switch to rounded Normal approximations at mean / $n\min(p, 1-p) \ge 30$ (introducing approximately $+1/12$ Sheppard rounding variance per rounded component), and that `demographic_moments` and `extinction_pgf` describe the exact nominal Multinomial + Poisson law.
- Documented $O(H S^3)$ scaling of `demographic_moments` and advised caution for dense IPM meshes ($S > 35$).

## [0.1.5] - 2026-12-01

### Changed
- Defaulted `net_repro_rate` to exact `:fundamental` method.
- Added `state_names` support to `MarkovEnvironment`.
- Formatted codebase with `Runic.jl` and enforced `Aqua.jl` + `JET.jl` checks in tests and CI.
