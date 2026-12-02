"""
Shared state-domain types for projection and population-dynamics packages.
"""

"""
    AbstractStateDomain

Supertype for shared domain descriptors over which state variables are defined.
"""
abstract type AbstractStateDomain end

Base.broadcastable(d::AbstractStateDomain) = Ref(d)

"""
    ContinuousDomain{T<:Real}

Represents a continuous state variable domain discretised via the midpoint
rule.

The domain `[lower, upper]` is divided into `n_meshpoints` bins. Meshpoints are
the midpoints of each bin.
"""
struct ContinuousDomain{T <: Real} <: AbstractStateDomain
    lower::T
    upper::T
    n_meshpoints::Int

    function ContinuousDomain(lower::T, upper::T, n_meshpoints::Int) where {T <: Real}
        lower < upper || throw(ArgumentError("lower must be less than upper"))
        n_meshpoints > 0 || throw(ArgumentError("n_meshpoints must be positive"))
        return new{T}(lower, upper, n_meshpoints)
    end
end

function ContinuousDomain(lower::Real, upper::Real, n_meshpoints::Int)
    T = promote_type(typeof(lower), typeof(upper))
    return ContinuousDomain(T(lower), T(upper), n_meshpoints)
end

Base.ndims(::ContinuousDomain) = 1
Base.ndims(::Type{<:ContinuousDomain}) = 1

"""
    step_size(d::ContinuousDomain)
    step_size(d::ProductDomain)

Width of each discretisation bin: `(upper - lower) / n_meshpoints` for a 1D
[`ContinuousDomain`](@ref), or the tuple of per-axis bin widths for a
[`ProductDomain`](@ref).
"""
step_size(d::ContinuousDomain) = (d.upper - d.lower) / d.n_meshpoints

"""
    meshpoints(d::ContinuousDomain)
    meshpoints(d::ProductDomain)
    meshpoints(d::ProductDomain, dim::Int)

Return the bin midpoints of `d`.

- For a [`ContinuousDomain`](@ref), returns a `Vector` of the `n_meshpoints`
  bin midpoints spanning `[lower, upper]`.
- For a [`ProductDomain`](@ref) of dimension `N`, returns a `Vector{NTuple{N, Float64}}`
  of length `n_states(d)` in column-major order (first axis fastest), matching
  `reshape(v, size(d))`.
- `meshpoints(d::ProductDomain, dim::Int)` returns the 1D midpoint vector for
  axis `dim`.
"""
function meshpoints(d::ContinuousDomain{T}) where {T}
    n = d.n_meshpoints
    domain_bounds = range(d.lower, d.upper; length = n + 1)
    return [(domain_bounds[i] + domain_bounds[i + 1]) / 2 for i in 1:n]
end

"""
    bounds(d::ContinuousDomain)
    bounds(d::ProductDomain)

Return the `n_meshpoints + 1` bin edges spanning `[lower, upper]` for a
[`ContinuousDomain`](@ref), or the tuple of per-axis bin-edge vectors for a
[`ProductDomain`](@ref).
"""
function bounds(d::ContinuousDomain)
    return collect(range(d.lower, d.upper; length = d.n_meshpoints + 1))
end

"""
    DiscreteDomain

Represents a discrete state variable with named levels.
"""
struct DiscreteDomain <: AbstractStateDomain
    labels::Vector{Symbol}
end

Base.ndims(::DiscreteDomain) = 1
Base.ndims(::Type{<:DiscreteDomain}) = 1

"""
    ProductDomain{N, D<:Tuple{Vararg{ContinuousDomain, N}}} <: AbstractStateDomain

Cartesian product of `N` one-dimensional [`ContinuousDomain`](@ref)s,
representing a multi-dimensional continuous state space (for example,
host body size × pathogen load in a 2D integral projection model).

States on a `ProductDomain` are indexed in Julia's column-major order with the
first axis varying fastest: for a 2D domain `(d1, d2)` with sizes `(n1, n2)`,
grid cell `(i, j)` has linear index `i + (j - 1) * n1`, so `reshape(v, size(d))`
has rows along `d1` and columns along `d2`.

# Constructors
- `ProductDomain(d1, d2, ...)`
- `ProductDomain((d1, d2, ...))`

# Examples
```julia
size_dom = ContinuousDomain(0.0, 10.0, 20)
load_dom = ContinuousDomain(0.0, 12.0, 15)
dom2d = ProductDomain(size_dom, load_dom)
ndims(dom2d)       # 2
n_states(dom2d)    # 300
cell_measure(dom2d) # step_size(size_dom) * step_size(load_dom)
```
"""
struct ProductDomain{N, D <: Tuple{Vararg{ContinuousDomain, N}}} <: AbstractStateDomain
    domains::D

    function ProductDomain(domains::D) where {N, D <: Tuple{Vararg{ContinuousDomain, N}}}
        N >= 1 || throw(ArgumentError("ProductDomain requires at least one factor domain"))
        return new{N, D}(domains)
    end
end

function ProductDomain(d1::ContinuousDomain, ds::ContinuousDomain...)
    return ProductDomain((d1, ds...))
end

Base.ndims(::ProductDomain{N}) where {N} = N
Base.ndims(::Type{<:ProductDomain{N}}) where {N} = N
Base.size(d::ProductDomain) = map(n_states, d.domains)
Base.size(d::ProductDomain, dim::Int) = n_states(d.domains[dim])
Base.length(d::ProductDomain) = prod(size(d))
Base.getindex(d::ProductDomain, dim::Int) = d.domains[dim]

function Base.show(io::IO, d::ProductDomain{N}) where {N}
    return print(io, "ProductDomain{", N, "}(", join(size(d), "×"), ")")
end

step_size(d::ProductDomain) = map(step_size, d.domains)
bounds(d::ProductDomain) = map(bounds, d.domains)

"""
    axis_meshpoints(d::ProductDomain)

Return the tuple of 1D midpoint vectors `(meshpoints(d[1]), meshpoints(d[2]), ...)`
for each factor domain of `d`.
"""
axis_meshpoints(d::ProductDomain) = map(meshpoints, d.domains)

meshpoints(d::ProductDomain, dim::Int) = meshpoints(d.domains[dim])

function meshpoints(d::ProductDomain{N}) where {N}
    axes_pts = axis_meshpoints(d)
    pts = Vector{NTuple{N, Float64}}(undef, n_states(d))
    k = 1
    for pt in Iterators.product(axes_pts...)
        pts[k] = NTuple{N, Float64}(pt)
        k += 1
    end
    return pts
end

"""
    n_states(d::AbstractStateDomain)

Number of state classes represented by `d`. For a [`DiscreteDomain`](@ref) this
is the number of named levels; for a [`ContinuousDomain`](@ref) it is the
number of mesh points; for a [`ProductDomain`](@ref) it is the product of the
factor mesh sizes.
"""
n_states(d::DiscreteDomain) = length(d.labels)
n_states(d::ContinuousDomain) = d.n_meshpoints
n_states(d::ProductDomain) = prod(n_states, d.domains)

"""
    nstates(d::AbstractStateDomain)

Alias for [`n_states`](@ref): total number of discretised state classes in `d`.
"""
nstates(d::AbstractStateDomain) = n_states(d)

"""
    cell_measure(d::AbstractStateDomain)

Scalar quadrature measure of a single discretisation cell of `d`:
`step_size(d)` for a 1D [`ContinuousDomain`](@ref), `prod(step_size(d))` (e.g.
`dx * dy` in 2D) for a [`ProductDomain`](@ref), and `1.0` for a
[`DiscreteDomain`](@ref).
"""
cell_measure(d::ContinuousDomain) = Float64(step_size(d))
cell_measure(::DiscreteDomain) = 1.0
cell_measure(d::ProductDomain) = Float64(prod(step_size(d)))

"""
    meshweights(d::AbstractStateDomain)

Return the vector of quadrature cell weights for `d` (length `n_states(d)`):
- [`ContinuousDomain`](@ref): `fill(step_size(d), n_states(d))`
- [`ProductDomain`](@ref): `fill(cell_measure(d), n_states(d))` (cell area `dx * dy` in 2D)
- [`DiscreteDomain`](@ref): `ones(n_states(d))`
"""
meshweights(d::ContinuousDomain) = fill(Float64(step_size(d)), n_states(d))
meshweights(d::DiscreteDomain) = ones(Float64, n_states(d))
meshweights(d::ProductDomain) = fill(cell_measure(d), n_states(d))

"""
    linear_to_cartesian(d::ProductDomain, idx::Integer) -> CartesianIndex

Convert a 1-based linear state index `idx` on `d` into its multi-dimensional
`CartesianIndex` in column-major order (first axis fastest).
"""
function linear_to_cartesian(d::ProductDomain, idx::Integer)
    1 <= idx <= n_states(d) || throw(BoundsError(d, idx))
    return CartesianIndices(size(d))[idx]
end

"""
    cartesian_to_linear(d::ProductDomain, idx::CartesianIndex) -> Int
    cartesian_to_linear(d::ProductDomain, I::Integer...) -> Int

Convert a multi-dimensional grid index on `d` into its 1-based linear state
index in column-major order (first axis fastest).
"""
function cartesian_to_linear(d::ProductDomain{N}, idx::CartesianIndex{N}) where {N}
    return LinearIndices(size(d))[idx]
end

function cartesian_to_linear(d::ProductDomain{N}, I::Vararg{Integer, N}) where {N}
    return LinearIndices(size(d))[I...]
end

"""
    reshape_state(d::ProductDomain, v::AbstractVector)

Reshape a flat state vector `v` of length `n_states(d)` into an `N`-dimensional
array of shape `size(d)` in column-major order.
"""
function reshape_state(d::ProductDomain, v::AbstractVector)
    length(v) == n_states(d) ||
        throw(DimensionMismatch("state vector length ($(length(v))) must equal n_states(d) ($(n_states(d)))"))
    return reshape(v, size(d))
end

"""
    marginal(d::ProductDomain, v::AbstractVector, dim::Int) -> Vector

Compute the 1D marginal distribution of a flat state vector `v` along axis `dim`
by summing over all remaining axes of `d`.
"""
function marginal(d::ProductDomain{N}, v::AbstractVector, dim::Int) where {N}
    1 <= dim <= N || throw(ArgumentError("dim must lie in 1:$N, got $dim"))
    A = reshape_state(d, v)
    N == 1 && return collect(vec(A))
    other_dims = Tuple(k for k in 1:N if k != dim)
    return collect(vec(sum(A; dims = other_dims)))
end
