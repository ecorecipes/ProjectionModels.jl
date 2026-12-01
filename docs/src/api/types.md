# Types

Abstract and concrete types for classifying structured population projection models.

## Top-level structure

```@docs
AbstractProjectionStructure
AbstractContinuousStateStructure
AbstractIPMStructure
SimpleIPM
GeneralIPM
SimpleContinuousState
GeneralContinuousState
```

## Density dependence and stochasticity

```@docs
AbstractDensityDependence
DensityIndependent
DensityDependent
AbstractStochasticity
Deterministic
StochasticKernelResampled
StochasticParameterResampled
Demographic
```

## State and time semantics

```@docs
AbstractStateSemantics
FiniteState
ContinuousState
AbstractTimeSemantics
DiscreteTime
ContinuousTime
```

## Solver / analysis dispatch tags

```@docs
DirectIteration
EigenAnalysis
AbstractProjectionSolution
```

## Delay-generator term

```@docs
DelayGeneratorTerm
```

## Transport discretizations

Shared by ContinuousStatePopulationDynamics.jl and
PhysiologicallyBasedDemographicModels.jl, which export them. Not exported from the core
package.

```@docs
StructuredPopulationCore.AbstractTransportDiscretization
StructuredPopulationCore.FixedMeshUpwind
```
