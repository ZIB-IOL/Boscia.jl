# MathOptInterface

Boscia supports MathOptInterface (MOI) to solve optimization problems with JuMP. Users can pass symbolic `f` and no longer need its gradient `g`.

## Inner Solver
Users construct a model by passing an inner solver, e.g., SCIP, to `Boscia.Optimizer`.

```@docs
Boscia.Optimizer
```

## Objective functions
The MOI supports the quadratic and general nonlinear function. There will be a warning if the user passes an affine objective function. Users can define the objective function by using only symbolic function `f` and do not need its gradient `g`; or by using an oracle to pass `f`, which also requires its gradient `g`. Feasibility problems without an objective are not supported.

For quadratic objectives, convexity is checked. Convexity of nonlinear objectives is not checked; the user must ensure it.

## Constraints
The MOI supports variable constraints (GreaterThan, LessThan, EqualTo, Interval, Integer, ZeroOne), affine constraints (GreaterThan, LessThan, EqualTo) and Indicator constraints, if the inner solver supports.

### Custom sets
The MOI also supports the following custom sets:
* ZeroOneHypercube
* ProbabilitySimplex
* UnitSimplex
* HyperSimplex
* UnitHyperSimplex
* ReverseKnapsack

Only one of them can be used at a time. Also, all variables need to be included exactly once and only Integer and ZeroOne constraints are allowed besides the custom set.

```@autodocs
Modules = [Boscia]
Pages = ["src/MathOptInterface/sets.jl"]
```