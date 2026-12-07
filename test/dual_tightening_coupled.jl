using Boscia
using Test
import HiGHS
using FrankWolfe

# Dual tightening must be sound on coupled feasible sets.
# Similar example
#   min 3(x1-x2)^2 + 3(x1+x2) + 5x3 + 20x4 + ||x||^2  s.t. sum(x) = 1, binary.
# At the relaxed optimum x = (1/2,1/2,0,0), ∇f = (4,4,5,20), g = 0 and f(x) = 3.5.
# With incumbent 7, the masked gaps are g_{-x3} = g_{-x4} = 4, so the corrected rhs is
# 7 - 3.5 + 2*4 = 11.5: x3 (∇f = 5) must not be fixed, x4 (0.99*20 > 11.5) is validly fixed to 0.
@testset "Dual tightening on coupled feasible set: valid tightening kept" begin
    f(x) = 3 * (x[1] - x[2])^2 + 3 * (x[1] + x[2]) + 5 * x[3] + 20 * x[4] + sum(abs2, x)
    function grad!(s, x)
        s[1] = 6 * (x[1] - x[2]) + 3 + 2 * x[1]
        s[2] = -6 * (x[1] - x[2]) + 3 + 2 * x[2]
        s[3] = 5 + 2 * x[3]
        s[4] = 20 + 2 * x[4]
        return s
    end
    for (local_dt, global_dt) in ((true, false), (false, true))
        # tightest upper bounds on x3 and x4 seen at the root (local) or globally
        ub = Dict(3 => Inf, 4 => Inf)
        num_tightenings = Ref(0)
        function cb(tree, node; kwargs...)
            for j in (3, 4)
                if node.std.id == 1
                    ub[j] = min(ub[j], get(node.local_bounds.upper_bounds, j, Inf))
                end
                ub[j] = min(ub[j], get(tree.root.global_tightenings.upper_bounds, j, Inf))
            end
            return num_tightenings[] += node.local_tightenings + node.global_tightenings
        end
        settings = Boscia.create_default_settings()
        settings.branch_and_bound[:verbose] = false
        settings.branch_and_bound[:start_solution] = [1.0, 0.0, 0.0, 0.0]
        settings.branch_and_bound[:bnb_callback] = cb
        settings.tightening[:dual_tightening] = local_dt
        settings.tightening[:global_dual_tightening] = global_dt
        blmo = Boscia.ProbabilitySimplexLMO(1)
        x, _, result =
            Boscia.solve(f, grad!, blmo, zeros(4), ones(4), collect(1:4), 4; settings=settings)
        @test ub[4] == 0      # valid tightening still happens
        @test ub[3] >= 1      # invalid tightening is rejected
        @test num_tightenings[] >= 1
        @test result[:primal_objective] ≈ 6.0
        @test x ≈ [0.0, 0.0, 1.0, 0.0]
    end
end

# The strong-convexity term must increase the bound in both directions
@testset "Dual tightening symmetric in direction" begin
    for gj in (0.3, 1.0, 4.0), μ in (0.0, 0.5, 2.0), rhs in (0.0, 1.0, 5.0, 20.0)
        up = Boscia.dual_tightened_bound(gj, rhs, 0, 10, 1; μ=μ, scale=0.99)
        down = Boscia.dual_tightened_bound(-gj, rhs, 10, 0, -1; μ=μ, scale=0.99)
        @test (up === nothing && down === nothing) || down == 10 - up
    end
    # no lower bound: the quadratic term makes the increase unbounded, so a bound is found
    @test Boscia.dual_tightened_bound(-1.0, 5.0, 10, -Inf, -1; μ=2.0) == 9
end

# An inexact LMO only gives a lower bound on the masked gap, which is corrected by the tolerance `lmo_objective_tol`.
struct SuboptimalMockLMO <: Boscia.FrankWolfe.LinearMinimizationOracle end
Boscia.FrankWolfe.compute_extreme_point(::SuboptimalMockLMO, d; kwargs...) = [1.0, 0.0, 0.0, 1.0]

@testset "Dual tightening with an inexact LMO" begin
    x = [0.5, 0.5, 0.0, 1.0]
    grad = [4.0, 4.0, 5.0, 1e7]
    incumbent, fx, dual_gap = 7.0, 3.5, 0.0
    rhs = incumbent - fx + 2 * dual_gap + sqrt(eps(incumbent))
    function tightened(tol)
        masked_gap = Boscia.masked_dual_gap(SuboptimalMockLMO(), grad, x, 3; lmo_objective_tol=tol)
        rhs_j = rhs + 2 * max(masked_gap - dual_gap, 0)
        return Boscia.dual_tightened_bound(grad[3], rhs_j, 0, 1, 1; μ=2.0, scale=0.99)
    end
    # without tolerance, the reported gap is 0 and x3 ≤ 0 cuts off the unique optimum (0, 0, 1, 1)
    @test Boscia.masked_dual_gap(SuboptimalMockLMO(), grad, x, 3) == 0
    @test tightened(0.0) == 0
    # a tolerance covering the LMO error makes the test sound: no tightening
    @test Boscia.masked_dual_gap(SuboptimalMockLMO(), grad, x, 3; lmo_objective_tol=4.0) == 4
    @test tightened(4.0) === nothing

    # defaults
    @test Boscia.create_default_settings().tightening[:lmo_objective_tol] === nothing
    @test Boscia.default_lmo_objective_tol(Boscia.ProbabilitySimplexLMO(1)) == 1e-5
    @test Boscia.default_lmo_objective_tol(FrankWolfe.MathOptLMO(HiGHS.Optimizer())) == 5e-4
    o = HiGHS.Optimizer()
    MOI.set(o, MOI.AbsoluteGapTolerance(), 1.0)
    @test Boscia.default_lmo_objective_tol(FrankWolfe.MathOptLMO(o)) == 1.0    
end
