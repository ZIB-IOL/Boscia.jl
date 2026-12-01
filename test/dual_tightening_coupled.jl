using Boscia
using Test

# Dual tightening must be sound on coupled feasible sets.
#   min 3(x1-x2)^2 + 3(x1+x2) + 5x3 + x1^2 + x2^2 + x3^2  s.t. sum(x) = 1, binary.
# Unique optimum (0,0,1) with value 6. At the relaxed optimum x = (1/2,1/2,0),
# ∇f = (4,4,5) and the FW gap is 0, so the rule ∇f_j > UB - f(x) + gap (5 > 7 - 3.5)
# fixes w ≤ 0 with incumbent 7, which cuts off the optimum.
@testset "Dual tightening on coupled feasible set" begin
    f(x) = 3 * (x[1] - x[2])^2 + 3 * (x[1] + x[2]) + 5 * x[3] + sum(abs2, x)
    function grad!(s, x)
        s[1] = 6 * (x[1] - x[2]) + 3 + 2 * x[1]
        s[2] = -6 * (x[1] - x[2]) + 3 + 2 * x[2]
        s[3] = 5 + 2 * x[3]
        return s
    end
    for (local_dt, global_dt) in ((true, false), (false, true))
        ub_w = Ref(Inf)
        # tightest upper bound on w seen at the root (local) or globally
        function cb(tree, node; kwargs...)
            if node.std.id == 1
                ub_w[] = min(ub_w[], get(node.local_bounds.upper_bounds, 3, Inf))
            end
            ub_w[] = min(ub_w[], get(tree.root.global_tightenings.upper_bounds, 3, Inf))
        end
        settings = Boscia.create_default_settings()
        settings.branch_and_bound[:verbose] = false
        settings.branch_and_bound[:start_solution] = [1.0, 0.0, 0.0]
        settings.branch_and_bound[:bnb_callback] = cb
        settings.tightening[:dual_tightening] = local_dt
        settings.tightening[:global_dual_tightening] = global_dt
        blmo = Boscia.ProbabilitySimplexSimpleBLMO(1)
        x, _, result = Boscia.solve(f, grad!, blmo, zeros(3), ones(3), 1:3, 3; settings=settings)
        @test ub_w[] >= 1
        @test result[:primal_objective] ≈ 6.0
    end
end
