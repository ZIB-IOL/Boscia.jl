"""
Tightening of the bounds at node level. Children node inherit the updated bounds.
"""
function dual_tightening(tree, node, x, dual_gap)
    if tree.root.options[:dual_tightening] && isfinite(tree.incumbent)
        grad = similar(x)
        tree.root.problem.g(grad, x)
        num_tightenings = 0
        num_potential_tightenings = 0
        μ = tree.root.options[:strong_convexity]
        safety_tolerance = 2.0
        rhs =
            tree.incumbent - tree.root.problem.f(x) +
            safety_tolerance * dual_gap +
            sqrt(eps(tree.incumbent))
        # If rhs is negative, we are either very close to the incumbent
        # or f(x) is actually larger than the incumbent.
        if rhs < 0
            @debug "Skipping tightening because rhs is negative: $rhs"
            return
        end
        num_rejected = 0
        for j in tree.root.problem.integer_variables
            lb_global = get(tree.root.problem.integer_variable_bounds, (j, :greaterthan), -Inf)
            ub_global = get(tree.root.problem.integer_variable_bounds, (j, :lessthan), Inf)
            lb = get(node.local_bounds.lower_bounds, j, lb_global)
            ub = get(node.local_bounds.upper_bounds, j, ub_global)
            @assert lb >= lb_global
            @assert ub <= ub_global
            if lb ≈ ub
                # variable already fixed
                continue
            end
            gj = grad[j]
            at_lb = ≈(x[j], lb, atol=tree.options.atol, rtol=tree.options.rtol)
            at_ub = !at_lb && ≈(x[j], ub, atol=tree.options.atol, rtol=tree.options.rtol)
            if (at_lb || at_ub) && !isapprox(gj, 0, atol=1e-5)
                num_potential_tightenings += 1
            end
            # action only if dir ≠ 0
            # dir = 1: tighten the upper bound from lb
            # dir = -1: tighten the lower bound from ub
            dir = at_lb && gj > 0 ? 1 : at_ub && gj < 0 ? -1 : 0
            dir == 0 && continue
            start, stop = dir == 1 ? (lb, ub) : (ub, lb)
            # Step 1: test with the full FW gap.
            # the masked gap is never smaller,
            # a variable failing this test also fails the exact one.
            if dual_tightened_bound(gj, rhs, start, stop, dir; μ=μ, scale=0.99) === nothing
                continue
            end
            # Step 2: exact test with the masked gap (one LMO call over the node feasible set)
            masked_gap = masked_dual_gap(
                tree.root.problem.tlmo,
                grad,
                x,
                j;
                lmo_objective_tol=tree.root.options[:lmo_objective_tol],
            )
            rhs_j = rhs + safety_tolerance * max(masked_gap - dual_gap, 0)
            new_bound = dual_tightened_bound(gj, rhs_j, start, stop, dir; μ=μ, scale=0.99)
            if new_bound === nothing
                num_rejected += 1
                continue
            end
            bound_name = dir == 1 ? :lessthan : :greaterthan
            @debug "found $(bound_name) tightening of variable $j -> $new_bound"
            node.local_bounds[j, bound_name] = new_bound
            num_tightenings += 1
            if haskey(tree.root.problem.integer_variable_bounds, (j, bound_name))
                @assert dir * new_bound <=
                        dir * tree.root.problem.integer_variable_bounds[j, bound_name]
            end
        end
        @debug "# candidates rejected by the masked-gap test $num_rejected"
        @debug "# tightenings $num_tightenings"
        node.local_tightenings = num_tightenings
        node.local_potential_tightenings = num_potential_tightenings
    end
end

"""
Save the gradient of the root solution (i.e. the relaxed solution) and the 
corresponding lower and upper bounds.
The root iterate, gradient and FW gap are kept as well, so that the masked gap
of a candidate can be computed lazily in `global_tightening`.
"""
function store_data_global_tightening(tree, node, x, dual_gap)
    if tree.root.options[:global_dual_tightening] && node.std.id == 1
        @debug "storing root node info for tightening"
        grad = similar(x)
        tree.root.problem.g(grad, x)
        safety_tolerance = 2.0
        tree.root.global_tightening_rhs[] = -tree.root.problem.f(x) + safety_tolerance * dual_gap
        info = tree.root.global_tightening_root_info
        info.point[] = collect(float.(x))
        info.gradient[] = collect(float.(grad))
        info.dual_gap[] = dual_gap
        empty!(info.masked_gaps)
        for j in tree.root.problem.integer_variables
            if haskey(tree.root.problem.integer_variable_bounds.upper_bounds, j)
                ub = tree.root.problem.integer_variable_bounds[j, :lessthan]
                if ≈(x[j], ub, atol=tree.options.atol, rtol=tree.options.rtol) && grad[j] < 0
                    info.upper_bounds[j] = (grad[j], ub)
                end
            end
            if haskey(tree.root.problem.integer_variable_bounds.lower_bounds, j)
                lb = tree.root.problem.integer_variable_bounds[j, :greaterthan]
                if ≈(x[j], lb, atol=tree.options.atol, rtol=tree.options.rtol) && grad[j] > 0
                    info.lower_bounds[j] = (grad[j], lb)
                end
            end
        end
    end
end

"""
Use the gradient of the root node to tighten the global bounds.

Two-step filter: a candidate is first tested with the full root FW gap (free).
Only the candidates passing this test are tested again with the masked gap
`g_{-j}` of the root iterate over the global feasible region. The masked gaps
only depend on root data, so each one is computed at most once and cached.
"""
function global_tightening(tree, node)
    # new incumbent: check global fixings
    if tree.root.options[:global_dual_tightening] && tree.root.updated_incumbent[]
        num_tightenings = 0
        rhs = tree.incumbent + tree.root.global_tightening_rhs[]
        @assert isfinite(rhs)
        info = tree.root.global_tightening_root_info
        safety_tolerance = 2.0

        # (j, dir, gj, start, stop), dir = 1 tightens the upper bound, -1 the lower bound
        candidates = Tuple{Int,Int,Float64,Float64,Float64}[]
        for (j, (gj, lb)) in info.lower_bounds
            ub = get(tree.root.problem.integer_variable_bounds.upper_bounds, j, Inf)
            ub_new = get(info.upper_bounds, j, Inf)
            ub = min(ub, ub_new)
            push!(candidates, (j, 1, gj, lb, ub))
        end
        for (j, (gj, ub)) in info.upper_bounds
            lb = get(tree.root.problem.integer_variable_bounds.lower_bounds, j, -Inf)
            lb_new = get(info.lower_bounds, j, -Inf)
            lb = max(lb, lb_new)
            push!(candidates, (j, -1, gj, ub, lb))
        end

        # Step 1: test with the full root gap, which can only be weaker than the masked gap.
        passing = filter(candidates) do (j, dir, gj, start, stop)
            return dual_tightened_bound(gj, rhs, start, stop, dir) !== nothing
        end

        # Masked gaps of the new candidates, computed over the global feasible region.
        missing_gaps = unique(j for (j, _) in passing if !haskey(info.masked_gaps, j))
        if !isempty(missing_gaps)
            tlmo = tree.root.problem.tlmo
            build_LMO(
                tlmo,
                tree.root.problem.integer_variable_bounds,
                IntegerBounds(),
                tree.root.problem.integer_variables,
            )
            for j in missing_gaps
                info.masked_gaps[j] = masked_dual_gap(
                    tlmo,
                    info.gradient[],
                    info.point[],
                    j;
                    lmo_objective_tol=tree.root.options[:lmo_objective_tol],
                )
            end
            # reset LMO to node state
            build_LMO(
                tlmo,
                tree.root.problem.integer_variable_bounds,
                node.local_bounds,
                tree.root.problem.integer_variables,
            )
        end

        # Step 2: exact test with the masked gap.
        for (j, dir, gj, start, stop) in passing
            rhs_j = rhs + safety_tolerance * max(info.masked_gaps[j] - info.dual_gap[], 0)
            new_bound = dual_tightened_bound(gj, rhs_j, start, stop, dir)
            new_bound === nothing && continue
            @debug "found global tightening (dir $dir) of variable $j -> $new_bound"
            tightenings =
                dir == 1 ? tree.root.global_tightenings.upper_bounds :
                tree.root.global_tightenings.lower_bounds
            if get(tightenings, j, nothing) != new_bound
                num_tightenings += 1
            end
            tightenings[j] = new_bound
        end
        node.global_tightenings = num_tightenings
    end
end

"""
    dual_tightened_bound(gj, rhs, start, stop, dir; μ=0.0, scale=1.0)

Smallest `M ≥ 1` such that moving the variable by `M` from its current bound `start`
in direction `dir` (`1`: up from the lower bound, `-1`: down from the upper bound)
provably increases the objective by more than `rhs`, i.e.
`scale * (dir * M * gj + μ / 2 * M^2) > rhs`, where `dir * gj > 0`.
The strong-convexity term `μ / 2 * M^2` is a lower bound on `μ / 2 * (y_j - x_j)^2`
and therefore always adds to the increase, in both directions.
Returns the new bound `start + dir * (M - 1)`, or `nothing` if the opposite bound
`stop` is reached first (no tightening).
"""
function dual_tightened_bound(gj, rhs, start, stop, dir; μ=0.0, scale=1.0)
    M = 0
    while scale * (dir * M * gj + μ / 2 * M^2) <= rhs
        M += 1
        if start + dir * (M - 1) == stop
            return nothing
        end
    end
    return start + dir * (M - 1)
end

"""
    masked_dual_gap(lmo, grad, x, j; lmo_objective_tol=0.0)

Upper bound on the FW gap of `x` with the gradient entry `j` set to zero:
`g_{-j}(x) = max_{y ∈ X} Σ_{k ≠ j} ∇f(x)_k (x_k - y_k)`, where `X` is the
feasible region currently encoded in `lmo`.
This is the gap needed for dual tightening of variable `j` to be valid when
`X` couples `x_j` with the other variables. It satisfies `g_{-j}(x) ≥ g(x)` when
`x_j` sits at the bound being tightened and the gradient sign matches.
"""
function masked_dual_gap(lmo, grad, x, j; lmo_objective_tol=0.0)
    d = float.(grad)
    d[j] = 0
    v = compute_extreme_point(lmo, d)
    return dot(d, x) - dot(d, v) + lmo_objective_tol
end

"""
    default_lmo_objective_tol(lmo)

Default absolute optimality tolerance of the LMO, see the `lmo_objective_tol` setting.
MathOptInterface-based LMOs typically solve a MIP with a nonzero gap tolerance,
so they get a looser default.
"""
default_lmo_objective_tol(::FrankWolfe.LinearMinimizationOracle) = 1e-5
default_lmo_objective_tol(lmo::TimeTrackingLMO) = default_lmo_objective_tol(lmo.lmo)

"""
Tighten the lower bound using strong convexity and/or sharpness of the objective.
"""
function tightening_lowerbound(tree, node, x, lower_bound)
    μ = tree.root.options[:strong_convexity]
    M = tree.root.options[:sharpness_constant]
    θ = tree.root.options[:sharpness_exponent]

    if μ > 0 || (M > 0 && θ != Inf)
        @debug "Tightening lower bound using strong convexity $μ and/or sharpness ($θ, $M)"
        num_fractional = 0
        bound_improvement = 0.0
        for j in tree.root.problem.integer_variables
            if x[j] > floor(x[j]) + 1e-6 && x[j] < ceil(x[j]) - 1e-6
                num_fractional += 1
                new_left_increment = (x[j] - floor(x[j]))^2
                new_right_increment = (ceil(x[j]) - x[j])^2
                new_increment = min(new_left_increment, new_right_increment)
                bound_improvement += new_increment
            end
        end
        strong_convexity_bound = lower_bound
        sharpness_bound = -Inf

        # strong convexity
        if μ > 0
            @debug "Using strong convexity $μ"
            strong_convexity_bound += μ / 2 * bound_improvement
            @debug "Strong convexity: $lower_bound -> $strong_convexity_bound"
            @assert num_fractional == 0 || strong_convexity_bound > lower_bound
        end

        # sharpness
        if M > 0 && θ != Inf

            @debug "Using sharpness θ=$θ and M=$M"
            fx = tree.root.problem.f(x)

            if node.dual_gap < 0.0
                @assert abs(node.dual_gap) < sqrt(eps()) "node dual gap is negative: $(node.dual_gap)"
                node.dual_gap = 0.0
            end

            sharpness_bound =
                M^(-1 / θ) * 1 / 2 * (sqrt(bound_improvement) - M / 2 * node.dual_gap^θ)^(1 / θ) +
                fx - node.dual_gap

            @debug "Sharpness: $lower_bound -> $sharpness_bound"
            @assert num_fractional == 0 || sharpness_bound >= lower_bound "$(num_fractional) == 0 || $(sharpness_bound) > $(lower_bound)"
        end

        lower_bound = max(strong_convexity_bound, sharpness_bound)
    end
    return lower_bound
end

"""
Use strong convexity and/or sharpness to potentially remove one of the children nodes.
If both sharpness and strong convexity parameters are provided, strong convexity is preferred.
"""
function prune_children(tree, node, lower_bound_base, x, vidx)
    prune_left = false
    prune_right = false

    μ = tree.root.options[:strong_convexity]
    M = tree.root.options[:sharpness_constant]
    θ = tree.root.options[:sharpness_exponent]

    if μ > 0 || (M > 0 && θ != Inf)
        bound_improvement = 0.0
        for j in tree.root.problem.integer_variables
            if vidx == j
                continue
            end
            bound_improvement += min((x[j] - floor(x[j]))^2, (ceil(x[j]) - x[j])^2)
        end
        new_bound_left = bound_improvement + (x[vidx] - floor(x[vidx]))^2
        new_bound_right = bound_improvement + (ceil(x[vidx]) - x[vidx])^2

        # strong convexity
        if μ > 0
            new_bound_left = lower_bound_base + μ / 2 * new_bound_left
            new_bound_right = lower_bound_base + μ / 2 * new_bound_right

            if new_bound_left > tree.incumbent
                @debug "prune left, from $(node.lb) -> $new_bound_left, ub $(tree.incumbent), lb $(node.lb)"
                prune_left = true
            end
            if new_bound_right > tree.incumbent
                @debug "prune right, from $(node.lb) -> $new_bound_right, ub $(tree.incumbent), lb $(node.lb)"
                prune_right = true
            end
            @assert !(
                (new_bound_left > tree.incumbent + tree.root.options[:dual_gap]) &&
                (new_bound_right > tree.incumbent + tree.root.options[:dual_gap])
            )
            # sharpness
        elseif M > 0 && θ != Inf
            fx = tree.root.problem.f(x)

            new_bound_left =
                M^(-1 / θ) * 1 / 2 * (sqrt(new_bound_left) - M / 2 * node.dual_gap^θ)^(1 / θ) + fx -
                node.dual_gap
            new_bound_right =
                M^(-1 / θ) * 1 / 2 * (sqrt(new_bound_right) - M / 2 * node.dual_gap^θ)^(1 / θ) +
                fx - node.dual_gap

            if new_bound_left > tree.incumbent
                @debug "prune left, from $(node.lb) -> $new_bound_left, ub $(tree.incumbent), lb $(node.lb)"
                prune_left = true
            end
            if new_bound_right > tree.incumbent
                @debug "prune right, from $(node.lb) -> $new_bound_right, ub $(tree.incumbent), lb $(node.lb)"
                prune_right = true
            end
        end
    end

    # If both nodes are pruned, when one of them has to be equal to the incumbent.
    # Thus, we have proof of optimality by strong convexity.
    if prune_left && prune_right
        tree.lb = min(new_bound_left, new_bound_right)
    end

    return prune_left, prune_right
end
