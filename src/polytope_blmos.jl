#### CubeLMO ####
"""
    CubeLMO(lower_bounds, upper_bounds, int_vars)

Legacy hypercube oracle. Use `BoxLMO(lower_bounds, upper_bounds)` with the
integer indices supplied to `ManagedBoundedLMO`.
"""
struct CubeLMO <: FrankWolfe.LinearMinimizationOracle
    lower_bounds::Vector{Float64}
    upper_bounds::Vector{Float64}
    int_vars::Vector{Int}

    function CubeLMO(lower_bounds, upper_bounds, int_vars)
        Base.depwarn(
            "`CubeLMO(lower_bounds, upper_bounds, int_vars)` is deprecated; use " *
            "`BoxLMO(lower_bounds, upper_bounds)` and pass the integer indices to `ManagedBoundedLMO`.",
            :CubeLMO,
        )
        return new(lower_bounds, upper_bounds, int_vars)
    end
end

const CubeSimpleBLMO = CubeLMO
Base.@deprecate_binding CubeSimpleBLMO CubeLMO

function bounded_compute_extreme_point(lmo::CubeLMO, d, lb, ub, int_vars; kwargs...)
    v = zeros(length(d))
    for i in eachindex(d)
        if i in int_vars
            idx = findfirst(x -> x == i, int_vars)
            v[i] = d[i] > 0 ? lb[idx] : ub[idx]
        else
            v[i] = d[i] > 0 ? lmo.lower_bounds[i] : lmo.upper_bounds[i]
        end
    end
    return v
end

function is_simple_linear_feasible(lmo::CubeLMO, v)
    for i in eachindex(v)
        if !(lmo.lower_bounds[i] ≤ v[i] + 1e-6 || !(v[i] - 1e-6 ≤ lmo.upper_bounds[i]))
            return false
        end
    end
    return true
end

function is_decomposition_invariant_oracle_simple(lmo::CubeLMO)
    return true
end

function is_simple_inface_feasible(lmo::CubeLMO, a, x, lb, ub, int_vars; kwargs...)
    return is_simple_inface_feasible_subroutine(lmo, a, x, lb, ub, int_vars; kwargs)
end

function bounded_compute_inface_extreme_point(
    lmo::CubeLMO,
    d,
    x,
    lb,
    ub,
    int_vars;
    atol=1e-6,
    rtol=1e-4,
    kwargs...,
)
    a = zeros(length(d))
    for i in eachindex(d)
        if i in int_vars
            idx = findfirst(x -> x == i, int_vars)
            if isapprox(x[i], ub[idx]; atol=atol, rtol=rtol)
                a[i] = ub[idx]
            elseif isapprox(x[i], lb[idx]; atol=atol, rtol=rtol)
                a[i] = lb[idx]
            else
                a[i] = d[i] > 0 ? lb[idx] : ub[idx]
            end
        else
            if isapprox(x[i], lmo.upper_bounds[i]; atol=atol, rtol=rtol)
                a[i] = lmo.upper_bounds[i]
            elseif isapprox(x[i], lmo.lower_bounds[i]; atol=atol, rtol=rtol)
                a[i] = lmo.lower_bounds[i]
            else
                a[i] = d[i] > 0 ? lmo.lower_bounds[i] : lmo.upper_bounds[i]
            end
        end
    end
    return a
end

function bounded_dicg_maximum_step(lmo::CubeLMO, direction, x, lb, ub, int_vars; kwargs...)
    gamma_max = one(eltype(direction))
    for idx in eachindex(x)
        di = direction[idx]
        if idx in int_vars
            i = findfirst(x -> x == idx, int_vars)
            if di < 0
                gamma_max = min(gamma_max, (ub[i] - x[idx]) / -di)
            elseif di > 0
                gamma_max = min(gamma_max, (x[idx] - lb[i]) / di)
            end
        else
            if di < 0
                gamma_max = min(gamma_max, (lmo.upper_bounds[idx] - x[idx]) / -di)
            elseif di > 0
                gamma_max = min(gamma_max, (x[idx] - lmo.lower_bounds[idx]) / di)
            end
        end

    end
    return gamma_max
end


#### BoxLMO ####

Base.@deprecate CubeLMO BoxLMO

"""
     bounded_compute_extreme_point(lmo::FrankWolfe.BoxLMO, d, lb, ub, int_vars; kwargs...)

If the entry is positive, choose the lower bound. Else, choose the upper bound.
"""
function bounded_compute_extreme_point(lmo::BoxLMO, d, lb, ub, int_vars; kwargs...)
    v = zeros(length(d))
    for i in eachindex(d)
        if i in int_vars
            idx = findfirst(x -> x == i, int_vars)
            v[i] = d[i] > 0 ? lb[idx] : ub[idx]
        else
            v[i] = d[i] > 0 ? lmo.lower_bounds[i] : lmo.upper_bounds[i]
        end
    end
    return v
end

"""
    is_simple_linear_feasible(lmo::FrankWolfe.BoxLMO, v)

Checks if a given point `v` is satisfying the box constraints on the problem.
"""
function is_simple_linear_feasible(lmo::BoxLMO, v)
    for i in eachindex(v) # This causes a minor breaking change.
        if !(lmo.lower_bounds[i] ≤ v[i] + 1e-6 || !(v[i] - 1e-6 ≤ lmo.upper_bounds[i]))
            @debug(
                "Vertex entry: $(v[i]) Lower bound: $(lmo.bounds[i, :greaterthan]) Upper bound: $(lmo.bounds[i, :lessthan]))"
            )
            return false
        end
    end
    return true
end

"""
    is_simple_inface_feasible(lmo::FrankWolfe.BoxLMO, a, x, lb, ub, int_vars; kwargs...)

Checks if a given point `a` is on the same face of the subproblem constraints as `x`.
"""
function is_simple_inface_feasible(lmo::BoxLMO, a, x, lb, ub, int_vars; kwargs...)
    return is_simple_inface_feasible_subroutine(lmo, a, x, lb, ub, int_vars; kwargs)
end

"""
    is_decomposition_invariant_oracle_simple(lmo::FrankWolfe.BoxLMO)

The FrankWolfe.BoxLMO/Boscia.CubeLMO is decomposition invariant.
"""
function is_decomposition_invariant_oracle_simple(lmo::BoxLMO)
    return true
end

"""
    bounded_compute_inface_extreme_point(lmo::FrankWolfe.BoxLMO, d, x, lb, ub, int_vars; kwargs...)

If the entry in x is at the boundary, choose the corresponding bound.
Otherwise, if the entry in direction is positive, choose the lower bound. Else, choose the upper bound.
"""
function bounded_compute_inface_extreme_point(
    lmo::BoxLMO,
    d,
    x,
    lb,
    ub,
    int_vars;
    atol=1e-6,
    rtol=1e-4,
    kwargs...,
)
    a = zeros(length(d))
    for i in eachindex(d)
        if i in int_vars
            idx = findfirst(x -> x == i, int_vars)
            if isapprox(x[i], ub[idx]; atol=atol, rtol=rtol)
                a[i] = ub[idx]
            elseif isapprox(x[i], lb[idx]; atol=atol, rtol=rtol)
                a[i] = lb[idx]
            else
                a[i] = d[i] > 0 ? lb[idx] : ub[idx]
            end
        else
            if isapprox(x[i], lmo.upper_bounds[i]; atol=atol, rtol=rtol)
                a[i] = lmo.upper_bounds[i]
            elseif isapprox(x[i], lmo.lower_bounds[i]; atol=atol, rtol=rtol)
                a[i] = lmo.lower_bounds[i]
            else
                a[i] = d[i] > 0 ? lmo.lower_bounds[i] : lmo.upper_bounds[i]
            end
        end
    end
    return a
end

"""
    bounded_dicg_maximum_step(lmo::FrankWolfe.BoxLMO, direction, x, lb, ub, int_vars; kwargs...)

Compute the maximum step size for each entry and return the minimum of all the possible step sizes.
"""
function bounded_dicg_maximum_step(lmo::BoxLMO, direction, x, lb, ub, int_vars; kwargs...)
    gamma_max = one(eltype(direction))
    for idx in eachindex(x)
        di = direction[idx]
        if idx in int_vars
            i = findfirst(x -> x == idx, int_vars)
            if di < 0
                gamma_max = min(gamma_max, (ub[i] - x[idx]) / -di)
            elseif di > 0
                gamma_max = min(gamma_max, (x[idx] - lb[i]) / di)
            end
        else
            if di < 0
                gamma_max = min(gamma_max, (lmo.upper_bounds[idx] - x[idx]) / -di)
            elseif di > 0
                gamma_max = min(gamma_max, (x[idx] - lmo.lower_bounds[idx]) / di)
            end
        end

    end
    return gamma_max
end

#### ZeroOneHypercubeLMO ####

"""
     bounded_compute_extreme_point(lmo::FrankWolfe.ZeroOneHypercubeLMO, d, lb, ub, int_vars; kwargs...)

If the entry is positve, choose the lower bound. Else, choose the upper bound.
"""
function bounded_compute_extreme_point(lmo::ZeroOneHypercubeLMO, d, lb, ub, int_vars; kwargs...)
    v = zeros(length(d))
    for i in eachindex(d)
        if i in int_vars
            idx = findfirst(x -> x == i, int_vars)
            v[i] = d[i] > 0 ? lb[idx] : ub[idx]
        else
            v[i] = d[i] > 0 ? 0 : 1
        end
    end
    return v
end

"""
    is_simple_linear_feasible(lmo::FrankWolfe.ZeroOneHypercubeLMO, v)

Checks if a given point `v` is satisfying the box constraints on the problem.
"""
function is_simple_linear_feasible(lmo::ZeroOneHypercubeLMO, v)
    for i in eachindex(v) # This causes a minor breaking change.
        if !(0 ≤ v[i] + 1e-6 || !(v[i] - 1e-6 ≤ 1))
            @debug("Vertex entry: $(v[i]) Lower bound: 0 Upper bound: 1")
            return false
        end
    end
    return true
end

"""
    is_simple_inface_feasible(lmo::FrankWolfe.ZeroOneHypercubeLMO, a, x, lb, ub, int_vars; kwargs...)

Checks if a given point `a` is on the same face of the subproblem constraints as `x`.
"""
function is_simple_inface_feasible(lmo::ZeroOneHypercubeLMO, a, x, lb, ub, int_vars; kwargs...)
    for i in eachindex(x)
        if i in int_vars
            idx = findfirst(x -> x == i, int_vars)
            if isapprox(x[idx], lb[idx]; atol=atol, rtol=rtol) &&
               !isapprox(a[i], lb[idx]; atol=atol, rtol=rtol)
                return false
            elseif isapprox(x[idx], ub[idx]; atol=atol, rtol=rtol) &&
                   !isapprox(a[i], ub[idx]; atol=atol, rtol=rtol)
                return false
            end
        else
            if isapprox(x[i], 0; atol=atol, rtol=rtol) && !isapprox(a[i], 0; atol=atol, rtol=rtol)
                return false
            elseif isapprox(x[i], 1; atol=atol, rtol=rtol) &&
                   !isapprox(a[i], 1; atol=atol, rtol=rtol)
                return false
            end
        end
    end
    return true
end

"""
    bounded_compute_inface_extreme_point(lmo::FrankWolfe.ZeroOneHypercubeLMO, d, x, lb, ub, int_vars; kwargs...)

If the entry in x is at the boundary, choose the corresponding bound.
Otherwise, if the entry in direction is positive, choose the lower bound. Else, choose the upper bound.
"""
function bounded_compute_inface_extreme_point(
    lmo::ZeroOneHypercubeLMO,
    d,
    x,
    lb,
    ub,
    int_vars;
    atol=1e-6,
    rtol=1e-4,
    kwargs...,
)
    a = zeros(length(d))
    for i in eachindex(d)
        if i in int_vars
            idx = findfirst(x -> x == i, int_vars)
            if isapprox(x[i], ub[idx]; atol=atol, rtol=rtol)
                a[i] = ub[idx]
            elseif isapprox(x[i], lb[idx]; atol=atol, rtol=rtol)
                a[i] = lb[idx]
            else
                a[i] = d[i] > 0 ? lb[idx] : ub[idx]
            end
        else
            if isapprox(x[i], 1; atol=atol, rtol=rtol)
                a[i] = 1
            elseif isapprox(x[i], 0; atol=atol, rtol=rtol)
                a[i] = 0
            else
                a[i] = d[i] > 0 ? 0 : 1
            end
        end
    end
    return a
end

"""
    bounded_dicg_maximum_step(lmo::FrankWolfe.ZeroOneHypercubeLMO, direction, x, lb, ub, int_vars; kwargs...)

Compute the maximum step size for each entry and return the minimum of all the possible step sizes.
"""
function bounded_dicg_maximum_step(
    lmo::ZeroOneHypercubeLMO,
    direction,
    x,
    lb,
    ub,
    int_vars;
    kwargs...,
)
    gamma_max = one(eltype(direction))
    for idx in eachindex(x)
        di = direction[idx]
        if idx in int_vars
            i = findfirst(x -> x == idx, int_vars)
            if di < 0
                gamma_max = min(gamma_max, (ub[i] - x[idx]) / -di)
            elseif di > 0
                gamma_max = min(gamma_max, (x[idx] - lb[i]) / di)
            end
        else
            if di < 0
                gamma_max = min(gamma_max, (1 - x[idx]) / -di)
            elseif di > 0
                gamma_max = min(gamma_max, (x[idx] - 0 / di))
            end
        end

    end
    return gamma_max
end

#### ProbabilitySimplexLMO ####

const ProbabilitySimplexSimpleBLMO = ProbabilitySimplexLMO#

Base.@deprecate_binding ProbabilitySimplexSimpleBLMO ProbabilitySimplexLMO

function is_decomposition_invariant_oracle_simple(lmo::ProbabilitySimplexLMO)
    return true
end

function is_simple_inface_feasible(lmo::ProbabilitySimplexLMO, a, x, lb, ub, int_vars; kwargs...)
    return is_simple_inface_feasible_subroutine(lmo, a, x, lb, ub, int_vars; kwargs)
end

"""
    bounded_compute_extreme_point(lmo::ProbabilitySimplexLMO, d, lb, ub, int_vars; kwargs...)

Assign the largest possible values to the entries corresponding to the smallest entries of d.
"""
function bounded_compute_extreme_point(lmo::ProbabilitySimplexLMO, d, lb, ub, int_vars; kwargs...)
    v = zeros(length(d))
    indices = collect(1:length(d))
    perm = sortperm(d)

    # Step 1: satisfy integer lower bounds
    v[int_vars] = lb

    # Step 2: distribute remaining N
    for i in indices[perm]
        rem = lmo.right_side - sum(v)
        if rem ≤ 1e-10
            break
        end

        if i in int_vars
            idx = findfirst(x -> x == i, int_vars)
            add_int = min(ub[idx] - v[i], floor(rem))  # make sure it is int
            v[i] += add_int
        else
            v[i] += rem
        end
    end

    return v
end


"""
Fix the corresponding entries to the boudary based on the given x.
Assign the largest possible values to the unfixed entries corresponding to the smallest entries of d.
"""
function bounded_compute_inface_extreme_point(
    lmo::ProbabilitySimplexLMO,
    d,
    x,
    lb,
    ub,
    int_vars;
    atol=1e-6,
    rtol=1e-4,
    kwargs...,
)
    indices = collect(1:length(d))
    a = zeros(length(d))
    a[int_vars] = lb
    fixed_vars = []

    for i in indices
        if i in int_vars
            idx = findfirst(==(i), int_vars)
            if isapprox(x[i], lb[idx]; atol=atol, rtol=rtol)
                push!(fixed_vars, i)
                a[i] = lb[idx]
            elseif isapprox(x[i], ub[idx]; atol=atol, rtol=rtol)
                push!(fixed_vars, i)
                a[i] = ub[idx]
            end
        else
            if isapprox(x[i], 0.0; atol=atol, rtol=rtol)
                push!(fixed_vars, i)
                a[i] = 0.0
            end
        end
    end

    if isapprox(sum(a), lmo.right_side; atol=atol, rtol=rtol)
        return a
    end

    non_fixed_idx = setdiff(indices, fixed_vars)
    d_updated = d[non_fixed_idx]
    perm = sortperm(d_updated)
    sorted = non_fixed_idx[perm]
    rem = lmo.right_side - sum(a)


    for i in sorted
        if i in int_vars
            idx = findfirst(x -> x == i, int_vars)
            add_int = min(ub[idx] - a[i], floor(rem))
            a[i] += add_int
        else
            a[i] += rem
        end
        rem = lmo.right_side - sum(a)
        if isapprox(sum(a), lmo.right_side; atol=atol, rtol=rtol)
            return a
        end
    end

    return a
end

"""
Compute the maximum step size for each entry and return the minium of all the possible step sizes.
"""
function bounded_dicg_maximum_step(
    lmo::ProbabilitySimplexLMO,
    direction,
    x,
    lb,
    ub,
    int_vars;
    tol=1e-6,
    kwargs...,
)
    # the direction should never violate the simplex constraint because it would correspond to a gamma_max > 1
    gamma_max = one(eltype(direction))
    for idx in eachindex(x)
        di = direction[idx]
        if di > tol
            if idx in int_vars
                int_idx = findfirst(==(idx), int_vars)
                gamma_max = min(gamma_max, (x[idx] - lb[int_idx]) / di)
            else
                gamma_max = min(gamma_max, (x[idx] - 0.0) / di)
            end
        elseif di < -tol
            if idx in int_vars
                int_idx = findfirst(==(idx), int_vars)
                gamma_max = min(gamma_max, (ub[int_idx] - x[idx]) / -di)
            else
                gamma_max = min(gamma_max, (lmo.right_side - x[idx]) / -di)
            end
        end

        if isapprox(gamma_max, 0.0; atol=tol)
            return 0.0
        end
    end
    return gamma_max
end

function is_simple_linear_feasible(lmo::ProbabilitySimplexLMO, v)
    if any(v .< -1e-8)
        @debug "v has negative entries: $(v)"
        return false
    end
    return isapprox(sum(v), lmo.right_side, atol=1e-4, rtol=1e-2)
end

function check_feasibility(lmo::ProbabilitySimplexLMO, lb, ub, int_vars, n)
    m = n - length(int_vars)
    if length(int_vars) == n && !isinteger(lmo.right_side)
        error("Invalid problem: all variables are integer but the right hand side is non-integer.")
    end
    if sum(lb) ≤ lmo.right_side ≤ sum(ub) + m * lmo.right_side
        return OPTIMAL
    else
        return INFEASIBLE
    end
end

"""
    rounding_hyperplane_heuristic(tree::BnBTree, tlmo::TimeTrackingLMO{ManagedBoundedLMO{ProbabilitySimplexLMO}}, x) 

Hyperplane-aware rounding for the probability simplex.
"""
function rounding_hyperplane_heuristic(
    tree::BnBTree,
    tlmo::TimeTrackingLMO{<:ManagedBoundedLMO{<:ProbabilitySimplexLMO}},
    x,
)
    z = copy(x)
    for idx in tree.branching_indices
        z[idx] = round(x[idx])
    end

    if count(!iszero, z[tree.branching_indices]) == 0
        return [z], false
    end

    N = tlmo.lmo.lmo.right_side

    non_zero_int = intersect(findall(!iszero, z), tree.branching_indices)
    cont_z =
        isempty(setdiff(collect(1:tree.root.problem.nvars), tree.branching_indices)) ? 0 :
        sum(z[setdiff(collect(1:tree.root.problem.nvars), tree.branching_indices)])
    if cont_z + sum(tlmo.lmo.upper_bounds[non_zero_int]) < N ||
       cont_z + sum(tlmo.lmo.lower_bounds[non_zero_int]) > N
        @debug "No heuristics improvement possible, bounds already reached, N=$(N), maximal possible sum $(cont_z + sum(tlmo.lmo.upperbounds[non_zero_int])), minimal possible sum $(cont_z + sum(tlmo.lmo.lower_bounds[non_zero_int]))"
        return [z], true
    end

    if sum(z) < N
        while sum(z) < N
            z = add_to_min(z, tlmo.lmo.upper_bounds, tree.branching_indices)
        end
    elseif sum(z) > N
        while sum(z) > N
            z = remove_from_max(z, tlmo.lmo.lower_bounds, tree.branching_indices)
        end
    end
    return [z], false
end
function add_to_min(x, ub, int_vars)
    perm = sortperm(x)
    j = findfirst(x -> x != 0, x[perm])

    for i in intersect(perm[j:end], int_vars)
        if x[i] < ub[i]
            x[i] += 1
            break
        else
            continue
        end
    end
    return x
end
function remove_from_max(x, lb, int_vars)
    perm = sortperm(x, rev=true)
    j = findlast(x -> x != 0, x[perm])

    for i in intersect(perm[1:j], int_vars)
        if x[i] > lb[i]
            x[i] -= 1
            break
        else
            continue
        end
    end
    return x
end

#### UnitSimplexLMO ####

const UnitSimplexSimpleBLMO = UnitSimplexLMO

Base.@deprecate_binding UnitSimplexSimpleBLMO UnitSimplexLMO

function is_decomposition_invariant_oracle_simple(lmo::UnitSimplexLMO)
    return true
end

function is_simple_inface_feasible(lmo::UnitSimplexLMO, a, x, lb, ub, int_vars; kwargs...)
    if isapprox(sum(x), lmo.right_side; atol=atol, rtol=rtol) &&
       !isapprox(sum(a), lmo.right_side; atol=atol, rtol=rtol)
        return false
    end
    return is_simple_inface_feasible_subroutine(lmo, a, x, lb, ub, int_vars; kwargs)
end

"""
    bounded_compute_extreme_point(lmo::UnitSimplexSimpleLMO, d, lb, ub, int_vars; kwargs...)

For all positive entries of d, assign the corresponding lower bound.
For non-positive entries, assign largest possible value in increasing order.
"""
function bounded_compute_extreme_point(lmo::UnitSimplexLMO, d, lb, ub, int_vars; kwargs...)
    v = zeros(length(d))
    # The wloer bounds always have to be met.
    v[int_vars] = lb
    cont_vars = setdiff(collect(1:length(d)), int_vars)
    if !isempty(cont_vars)
        v[cont_vars] .= 0.0
    end

    idx_neg = findall(x -> x <= 0, d)
    perm = sortperm(d[idx_neg])
    for i in idx_neg[perm]
        if i in int_vars
            idx = findfirst(x -> x == i, int_vars)
            v[i] += min(ub[idx] - lb[idx], lmo.right_side - sum(v))
        else
            v[i] += lmo.right_side - sum(v)
        end
    end
    return v
end



"""
For boundary entries of x, assign the corresponding boudary.
For all positive entries of d, assign the corresponding lower bound.
For non-positive entries, assign largest possible value in increasing order.
"""
function bounded_compute_inface_extreme_point(
    lmo::UnitSimplexLMO,
    d,
    x,
    lb,
    ub,
    int_vars;
    atol=1e-6,
    rtol=1e-4,
    kwargs...,
)
    indices = collect(1:length(d))
    a = zeros(length(d))

    a[int_vars] = lb

    fixed_vars = []

    for i in indices
        if i in int_vars
            idx = findfirst(==(i), int_vars)
            if isapprox(x[i], lb[idx]; atol=atol, rtol=rtol)
                push!(fixed_vars, i)
                a[i] = lb[idx]
            elseif isapprox(x[i], ub[idx]; atol=atol, rtol=rtol)
                push!(fixed_vars, i)
                a[i] = ub[idx]
            end
        else
            if isapprox(x[i], 0.0; atol=atol, rtol=rtol)
                push!(fixed_vars, i)
                a[i] = 0.0
            end
        end
    end

    if isapprox(sum(a), lmo.right_side; atol=atol, rtol=rtol)
        return a
    end

    non_fixed_idx = setdiff(indices, fixed_vars)
    d_updated = d[non_fixed_idx]
    idx_neg = findall(x -> x <= 0, d_updated)
    perm = sortperm(d_updated[idx_neg])
    sorted_neg = idx_neg[perm]
    sorted = non_fixed_idx[sorted_neg]
    rem = lmo.right_side - sum(a)


    for i in sorted
        if i in int_vars
            idx = findfirst(x -> x == i, int_vars)
            add_int = min(ub[idx] - a[i], floor(rem))
            a[i] += add_int
        else
            a[i] += rem
        end
        rem = lmo.right_side - sum(a)
        if isapprox(sum(a), lmo.right_side; atol=atol, rtol=rtol)
            return a
        end
    end

    return a
end

"""
Compute the maximum step size for each entry and the sum of entries should satisfy inequality constraint.
Return the minium of all the possible step sizes.
"""
function bounded_dicg_maximum_step(
    lmo::UnitSimplexLMO,
    direction,
    x,
    lb,
    ub,
    int_vars;
    tol=1e-6,
    kwargs...,
)
    # the direction should never violate the simplex constraint because it would correspond to a gamma_max > 1.
    gamma_max = one(eltype(direction))
    for idx in eachindex(x)
        di = direction[idx]
        if di > tol
            if idx in int_vars
                int_idx = findfirst(==(idx), int_vars)
                gamma_max = min(gamma_max, (x[idx] - lb[int_idx]) / di)
            else
                gamma_max = min(gamma_max, (x[idx] - 0.0) / di)
            end
        elseif di < -tol
            if idx in int_vars
                int_idx = findfirst(==(idx), int_vars)
                gamma_max = min(gamma_max, (ub[int_idx] - x[idx]) / -di)
            else
                gamma_max = min(gamma_max, (lmo.right_side - x[idx]) / -di)
            end
        end

        if isapprox(gamma_max, 0.0; atol=tol)
            return 0.0
        end
    end

    # the sum of entries should be smaller than N.
    if sum(direction) < 0.0
        gamma_max = min(gamma_max, (sum(x) - lmo.right_side) / sum(direction))
    end

    return gamma_max
end

function is_simple_linear_feasible(lmo::UnitSimplexLMO, v)
    if sum(v .≥ 0) < length(v)
        @debug "v has negative entries: $(v)"
        return false
    end
    return sum(v) ≤ lmo.right_side + 1e-3
end

function check_feasibility(lmo::UnitSimplexLMO, lb, ub, int_vars, n)
    if sum(lb) ≤ lmo.right_side
        return OPTIMAL
    else
        INFEASIBLE
    end
end

"""
    rounding_hyperplane_heuristic(tree::BnBTree, tlmo::TimeTrackingLMO{ManagedBoundedLMO{UnitSimplexLMO}}, x) 
    
Hyperplane-aware rounding for the unit simplex.
"""
function rounding_hyperplane_heuristic(
    tree::BnBTree,
    tlmo::TimeTrackingLMO{<:ManagedBoundedLMO{<:UnitSimplexLMO}},
    x,
)
    z = copy(x)
    for idx in tree.branching_indices
        z[idx] = round(x[idx])
    end

    T = tlmo.lmo.lmo.right_side

    non_zero_int = intersect(findall(!iszero, z), tree.branching_indices)
    cont_z =
        isempty(setdiff(collect(1:tree.root.problem.nvars), tree.branching_indices)) ? 0 :
        sum(z[setdiff(collect(1:tree.root.problem.nvars), tree.branching_indices)])
    if cont_z + sum(tlmo.lmo.lower_bounds[non_zero_int]) > T
        @debug "No heuristics improvement possible, bounds already reached, T=$(T), minimal possible sum $(cont_z + sum(tlmo.lmo.lower_bounds[non_zero_int]))"
        return [z], true
    end


    if sum(z) > T
        while sum(z) > T
            z = remove_from_max(z, tlmo.lmo.lower_bounds, tree.branching_indices)
        end
    end
    return [z], false
end

"""
    is_simple_inface_feasible_subroutine(lmo::FrankWolfe.LinearMinimizationOracle, a, x, lb, ub, int_vars; atol=1e-6, rtol=1e-5, kwargs...)

Checks if a given point a lies on the same face of a box as the point x.
"""
function is_simple_inface_feasible_subroutine(
    lmo::FrankWolfe.LinearMinimizationOracle,
    a,
    x,
    lb,
    ub,
    int_vars;
    atol=1e-6,
    rtol=1e-5,
    kwargs...,
)
    for i in eachindex(x)
        if i in int_vars
            idx = findfirst(x -> x == i, int_vars)
            if isapprox(x[idx], lb[idx]; atol=atol, rtol=rtol) &&
               !isapprox(a[i], lb[idx]; atol=atol, rtol=rtol)
                return false
            elseif isapprox(x[idx], ub[idx]; atol=atol, rtol=rtol) &&
                   !isapprox(a[i], ub[idx]; atol=atol, rtol=rtol)
                return false
            end
        else
            if isapprox(x[i], lmo.lower_bounds[i]; atol=atol, rtol=rtol) &&
               !isapprox(a[i], lmo.lower_bounds[i]; atol=atol, rtol=rtol)
                return false
            elseif isapprox(x[i], lmo.upper_bounds[i]; atol=atol, rtol=rtol) &&
                   !isapprox(a[i], lmo.upper_bounds[i]; atol=atol, rtol=rtol)
                return false
            end
        end
    end
    return true
end

"""
    ReverseKnapsackLMO(N, upper_bounds)

BLMO denotes the reverse Knapsack constraint: ∑ x ≥ N.
We assume x ≥ 0. 
Explicit upper bounds are needed, otherwise the feasible region is unbounded.
"""
struct ReverseKnapsackLMO <: FrankWolfe.LinearMinimizationOracle
    N::Float64
    upper_bounds::Vector{Float64}
end

const ReverseKnapsackBLMO = ReverseKnapsackLMO

# Have the same upper bounds for all variables
function ReverseKnapsackLMO(size; N=1.0, upper=1.0)
    return ReverseKnapsackLMO(N, fill(upper, size))
end

"""
Entries corresponding to non positive entries in d, are assigned their upper bound.
"""
function bounded_compute_extreme_point(lmo::ReverseKnapsackLMO, d, lb, ub, int_vars; kwargs...)
    v = copy(lmo.upper_bounds)
    v[int_vars] = min.(v[int_vars], ub)

    idx_pos = findall(x -> x > 0, d)
    #v[idx_pos] = 0.0
    #v[intersect(idx_pos, int_vars)] = lb

    perm = sortperm(d[idx_pos], rev=true)
    for i in idx_pos[perm]
        if i in int_vars
            v[i] += max(lmo.N - sum(v), lb[i] - ub[i], -v[i])
        else
            v[i] += max(lmo.N - sum(v), -v[i])
        end
    end
    return v
end

function is_simple_linear_feasible(lmo::ReverseKnapsackLMO, v)
    if sum(v .≥ 0) < length(v)
        @debug "v has negative entries: $(v)"
        return false
    end
    if sum(v .<= lmo.upper_bounds) < length(v)
        @debug begin
            idxs = findall(x -> x == 0, v .<= lmo.upper_bounds)
            @info "vertex violates the upper bounds at indices $(idxs), upper bounds: $(lmo.upper_bounds[idxs]), v: $(v[idxs])"
        end
    end
    return sum(v) ≥ lmo.N - 1e-4
end

function check_feasibility(lmo::ReverseKnapsackLMO, lb, ub, int_vars, n)
    u = copy(lmo.upper_bounds)
    u[int_vars] = min.(u[int_vars], ub)

    if sum(u) ≥ lmo.N
        return OPTIMAL
    else
        return INFEASIBLE
    end
end

"""
Hyperplane-aware rounding for the reverse knapsack constraint.
"""
function rounding_hyperplane_heuristic(
    tree::BnBTree,
    tlmo::TimeTrackingLMO{<:ManagedBoundedLMO{<:ReverseKnapsackLMO}},
    x,
)
    z = copy(x)
    for idx in tree.branching_indices
        z[idx] = round(x[idx])
    end

    N = tlmo.lmo.lmo.N

    non_zero_int = intersect(findall(!iszero, z), tree.branching_indices)
    cont_z =
        isempty(setdiff(collect(1:tree.root.problem.nvars), tree.branching_indices)) ? 0 :
        sum(z[setdiff(collect(1:tree.root.problem.nvars), tree.branching_indices)])
    if cont_z + sum(tlmo.lmo.upper_bounds[non_zero_int]) < N
        @debug "No heuristics improvement possible, bounds already reached, N=$(N), maximal possible sum $(cont_z + sum(tlmo.lmo.upper_bounds[non_zero_int]))"
        return [z], true
    end

    if sum(z) < N
        while sum(z) < N
            z = add_to_min(z, tlmo.lmo.upper_bounds, tree.branching_indices)
        end
    end
    return [z], false
end

#### UnitHyperSimplex, HyperSimplexLMO ####

function bounded_compute_extreme_point(
    lmo::Union{FrankWolfe.UnitHyperSimplexLMO,FrankWolfe.HyperSimplexLMO},
    direction,
    lb,
    ub,
    int_vars;
    kwargs...,
)
    K = _compute_k_hypersimplex(lmo, direction)
    @assert isinteger(lmo.radius)
    v = spzeros(length(direction))
    if maximum(lb) > 0
        @assert sum(lb) <= lmo.K
        for (idx, i) in enumerate(int_vars)
            v[i] = lb[idx]
        end
        if sum(lb) >= K
            return v
        end
    end
    K_remain = Int(K - sum(lb))
    K_indices = sortperm(direction)
    for i in K_indices
        if K_remain == 0
            break
        end
        if lmo isa FrankWolfe.UnitHyperSimplexLMO && direction[i] >= 0
            break
        end
        idx = findfirst(==(i), int_vars)
        v[i] = if idx === nothing
            min(lmo.radius, K_remain)
        else
            min(lmo.radius, K_remain, ub[idx])
        end
        K_remain = max(K_remain - v[i], 0)
    end
    return v
end

function is_simple_linear_feasible(lmo::FrankWolfe.UnitHyperSimplexLMO, v)
    if sum(v) > lmo.K + 100eps()
        return false
    end
    for i in eachindex(v)
        if v[i] < -100eps() || v[i] > lmo.radius + 100eps()
            return false
        end
    end
    return true
end

function is_simple_linear_feasible(lmo::FrankWolfe.HyperSimplexLMO, v)
    if sum(v) ≉ lmo.K
        return false
    end
    for i in eachindex(v)
        if v[i] < -100eps() || v[i] > lmo.radius + 100eps()
            return false
        end
    end
    return true
end

_compute_k_hypersimplex(lmo::FrankWolfe.HyperSimplexLMO, direction) = lmo.K
_compute_k_hypersimplex(lmo::FrankWolfe.UnitHyperSimplexLMO, direction) =
    min(lmo.K, length(direction), sum(<(0), direction))



"""
    bounded_compute_extreme_point(lmo::KSparseLMO, direction, lb, ub, int_vars)

    KSparse: C = B_1(τK) ∩ B_∞(τ)

Compute an extreme point of a K-sparse LMO along a given direction.  

Compute an extreme point of a K-sparse LMO using a greedy strategy:  
integer variables are fixed first, then the remaining entries are filled greedily according to the largest absolute values in `direction`, respecting the K-sparse and bounds constraints.
"""
function bounded_compute_extreme_point(
    lmo::FrankWolfe.KSparseLMO{T},
    direction,
    lb,
    ub,
    int_vars;
    atol=1e-6,
    rtol=1e-4,
    v=nothing,
    kwargs...,
) where {T}
    K = lmo.K
    K_indices = sortperm(direction, by=abs, rev=true)
    v = spzeros(Float64, length(direction))

    for i in int_vars
        idx = findfirst(==(i), int_vars)
        if lb[idx] > 0
            v[i] = ceil(lb[idx])
        elseif ub[idx] < 0
            v[i] = floor(ub[idx])
        end
    end

    for i in K_indices

        rem = K * lmo.right_hand_side - sum(abs, v)

        if isapprox(rem, 0.0; atol=1e-6, rtol=1e-8)
            break
        end

        if i in int_vars
            idx = findfirst(==(i), int_vars)
            lower_eff = clamp(ceil(max(-lmo.right_hand_side, -rem)), ceil(lb[idx]), floor(ub[idx]))
            upper_eff = clamp(floor(min(lmo.right_hand_side, rem)), ceil(lb[idx]), floor(ub[idx]))
        else
            lower_eff = max(-rem, -lmo.right_hand_side)
            upper_eff = min(rem, lmo.right_hand_side)
        end
        if direction[i] > 0
            v[i] = lower_eff
        elseif direction[i] < 0
            v[i] = upper_eff
        else
            v[i] = clamp(0, lower_eff, upper_eff)
        end
    end
    return v
end

"""
    bounded_compute_inface_extreme_point(lmo::KSparseLMO, direction, x, lb, ub, int_vars)

    KSparse: C = B_1(τK) ∩ B_∞(τ)

This function computes an extreme point of a K-sparse LMO using a greedy strategy:  
integer variables are fixed first, then the remaining entries are filled greedily according to the largest absolute values in `direction`, respecting the K-sparse and bounds constraints.
This routine is similar to `compute_bounded_extreme_point`, but here we additionally fix the variable entries to the current minimal face of the iterate.
"""
function bounded_compute_inface_extreme_point(
    sblmo::FrankWolfe.KSparseLMO{T},
    direction,
    x,
    lb,
    ub,
    int_vars;
    atol=1e-6,
    rtol=1e-4,
    kwargs...,
) where {T}
    n = length(direction)
    rhs = sblmo.right_hand_side
    K = sblmo.K

    v = copy(x)
    fixed_vars = Int[]

    # Identify fixed coordinates (already on the face boundary)
    for i in 1:n
        if i in int_vars
            idx = findfirst(==(i), int_vars)
            if isapprox(x[i], ceil(lb[idx]); atol=atol, rtol=rtol) ||
               isapprox(x[i], floor(ub[idx]); atol=atol, rtol=rtol)
                push!(fixed_vars, i)
            end
        else
            if isapprox(x[i], rhs; atol=atol, rtol=rtol) ||
               isapprox(x[i], -rhs; atol=atol, rtol=rtol)
                push!(fixed_vars, i)
            end
        end
    end

    free_idx = setdiff(1:n, fixed_vars)
    if isempty(free_idx)
        return v  # already at in-face extreme point
    end

    # Construct new in-face extreme point
    v[free_idx] .= 0
    free_idx = sort(free_idx, by=i -> abs(direction[i]), rev=true)

    for i in intersect(int_vars, free_idx)
        idx = findfirst(==(i), int_vars)
        if lb[idx] > 0
            v[i] = ceil(lb[idx])
        elseif ub[idx] < 0
            v[i] = floor(ub[idx])
        end
    end

    for i in free_idx

        rem = K * sblmo.right_hand_side - sum(abs, v)

        if isapprox(rem, 0.0; atol=1e-6, rtol=1e-8)
            break
        end

        if i in int_vars
            idx = findfirst(==(i), int_vars)
            lower_eff =
                clamp(ceil(max(-sblmo.right_hand_side, -rem)), ceil(lb[idx]), floor(ub[idx]))
            upper_eff = clamp(floor(min(sblmo.right_hand_side, rem)), ceil(lb[idx]), floor(ub[idx]))
        else
            lower_eff = max(-rem, -sblmo.right_hand_side)
            upper_eff = min(rem, sblmo.right_hand_side)
        end
        if direction[i] > 0
            v[i] = lower_eff
        elseif direction[i] < 0
            v[i] = upper_eff
        else
            v[i] = clamp(0, lower_eff, upper_eff)
        end
    end
    return v
end

"""
    bounded_dicg_maximum_step(sblmo::KSparseLMO, direction, x, lb, ub, int_vars; tol=1e-6)

Compute the maximum feasible step size `γ` along `direction` from point `x`  
for the K-sparse LMO, respecting integer and continuous bounds.  
The step is limited by hitting either the bounds or the K-sparse LMO constraints.
"""
function bounded_dicg_maximum_step(
    sblmo::FrankWolfe.KSparseLMO{T},
    direction,
    x,
    lb,
    ub,
    int_vars;
    tol=1e-6,
    kwargs...,
) where {T}
    gamma_max = one(eltype(direction))
    for idx in eachindex(x)
        di = direction[idx]
        if di > tol
            if idx in int_vars
                int_idx = findfirst(==(idx), int_vars)
                gamma_max = min(gamma_max, (x[idx] - lb[int_idx]) / di)
            else
                gamma_max = min(gamma_max, (x[idx] - (-sblmo.rhs)) / di)
            end
        elseif di < -tol
            if idx in int_vars
                int_idx = findfirst(==(idx), int_vars)
                gamma_max = min(gamma_max, (ub[int_idx] - x[idx]) / -di)
            else
                gamma_max = min(gamma_max, (sblmo.rhs - x[idx]) / -di)
            end
        end

        if isapprox(gamma_max, 0.0; atol=tol)
            return 0.0
        end
    end

    return max(gamma_max, 0.0)
end

"""
    is_simple_linear_feasible(sblmo::KSparseLMO, x, int_vars; tol=1e-8)

If L1 norm is larger than K * τ or Infinite norm is larger than τ, than the point is not feasible.
"""
function is_simple_linear_feasible(
    sblmo::FrankWolfe.KSparseLMO{T},
    v;
    int_vars=Int[],
    tol=1e-8,
) where {T}
    τ = sblmo.right_hand_side
    K = sblmo.K

    l1_norm = sum(abs, v)
    if l1_norm > K * τ + tol
        @debug "v violates sparsity constraint: ‖v‖₀ = $l1_norm > K*τ = $(K*τ)"
        return false
    end

    if any(abs.(v) .> τ + tol)
        @debug "v violates bound constraint: some |vᵢ| > τ = $τ (v=$v)"
        return false
    end

    return true
end

"""
    check_feasibility(sblmo::KSparseLMO, lb, ub, int_vars, n; tol=1e-8)

    If the absolute value of lb or ub is already larger than τ, or the sum of each dimensions is larger than K * τ then there is no feasible point in this region.
"""
function check_feasibility(sblmo::FrankWolfe.KSparseLMO{T}, lb, ub, int_vars, n; tol=1e-8) where {T}
    K = sblmo.K
    τ = sblmo.right_hand_side
    n_int = length(lb)

    for i in 1:n_int
        v = clamp(τ, lb[i], ub[i])
        if abs.(v) .> τ + tol
            return INFEASIBLE
        end
    end
    return OPTIMAL
end

is_decomposition_invariant_oracle_simple(::FrankWolfe.KSparseLMO{T}) where {T} = true
