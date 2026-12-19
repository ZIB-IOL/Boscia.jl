using JuMP
using Boscia
using SCIP
using Test
using StableRNGs

seed = rand(UInt64)
@show seed
rng = StableRNG(seed)

@testset "Convex Quadratic Test" begin
    n = 20
    diffi = rand(rng, Bool, n) * 0.6 .+ 0.3

    opt = Boscia.Optimizer(SCIP.Optimizer)
    model = Model(() -> opt)
    set_silent(model)

    @variable(model, x[1:n], Bin)
    @objective(model, Min, 0.5 * sum((x[i] - diffi[i])^2 for i in 1:n))

    optimize!(model)

    @test termination_status(model) == MOI.OPTIMAL
    @test value.(x) ≈ round.(diffi) atol = 1e-6
    @test objective_value(model) ≈ 0.5 * sum((round.(diffi) .- diffi) .^ 2) atol = 1e-6
end

@testset "Non-Convex Quadratic Min Test" begin
    n = 20

    opt = Boscia.Optimizer(SCIP.Optimizer)
    model = Model(() -> opt)
    set_silent(model)

    @variable(model, x[1:n], Bin)
    @objective(model, Min, - sum((x[i])^2 for i in 1:n))

    @test_throws "not convex" optimize!(model)
end

@testset "Non-Concave Quadratic Max Test" begin
    n = 20
    diffi = rand(rng, Bool, n) * 0.6 .+ 0.3

    opt = Boscia.Optimizer(SCIP.Optimizer)
    model = Model(() -> opt)
    set_silent(model)

    @variable(model, x[1:n], Bin)
    @objective(model, Max, 0.5 * sum((x[i] - diffi[i])^2 for i in 1:n))

    @test_throws "not convex" optimize!(model)
end

@testset "Quadratic function without quadratic term" begin
    n = 20

    opt = Boscia.Optimizer(SCIP.Optimizer)
    model = Model(() -> opt)
    set_silent(model)

    @variable(model, x[1:n], Bin)
    @objective(model, Min, 0.5 * sum(x[i] for i in 1:n))

    @test_logs (:warn, r"linear") match_mode = :any optimize!(model)
    @test termination_status(model) == MOI.OPTIMAL
    @test value.(x) ≈ zeros(n) atol = 1e-6
    @test objective_value(model) ≈ 0.0 atol = 1e-6
end

@testset "No objective function" begin
    n = 20

    opt = Boscia.Optimizer(SCIP.Optimizer)
    model = Model(() -> opt)
    set_silent(model)

    @variable(model, x[1:n], Bin)

    @test_throws "Unsupported objective sense" optimize!(model)
end

@testset "Indicator" begin
    n = 3

    opt = Boscia.Optimizer(SCIP.Optimizer)
    model = Model(() -> opt)
    set_silent(model)

    @variable(model, 0 <= x[1:n] <= 2, Int)
    @variable(model, z, Bin)

    @constraint(model, z == 1)
    @constraint(model, z --> {x[1] <= 0})

    @objective(model, Min, sum((x[i] - 2) ^ 2 for i in 1:n))

    optimize!(model)

    @test termination_status(model) == MOI.OPTIMAL
    @test value.(x) ≈ [0.0, 2.0, 2.0]
    @test objective_value(model) ≈ 4.0

    empty!(model)
    @variable(model, 0 <= x[1:n] <= 2, Int)
    @variable(model, z, Bin)

    @constraint(model, z == 0)
    @constraint(model, z --> {x[1] <= 0})

    @objective(model, Min, sum((x[i] - 2) ^ 2 for i in 1:n))

    optimize!(model)

    @test termination_status(model) == MOI.OPTIMAL
    @test value.(x) ≈ [2.0, 2.0, 2.0]
    @test objective_value(model) ≈ 0.0
end
