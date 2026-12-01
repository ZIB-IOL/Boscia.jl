using Boscia
using JuMP
using SCIP
using StableRNGs
using Test

#Log barrier
# min_x - ∑ log(xi + ϵ) - log(N - ∑ xi + ϵ)
# s.t.  x ∈ {0,1}^n

@testset "Log barrier" begin
    n = 10
    N = Int(floor(3 / 4 * n))
    ϵ = 1e-3

    # Boscia
    function f(x)
        return -sum(log(xi + ϵ) for xi in x) - log(N - sum(x) + ϵ)
    end

    function grad!(storage, x)
        storage .= -1 ./ (x .+ ϵ) .- 1 / sum(N - sum(x) + ϵ)
        return storage
    end

    int_vars = collect(1:n)
    sblmo = Boscia.UnitSimplexSimpleBLMO(N)

    settings = Boscia.create_default_settings()
    settings.branch_and_bound[:verbose] = false
    x_ref, _, result = Boscia.solve(
        f,
        grad!,
        sblmo,
        fill(0.0, n),
        fill(floor(N / 2), n),
        int_vars,
        n;
        settings=settings,
    )

    #JuMP
    model = Model(() -> Boscia.Optimizer(SCIP.Optimizer))
    set_silent(model)

    @variable(model, x[1:n], Int)
    @constraint(model, x in Boscia.UnitSimplex(n, N))
    @objective(model, Min, -sum(log(xi + ϵ) for xi in x) - log(N - sum(x) + ϵ))

    optimize!(model)

    @test termination_status(model) == MOI.OPTIMAL
    @test sum(value.(x)) <= N + 1e-6
    @test objective_value(model) ≈ f(x_ref) rtol = 1e-2 atol = 1e-6
end
