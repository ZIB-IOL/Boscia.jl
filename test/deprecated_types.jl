using Boscia
using FrankWolfe
using LinearAlgebra
using Random
using StableRNGs
using Test

println("\nDeprecated Types Tests")

seed = rand(UInt64)
@show seed
rng = StableRNG(seed)

n = 20
@testset "Deprecated Types" begin
    @testset "Constructor deprecations" begin
        @test (@test_deprecated r"BestFirstSearch" Boscia.BFS()) isa Boscia.BestFirstSearch
        lb, ub, int_vars = zeros(n), ones(n), collect(1:n)
        cube = @test_deprecated r"CubeLMO.*BoxLMO" Boscia.CubeLMO(lb, ub, int_vars)
        @test cube isa Boscia.CubeLMO
        @test cube.lower_bounds == lb
        @test cube.upper_bounds == ub
        @test cube.int_vars == int_vars
        @test (@test_deprecated r"CubeLMO.*BoxLMO" Boscia.CubeLMO(lb, ub)) isa Boscia.BoxLMO
    end

    @testset "Binding deprecations" begin
        # Julia reports deprecated bindings on stderr, outside the logger
        # used by @test_deprecated. Use a fresh process for these lookups.
        code = """
        import Boscia
        Boscia.CubeSimpleBLMO
        Boscia.ProbabilitySimplexSimpleBLMO
        Boscia.UnitSimplexSimpleBLMO
        """
        project = dirname(Base.active_project())
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=$project --depwarn=yes -e $code`
        warnings = mktemp() do _, err
            run(pipeline(cmd; stdout=devnull, stderr=err))
            seekstart(err)
            return read(err, String)
        end
        for (old, replacement) in (
            ("CubeSimpleBLMO", "CubeLMO"),
            ("ProbabilitySimplexSimpleBLMO", "ProbabilitySimplexLMO"),
            ("UnitSimplexSimpleBLMO", "UnitSimplexLMO"),
        )
            @test occursin(Regex("$old is deprecated.*$replacement"), warnings)
        end
    end

    @testset "Function test" begin
        function quadratic_objective(target)
            f(x) = sum(abs2, x .- target) / 2
            function grad!(storage, x)
                return @. storage = x - target
            end
            return f, grad!
        end

        diffi = rand(rng, Bool, n) * 0.6 .+ 0.3
        f, grad! = quadratic_objective(diffi)

        @testset "CubeSimpleBLMO" begin
            inner_lmo = Boscia.CubeSimpleBLMO(fill(0.0, n), fill(1.0, n), collect(1:n))
            @test inner_lmo isa Boscia.CubeLMO
            lmo = Boscia.ManagedBoundedLMO(inner_lmo, fill(0.0, n), fill(1.0, n), collect(1:n), n)

            x, _, _ = Boscia.solve(f, grad!, lmo)
            @test x ≈ round.(diffi)
        end

        @testset "CubeLMO" begin
            inner_lmo = Boscia.CubeLMO(fill(0.0, n), fill(1.0, n), collect(1:n))
            lmo = Boscia.ManagedBoundedLMO(inner_lmo, fill(0.0, n), fill(1.0, n), collect(1:n), n)

            x, _, _ = Boscia.solve(f, grad!, lmo)
            @test x ≈ round.(diffi)
        end

        @testset "BFS" begin
            inner_lmo = Boscia.BoxLMO(fill(0.0, n), fill(1.0, n))
            settings = Boscia.create_default_settings()
            settings.branch_and_bound[:traverse_strategy] = Boscia.BFS()
            lmo = Boscia.ManagedBoundedLMO(inner_lmo, fill(0.0, n), fill(1.0, n), collect(1:n), n)

            x, _, _ = Boscia.solve(f, grad!, lmo, settings=settings)
            @test x ≈ round.(diffi)
        end

        x_sol = rand(rng, 1:floor(Int, n / 4), n)
        N = sum(x_sol)
        dir = vcat(fill(1, floor(Int, n / 2)), fill(-1, floor(Int, n / 2)), fill(0, mod(n, 2)))
        diffi = x_sol + 0.3 * dir
        f, grad! = quadratic_objective(diffi)

        @testset "ProbabilitySimplexSimpleBLMO" begin
            inner_lmo = Boscia.ProbabilitySimplexSimpleBLMO(N)
            @test inner_lmo isa ProbabilitySimplexLMO
            lmo =
                Boscia.ManagedBoundedLMO(inner_lmo, fill(0.0, n), fill(1.0 * N, n), collect(1:n), n)

            x, _, _ = Boscia.solve(f, grad!, lmo)
            @test x ≈ x_sol
        end

        x_sol = rand(rng, 1:floor(Int, n / 4), n)
        diffi = x_sol + 0.3 * rand(rng, [-1, 1], n)
        N = sum(x_sol) + floor(n / 2)
        f, grad! = quadratic_objective(diffi)

        @testset "UnitSimplexSimpleBLMO" begin
            inner_lmo = Boscia.UnitSimplexSimpleBLMO(N)
            @test inner_lmo isa UnitSimplexLMO
            lmo =
                Boscia.ManagedBoundedLMO(inner_lmo, fill(0.0, n), fill(1.0 * N, n), collect(1:n), n)

            x, _, _ = Boscia.solve(f, grad!, lmo)
            @test x ≈ x_sol
        end
    end
end
