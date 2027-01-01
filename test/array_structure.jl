using Test, ModelOrderReduction, ModelingToolkit
import SymbolicIndexingInterface as SII
using SciMLBase: DAEProblem

@independent_variables t
@variables u(t)[1:4]
D = Differential(t)
snapshot = [sin(0.3 * i * j) + cos(0.2 * i * (j + 1)) for i in 1:4, j in 1:8]

@testset "array ROM regressions" begin
    @testset "structure" begin
        @mtkcompile sys = System([D(u) ~ -u - u .^ 3], t)
        rom = deim(sys, snapshot, 2)
        @test length(equations(rom)) == 1
        @test length(observed(rom)) == 1
    end
    @testset "parameter defaults" begin
        @parameters α = 2.0
        @mtkcompile sys = System([D(u) ~ -u - α * u .^ 3], t)
        rom = deim(sys, snapshot, 2)
        default_value = initial_conditions(rom)[Symbolics.unwrap(α)]
        @test SymbolicUtils.unwrap_const(Symbolics.unwrap(default_value)) == 2.0
    end
    @testset "grid-independent graph with uniform forcing" begin
        tree_size(expression) = (
            value = Symbolics.unwrap(expression);
            SymbolicUtils.iscall(value) ?
                1 + sum(tree_size, SymbolicUtils.arguments(value); init = 0) : 1
        )
        function graph_size(n)
            @variables q(t)[1:n]
            @parameters α = 2.0
            @mtkcompile sys = System([D(q) ~ -q - α * q .^ 3 .+ sin(t)], t)
            local_snapshot = [sin(0.3 * i * j) + cos(0.2 * i * (j + 1)) for i in 1:n, j in 1:8]
            rom = deim(sys, local_snapshot, 2; snapshot_times = collect(0.0:0.1:0.7))
            equation = only(equations(rom))
            return tree_size(equation.lhs) + tree_size(equation.rhs)
        end
        @test graph_size(4) == graph_size(12)
    end
    @testset "deterministic generated names" begin
        @mtkcompile sys = System([D(u) ~ -u - u .^ 3], t)
        first_rom = deim(sys, snapshot, 2)
        second_rom = deim(sys, snapshot, 2)
        state_name(rom) = SII.getname(first(unknowns(rom)))
        @test occursin(ModelOrderReduction.GENERATED_SUFFIX, String(state_name(first_rom)))
        @test state_name(first_rom) == state_name(second_rom)
        # Equal equations and parameters mean equal generated code, so a second reduction
        # reuses the first one's compiled functions instead of recompiling.
        @test isequal(only(equations(first_rom)), only(equations(second_rom)))
        @test isequal(only(observed(first_rom)), only(observed(second_rom)))
        @test isequal(parameters(first_rom), parameters(second_rom))
    end
    @testset "generated names avoid source names" begin
        taken = Set([Symbol(:ŷ, ModelOrderReduction.GENERATED_SUFFIX)])
        @test ModelOrderReduction._generated_name(:ŷ, taken) ==
            Symbol(:ŷ, ModelOrderReduction.GENERATED_SUFFIX, 2)

        @parameters ŷˍmor = 2.0
        @mtkcompile sys = System([D(u) ~ -u - ŷˍmor * u .^ 3], t)
        rom = deim(sys, snapshot, 2)
        @test SII.getname(first(unknowns(rom))) ==
            Symbol(:ŷ, ModelOrderReduction.GENERATED_SUFFIX, 2)
        @test any(isequal(Symbolics.unwrap(ŷˍmor)), parameters(rom))
    end
    @testset "scalar input" begin
        @variables z₁(t) z₂(t)
        @mtkcompile sys = System([D(z₁) ~ z₁ - z₁^3, D(z₂) ~ -z₂ - z₂^3], t)
        # Rank-1 state or nonlinear snapshots make TSVD's random Lanczos start fail
        # or stall, so both must have rank 2 for a one-mode reduction.
        rom = deim(sys, [1.0 0.8 0.5; 0.5 0.4 0.6], 1)
        @test length(unknowns(rom)) == 1
        @test isempty(guesses(rom))
        @test isempty(initialization_equations(rom))
    end
    @testset "initial state and reconstruction lift" begin
        @variables x(t) y(t) z(t)
        dynamics = [D(x) ~ -x - x^3, D(z) ~ -z]
        @named explicit = System(dynamics, t, [x, z], [])
        @named constrained = System([dynamics; 0 ~ y - 2x], t, [x, z, y], [])
        explicit_snapshot = Float32[1 0 -1 0; 0 0.5 0 -0.5]
        constrained_snapshot = Float32[1 0 -1 0; 0 0.5 0 -0.5; 2 0 -2 0]
        @test ModelOrderReduction.FullOrderModel(explicit).rows == [1, 2]
        @test sort(ModelOrderReduction.FullOrderModel(constrained).rows) == [1, 2]
        cases = ((explicit, explicit_snapshot, (x, z)), (constrained, constrained_snapshot, (x, z, y)))
        for (sys, data, states) in cases
            rom = pod(sys, data, 1)
            prob = DAEProblem(rom, nothing, (0.0, 1.0); build_initializeprob = false)
            @test prob.u0 isa Vector{Float64}
            @test abs(only(prob.u0)) ≈ 1.0
            for (row, state) in enumerate(states)
                reconstruct = SII.observed(rom, state)
                @test reconstruct(prob.u0, prob.p, first(prob.tspan)) ≈ data[row, 1] atol = 1.0e-12
            end
        end
    end
    @testset "POD array Galerkin structure" begin
        @variables z(t)[1:4]
        z_scalars = Symbolics.unwrap.(Symbolics.scalarize(z))
        @named sys = System([D(z) ~ -z - z .^ 3], t, z_scalars, [])
        rom = pod(complete(sys), snapshot, 2)
        @test length(equations(rom)) == 1
        @test length(observed(rom)) == 1
        tree_size(expression) = (
            value = Symbolics.unwrap(expression);
            SymbolicUtils.iscall(value) ?
                1 + sum(tree_size, SymbolicUtils.arguments(value); init = 0) : 1
        )
        function pod_graph_size(n)
            @variables q(t)[1:n]
            qs = Symbolics.unwrap.(Symbolics.scalarize(q))
            @named local_sys = System([D(q) ~ -q - q .^ 3], t, qs, [])
            local_snapshot = [sin(0.3 * i * j) + cos(0.2 * i * (j + 1)) for i in 1:n, j in 1:8]
            local_rom = pod(complete(local_sys), local_snapshot, 2)
            local_equation = only(equations(local_rom))
            return tree_size(local_equation.lhs) + tree_size(local_equation.rhs)
        end
        @test pod_graph_size(4) == pod_graph_size(12)
        @test occursin(
            ModelOrderReduction.GENERATED_SUFFIX,
            String(SII.getname(first(unknowns(rom)))),
        )
    end
end
