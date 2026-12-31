using Test, ModelOrderReduction
using LinearAlgebra: svdvals
using OrdinaryDiffEq
using Random: randn, seed!

function lorenz_prob()
    function lorenz!(du, u, p, t)
        du[1] = p[1] * (u[2] - u[1])
        du[2] = u[1] * (p[2] - u[3]) - u[2]
        return du[3] = u[1] * u[2] - p[3] * u[3]
    end

    u0 = [1, 0, 0]
    p = [10, 28, 8 / 3]
    tspan = (0, 100)
    prob = ODEProblem(lorenz!, u0, tspan, p)
    sol = solve(prob, Tsit5())
    return sol
end

@testset "POD-Utils" begin
    solution = lorenz_prob()
    VoV = solution.u
    M = ModelOrderReduction.matricize(VoV)
    @test size(M, 1) == length(VoV[1]) # Parameters
    @test size(M, 2) == length(VoV) # Time
end

@testset "POD - Attractor Test" begin
    sol = lorenz_prob()
    solution = Array(sol)

    order = 2
    solver = SVD()
    matrix_reducer = POD(solution, order)
    snapshot_reducer = POD(sol.u, order)
    reduce!(matrix_reducer, solver)
    reduce!(snapshot_reducer, solver)

    @test all(matrix_reducer.rbasis .≈ snapshot_reducer.rbasis)
    @test matrix_reducer.renergy ≈ snapshot_reducer.renergy

    @test size(matrix_reducer.rbasis, 2) == matrix_reducer.nmodes
    @test size(matrix_reducer.rbasis, 1) == size(solution, 1)
    @test matrix_reducer.renergy > 0.9

    reducer = POD(solution, min_nmodes = 1, max_nmodes = 2, min_renergy = 0.1)
    reduce!(reducer, solver)
    @test reducer.renergy > 0.1
    @test reducer.nmodes == 1

    order = 2
    solver = TSVD()
    reducer = POD(solution, order)
    reduce!(reducer, solver)

    @test size(reducer.rbasis, 2) == reducer.nmodes
    @test size(reducer.rbasis, 1) == size(solution, 1)
    @test reducer.renergy > 0.7

    order = 2
    # Sample the full three-dimensional Lorenz state before truncating to two modes.
    solver = RSVD(1)
    reducer = POD(solution, order)
    reduce!(reducer, solver)

    @test size(reducer.rbasis, 2) == reducer.nmodes
    @test size(reducer.rbasis, 1) == size(solution, 1)
    @test reducer.renergy > 0.7
end

@testset "POD - RSVD" begin
    seed!(1)
    A = randn(40, 3) * randn(3, 25)
    pod = POD(A, 3)
    reduce!(pod, RSVD(2))

    @test pod.spectrum ≈ svdvals(A)[1:3] rtol = 1.0e-10
    @test pod.rbasis * (pod.rbasis' * A) ≈ A rtol = 1.0e-10
    @test_throws ArgumentError reduce!(POD(A[1:3, :], 3), RSVD(1))

    for T in (Float32, Float64), (m, k, n, p) in ((20, 10, 3, 2), (80, 40, 10, 20))
        A = randn(T, m, n) * randn(T, n, k)
        U, s, _ = @inferred ModelOrderReduction._rsvd(A, n, p)
        @test U isa Matrix{Float64}
        @test size(U) == (m, n)
        @test s ≈ svdvals(A)[1:n] rtol = 50eps(T)
        @test U * (U' * A) ≈ A rtol = 50eps(T)
    end
end
