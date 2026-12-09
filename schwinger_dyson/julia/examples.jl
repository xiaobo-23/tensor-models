# examples.jl -- a quick tour of the Julia port.
#
#     julia examples.jl
#
# It prints the same numbers as running syk_sd.py, syk_sd_real.py and finite_n.py.

using Printf

include(joinpath(@__DIR__, "SchwingerDyson.jl"))
include(joinpath(@__DIR__, "FiniteN.jl"))
using .SchwingerDyson
using .FiniteN

# ------------------------------------------------------------------ 1. the Schwinger-Dyson solution
# The same call serves SYK and Klebanov-Tarnopolsky: the model enters only through J
# (SYK: the coupling scale J itself; KT with tensor size N and coupling g: J = g * N^1.5).
println("Imaginary-time solution, q = 4, J = 1")
for bJ in (1.0, 10.0, 100.0)
    s = solve(bJ; J=1.0, M=2^14)
    th = thermodynamics(s)
    @printf("  beta J = %5.0f: %3d iterations, residual %.1e, E/N = %+.6f J, S/N = %.6f, F/N = %+.6f J\n",
            bJ, s.iterations, s.residual, th.E, th.S, th.F)
end
@printf("  conformal b = %.6f, S_0 = %.6f, dimensions h = %s\n",
        conformal_b(), zero_temperature_entropy(), string(round.(operator_dimensions(); digits=4)))

# ------------------------------------------------------------------ 2. the same equations on the real axis
println("Real-frequency solution")
for bJ in (5.0, 20.0, 50.0)
    r = solve_real(bJ)
    m = solve(bJ; M=2^14)
    taus = m.grid.tau[1:256:end]
    dev = maximum(abs.(G_tau_from_rho(r.w, r.rho, bJ, taus) .- m.G_tau[1:256:end]))
    mid = div(length(r.w), 2) + 1
    @printf("  beta J = %3.0f: %3d iterations, grid %d, sum rule %.6f, rho(0) sqrt(J T) = %.4f (conformal %.4f), max |G(tau) - Matsubara| = %.1e\n",
            bJ, r.iterations, length(r.w), sum(r.rho) * (r.w[2] - r.w[1]), r.rho[mid] / sqrt(bJ),
            rho_conformal(0.0, bJ) / sqrt(bJ), dev)
end

# ------------------------------------------------------------------ 3. the Klebanov-Tarnopolsky Hamiltonian, term by term
kt2_terms, kt2_coeffs = kt_terms(2)
println("Klebanov-Tarnopolsky, N = 2: ", length(kt2_terms), " terms")
for (t, c) in zip(kt2_terms, kt2_coeffs)
    @printf("  %+.0f g  psi_%d psi_%d psi_%d psi_%d\n", c, t[1], t[2], t[3], t[4])
end
println("  number of terms for N = 2, 3, 4, 5: ", [length(kt_terms(N)[1]) for N in 2:5],
        "  (formula: ", [div(N^3 * (N - 1)^2 * (N + 2), 4) for N in 2:5], ")")

# ------------------------------------------------------------------ 4. exact diagonalisation at finite size
println("Exact diagonalisation")
for model in (kt_model(2), syk_model(16), kt_model(3), gw_model(2))
    t0 = time()
    H, chi, labels = hamiltonian(model)
    blocks = diagonalize(H, labels)
    nm = model.n_majorana
    G = two_point(blocks, chi[1], [10.0], [0.0, 0.25, 0.5])
    @printf("  %-9s: %2d Majoranas, dim %5d, %4d sectors (largest %3d), E0/N = %+.5f J, G at beta J = 10, tau/beta = 0, 1/4, 1/2: %.5f %.5f %.5f  [%.1f s]\n",
            model.name, nm, size(H, 1), length(blocks), maximum(length(b.idx) for b in blocks),
            ground_energy(blocks) / nm, G[1, 1], G[1, 2], G[1, 3], time() - t0)
end
