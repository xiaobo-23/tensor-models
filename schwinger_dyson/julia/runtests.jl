# runtests.jl -- checks of the Julia port.
#
#     julia runtests.jl          (about a minute after compilation)
#
# The first 20 test sets are the checks of tests.py.  The last one compares the Julia results with
# numbers produced by the Python implementation; it is the direct test that the port is faithful.

using Test
using LinearAlgebra
using SparseArrays
using Random
using Statistics

include(joinpath(@__DIR__, "SchwingerDyson.jl"))
include(joinpath(@__DIR__, "FiniteN.jl"))
using .SchwingerDyson
using .FiniteN

# ------------------------------------------------------------------ helpers
maxabs(A::SparseMatrixCSC) = isempty(nonzeros(A)) ? 0.0 : maximum(abs, nonzeros(A))
maxabs(A::AbstractArray) = maximum(abs, A)

"Linear interpolation of the samples (xs, ys) at x, clamped at the ends."
function interp1(x::Real, xs::AbstractVector, ys::AbstractVector)
    x <= xs[1] && return ys[1]
    x >= xs[end] && return ys[end]
    i = searchsortedlast(xs, x)
    t = (x - xs[i]) / (xs[i+1] - xs[i])
    return (1 - t) * ys[i] + t * ys[i+1]
end

"Hamiltonian, Majorana operators and diagonalised sectors of a model."
function prepare(model)
    H, chi, labels = hamiltonian(model)
    blocks = diagonalize(H, labels)
    return (model = model, H = H, chi = chi, labels = labels, blocks = blocks)
end

simpson(f, a, b) = SchwingerDyson.simpson(f, a, b, 20000)


# ================================================================== imaginary-time solver
function test_transform_pair()
    g = MatsubaraGrid(7.0, 512)
    f = randn(MersenneTwister(0), 512)
    @test maxabs(to_time(g, to_freq(g, f)) .- f) < 1e-12
    # the free propagator G_0(tau) = 1/2 transforms to i / (lattice frequency), exactly
    @test maxabs(to_freq(g, fill(0.5, 512)) .- im ./ g.w_lat) < 1e-12
end

# q = 2 is a random-hopping model: semicircular density of states of half-width 2J.
# With w = 2 J sin(theta) the measure rho(w) dw becomes (2/pi) cos(theta)^2 dtheta.
function test_q2_exact()
    beta, J, M = 20.0, 1.0, 2^14
    s = solve(beta; J=J, q=2, M=M)
    weight(theta) = (2 / pi) * cos(theta)^2
    for x in (0.1, 0.25, 0.5)
        tau = x * beta
        exact = simpson(-pi / 2, pi / 2) do theta
            w = 2 * J * sin(theta)
            weight(theta) * exp(-tau * w) / (1 + exp(-beta * w))
        end
        @test abs(interp1(tau, s.grid.tau, s.G_tau) - exact) < 2e-6
    end
    th = richardson(beta; J=J, q=2, M=M)
    E_exact = simpson(0.0, pi / 2) do theta
        w = 2 * J * sin(theta)
        -0.5 * weight(theta) * w * tanh(beta * w / 2)
    end
    logZ_exact = simpson(0.0, pi / 2) do theta
        w = 2 * J * sin(theta)
        weight(theta) * (beta * w / 2 + log1p(exp(-beta * w)))
    end
    @test abs(th.E - E_exact) < 1e-8
    @test abs(th.logZ - logZ_exact) < 1e-8
end

# Holds on the grid (fixed M), because the discrete equations extremise the discrete action.
function test_energy_is_minus_dlogZ_dbeta()
    beta, M, h = 12.0, 4096, 1e-4
    E = thermodynamics(solve(beta; M=M, tol=1e-13)).E
    lp = thermodynamics(solve(beta + h; M=M, tol=1e-13)).logZ
    lm = thermodynamics(solve(beta - h; M=M, tol=1e-13)).logZ
    @test abs(E + (lp - lm) / (2 * h)) < 1e-8
end

# E/N -> -beta J^2 / 64 and S/N -> (1/2) log 2 - beta^2 J^2 / 128  (second moment of H).
function test_high_temperature_limit()
    beta = 0.02
    th = thermodynamics(solve(beta; M=1024))
    @test abs(th.E / (-beta / 64) - 1) < 1e-3
    @test abs((0.5 * log(2) - th.S) / (beta^2 / 128) - 1) < 1e-2
end

function test_discretisation_error_is_second_order()
    E = [thermodynamics(solve(20.0; M=M)).E for M in (1024, 2048, 4096)]
    ratio = (E[1] - E[2]) / (E[2] - E[3])
    @test abs(ratio - 4.0) < 0.2
end

# E_0 = -0.04063 J,  S_0 = 0.2324 (exact formula),  S = S_0 + gamma T with gamma = 0.396 / J.
function test_low_temperature_constants()
    betas = [100.0, 200.0, 400.0]
    th = [richardson(b; M=Int(2^14 * b / 100)) for b in betas]
    T = 1 ./ betas
    S = [t.S for t in th]
    E = [t.E for t in th]
    c2, gamma_T, S0 = hcat(T .^ 2, T, ones(3)) \ S               # S = S0 + gamma T + c2 T^2
    E0 = (4 * E[3] - E[2]) / 3                                    # E = E0 + (gamma/2) T^2 + ...
    @test abs(S0 - zero_temperature_entropy(4)) < 1e-5
    @test abs(zero_temperature_entropy(4) - 0.232424) < 1e-6
    @test abs(gamma_T - 0.396) < 2e-3
    @test abs(E0 + 0.040630) < 2e-6
end

function test_conformal_limit()
    @test abs(conformal_b(4) - (4 * pi)^(-0.25)) < 1e-14
    dev = Float64[]
    for beta in (100.0, 400.0)
        s = solve(beta; M=2^16)
        mid = div(s.grid.M, 2) + 1
        push!(dev, 1 - s.G_tau[mid] / conformal_G(s.grid.tau[mid], beta))
    end
    @test 0 < dev[2] < dev[1] < 0.05                              # approaches G_c from below, slowly
    @test 3.0 < dev[1] / dev[2] < 5.0                             # leading correction ~ 1 / (beta J)
end

function test_ladder_kernel()
    @test abs(kernel_eigenvalue(2.0) - 1.0) < 1e-12               # h = 2: reparametrisations
    @test abs(kernel_eigenvalue(0.5) + 0.75 * pi) < 1e-12         # edge of the continuum
    @test maxabs(operator_dimensions(4, 5) .- [2.0, 3.7735, 5.6795, 7.6320, 9.6040]) < 2e-4
end

# x = 1, no safeguard: change of G in the last of `steps` iterations
function undamped_change(beta; steps=400, M=1024)
    g = MatsubaraGrid(beta, M)
    G_tau = fill(0.5, M)
    change = Inf
    for _ in 1:steps
        G_w = im .* imag.(1.0 ./ (-im .* g.w_lat .- to_freq(g, G_tau .^ 3)))
        G_next = real.(to_time(g, G_w))
        change = maxabs(G_next .- G_tau)
        G_tau = G_next
    end
    return change
end

# Linearised map: all eigenvalues negative, lowest one in (-3 pi / 4, 0); x = 1 fails below T ~ J/10.
function test_stability_of_the_iteration()
    low = Float64[]
    for beta in (5.0, 20.0, 100.0)
        ev = iteration_kernel(solve(beta; M=1024); parity=1)
        @test ev[end] < 1e-9
        @test ev[1] > -0.75 * pi
        push!(low, ev[1])
    end
    @test low[1] > -1.0 > low[2] > low[3]
    @test undamped_change(5.0) < 1e-12
    @test undamped_change(20.0) > 1e-3
    history = Float64[]
    solve(2000.0; M=2^17, history=history)                        # x = 1/2: monotonic, no halving needed
    @test all(diff(history) .<= 0)
    @test length(history) < 100
end

function test_gurau_witten_colours_converge_to_syk()
    for beta in (5.0, 100.0)
        ref = solve(beta; M=2048)
        grid, G, iterations, residual = solve_colored(beta; M=2048)   # four different starting functions
        @test maxabs(G .- ref.G_tau) < 1e-10
    end
end

# Four-colour iteration without the projection, started next to the colour-symmetric solution with
# a tau-odd, colour-asymmetric perturbation.  Returns (last residual, odd part per step, predicted factor).
function unconstrained_colours(beta; M=2048, x=0.25, steps=2000)
    g = MatsubaraGrid(beta, M)
    ref = solve(beta; M=M)
    signs = [1.0, -1.0, -1.0, 1.0]
    G = ref.G_tau .+ 1e-6 .* cos.(pi .* g.tau ./ beta) .* signs'      # M x 4
    G_w = to_freq(g, G)
    odd = Float64[]
    residual = Inf
    for _ in 1:steps
        Sig = ones(M, 4)
        for c in 1:4, cp in 1:4
            if cp != c
                Sig[:, c] .*= G[:, cp]
            end
        end
        G_next = 1.0 ./ (-im .* g.w_lat .- to_freq(g, Sig))           # no projection
        residual = norm(G_next .- G_w) / norm(G_w)
        G_w = (1 - x) .* G_w .+ x .* G_next
        G = real.(to_time(g, G_w))
        push!(odd, maxabs(0.5 .* (G .- G[end:-1:1, :])))
    end
    k_odd = iteration_kernel(ref; parity=-1)[1]
    return residual, odd, 1 + x * (abs(k_odd) / 3 - 1)
end

# If G_c(tau) = G_c(beta - tau) is not imposed, the colour-symmetric solution of the four-colour
# equations is an unstable fixed point for beta J >~ 21, and the iteration ends at another solution.
function test_unconstrained_colour_equations()
    residual, odd, factor = unconstrained_colours(10.0)            # stable: the perturbation dies out
    @test factor < 1
    @test abs((odd[41] / odd[21])^0.05 - factor) < 1e-3
    @test odd[end] < 1e-12
    residual, odd, factor = unconstrained_colours(30.0)            # unstable: a different fixed point is reached
    @test factor > 1
    @test abs((odd[41] / odd[21])^0.05 - factor) < 1e-3
    @test residual < 1e-12
    @test odd[end] > 0.1
    # the library routine with the safeguard on stalls
    @test_throws ErrorException solve_colored(100.0; M=2048, majorana=false, max_iter=2000)
end


# ================================================================== real-frequency solver
function test_real_frequency_solution()
    beta = 20.0
    r = solve_real(beta)
    dw = r.w[2] - r.w[1]
    @test abs(sum(r.rho) * dw - 1.0) < 1e-5                        # sum rule
    @test maxabs(r.rho[2:end] .- r.rho[end:-1:2]) < 1e-8          # rho(w) = rho(-w)
    m = solve(beta; M=2^14)
    taus = beta .* [0.05, 0.25, 0.5]
    G_cont = G_tau_from_rho(r.w, r.rho, beta, taus)
    G_mats = [interp1(t, m.grid.tau, m.G_tau) for t in taus]
    @test maxabs(G_cont .- G_mats) < 1e-5                          # same G(tau) as Matsubara
end

# rho(w) sqrt(J T) -> conformal scaling function of w/T; rho_c(0) sqrt(J T) = 0.5002.
function test_spectral_function_scaling()
    @test abs(rho_conformal(0.0, 1.0) - 0.5002) < 1e-4
    r = solve_real(200.0)
    for x in (0.0, 1.0, 5.0)
        value = interp1(x / 200.0, r.w, r.rho)
        @test abs(value / rho_conformal(x / 200.0, 200.0) - 1) < 0.02
    end
end


# ================================================================== finite-N diagonalisation
function test_block_diagonalisation()
    for model in (kt_model(2), syk_model(12; seed=3))
        p = prepare(model)
        E_blocks = sort(reduce(vcat, [b.E for b in p.blocks]))
        E_full = eigvals(Hermitian(Matrix(p.H)))
        @test maxabs(E_blocks .- E_full) < 1e-12
    end
end

function test_majorana_algebra()
    for (n, slot) in ((8, collect(0:7)), (27, kt_model(3).slot))
        gam, nq = majorana_operators(n, slot)
        for (a, b) in ((1, 1), (1, 2), (n, n), (n, 3), (4, n - 1))
            anti = gam[a] * gam[b] + gam[b] * gam[a]
            target = (a == b ? 2.0 : 0.0) * sparse(I, 2^nq, 2^nq)
            @test maxabs(anti - target) < 1e-12
        end
    end
end

commutator_norm(H, Q) = maxabs(H * Q - Q * H)

# [H, Q] = 0 for the generators Q = i sum chi chi of the O(N) rotations acting on one index.
function test_kt_symmetries(kt2, kt3)
    for (N, p) in ((2, kt2), (3, kt3))
        H, chi = p.H, p.chi
        dim = size(H, 1)
        kt_label(a, b, c) = (a - 1) * N^2 + (b - 1) * N + c
        Qa = spzeros(ComplexF64, dim, dim)
        Qb = spzeros(ComplexF64, dim, dim)
        Qc = spzeros(ComplexF64, dim, dim)
        for u in 1:N, v in 1:N
            Qa += 2im * chi[kt_label(1, u, v)] * chi[kt_label(2, u, v)]
            Qb += 2im * chi[kt_label(u, 1, v)] * chi[kt_label(u, 2, v)]
            Qc += 2im * chi[kt_label(u, v, 1)] * chi[kt_label(u, v, 2)]
        end
        @test commutator_norm(H, Qa) < 1e-12
        @test commutator_norm(H, Qb) < 1e-12
        @test commutator_norm(H, Qc) < 1e-12
        if N == 3
            Q13 = spzeros(ComplexF64, dim, dim)
            for u in 1:N, v in 1:N
                Q13 += 2im * chi[kt_label(1, u, v)] * chi[kt_label(3, u, v)]
            end
            @test commutator_norm(H, Q13) < 1e-12
        end
        @test maxabs(H - H') < 1e-14
        @test abs(sum(diag(H))) < 1e-10
    end
end

# Gurau-Witten, n = 2: one O(2) for each pair of colours.  Each entry of `shared` is a pair of
# colours followed by the position (1, 2 or 3) of their common index in the two index triples.
function test_gw_symmetries(gw2)
    H, chi = gw2.H, gw2.chi
    dim = size(H, 1)
    gw_label(col, i, j, k) = col * 8 + (i - 1) * 4 + (j - 1) * 2 + k
    shared = (((0, 1), (1, 1)), ((0, 2), (2, 1)), ((0, 3), (3, 1)),
              ((1, 2), (2, 2)), ((1, 3), (3, 2)), ((2, 3), (3, 3)))
    for ((c1, c2), (p1, p2)) in shared
        Q = spzeros(ComplexF64, dim, dim)
        for (col, pos) in ((c1, p1), (c2, p2)), u in 1:2, v in 1:2
            t1 = insert!([u, v], pos, 1)
            t2 = insert!([u, v], pos, 2)
            Q += 2im * chi[gw_label(col, t1[1], t1[2], t1[3])] * chi[gw_label(col, t2[1], t2[2], t2[3])]
        end
        @test commutator_norm(H, Q) < 1e-12
    end
end

second_moment(H) = sum(abs2, H) / size(H, 1)

# Tr H^2 / (dim N_M) = (J^2/64) * f:  f = 1 - 3/N^2 + 2/N^3 (KT),  1 (GW),  (N-1)(N-2)(N-3)/N^3 (SYK, mean).
function test_second_moments(kt2, kt3, gw2)
    for (N, p) in ((2, kt2), (3, kt3))
        @test abs(second_moment(p.H) / N^3 * 64 - (1 - 3 / N^2 + 2 / N^3)) < 1e-12
    end
    @test abs(second_moment(gw2.H) / 32 * 64 - 1) < 1e-12
    N = 12
    moments = [second_moment(hamiltonian(syk_model(N; seed=seed))[1]) / N * 64 for seed in 1:200]
    f = (N - 1) * (N - 2) * (N - 3) / N^3
    @test abs(mean(moments) - f) < 4 * std(moments) / sqrt(length(moments))
end

# G(0) = 1/2, G(tau) = G(beta - tau), all Majoranas equivalent, and q E / N = dG/dtau at tau = 0+.
function test_two_point_function_identities(kt3, gw2)
    beta, dx = 4.0, 1e-6
    x = [0.0, dx, 0.3, 0.5, 0.7, 1.0]
    for p in (kt3, gw2)
        nm = p.model.n_majorana
        G = [vec(two_point(p.blocks, p.chi[m], [beta], x)) for m in (1, div(nm, 2) + 1, nm)]
        for g in G
            @test abs(g[1] - 0.5) < 1e-12
            @test abs(g[3] - g[5]) < 1e-12
            @test maxabs(g .- G[1]) < 1e-12                       # includes the Majorana represented by Z..Z (KT, N = 3)
        end
        E = ed_thermodynamics(p.blocks, nm, [1 / beta]).E[1]
        slope = (G[1][2] - G[1][1]) / (dx * beta)
        @test abs(slope - 4 * E) < 1e-5
    end
end

# Exact values: KT, N = 2: E_0 = -2 g;  GW, n = 2: E_0 = -sqrt(7) J  (g = J / 2^(3/2)).
function test_exact_ground_states(kt2, gw2)
    @test abs(ground_energy(kt2.blocks) + 2 / 2^1.5) < 1e-12
    @test abs(ground_energy(gw2.blocks) + sqrt(7.0)) < 1e-10
end

# At beta J = 1 the three finite systems agree with the SD solution to within a few per cent.
function test_finite_n_approaches_large_n(kt3, gw2)
    beta = 1.0
    ref = solve(beta; M=4096)
    G_sd = interp1(0.5 * beta, ref.grid.tau, ref.G_tau)
    for p in (kt3, gw2)
        value = two_point(p.blocks, p.chi[1], [beta], [0.5])[1, 1]
        @test abs(value / G_sd - 1) < 0.02
    end
    samples = Float64[]
    for seed in 1:20
        p = prepare(syk_model(16; seed=seed))
        push!(samples, mean(two_point(p.blocks, p.chi[m], [beta], [0.5])[1, 1] for m in (1, 6, 11, 16)))
    end
    @test abs(mean(samples) / G_sd - 1) < 0.02
end


# ================================================================== comparison with the Python results
function test_against_python_solver()
    s = solve(10.0; M=4096)
    th = thermodynamics(s)
    @test isapprox(th.E, -0.03902275249215368; atol=1e-10)
    @test isapprox(th.S, 0.26637243439382086; atol=1e-10)
    @test isapprox(th.logZ, 0.6565999593153576; atol=1e-10)
    @test isapprox(s.G_tau[1], 0.4998094592163467; atol=1e-10)
    @test isapprox(s.G_tau[2049], 0.27918819196615846; atol=1e-10)
    @test isapprox(imag(s.G_w[2049]), 1.9633201397055717; atol=1e-9)
    @test isapprox(imag(s.Sigma_w[2049]), 0.19518202590312533; atol=1e-9)
    th6 = thermodynamics(solve(50.0; q=6, M=4096))
    @test isapprox(th6.E, -0.011296039594225493; atol=1e-10)
    @test isapprox(th6.S, 0.2976470162589735; atol=1e-10)
    r = richardson(20.0; M=2048)
    @test isapprox(r.E, -0.04018422225400673; atol=1e-10)
    @test isapprox(r.S, 0.2507450170891645; atol=1e-10)
    @test isapprox(r.logZ, 1.0544294621692991; atol=1e-10)
    @test isapprox(conformal_b(4), 0.5311259660135984; atol=1e-13)
    @test isapprox(conformal_b(6, 2.0), 0.4983311581945832; atol=1e-13)
    @test isapprox(conformal_G(3.0, 20.0), 0.31241659164336943; atol=1e-13)
    @test isapprox(zero_temperature_entropy(4), 0.23242384958540255; atol=1e-11)
    @test isapprox(zero_temperature_entropy(6), 0.2907906971845018; atol=1e-11)
    @test abs(zero_temperature_entropy(2)) < 1e-9
    @test isapprox(kernel_eigenvalue(3.0), -0.6; atol=1e-12)
    @test isapprox(kernel_eigenvalue(1.3, 6), -38.79958735364956; rtol=1e-10)
    @test maxabs(operator_dimensions(4, 5) .- [2.0, 3.773535618637347, 5.679458989211242, 7.631970759040291, 9.603957707457187]) < 1e-9
    @test maxabs(operator_dimensions(6, 3) .- [2.0, 3.577631725843135, 5.454270200387199]) < 1e-9
    s20 = solve(20.0; M=1024)
    even = iteration_kernel(s20; parity=1)
    odd = iteration_kernel(s20; parity=-1)
    @test isapprox(even[1], -1.3725168981942861; atol=1e-8)
    @test isapprox(even[end], -1.1994713338265351e-05; atol=1e-9)
    @test isapprox(odd[1], -2.910935138177253; atol=1e-8)
    grid, G, iterations, residual = solve_colored(20.0; M=1024)
    @test maxabs(G .- s20.G_tau) < 1e-11
end

function test_against_python_real_axis()
    r = solve_real(20.0)
    @test length(r.w) == 16384
    @test r.w[8293] == 0.1953125
    @test isapprox(r.rho[8193], 2.298198945712874; atol=1e-7)                   # rho(0)
    @test isapprox(r.rho[8293], 0.6430132861585379; atol=1e-7)
    @test isapprox(real(r.Sigma_R[8293]), -0.048366066974272426; atol=1e-7)
    @test isapprox(imag(r.Sigma_R[8293]), -0.20410855034383704; atol=1e-7)
    @test isapprox(sum(r.rho) * (r.w[2] - r.w[1]), 0.9999976040639933; atol=1e-8)
    @test maxabs(G_tau_from_rho(r.w, r.rho, 20.0, [1.0, 5.0, 10.0]) .-
                 [0.384732546752132, 0.236903481646386, 0.204448520719298]) < 1e-8
    @test isapprox(rho_conformal(0.3, 20.0), 0.5601130984806931; atol=1e-12)
    @test isapprox(rho_conformal(0.0, 1.0), 0.5002014436861651; atol=1e-12)
end

# One row per model: terms, sectors, largest sector, E0, degeneracy, gap, G(tau) and thermodynamics.
function check_model(p, ref)
    nm = p.model.n_majorana
    @test length(p.model.terms) == ref.terms
    @test p.model.slot == ref.slot
    @test [(kind, sort(qubits)) for (kind, qubits) in p.model.sectors] == ref.sectors
    @test length(p.blocks) == ref.n_sectors
    @test maximum(length(b.idx) for b in p.blocks) == ref.largest
    E_all = sort(reduce(vcat, [b.E for b in p.blocks]))
    degeneracy = count(E -> E - E_all[1] < 1e-9, E_all)
    @test isapprox(E_all[1], ref.E0; atol=1e-10)
    @test degeneracy == ref.degeneracy
    @test isapprox(E_all[degeneracy+1] - E_all[1], ref.gap; atol=1e-10)
    G = two_point(p.blocks, p.chi[1], [10.0, 2.0], [0.0, 0.25, 0.5])
    @test maxabs(G[1, :] .- ref.G10) < 1e-10
    @test maxabs(G[2, :] .- ref.G2) < 1e-10
    th = ed_thermodynamics(p.blocks, nm, [0.1, 1.0])
    @test maxabs(th.E .- ref.E) < 1e-10
    @test maxabs(th.S .- ref.S) < 1e-10
end

function test_against_python_finite_n(kt2, kt3, gw2)
    g = 1 / 2^1.5
    @test kt2.model.terms == [(1, 2, 3, 4), (1, 2, 5, 6), (1, 3, 5, 7), (1, 4, 6, 7),
                              (2, 3, 5, 8), (2, 4, 6, 8), (3, 4, 7, 8), (5, 6, 7, 8)]
    @test maxabs(kt2.model.coeffs ./ g .- [1, -1, 1, 1, 1, 1, -1, 1]) < 1e-14
    @test all(c -> abs(abs(c) - 1 / 3^1.5) < 1e-14, kt3.model.coeffs)
    @test all(c -> abs(c - g) < 1e-14, gw2.model.coeffs)
    check_model(kt2, (terms = 8, slot = [0, 2, 4, 6, 1, 3, 5, 7],
        sectors = [(:number, [0, 1, 2, 3])],
        n_sectors = 5, largest = 6, E0 = -0.7071067811865475, degeneracy = 1, gap = 0.7071067811865475,
        G10 = [0.5, 0.091921952954777, 0.033861245806235], G2 = [0.5, 0.472882561627011, 0.464208610586525],
        E = [-0.087349585404502, -0.008212499046328], S = [0.011865264371914, 0.342367928008247]))
    check_model(kt3, (terms = 135,
        slot = [0, 2, 4, 6, 8, 10, 12, 14, 16, 1, 3, 5, 7, 9, 11, 13, 15, 17, 18, 20, 22, 19, 21, 23, 24, 25, 26],
        sectors = [(:number, [0, 1, 2, 3, 4, 5, 6, 7, 8]), (:parity, [0, 1, 2, 3, 4, 5, 9, 10, 11]),
                   (:parity, [0, 1, 3, 4, 6, 7, 9, 10, 12])],
        n_sectors = 40, largest = 504, E0 = -1.5403522925568647, degeneracy = 8, gap = 0.1361106496789226,
        G10 = [0.5, 0.268589680731916, 0.230114898179406], G2 = [0.5, 0.467014076063827, 0.456658339610943],
        E = [-0.05122045358152, -0.011612063029591], S = [0.208021583419503, 0.34076004289335]))
    check_model(gw2, (terms = 64,
        slot = [0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31],
        sectors = [(:number, [0, 1, 2, 3, 4, 5, 6, 7]), (:number, [8, 9, 10, 11, 12, 13, 14, 15]),
                   (:parity, [2, 3, 10, 11]), (:parity, [1, 3, 14, 15]), (:parity, [6, 7, 9, 11]), (:parity, [5, 7, 13, 15])],
        n_sectors = 1160, largest = 332, E0 = -2.64575131106459, degeneracy = 1, gap = 0.1962615682814115,
        G10 = [0.5, 0.125390223990586, 0.063902158662429], G2 = [0.5, 0.458672800754781, 0.445706005845557],
        E = [-0.077169175946937, -0.015303513792277], S = [0.072477696744965, 0.339001835944966]))
end


# ================================================================== run
# The solver checks come first; the finite-N systems are diagonalised only after them, so a problem
# in one part does not hide the results of the other.
@testset "Schwinger-Dyson equations, Julia port" begin
    @testset "transform pair is exact" begin test_transform_pair() end
    @testset "q = 2 against the exact solution" begin test_q2_exact() end
    @testset "E = -d log Z / d beta" begin test_energy_is_minus_dlogZ_dbeta() end
    @testset "high-temperature limit" begin test_high_temperature_limit() end
    @testset "second-order discretisation" begin test_discretisation_error_is_second_order() end
    @testset "low-temperature constants" begin test_low_temperature_constants() end
    @testset "conformal limit" begin test_conformal_limit() end
    @testset "ladder kernel" begin test_ladder_kernel() end
    @testset "stability of the iteration" begin test_stability_of_the_iteration() end
    @testset "Gurau-Witten colours converge to SYK" begin test_gurau_witten_colours_converge_to_syk() end
    @testset "unconstrained colour equations" begin test_unconstrained_colour_equations() end
    @testset "real-frequency solution" begin test_real_frequency_solution() end
    @testset "spectral function scaling" begin test_spectral_function_scaling() end
    @testset "same numbers as Python: solver" begin test_against_python_solver() end
    @testset "same numbers as Python: real axis" begin test_against_python_real_axis() end

    @testset "block diagonalisation" begin test_block_diagonalisation() end
    @testset "Majorana algebra" begin test_majorana_algebra() end
    println("Diagonalising KT N=2, KT N=3 and GW n=2 ...")
    kt2 = prepare(kt_model(2))
    kt3 = prepare(kt_model(3))
    gw2 = prepare(gw_model(2))
    @testset "Klebanov-Tarnopolsky symmetries" begin test_kt_symmetries(kt2, kt3) end
    @testset "Gurau-Witten symmetries" begin test_gw_symmetries(gw2) end
    @testset "second moments" begin test_second_moments(kt2, kt3, gw2) end
    @testset "two-point function identities" begin test_two_point_function_identities(kt3, gw2) end
    @testset "exact ground states" begin test_exact_ground_states(kt2, gw2) end
    @testset "finite N approaches large N" begin test_finite_n_approaches_large_n(kt3, gw2) end
    @testset "same numbers as Python: finite N" begin test_against_python_finite_n(kt2, kt3, gw2) end
end
