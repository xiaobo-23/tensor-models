# runtests.jl -- tests of the Julia SYK exact diagonalisation.
#
#     julia runtests.jl          (a minute or two after compilation; needs no data and no extra packages)
#
# Three kinds of checks:
#   * identities that must hold exactly (Clifford algebra, N mod 8 degeneracies, G(0) = 1/2, ...),
#   * the tests of code/test_syk.py that concern exact diagonalisation,
#   * "same numbers as Python": eigenvalues stored in code/data/spectra.npz and numbers derived from
#     them, hard-coded below.  They test the whole chain: random couplings (numpy's stream), Hamiltonian,
#     diagonalisation, thermodynamics, Green function.

using Test
using LinearAlgebra
using SparseArrays
using Statistics

include(joinpath(@__DIR__, "syklib.jl"))
using .TMCore
using .SYKLib
include(joinpath(@__DIR__, "01_majorana_basics.jl"))
include(joinpath(@__DIR__, "02_ed_spectra.jl"))
include(joinpath(@__DIR__, "06_level_statistics.jl"))
include(joinpath(@__DIR__, "make_green.jl"))               # also loads make_data.jl

maxabs(A) = maximum(abs, A)
SYKLib.DATA[] = mktempdir()                                # the tests never touch data_julia

# eigenvalues of sample 0 at N = 8 (seed 80000), from code/data/spectra.npz
const E8_STORED = [-0.3305608252401666, -0.2651129980303545, -0.2093561830000005, -0.2052542346296473,
                   -0.1120074056210649, -0.09881390916903572, -0.08562764513523881, -0.07206973564153268,
                   0.015964506724483, 0.05240997593570294, 0.1116964529276784, 0.1679735705745861,
                   0.17545129085525, 0.2076126454858907, 0.2696181970207588, 0.3780762969426911]

@testset "SYK exact diagonalisation, Julia" begin

    @testset "numpy random stream" begin
        rng = TMCore.NumpyRandom.PCG64(80005)
        @test rng.state == 0x3565ee191e6edb618af8566eaaf33baa
        @test rng.inc == 0x0f0925c800b9956552a5c70fe6acfa73
        @test TMCore.NumpyRandom.next_uint64!(rng) == 0x060937f7c2cafeff
        @test TMCore.NumpyRandom.next_uint64!(rng) == 0x22b62d0ab978c545
        @test TMCore.NumpyRandom.PCG64(big(2)^70 + 3).state == 0xc4dd53ca36b715f58d34a46de147be20    # seed wider than 64 bits
        v = numpy_normal(0, 5)
        @test v[1] == 0.1257302210933933 && v[2] == -0.1321048632913019 && v[5] == -0.535669373161111
        v = numpy_normal(80005, 70)
        @test v[1] == 0.6892657585976165 && v[2] == -0.09600077492202651 && v[70] == 0.9193515946825033
        @test isapprox(sum(v), -1.6167536956915332; atol=1e-12)
        @test isapprox(sum(abs2, v), 78.75391802371722; rtol=1e-13)
        v = numpy_normal(12345, 100000)                      # long stream: wedge and tail branches of the ziggurat
        @test v[1] == -1.4238250364546312 && v[end] == -1.1626148740543023
        @test isapprox(sum(v), 572.9685226313534; atol=1e-8)
        @test isapprox(sum(abs2, v), 99802.45170381377; rtol=1e-12)
        @test isapprox(minimum(v), -4.07355037788305; rtol=1e-13)
        @test isapprox(maximum(v), 4.512438382287984; rtol=1e-13)
    end

    @testset "Jordan-Wigner worked example" begin
        chi = [dense_full(majorana_pauli(i), 2) for i in 1:4]
        Z = [1.0 0.0; 0.0 -1.0]
        id2 = [1.0 0.0; 0.0 1.0]
        Z1 = kron(id2, Z)                                    # qubit 1 = least significant bit
        Z2 = kron(Z, id2)
        @test maxabs(chi[1] * chi[2] - 0.5im * Z1) < 1e-15
        @test maxabs(chi[1] * chi[2] * chi[3] * chi[4] + 0.25 * Z1 * Z2) < 1e-15
        for i in 1:4, j in 1:4
            @test maxabs(chi[i] * chi[j] + chi[j] * chi[i] - (i == j) * Matrix(I, 4, 4)) < 1e-15
        end
        coef, label = pauli_label(monomial((1, 2)), 2)
        @test coef == 0.5im && label == "Z1"
        coef, label = pauli_label(monomial((1, 2, 3, 4)), 2)
        @test coef == -0.25 && label == "Z1 Z2"
        coef, label = pauli_label(monomial((1, 3, 5, 7)), 4)
        @test coef == -0.25 && label == "Y1 X2 Y3 X4"
        coef, label = pauli_label(monomial((2, 4, 5, 8)), 4)
        @test coef == 0.25 && label == "X1 Y2 Y3 Y4"
        c = clifford_checks(8)
        @test c.anticommutator_err < 1e-14 && c.parity_err < 1e-14 && c.H_P_commutator < 1e-14
    end

    @testset "N = 4: one term, E = -/+ J/4" begin
        m = syk(4; seed=1)
        J = m.terms[1][1]
        @test isapprox(J, 0.10581311671633813; atol=1e-15)
        @test isapprox(eigvals(Hermitian(matrix(m, 0))), [-J / 4, -J / 4]; atol=1e-14)
        @test isapprox(eigvals(Hermitian(matrix(m, 1))), [J / 4, J / 4]; atol=1e-14)
    end

    @testset "couplings and second moment" begin
        c = syk_couplings(8, 80005)
        @test length(c) == 70
        @test isapprox(c[1], 0.07461520711303603; atol=1e-15) && isapprox(c[2], -0.01039238873318338; atol=1e-15)
        @test isapprox(c[end], 0.0995227295005978; atol=1e-15)
        @test isapprox(sum(abs2, c) / 16, 0.05768109230252725; rtol=1e-13)
        for N in (8, 12)
            m = syk(N; seed=seed_of(N, 5))
            cN = syk_couplings(N, seed_of(N, 5))
            @test [t[1] for t in m.terms] == cN
            @test m.terms[1][2] == (1, 2, 3, 4) && m.terms[2][2] == (1, 2, 3, 5) && m.terms[end][2] == (N - 3, N - 2, N - 1, N)
            @test isapprox(second_moment(m), sum(abs2, cN) / 16; rtol=1e-12)     # Tr H^2/dim = sum J^2 / 16
            @test abs(m.constant) < 1e-15
        end
        @test abs(mean_second_moment_exact(32) - 0.012860) < 5e-7
        @test binomial(32, 4) == 35960
        @test seed_of(8, 0) == 80000 && second_moment_seed(8, 199) == 130199
    end

    @testset "same spectra as the Python run" begin
        r = block_spectra(8, 80000)
        @test maxabs(sort(vcat(r.E_even, r.E_odd)) .- E8_STORED) < 1e-13
        @test isapprox(r.E_even[1], -0.2651129980303547; atol=1e-13) && isapprox(r.E_odd[1], -0.3305608252401667; atol=1e-13)
        @test isapprox(r.second_moment, mean(E8_STORED .^ 2); rtol=1e-12)
        r = block_spectra(12, 120000)
        E = sort(vcat(r.E_even, r.E_odd))
        @test maxabs(E[[1, 32, 64]] .- [-0.5328776874176548, -0.003221437808063523, 0.5690706086758682]) < 1e-12
        @test isapprox(r.second_moment, 0.0993193017539128; rtol=1e-12)
        r = block_spectra(16, 160003)
        @test isapprox(min(r.E_even[1], r.E_odd[1]), -0.8036304479502795; atol=1e-12)
        @test isapprox(r.second_moment, 0.16242448009315733; rtol=1e-12)
        r = block_spectra(16, 160000)
        @test isapprox(r.E_even[1], -0.7938540495065252; atol=1e-12) && isapprox(r.E_odd[1], -0.7675985295365212; atol=1e-12)
    end

    @testset "sparse and dense matrices agree" begin
        m = syk(10; seed=7)
        for parity in (0, 1)
            D = matrix(m, parity)
            S = matrix(m, parity; sparse=true)
            @test maxabs(Matrix(S) - D) < 1e-14
            @test maxabs(D - D') < 1e-15
            @test abs(tr(D)) < 1e-12
        end
        full = dense_full(m.pauli, m.n_qubits)
        even = basis_states(m.n_qubits, 0) .+ 1
        odd = basis_states(m.n_qubits, 1) .+ 1
        @test maxabs(full[even, even] - matrix(m, 0)) < 1e-15
        @test maxabs(full[even, odd]) == 0                    # H conserves the fermion parity
    end

    @testset "N mod 8 degeneracies" begin
        first_level = Dict(8 => -0.39810504590872525, 10 => -0.4411340355007131, 12 => -0.5401729822650767, 14 => -0.6949717982993454)
        for N in (8, 10, 12, 14)
            m = syk(N; seed=123)
            Ee = eigvals(Hermitian(matrix(m, 0)))
            Eo = eigvals(Hermitian(matrix(m, 1)))
            @test isapprox(Ee[1], first_level[N]; atol=1e-12)
            deg = unique_levels(Ee)[2]
            iso = maxabs(Ee .- Eo) < 1e-10
            if mod(N, 8) == 0
                @test !iso && all(deg .== 1)                  # GOE: non-degenerate, unrelated blocks
            elseif mod(N, 8) == 4
                @test !iso && all(deg .== 2)                  # GSE: Kramers pairs inside each block
            else
                @test iso && all(deg .== 1)                   # GUE: blocks isospectral
            end
            cls = rmt_class(N)
            @test iso == cls.isospectral_blocks
            @test all(deg .== cls.block_degeneracy)
        end
    end

    @testset "Wick moment ratio" begin
        for N in 8:40      # excess kurtosis eta_N - 1 = -32 (N-4)(N^2-11N+36) / [N(N-1)(N-2)(N-3)]
            ggv = -32 * (N - 4) * (N * N - 11 * N + 36) / (N * (N - 1) * (N - 2) * (N - 3))
            @test isapprox(eta_commute(N) - 1, ggv; rtol=1e-12)
        end
        @test abs(2 + eta_commute(24) - 2.1267) < 5e-5
    end

    @testset "spectra cache is validated and resumed" begin
        SYKLib.DATA[] = mktempdir()
        two = spectra(8, 2; verbose=false)
        @test two.seeds == [seed_of(8, 0), seed_of(8, 1)]
        extended = spectra(8, 3; verbose=false)              # reuses samples 0, 1 and appends sample 2
        @test extended.E_even[1:2] == two.E_even && extended.seeds[3] == seed_of(8, 2)
        @test maxabs(extended.E_even[3] .- block_spectra(8, seed_of(8, 2)).E_even) < 1e-14
        @test maxabs(full_spectrum(extended, 1) .- E8_STORED) < 1e-13
        wrong = merge(extended, (seeds = extended.seeds .+ 1,))    # a cache with foreign seeds is not reused
        SYKLib.save_spectra(wrong)
        @test load_spectra(8) === nothing
        @test spectra(8, 2; verbose=false).seeds == [seed_of(8, 0), seed_of(8, 1)]
    end

    @testset "isospectral odd block is checked on sample 0" begin
        SYKLib.DATA[] = mktempdir()
        d = spectra(10, 2; isospectral_odd_up_to=8, verbose=false)     # N = 10 is GUE: above the cut-off
        @test d.odd_computed == [true, false]
        @test maxabs(d.E_odd[1] .- d.E_even[1]) < 1e-12                 # diagonalised and isospectral
        @test d.E_odd[2] == d.E_even[2]                                 # copied
    end

    @testset "summary of a small run (script 02)" begin
        SYKLib.DATA[] = mktempdir()
        d = spectra(8, 30; verbose=false)
        s = summarise(8, d)
        @test s.samples == 30 && s.block_dim == 8 && s.rmt.ensemble == "GOE"
        @test isapprox(s.E0_mean, -0.047763670613083606; atol=1e-13)
        @test isapprox(s.E0_std, 0.0059358351493463074; atol=1e-13)
        @test isapprox(s.m2_mean, 0.006436680829595273; rtol=1e-12)
        @test isapprox(s.moment_ratio, 2.0519139000517277; rtol=1e-11)
        @test isapprox(s.moment_ratio_err, 0.04203103621999138; rtol=1e-9)
        @test isapprox(s.moment_ratio_per_sample_mean, 1.9786231499421956; rtol=1e-11)
        @test s.block_degeneracy_counts == [0, 8] && s.full_degeneracy_counts == [0, 16]
        @test s.max_block_difference === nothing && s.isospectral_samples_checked == 0
        @test s.beta[1] == 0.0 && isapprox(s.S[1], 0.5 * log(2); atol=1e-14) && abs(s.E[1]) < 1e-14
        @test length(s.beta) == 91 && isapprox(s.beta[end], 300.0; rtol=1e-12)
    end

    @testset "thermodynamics (same numbers as Python)" begin
        SYKLib.DATA[] = mktempdir()
        d = spectra(8, 20; verbose=false)
        full = [full_spectrum(d, s) for s in 1:20]
        th = averaged_thermodynamics(full, [10.0, 1.0], 8)
        @test th.samples == 20
        @test maxabs(th.E .- [-0.03675207796258155, -0.006180175214597152]) < 1e-13
        @test maxabs(th.S .- [0.21059043501247904, 0.3434966716326858]) < 1e-13
        @test maxabs(th.C .- [0.1274511111119993, 0.00607346362517591]) < 1e-12
        @test maxabs(th.E_err .- [0.0011286756173646982, 0.0002192312177922355]) < 1e-13
        one = thermodynamics(E8_STORED, [0.0, 1e4], 8)
        @test isapprox(one.S[1], 0.5 * log(2); atol=1e-14) && abs(one.C[1]) < 1e-15        # infinite temperature
        @test isapprox(one.E[2], E8_STORED[1] / 8; atol=1e-12) && abs(one.S[2]) < 1e-12     # ground state
    end

    @testset "temperature grid of the data tables" begin
        @test length(T_GRID) == 186
        @test T_GRID[1:3] == [0.0001, 0.00010682, 0.000114106]
        @test T_GRID[106] == 0.1 && T_GRID[141] == 1.0 && T_GRID[end] == 20.0
        @test all(t -> t in T_GRID, ROUND_T)
        pts = grid_points(T_GRID)
        @test length(pts) == 686                               # 186 temperatures + 5 profiles of 100 extra points
        @test moment_matching_scale(1 / 64, 1) == 1.0
    end

    @testset "level statistics" begin
        toy = [0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 21.0, 28.0, 36.0, 45.0, 55.0, 66.0]
        @test isapprox(gap_ratios(toy), [0.8, 5 / 6, 6 / 7, 0.875]; atol=1e-14)
        @test isapprox(gap_ratios(toy; window=1.0), [k / (k + 1) for k in 1:10]; atol=1e-14)
        SYKLib.DATA[] = mktempdir()
        d = spectra(12, 40; verbose=false)
        blocks = blocks_for_statistics(12, d)                  # GSE: both blocks of every sample
        @test length(blocks) == 80
        per_block = [mean(gap_ratios(E)) for E in blocks]
        @test isapprox(mean(gap_ratios(d.E_even[1])), 0.6980600346035479; atol=1e-10)
        @test isapprox(mean(per_block), 0.684493754484089; atol=1e-10)
        @test isapprox(std(per_block) / sqrt(80), 0.00918834912585821; atol=1e-10)
        @test length(blocks_for_statistics(10, spectra(10, 3; verbose=false))) == 3       # GUE: even blocks only
        @test isapprox(surmise(0.5, 1), 2 * 0.75 / 1.75^2.5 / (8 / 27); rtol=1e-14)
        spectra(8, 10; verbose=false)
        sff = spectral_form_factor(8; times=[3.0])
        @test sff.samples == 10
        @test isapprox(sff.plateau[1], 1 / 16; rtol=1e-12)     # no degeneracy: sum d_k^2 / (sum d_k)^2 = 1/dim
        @test isapprox(sff.plateau[2], 0.1258695018901557; rtol=1e-10)
        @test isapprox(sff.g[1][1], 0.6379511165614296; rtol=1e-10)
        @test isapprox(sff.g[2][1], 0.800266705311406; rtol=1e-10)
        @test isapprox(smooth_log([1.0, 1.0, 8.0, 1.0, 1.0]; k=3), [1.0, 2.0, 2.0, 2.0, 1.0]; rtol=1e-12)
    end

    @testset "Lanczos" begin
        m = syk(16; seed=160000)
        @test isapprox(lowest(m; parity=0), -0.7938540495065252; atol=1e-9)
        @test isapprox(lowest(m; parity=1), -0.7675985295365212; atol=1e-9)
        # a matrix with a doubly degenerate lowest level: deflation finds both vectors
        A = Matrix(Diagonal(vcat([-2.0, -2.0, -1.5], collect(range(0.0, 3.0, length=37)))))
        Q = Matrix(qr(randn(40, 40)).Q)
        A = Q * A * Q'
        theta1, v1, _ = lanczos_lowest(A)
        theta2, v2, _ = lanczos_lowest(A; deflate=[v1])
        theta3, v3, _ = lanczos_lowest(A; deflate=[v1, v2])
        @test isapprox(theta1, -2.0; atol=1e-9) && isapprox(theta2, -2.0; atol=1e-9) && isapprox(theta3, -1.5; atol=1e-9)
        @test abs(dot(v1, v2)) < 1e-9 && isapprox(norm(v2), 1.0; atol=1e-12)
        @test isapprox(-lanczos_lowest(-A)[1], 3.0; atol=1e-9)
    end

    @testset "Green function" begin
        betas = [10.0, 10.0, 10.0, 10.0]
        taus = [0.0, 2.5, 5.0, 7.5]
        plain = Vector{Float64}[]
        matched = Vector{Float64}[]
        for s in 0:4
            Ee, Eo, A, m2 = syk_sample(8, seed_of(8, s))
            if s == 0
                @test maxabs(sort(vcat(Ee, Eo)) .- E8_STORED) < 1e-13
                @test check_derivative(Ee, Eo, A, 8, 8) < 1e-12           # G'(0+) = 4 <H> / N
                @test isapprox(sum(A) / 8, 4.0; rtol=1e-12)                # sum rule: sum_i chi_i^2 = N/2 on 8 even states
            end
            lam = moment_matching_scale(m2, 8)
            push!(plain, green(Ee, Eo, A, betas, taus, 8))
            push!(matched, green(lam .* Ee, lam .* Eo, A, betas, taus, 8))
        end
        G, G_err = mean_and_error(plain)
        G_mm, _ = mean_and_error(matched)
        @test maxabs(G[1:3] .- [0.5, 0.31907939582010875, 0.276319052573239]) < 1e-12
        @test maxabs(G_mm[1:3] .- [0.5, 0.22362870389711823, 0.17901622818512936]) < 1e-12
        @test abs(G[2] - G[4]) < 1e-13                                     # G(tau) = G(beta - tau)
        @test all(e -> e >= 0, G_err)
    end

    @testset "output helpers" begin
        dir = mktempdir()
        path = write_csv(joinpath(dir, "t.csv"), ["N" => [8, 8], "x" => [0.5, NaN]])
        names, cols = read_csv(path)
        @test names == ["N", "x"] && cols["N"] == [8.0, 8.0] && cols["x"][1] == 0.5 && isnan(cols["x"][2])
        SYKLib.DATA[] = dir
        save_result("demo", (a = 1, b = [1.5, 2.5], c = "text", d = nothing, e = Dict(2 => true)))
        @test has_result("demo") && load_result("demo").b == [1.5, 2.5]
        @test strip(read(joinpath(dir, "demo.json"), String)) == "{\"a\": 1, \"b\": [1.5, 2.5], \"c\": \"text\", \"d\": null, \"e\": {\"2\": true}}"
    end
end
