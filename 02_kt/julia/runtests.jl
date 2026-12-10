# runtests.jl -- tests of the Julia KT exact diagonalisation.
#
#     julia runtests.jl          (about a minute after compilation; needs no data and no extra packages)
#
# The tests of code/test_kt.py that concern exact diagonalisation, recomputed from scratch (the Python
# tests read some of these numbers from data files), plus checks of the pieces: the Cartan ordering, the
# charge that labels the sectors, and the Casimirs.

using Test
using LinearAlgebra
using SparseArrays
using Statistics

include(joinpath(@__DIR__, "ktlib.jl"))
using .TMCore
using .KTLib
include(joinpath(@__DIR__, "01_counting.jl"))
include(joinpath(@__DIR__, "02_kt_n2_exact.jl"))
include(joinpath(@__DIR__, "03_kt_n3_ed.jl"))
include(joinpath(@__DIR__, "04_unequal_ranks.jl"))
include(joinpath(@__DIR__, "06_level_statistics.jl"))

maxabs(A) = maximum(abs, A)
KTLib.KT_DATA[] = mktempdir()                               # the tests never touch data_julia

@testset "KT exact diagonalisation, Julia" begin

    # ---------------------------------------------------------------- 1. counting and normalisation
    @testset "raw sum, word by word" begin
        @test normal_form([3, 1, 2, 1]) == (0.5, [2, 3])      # psi3 psi1 psi2 psi1 = -psi3 psi1 psi1 psi2 = (1/2) psi2 psi3
        @test normal_form([2, 2]) == (0.5, Int[])
        for ranks in ((2, 2, 2), (3, 3, 3), (2, 2, 3), (2, 3, 4))
            res = analyse(ranks)
            @test res.n_distinct == distinct_terms_formula(ranks)
            @test res.lengths == [0, 4]                       # no bilinears are generated
            @test res.coef_abs == [1.0] && res.tuples_per_monomial == [4] && res.klein_orbits
            @test isapprox(res.constant, constant_formula(ranks); atol=1e-12)
            @test isapprox(res.constant, res.constant_core; atol=1e-12)
            @test isapprox(res.moment_ratio, moment_ratio(ranks); rtol=1e-12)      # Tr H^2 from the Pauli strings
        end
    end

    @testset "counting numbers" begin
        @test [distinct_terms_formula((N, N, N)) for N in (2, 3, 4, 5)] == [8, 135, 864, 3500]
        @test [kt_distinct_quartic_terms(N) for N in (2, 3, 4, 5)] == [8, 135, 864, 3500]
        @test [constant_formula((N, N, N)) for N in (2, 3, 4)] == [N^4 / 16 for N in (2, 3, 4)]
        for N in (2, 3, 4, 5, 10)
            @test isapprox(moment_ratio((N, N, N)), 1 - 3 / N^2 + 2 / N^3; rtol=1e-13)
        end
        @test abs(moment_ratio((3, 3, 3)) / 64 - 0.011574) < 1e-6
        m = kt(2)                                             # J = 1: g = 1 / sqrt(8), 8 distinct terms with |c| = g/4 ... as strings
        @test length(m.terms) == 64 && length(m.pauli) == 8
        @test all(c -> isapprox(abs(c), m.coupling / 4; rtol=1e-13), values(m.pauli))
        @test isapprox(m.constant, m.coupling * 16 / 16; rtol=1e-13) && isapprox(m.coupling, 1 / sqrt(8); rtol=1e-15)
        @test irrep_dim(kt(3)) == 8192 && kt(3).n_qubits == 14 && groups(kt((2, 1, 3))) == [:a, :c]
    end

    # ---------------------------------------------------------------- 2. the pieces of the sector method
    @testset "Cartan ordering and the sector charge" begin
        @test cartan_order((2, 2, 2)) == [1, 3, 5, 7, 2, 4, 6, 8]
        @test cartan_order((2, 3, 2)) == [1, 3, 5, 7, 9, 11, 2, 4, 6, 8, 10, 12]
        @test cartan_order((3, 3, 3)) == vcat(1:2:17, 2:2:18, 19:27)
        for ranks in ((2, 2, 2), (2, 2, 3), (3, 2, 2))
            s = SectorED(ranks; g=1.0)
            N1, N2, N3 = ranks
            # Q^a_12 = i sum_bc psi^{1bc} psi^{2bc}, written in the new labels, must be diagonal with entries q
            Q = pauli_sum([(1.0im, (s.perm[kt_index(1, b, c, N2, N3)], s.perm[kt_index(2, b, c, N2, N3)])) for b in 1:N2 for c in 1:N3])
            Qd = dense_block(Q, s.nq, 0)
            @test maxabs(Qd - Diagonal(s.charge2 ./ 2)) < 1e-14
            Hd = Matrix(s.H)
            @test maxabs(Hd * Qd - Qd * Hd) < 1e-13            # H conserves the charge
            @test maxabs(Hd - Hd') < 1e-15 && abs(tr(Hd)) < 1e-12
            for C in s.casimirs
                Cd = Matrix(C)
                @test maxabs(Hd * Cd - Cd * Hd) < 1e-12        # the Casimirs commute with H
                @test maxabs(Qd * Cd - Cd * Qd) < 1e-12        # and with the charge
                @test minimum(eigvals(Hermitian(Cd))) > -1e-12
            end
            Ca = Matrix(s.casimirs[1])
            if N1 == 2
                @test maxabs(Ca - Qd * Qd) < 1e-13             # O(2): the Casimir is the squared charge
            end
        end
        # The spectrum does not depend on the order of the Majoranas in the Jordan-Wigner string.  (Both
        # parity blocks are compared: an odd permutation of the Majoranas exchanges the two blocks.)
        @test maxabs(full_spectrum_kt((2, 2, 3); g=0.3) .- spectrum(kt((2, 2, 3); g=0.3))) < 1e-12
    end

    # ---------------------------------------------------------------- 3. N = 2 exactly
    @testset "N = 2: spectrum and singlets" begin
        g = 1 / sqrt(8)                                       # J^2 = g^2 N^3 = 1
        rows = vcat([solve(SectorED((2, 2, 2); g=g, parity=p)) for p in (0, 1)]...)
        E = sort(rows[:, 1])
        @test maxabs(E .- vcat(-2g, zeros(14), 2g)) < 1e-12
        singlet = [all(abs.(rows[i, 3:5]) .< 1e-9) for i in axes(rows, 1)]
        @test isapprox(sort(rows[singlet, 1]), [-2g, 2g]; atol=1e-12)
        @test abs(E[1] / 8 + 0.088388) < 1e-6
        @test maxabs(E .- spectrum(kt(2))) < 1e-12            # natural ordering, both parity blocks
        out = main_n2()
        @test out.degeneracies == [1, 14, 1] && out.n_zero_by_parity == [6, 8]
        @test isapprox(out.singlet_energies_over_g, [-2.0, 2.0]; atol=1e-10)
    end

    # ---------------------------------------------------------------- 4. N = 3 (8192-dim irrep)
    @testset "N = 3: ground state by Lanczos" begin
        g = 1 / sqrt(27)
        s = SectorED((3, 3, 3); g=g)
        idx = sector_indices(s, 1)                            # Q^a_12 = +1/2 sector
        @test length(idx) == 2016
        e0 = lanczos_lowest(s.H[idx, idx]; tol=1e-12)[1]
        @test isapprox(e0, -1.25 * sqrt(41) * g; atol=1e-9)
        @test abs(e0 + 1.540352) < 1e-6
        @test abs(e0 / 27 + 0.05705) < 1e-5
    end

    @testset "N = 3: all levels with O(3)^3 labels" begin
        d = main_n3(false)
        @test d.n_states == 8192
        @test isapprox(d.E0_over_g, -1.25 * sqrt(41); atol=1e-9)
        @test isapprox(d.E0_over_J, -1.5403522925568671; atol=1e-11)
        @test d.ground_multiplet.j == [0.5, 0.5, 0.5] && d.ground_multiplet.degeneracy == 8
        @test d.first_excited.j == [1.5, 1.5, 1.5] && d.first_excited.degeneracy == 64
        @test abs(d.gap_over_J - 0.13611) < 1e-5
        @test d.n_distinct_levels == 34 && d.n_multiplets == 110
        @test d.min_degeneracy == 8 && d.n_singlet_states == 0 && d.spectrum_symmetric
        @test sum(d.level_degeneracies) == 8192
        @test isapprox(d.second_moment_per_maj, 20 / 27 / 64; rtol=1e-12)
        @test isapprox(d.min_casimir, 0.75; atol=1e-9)
        sizes = Dict(x.q => x.states for x in d.sector_sizes)
        @test sizes[0.5] == 2016 && sizes[4.5] == 16 && length(sizes) == 10
        @test maxabs(d.distinct_levels_over_g[1:3] .- [-8.003905, -7.296654, -6.948496]) < 2e-6
        stats = main_level_statistics()                       # reads the rows that main_n3 has just written
        @test stats.fraction_zero_spacings > 0.99
        @test stats.n_distinct == 34 && stats.max_levels_per_sector == 4 && stats.n_sectors == 57
        @test stats.sector_size_histogram == Dict(1 => 24, 2 => 20, 3 => 6, 4 => 7)
        @test isapprox(stats.r_distinct_mean, 0.5126942048565972; atol=1e-5)
        @test stats.r_sector_count == 20 && isapprox(stats.r_sector_mean, 0.8598812268191531; atol=1e-5)
    end

    # ---------------------------------------------------------------- 5. unequal ranks O(N1) x O(N2) x O(2)
    @testset "O(N1) x O(N2) x O(2): integer spectrum" begin
        for pair in ((2, 3), (3, 3), (2, 4))
            E = full_spectrum_kt((pair[1], pair[2], 2); g=1.0)
            x = 4 .* E
            @test maxabs(x .- round.(x)) < 1e-9
            @test integer_levels(E) == KMPT_TABLE6[pair]
        end
        E = full_spectrum_kt((2, 2, 3); g=1 / sqrt(12))
        @test isapprox(E[1], -0.9381941874331424; atol=1e-12) && isapprox(E[end], 0.9381941874331424; atol=1e-12)
        lo, hi = extreme_lanczos((2, 2, 3); g=1 / sqrt(12))
        @test isapprox(lo, E[1]; atol=1e-9) && isapprox(hi, E[end]; atol=1e-9)
        @test isapprox(E0_PAKROUSKI_N4, -5.00438; atol=1e-5)
    end

    @testset "helpers" begin
        @test spin_from_casimir(0.75) == 0.5 && spin_from_casimir(2.0) == 1.0 && spin_from_casimir(0.0) == 0.0
        rows = [0.5 0.0 0.0 2.0 0.75; 0.5 0.0 -0.0 2.0 0.75; -1.0 0.0 0.0 0.0 0.0]
        groups_found = group_levels(rows)
        @test sort(collect(values(groups_found))) == [1, 2]      # two keys: -0.0 and 0.0 are the same label
        r, skipped = ratios([0.0, 0.0, 1.0, 3.0, 3.0, 3.0])
        @test r == [0.0, 0.5, 0.0] && skipped == 1
        @test rounded(-1e-9, 6) === 0.0
    end
end
