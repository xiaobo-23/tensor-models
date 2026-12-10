# 04 - Unequal ranks O(N1) x O(N2) x O(N3) and finite-N trends of the ground-state energy.
# Julia version of code/04_unequal_ranks.py (without the figures).
#
# (i)  O(N1) x O(N2) x O(2): H is a combination of Casimirs, so all eigenvalues of 4H/g are integers; for
#      even N1, N2 the ground state is a singlet with E0 = -(g/8)(N1 + N2) N1 N2.  Checked by full ED for
#      N1, N2 in {2, 3, 4} (both parity blocks) and by Lanczos for O(4)^2 x O(2); for O(4)^2 x O(2) the
#      4 singlets (energies +-16g, +-4g) are found as the null space of C_a + C_b + C_c.
# (ii) E0 per Majorana for all small rank triples, in natural units (J^2 = g^2 N1 N2 N3 = 1) and
#      moment-matched units (J_eff^2 = r J^2 so that Tr H^2/(d N_maj) = J_eff^2/64).
#
#     julia 04_unequal_ranks.jl          a few minutes; writes data_julia/kt_unequal.json
#
# scipy's eigsh (Lanczos, and shift-invert for the singlets) is replaced by TMCore.lanczos_lowest; the
# degenerate null vectors of the Casimir sum are collected one at a time by deflation.

isdefined(@__MODULE__, :KTLib) || include(joinpath(@__DIR__, "ktlib.jl"))
using .TMCore
using .KTLib
using LinearAlgebra
using Printf

const E0_SYK = -0.04063                       # large-N SYK_4, J = 1
const E0_PAKROUSKI_N4 = -sqrt(32 * (447 + sqrt(125601))) / 4 / 8   # Pakrouski et al., PRL 122, 011601: E0 in g = 4 units -> J
const FULL_ED_MAX_MAJ = 24
# KMPT (arXiv:1802.10263) Table 6, O(N1) x O(N2) x O(2): 4E/g => degeneracy
const KMPT_TABLE6 = Dict(
    (2, 2) => Dict(-8 => 1, 0 => 14, 8 => 1),
    (2, 3) => Dict(-13 => 2, -7 => 6, -3 => 2, -1 => 22, 1 => 22, 3 => 2, 7 => 6, 13 => 2),
    (3, 3) => Dict(-20 => 6, -16 => 18, -12 => 16, -8 => 60, -4 => 42, 0 => 228, 4 => 42, 8 => 60, 12 => 16, 16 => 18, 20 => 6),
    (2, 4) => Dict(-24 => 1, -16 => 2, -12 => 16, -8 => 23, -4 => 16, 0 => 140, 4 => 16, 8 => 23, 12 => 16, 16 => 2, 24 => 1),
    (4, 3) => Dict(-34 => 6, -28 => 24, -24 => 8, -22 => 76, -20 => 40, -18 => 14, -16 => 152, -14 => 168, -12 => 40,
                   -10 => 170, -8 => 240, -6 => 194, -4 => 384, -2 => 270, 0 => 248, 2 => 640, 4 => 384, 6 => 76, 8 => 312,
                   10 => 216, 14 => 32, 16 => 128, 18 => 168, 20 => 64, 26 => 10, 28 => 24, 30 => 6, 38 => 2),
)

"All eigenvalues (both parity blocks), ascending."
function full_spectrum_kt(ranks; g::Real)
    E = Float64[]
    for parity in (0, 1)
        append!(E, solve(SectorED(ranks; g=g, parity=parity); labels=false)[:, 1])
    end
    return sort(E)
end

"Lowest and highest eigenvalue, sector by sector (both parities): dense for small blocks, Lanczos otherwise."
function extreme_lanczos(ranks; g::Real)
    lo, hi = Inf, -Inf
    for parity in (0, 1)
        s = SectorED(ranks; g=g, parity=parity)
        for two_q in sectors(s)
            idx = sector_indices(s, two_q)
            B = s.H[idx, idx]
            if length(idx) < 200
                e = eigvals(Hermitian(Matrix(B)))
                lo, hi = min(lo, e[1]), max(hi, e[end])
            else
                lo = min(lo, lanczos_lowest(B; tol=1e-10)[1])
                hi = max(hi, -lanczos_lowest(-B; tol=1e-10)[1])
            end
        end
    end
    return lo, hi
end

"Integer levels of 4E/g and their degeneracies, as a dictionary."
function integer_levels(E)
    counts = Dict{Int,Int}()
    for x in E
        k = round(Int, 4 * x)
        counts[k] = get(counts, k, 0) + 1
    end
    return counts
end

"""
Singlet energies of O(4) x O(4) x O(2) (g = 1): the null space of C_a + C_b + C_c in the Q^a_12 = 0
sectors.  C is positive semi-definite, so its null vectors are its lowest eigenvectors; they are found one
by one, each orthogonal to the previous ones, until the lowest remaining eigenvalue is positive.
"""
function singlets_442()
    found = Float64[]
    for parity in (0, 1)
        s = SectorED((4, 4, 2); g=1.0, parity=parity)
        idx = sector_indices(s, 0)
        P = (s.casimirs[1] + s.casimirs[2] + s.casimirs[3])[idx, idx]
        H = s.H[idx, idx]
        null_vectors = Vector{ComplexF64}[]
        while true
            theta, v, _ = lanczos_lowest(P; tol=1e-10, deflate=null_vectors)
            theta < 1e-6 || break
            push!(null_vectors, v)
        end
        if !isempty(null_vectors)
            V = hcat(null_vectors...)
            @assert maximum(abs.(P * V)) < 1e-6
            Hs = V' * (H * V)
            append!(found, eigvals(Hermitian(Matrix(Hs))))
        end
    end
    return sort(found)
end

function main_unequal()
    t0 = time()
    family = []
    # (i) N3 = 2 family: integer spectra, singlet ground states
    for N1 in (2, 3, 4), N2 in (2, 3, 4)
        ranks = (N1, N2, 2)
        prod(ranks) > FULL_ED_MAX_MAJ && continue           # (4,4,2): sectors of 8960 -> Lanczos below
        E = full_spectrum_kt(ranks; g=1.0)
        x = 4 .* E
        levels = integer_levels(E)
        keys_sorted = sort(collect(keys(levels)))
        rec = Dict{String,Any}("ranks" => collect(ranks), "dim" => length(E),
                               "integer_dev" => maximum(abs.(x .- round.(x))), "E0_over_g" => E[1],
                               "symmetric" => maximum(abs.(E .+ reverse(E))) < 1e-9, "n_distinct" => length(levels),
                               "levels_4E_over_g" => keys_sorted, "degeneracies" => [levels[k] for k in keys_sorted])
        if iseven(N1) && iseven(N2)
            rec["E0_kmpt_over_g"] = -(N1 + N2) * N1 * N2 / 8
        end
        if haskey(KMPT_TABLE6, (N1, N2))
            rec["matches_kmpt_table6"] = levels == KMPT_TABLE6[(N1, N2)]
        end
        push!(family, rec)
        @printf("%s: dim %d, max|4E/g - int| = %.1e, E0 = %.4f g, %d distinct, symmetric %s%s%s\n", string(ranks),
                length(E), rec["integer_dev"], E[1], length(levels), string(rec["symmetric"]),
                haskey(rec, "E0_kmpt_over_g") ? ", KMPT E0 = $(rec["E0_kmpt_over_g"]) g" : "",
                haskey(rec, "matches_kmpt_table6") ? ", matches KMPT Table 6: $(rec["matches_kmpt_table6"])" : "")
    end
    lo, hi = extreme_lanczos((4, 4, 2); g=1.0)
    singlets = singlets_442()
    o442 = (E0_over_g = lo, Emax_over_g = hi, E0_kmpt_over_g = -16.0, singlets_over_g = singlets)
    @printf("(4,4,2) Lanczos: E0 = %.8f g, Emax = %.8f g; singlets %s\n", lo, hi, string(round.(singlets; digits=8)))

    # (ii) E0 per Majorana for small rank triples (J = 1)
    triples = [(2, 2, 2), (2, 2, 3), (2, 2, 4), (2, 3, 3), (2, 2, 5), (2, 2, 6), (2, 3, 4), (3, 3, 3),
               (2, 2, 7), (2, 3, 5), (2, 2, 8), (2, 4, 4)]
    trend = []
    for ranks in triples
        n_maj = prod(ranks)
        g = 1 / sqrt(n_maj)
        if n_maj <= FULL_ED_MAX_MAJ || ranks == (3, 3, 3)
            E0 = minimum(solve(SectorED(ranks; g=g); labels=false)[:, 1])
            if iseven(n_maj)                                  # even number of Majoranas: the other parity block too
                E0 = min(E0, minimum(solve(SectorED(ranks; g=g, parity=1); labels=false)[:, 1]))
            end
        else
            E0 = extreme_lanczos(ranks; g=g)[1]
        end
        r = moment_ratio(ranks)
        push!(trend, (ranks = collect(ranks), n_maj = n_maj, E0_over_J = E0, E0_per_maj = E0 / n_maj, moment_ratio = r,
                      E0_per_maj_matched = E0 / n_maj / sqrt(r)))
        @printf("%s: N_maj %d, E0/N_maj = %.5f (natural J), %.5f (moment-matched, r = %.4f)\n", string(ranks), n_maj,
                E0 / n_maj, E0 / n_maj / sqrt(r), r)
    end
    r4 = moment_ratio((4, 4, 4))
    pakrouski = (E0_over_J = E0_PAKROUSKI_N4, E0_per_maj = E0_PAKROUSKI_N4 / 64,
                 E0_per_maj_matched = E0_PAKROUSKI_N4 / 64 / sqrt(r4), moment_ratio = r4)
    out = (o2_family = family, o442 = o442, trend = trend, pakrouski_n4 = pakrouski, E0_syk_large_N = E0_SYK,
           runtime_s = time() - t0)
    println("wrote ", kt_save_result("kt_unequal", out))
    @printf("done in %.0f s\n", time() - t0)
    return out
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_unequal()
end
