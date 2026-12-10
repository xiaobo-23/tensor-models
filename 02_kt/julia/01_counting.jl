# 01 - Anatomy of the KT Hamiltonian: terms, constant, no bilinears, second moment.
# Julia version of code/01_counting.py (without the figure).
#
# Expands the raw tetrahedral sum  H = (g/4) sum psi^{a1b1c1} psi^{a1b2c2} psi^{a2b1c2} psi^{a2b2c1}
# word by word with the Clifford algebra {psi_I, psi_J} = delta_IJ and checks:
#   * only quartic monomials and a constant survive (no bilinears),
#   * #distinct monomials = N1 N2 N3 [m1 m2 m3 + m1 m2 + m1 m3 + m2 m3] / 4,  m_i = N_i - 1,
#   * every monomial is produced by exactly 4 index tuples (a Klein four-group orbit), so its coefficient is +-g,
#   * the constant is (g/16) N1 N2 N3 (N1 - N2 + N3)   [= g N^4/16 for equal ranks],
#   * Tr H^2 / (dim N_maj) = (J^2/64) r  with  r = 4 #distinct / (N1 N2 N3)^2   (J^2 = g^2 N1 N2 N3).
#
#     julia 01_counting.jl          writes data_julia/kt_counting.json
#
# The word-by-word expansion below does not use TMCore; the last two checks compare it with the
# Pauli-string form of the Hamiltonian that all the diagonalisations use.

isdefined(@__MODULE__, :KTLib) || include(joinpath(@__DIR__, "ktlib.jl"))
using .TMCore
using .KTLib
using Printf

"""
Reduce a product of Majoranas to (coefficient, sorted distinct labels) using psi_i psi_j = -psi_j psi_i
(i != j) and psi_i^2 = 1/2.
"""
function normal_form(word)
    w = collect(Int, word)
    coef = 1.0
    i = 1
    while i < length(w)
        if w[i] == w[i+1]
            coef *= 0.5
            deleteat!(w, i:i+1)
            i = max(i - 1, 1)
        elseif w[i] > w[i+1]
            w[i], w[i+1] = w[i+1], w[i]
            coef = -coef
            i = max(i - 1, 1)
        else
            i += 1
        end
    end
    return coef, w
end

"Brute-force expansion of the raw sum; returns monomial => coefficient and monomial => list of index tuples."
function expand(ranks; g::Real=1.0)
    N1, N2, N3 = kt_ranks(ranks)
    coef = Dict{Vector{Int},Float64}()
    origin = Dict{Vector{Int},Vector{NTuple{6,Int}}}()
    for t in tetra_tuples(ranks)
        word = [kt_index(a, b, c, N2, N3) for (a, b, c) in tetra_fields(t)]
        c, mono = normal_form(word)
        coef[mono] = get(coef, mono, 0.0) + 0.25 * g * c
        push!(get!(origin, mono, NTuple{6,Int}[]), t)
    end
    return coef, origin
end

function analyse(ranks)
    r = kt_ranks(ranks)
    n_maj = prod(r)
    coef, origin = expand(r)
    quartic = [m for m in keys(coef) if length(m) == 4]
    orbit_ok = all(sort(origin[m]) == sort(unique(klein_images(origin[m][1]))) for m in quartic)
    model = kt(r; g=1.0)
    Jsq = Float64(n_maj)                                   # J^2 = g^2 N1 N2 N3 with g = 1
    return (ranks = collect(r), n_maj = n_maj, raw_tuples = n_maj^2,
            lengths = sort(unique(length(m) for m in keys(coef))),
            n_distinct = length(quartic), n_distinct_formula = distinct_terms_formula(r),
            n_syk = binomial(n_maj, 4),
            coef_abs = sort(unique(round(abs(coef[m]); digits=12) for m in quartic)),
            tuples_per_monomial = sort(unique(length(origin[m]) for m in quartic)),
            klein_orbits = orbit_ok,
            constant = get(coef, Int[], 0.0), constant_formula = constant_formula(r),
            constant_core = trace_per_dim(model),
            moment_ratio = second_moment(model) / (n_maj * Jsq / 64.0), moment_ratio_formula = moment_ratio(r))
end

function main_counting()
    cases = vcat([(N, N, N) for N in (2, 3, 4, 5)], [(2, 2, 3), (2, 3, 3), (3, 3, 2), (2, 3, 4), (3, 4, 2), (4, 4, 2)])
    rows = [analyse(r) for r in cases]
    for r in rows
        @printf("%s: distinct %d (formula %d), SYK %d, |coef| %s, tuples/monomial %s, Klein %s, word lengths %s, const %.4f (formula %.4f, Pauli strings %.4f), r %.6f (formula %.6f)\n",
                string(Tuple(r.ranks)), r.n_distinct, r.n_distinct_formula, r.n_syk, string(r.coef_abs),
                string(r.tuples_per_monomial), string(r.klein_orbits), string(r.lengths), r.constant, r.constant_formula,
                r.constant_core, r.moment_ratio, r.moment_ratio_formula)
        @assert r.n_distinct == r.n_distinct_formula && r.lengths == [0, 4]
        @assert r.coef_abs == [1.0] && r.tuples_per_monomial == [4] && r.klein_orbits
        @assert abs(r.constant - r.constant_formula) < 1e-9 && abs(r.constant_core - r.constant) < 1e-9
        @assert abs(r.moment_ratio - r.moment_ratio_formula) < 1e-9
    end
    # equal ranks beyond brute force: closed forms
    big = []
    for N in 2:10
        push!(big, (N = N, n_distinct = distinct_terms_formula((N, N, N)), n_distinct_closed = kt_distinct_quartic_terms(N),
                    n_syk = binomial(N^3, 4), r = moment_ratio((N, N, N)), r_closed = 1 - 3 / N^2 + 2 / N^3))
        @assert big[end].n_distinct == big[end].n_distinct_closed
        @assert abs(big[end].r - big[end].r_closed) < 1e-12
    end
    println("wrote ", kt_save_result("kt_counting", (cases = rows, equal_ranks = big)))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_counting()
end
