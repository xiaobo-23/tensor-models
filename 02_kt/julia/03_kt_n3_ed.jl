# 03 - Full spectrum of the N = 3 KT model (27 Majoranas -> 2^13 = 8192-dim irrep) with O(3)^3 labels.
# Julia version of code/03_kt_n3_ed.py (without the figure).
#
# Block-diagonalise H by the O(3)_a Cartan charge Q^a_{12} (10 sectors, largest 2016), diagonalise
# H + sum_x eps_x C_x in each block so every eigenvector has definite Casimirs, and group the 8192 states
# into O(3)_a x O(3)_b x O(3)_c multiplets.  Units: J = 1, g = J / N^(3/2) = 3^(-3/2); H traceless.
#
#     julia 03_kt_n3_ed.jl           about half a minute; writes data_julia/kt_n3_rows.jls and kt_n3_levels.json
#     julia 03_kt_n3_ed.jl dense     also diagonalises the full 8192 x 8192 block as a cross-check (minutes, 2-3 GB)

isdefined(@__MODULE__, :KTLib) || include(joinpath(@__DIR__, "ktlib.jl"))
using .TMCore
using .KTLib
using LinearAlgebra
using Statistics
using Printf

const N3 = 3
const G3 = 1 / sqrt(27)          # g = J / N^(3/2)

"Group the labelled rows of `solve` into multiplets, ordered by energy and Casimirs."
function multiplets_of(rows, g::Real)
    scaled = hcat(rows[:, 1] ./ g, rows[:, 2:5])
    mult = group_levels(scaled; tol=1e-6)
    out = []
    for key in sort(collect(keys(mult)))
        Eg, Ca, Cb, Cc = key
        j = [spin_from_casimir(Ca), spin_from_casimir(Cb), spin_from_casimir(Cc)]
        dim = round(Int, prod(2 .* j .+ 1))
        push!(out, (E_over_g = Eg, E_over_J = Eg * g, j = j, Casimirs = [Ca, Cb, Cc], degeneracy = mult[key],
                    irrep_dim = dim, multiplicity = mult[key] / dim))
    end
    return out
end

function main_n3(dense::Bool=false)
    t0 = time()
    s = SectorED((N3, N3, N3); g=G3)
    sizes = [(q = two_q / 2, states = count(==(two_q), s.charge2)) for two_q in sectors(s)]
    rows = solve(s)
    @printf("sector ED with Casimir labels: %.1f s, sectors %s\n", time() - t0,
            join(["q=$(x.q): $(x.states)" for x in sizes], ", "))
    kt_save_result("kt_n3_rows", rows)

    E = sort(rows[:, 1])
    dev = NaN
    if dense
        t1 = time()
        Ed = spectrum(kt(N3; g=G3); parity=0)
        dev = maximum(abs.(E .- Ed))
        @printf("dense 8192 diagonalisation: %.0f s; max |E_sector - E_dense| = %.1e\n", time() - t1, dev)
        @assert dev < 1e-9
    end

    multiplets = multiplets_of(rows, G3)
    @assert all(abs(m.multiplicity - round(m.multiplicity)) < 1e-9 for m in multiplets)
    levels = sort(unique(rounded.(E ./ G3, 6)))
    counts = [count(e -> rounded(e / G3, 6) == lev, E) for lev in levels]
    E0 = E[1]
    gs = multiplets[1]
    first_exc = multiplets[findfirst(m -> m.E_over_g > gs.E_over_g + 1e-6, multiplets)]
    out = (n_states = length(E), sector_sizes = sizes, dense_max_dev = dev,
           E0_over_J = E0, E0_over_g = E0 / G3, E0_exact_over_g = -1.25 * sqrt(41), E0_per_maj = E0 / N3^3,
           Emax_over_J = E[end], spectrum_symmetric = maximum(abs.(E .+ reverse(E))) < 1e-9,
           ground_multiplet = gs, first_excited = first_exc, gap_over_J = (first_exc.E_over_g - gs.E_over_g) * G3,
           n_distinct_levels = length(levels), n_multiplets = length(multiplets), min_degeneracy = minimum(counts),
           n_singlet_states = sum(Int[m.degeneracy for m in multiplets if maximum(m.Casimirs) < 1e-9]),
           min_casimir = minimum(rows[:, 3:5]),
           distinct_levels_over_g = levels, level_degeneracies = counts, multiplets = multiplets,
           second_moment_per_maj = mean(E .^ 2) / N3^3)
    kt_save_result("kt_n3_levels", out)
    @printf("E0 = %.6f J = %.6f g  (-(5/4)sqrt(41) = %.6f); E0/N_maj = %.5f\n", E0, E0 / G3, -1.25 * sqrt(41), E0 / N3^3)
    @printf("ground multiplet j = %s deg %d; first excited %s deg %d; gap = %.5f J\n", string(gs.j), gs.degeneracy,
            string(first_exc.j), first_exc.degeneracy, out.gap_over_J)
    @printf("%d distinct energies, %d multiplets, min degeneracy %d, singlet states %d, symmetric %s\n",
            out.n_distinct_levels, out.n_multiplets, out.min_degeneracy, out.n_singlet_states, string(out.spectrum_symmetric))
    @printf("Tr H^2/(d N_maj) = %.6f\n", out.second_moment_per_maj)
    for m in multiplets[1:8]
        @printf("  E/J = %+.5f  j = %s  deg %d  mult %.0f\n", m.E_over_J, string(m.j), m.degeneracy, m.multiplicity)
    end
    return out
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_n3("dense" in ARGS)
end
