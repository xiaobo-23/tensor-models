# 02 - The N = 2 KT model exactly: 8 Majoranas, 16 states, spectrum {-2g, 0 x 14, +2g}.
# Julia version of code/02_kt_n2_exact.py.
#
# For N = 2 every O(2) is a U(1), so the Casimirs are squared charges, C_x = Q_x^2.  All 16 states (both
# fermion-parity blocks) are labelled by (E, Q_a^2, Q_b^2, Q_c^2), and the script checks
#   * E = +-2g are the two O(2)^3 singlets,
#   * the 14 E = 0 states carry charge,
#   * H^3 = 4 g^2 H  (minimal polynomial).
#
#     julia 02_kt_n2_exact.jl          writes data_julia/kt_n2.json

isdefined(@__MODULE__, :KTLib) || include(joinpath(@__DIR__, "ktlib.jl"))
using .TMCore
using .KTLib
using LinearAlgebra
using Printf

const G2 = 1 / sqrt(8)          # J = 1  ->  g = J / N^(3/2)

function main_n2()
    states = []
    for parity in (0, 1)
        s = SectorED((2, 2, 2); g=G2, parity=parity)
        rows = solve(s)
        for i in axes(rows, 1)
            push!(states, (parity = parity, E_over_g = rows[i, 1] / G2, E_over_J = rows[i, 1], Qa2 = rows[i, 3],
                           Qb2 = rows[i, 4], Qc2 = rows[i, 5]))
        end
        Hd = Matrix(s.H)
        @assert maximum(abs.(Hd * Hd * Hd - 4 * G2^2 * Hd)) < 1e-12
    end
    E = [st.E_over_g for st in states]
    singlets = [st for st in states if max(st.Qa2, st.Qb2, st.Qc2) < 1e-9]
    levels = sort(unique(rounded.(E, 9)))
    counts = [count(e -> rounded(e, 9) == lev, E) for lev in levels]
    bound = 8 * 4 * 1 / 16          # (g/16) N^3 (N+2) sqrt(N-1) in units of g
    zero_states = [st for st in states if abs(st.E_over_g) < 1e-9]
    out = (levels_over_g = levels, degeneracies = counts,
           singlet_energies_over_g = sort([st.E_over_g for st in singlets]),
           charged_zero_modes = sort(unique([[round(Int, st.Qa2), round(Int, st.Qb2), round(Int, st.Qc2)] for st in zero_states])),
           n_zero_by_parity = [count(st -> st.parity == p, zero_states) for p in (0, 1)],
           E0_over_g = minimum(E), E0_over_J = minimum(E) * G2, E0_per_maj = minimum(E) * G2 / 8,
           kmpt_bound_over_g = bound, states = states)
    kt_save_result("kt_n2", out)
    println("levels/g ", out.levels_over_g, " deg ", out.degeneracies)
    println("singlets at E/g = ", out.singlet_energies_over_g)
    println("zero modes: |Q|^2 patterns ", out.charged_zero_modes, " per parity ", out.n_zero_by_parity)
    println("E0 = ", out.E0_over_g, " g = ", out.E0_over_J, " J; per Majorana ", out.E0_per_maj)
    return out
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_n2()
end
