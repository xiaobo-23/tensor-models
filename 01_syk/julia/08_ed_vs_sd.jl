# 08 - Finite N (exact diagonalisation) versus large N (Schwinger-Dyson) for SYK_4.
# Julia version of the exact-diagonalisation parts of code/08_ed_vs_sd.py (without the figures).
#
# * Ground state: E0/N versus 1/N for N = 8 ... 30 (dense ED for N <= 26 from 02, Lanczos for N = 28, 30
#   from 04) and its extrapolation, in units of J and in the "moment-matched" units
#   J_eff = J [(N-1)(N-2)(N-3)/N^3]^(1/2) for which Tr H^2 / (dim N) equals its large-N value J^2/64 on average.
# * Thermodynamics: disorder-averaged E/N and S/N at beta J = 10 and 100 for N = 16, 20, 24, 28 against the
#   Schwinger-Dyson values, read from code/data/syk_large_N_thermo.csv (rows T = 0.1 and T = 0.01).
#
#     julia 08_ed_vs_sd.jl          reads the caches of 02, 03, 04; writes data_julia/syk_ed_vs_sd.json

isdefined(@__MODULE__, :SYKLib) || include(joinpath(@__DIR__, "syklib.jl"))
using .TMCore
using .SYKLib
using LinearAlgebra
using Statistics
using Printf

const DENSE_SIZES = 8:2:26               # E0 from dense ED (02): N = 8 ... 26
const LANCZOS_SIZES = (28, 30)           # E0 from Lanczos (04)
const LANCZOS_FILE = "syk_lanczos_e0"
const THERMO_SIZES = (16, 20, 24, 28)    # N = 28 only if 03 has run
const COMPARE_BETAS = (10.0, 100.0)
const OFFSET_SIZES = (8, 12, 16, 20, 24) # N mod 8 in {0, 4}: min over blocks vs even block (see e0_table)
const FIT_NMIN = 12
const SD_TABLE = joinpath(dirname(@__DIR__), "code", "data", "syk_large_N_thermo.csv")

"J_eff / J = [(N-1)(N-2)(N-3)/N^3]^(1/2): the coupling with <Tr H^2/(dim N)> = J_eff^2/64."
jeff(N) = sqrt((N - 1) * (N - 2) * (N - 3) / N^3)

function e0_row(N::Integer, energies, method::AbstractString)
    e = collect(Float64, energies) ./ N
    return (N = Int(N), mean = mean(e), err = std(e) / sqrt(length(e)), std = std(e), samples = length(e), method = String(method))
end

"""
Disorder-averaged ground-state energy per Majorana for every N, with two estimators per sample:
E0 = lowest level of both parity blocks (the true ground state) and E0(+) = lowest level of the even block.

For N mod 8 in {2, 6} the blocks are isospectral, so E0 = E0(+).  For N mod 8 in {0, 4} the blocks are not
related by symmetry and E0 = min(E0(+), E0(-)) lies below E0(+).  This N mod 4 wiggle has nothing to do with
1/N, so the extrapolations use either E0(+) or only the GUE sizes.
Returns (rows for E0, rows for E0(+)), ordered by N.
"""
function e0_table()
    rows_min = []
    rows_even = []
    for N in DENSE_SIZES
        d = load_spectra(N)
        d === nothing && continue
        even = [E[1] for E in d.E_even]
        odd = [E[1] for E in d.E_odd]
        push!(rows_min, e0_row(N, min.(even, odd), "dense"))
        push!(rows_even, e0_row(N, even, "dense"))
    end
    lanczos = has_result(LANCZOS_FILE) ? load_result(LANCZOS_FILE) : Dict{Int,Vector{Any}}()
    for N in LANCZOS_SIZES
        results = get(lanczos, N, Any[])
        if length(results) >= 2
            push!(rows_min, e0_row(N, [r.E0 for r in results], "lanczos"))
            push!(rows_even, e0_row(N, [r.E0_even for r in results], "lanczos"))
        end
    end
    return rows_min, rows_even
end

"""
For N mod 8 in {0, 4}: correlation rho of the even- and odd-block ground-state energies, and the offset
(mean E0(+) - mean E0) in sample s.d., against the value sqrt((1 - rho)/pi) of two correlated Gaussians.
"""
function block_minimum_offsets()
    rows = []
    for N in OFFSET_SIZES
        d = load_spectra(N)
        d === nothing && continue
        even = [E[1] for E in d.E_even] ./ N
        odd = [E[1] for E in d.E_odd] ./ N
        rho = cor(even, odd)
        push!(rows, (N = N, ensemble = rmt_class(N).ensemble, samples = length(even), correlation = rho,
                     offset_in_sd = (mean(even) - mean(min.(even, odd))) / std(even),
                     gaussian_offset = sqrt((1 - rho) / pi)))
    end
    return rows
end

"Weighted fit E0/N = e_inf + a/N + b/N^2 (N >= nmin); returns e_inf, a, b with standard errors and chi^2."
function fit_invN(rows; scale::Bool=false, nmin::Integer=FIT_NMIN, gue_only::Bool=false)
    r = [x for x in rows if x.N >= nmin && (!gue_only || mod(x.N, 4) == 2)]
    N = [Float64(x.N) for x in r]
    y = [x.mean for x in r] ./ (scale ? jeff.(N) : 1.0)
    s = [x.err for x in r] ./ (scale ? jeff.(N) : 1.0)
    A = hcat(ones(length(N)), 1 ./ N, 1 ./ N .^ 2)
    Aw = A ./ s                                             # every row divided by its error
    coef = Aw \ (y ./ s)
    cov = inv(Aw' * Aw)
    chi2 = sum(((A * coef .- y) ./ s) .^ 2)
    return (e_inf = coef[1], e_inf_err = sqrt(cov[1, 1]), a = coef[2], a_err = sqrt(cov[2, 2]), b = coef[3],
            b_err = sqrt(cov[3, 3]), chi2 = chi2, dof = length(N) - 3, nmin = nmin, scaled = scale, gue_only = gue_only,
            Ns = [x.N for x in r])
end

"Schwinger-Dyson E/N and S/N at beta J = 10 and 100, from the table written by the Python part 1 (if present)."
function sd_values()
    isfile(SD_TABLE) || return nothing
    _, cols = read_csv(SD_TABLE)
    out = []
    for beta in COMPARE_BETAS
        k = argmin(abs.(cols["beta"] .- beta))
        abs(cols["beta"][k] - beta) < 1e-6 * beta || return nothing
        push!(out, (beta = beta, E = cols["E_per_maj"][k], S = cols["S_per_maj"][k]))
    end
    return out
end

"ED (disorder averaged, all cached samples) at exactly beta J = 10 and 100."
function compare_at_betas()
    out = []
    for N in THERMO_SIZES
        d = load_spectra(N)
        d === nothing && continue
        full = [full_spectrum(d, s) for s in 1:length(d.seeds)]
        th = averaged_thermodynamics(full, collect(COMPARE_BETAS), N)
        push!(out, (N = N, samples = th.samples, beta = th.beta, E = th.E, S = th.S, E_err = th.E_err, S_err = th.S_err))
    end
    return out
end

function main_ed_vs_sd()
    rows_min, rows_even = e0_table()
    fits = Dict{String,Any}()
    if count(r -> r.N >= 14 && mod(r.N, 4) == 2, rows_min) >= 4
        fits["GUE_sizes"] = fit_invN(rows_min; nmin=14, gue_only=true)
        fits["GUE_sizes_Jeff"] = fit_invN(rows_min; nmin=14, gue_only=true, scale=true)
    end
    if count(r -> r.N >= FIT_NMIN, rows_min) >= 4
        fits["all_N_ge12_even_block"] = fit_invN(rows_even)
        fits["all_N_ge12_min"] = fit_invN(rows_min)
    end
    @printf("%3s %-8s %7s %9s %8s %9s %8s %12s\n", "N", "method", "samples", "E0/N", "s.e.", "E0(+)/N", "s.e.", "E0/(N J_eff)")
    for (r_even, r_min) in zip(rows_even, rows_min)
        @printf("%3d %-8s %7d %9.5f %8.5f %9.5f %8.5f %12.5f\n", r_min.N, r_min.method, r_min.samples, r_min.mean,
                r_min.err, r_even.mean, r_even.err, r_min.mean / jeff(r_min.N))
    end
    for name in sort(collect(keys(fits)))
        f = fits[name]
        @printf("  fit %-22s: e_inf = %.5f +- %.5f  (a=%.4f, b=%.3f, chi2/dof = %.1f/%d)   SD: %.8f\n", name, f.e_inf,
                f.e_inf_err, f.a, f.b, f.chi2, f.dof, E0_LARGE_N)
    end
    offsets = block_minimum_offsets()
    println("  min over blocks vs even block (N mod 8 in {0, 4}):")
    for o in offsets
        @printf("    N=%2d (%s): block correlation %+.3f, offset %.3f s.d. (correlated Gaussians: %.3f)\n", o.N,
                o.ensemble, o.correlation, o.offset_in_sd, o.gaussian_offset)
    end
    lowT = compare_at_betas()
    lowT_SD = sd_values()
    println("  ED vs SD at exactly the same beta J (E/N and S/N at beta J = 10, then at 100):")
    for v in lowT
        @printf("  ED N=%-3d %14.5f %14.4f %14.5f %14.4f\n", v.N, v.E[1], v.S[1], v.E[2], v.S[2])
    end
    if lowT_SD !== nothing
        @printf("  SD       %14.5f %14.4f %14.5f %14.4f\n", lowT_SD[1].E, lowT_SD[1].S, lowT_SD[2].E, lowT_SD[2].S)
    end
    path = save_result("syk_ed_vs_sd", (E0_rows = rows_min, E0_even_rows = rows_even, fits = fits,
                                       block_minimum_offsets = offsets, lowT = lowT, lowT_SD = lowT_SD, E0_SD = E0_LARGE_N))
    println("wrote ", path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_ed_vs_sd()
end
