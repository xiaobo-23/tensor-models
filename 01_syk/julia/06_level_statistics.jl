# 06 - Spectral statistics of SYK_4: the N mod 8 rule, adjacent-gap ratios and the spectral form factor.
# Julia version of code/06_level_statistics.py (without the figures).
#
# * <r~> with r~_n = min(s_n, s_{n+1}) / max(s_n, s_{n+1}) (s_n: gaps between distinct levels) in ONE parity
#   block, central half of the spectrum, exact degeneracies removed, averaged over disorder: GOE / GUE / GSE
#   for N mod 8 = 0 / {2, 6} / 4.  For GUE sizes only the even blocks enter (the odd blocks have the same levels).
# * Disorder-averaged spectral form factor g(t) = <|Z(beta + i t)|^2> / <Z(beta)>^2 at N = 24, its late-time
#   plateau sum_k d_k^2 e^{-2 beta E_k} / <Z(beta)>^2 (d_k: degeneracies) and the Heisenberg time.
#
#     julia 06_level_statistics.jl          reads data_julia/syk_spectra_N*.jls (02, 03), writes syk_levelstats.json
#     julia 06_level_statistics.jl 20       form factor at N = 20 instead of 24 (if N = 24 has not been run)

isdefined(@__MODULE__, :SYKLib) || include(joinpath(@__DIR__, "syklib.jl"))
using .TMCore
using .SYKLib
using Statistics
using Printf

const R_STAT_SIZES = 12:2:28
const SFF_BETAS = (0.0, 5.0)
const SFF_TIMES = exp.(range(log(0.1), log(3e5), length=700))
const SMOOTH_POINTS = 9                 # running average of log g over 9 log-spaced times (dip, plateau)
const PLATEAU_FRACTION = 0.9            # "plateau reached" = smoothed g(t) >= 90 % of the plateau
const RHO0_HALF_WIDTH = 0.1             # density of states at E = 0 from the levels with |E| < 0.1 J

"r~ for consecutive gaps of the distinct levels of one block, central `window` fraction of the spectrum."
function gap_ratios(E; window::Real=0.5)
    levels = unique_levels(E)[1]
    n = length(levels)
    lo = floor(Int, n * (1 - window) / 2)
    hi = floor(Int, n * (1 + window) / 2)
    gaps = diff(levels[lo+1:hi])
    return min.(gaps[2:end], gaps[1:end-1]) ./ max.(gaps[2:end], gaps[1:end-1])
end

"Parity blocks entering the level statistics: both if they are unrelated, only the even ones if isospectral."
function blocks_for_statistics(N::Integer, d)
    return rmt_class(N).isospectral_blocks ? copy(d.E_even) : vcat(d.E_even, d.E_odd)
end

"Surmise of Atas et al. (2013) for P(r~), Dyson index b = 1, 2, 4."
function surmise(r::Real, dyson_beta::Integer)
    z = dyson_beta == 1 ? 8 / 27 : dyson_beta == 2 ? 4 * pi / (81 * sqrt(3)) : 4 * pi / (729 * sqrt(3))
    return 2 * (r + r^2)^dyson_beta / (1 + r + r^2)^(1 + 1.5 * dyson_beta) / z
end

"Disorder-averaged <r~> per N: mean over blocks of the block averages, with its standard error."
function r_vs_N(sizes=R_STAT_SIZES)
    rows = []
    for N in sizes
        d = load_spectra(N)
        d === nothing && continue
        per_block = [mean(gap_ratios(E)) for E in blocks_for_statistics(N, d)]
        cls = rmt_class(N)
        r_err = length(per_block) > 1 ? std(per_block) / sqrt(length(per_block)) : NaN
        push!(rows, (N = N, ensemble = cls.ensemble, r = mean(per_block), r_err = r_err, n_blocks = length(per_block),
                     r_ref = cls.r_ref))
        @printf("  N=%2d (%s): <r~> = %.4f +- %.4f  [%.4f]  (%d blocks)\n", N, cls.ensemble, mean(per_block), r_err,
                cls.r_ref, length(per_block))
    end
    return rows
end

"g(t) = <|Z(beta + i t)|^2> / <Z(beta)>^2 averaged over all cached samples, and its plateau, for each beta."
function spectral_form_factor(N::Integer; betas=SFF_BETAS, times=SFF_TIMES)
    d = load_spectra(N)
    n_samples = length(d.seeds)
    full = [full_spectrum(d, s) for s in 1:n_samples]
    levels = [unique_levels(E) for E in full]
    g = Vector{Float64}[]
    plateau = Float64[]
    for beta in betas
        abs_Z_squared = zeros(length(times))
        Z_beta = 0.0
        for E in full
            weights = exp.(-beta .* E)
            for (k, t) in enumerate(times)
                abs_Z_squared[k] += abs2(sum(weights .* cis.(-t .* E)))
            end
            Z_beta += sum(weights)
        end
        mean_Z = Z_beta / n_samples
        push!(g, (abs_Z_squared ./ n_samples) ./ mean_Z^2)
        push!(plateau, mean(sum(deg .^ 2 .* exp.(-2 * beta .* lev)) for (lev, deg) in levels) / mean_Z^2)
    end
    return (N = N, t = collect(times), samples = n_samples, betas = collect(betas), g = g, plateau = plateau)
end

"Running average of log y over k neighbouring (log-spaced) times; edges handled by repetition."
function smooth_log(y; k::Integer=SMOOTH_POINTS)
    logy = log.(y)
    n = length(logy)
    h = div(k, 2)
    return exp.([mean(logy[clamp(i + j, 1, n)] for j in -h:h) for i in 1:n])
end

"Dip of the smoothed beta = 0 form factor and the first later time at which it reaches 90 % of the plateau."
function dip_and_plateau(sff)
    g = smooth_log(sff.g[1])
    i_dip = argmin(g)
    reached = findfirst(>=(PLATEAU_FRACTION * sff.plateau[1]), g[i_dip:end])
    reached === nothing && error("the form factor never reaches 90 % of its plateau: extend SFF_TIMES")
    return (t_dip = sff.t[i_dip], g_dip = g[i_dip], t_plateau = sff.t[i_dip+reached-1])
end

"""
Density of states at E = 0 (full spectrum, all samples) and t_H = 2 pi rho_block(0) of one parity block
(each block holds half of the levels).
"""
function heisenberg_time_one_block(N::Integer)
    d = load_spectra(N)
    counts = [count(e -> abs(e) < RHO0_HALF_WIDTH, full_spectrum(d, s)) for s in 1:length(d.seeds)]
    rho0 = mean(counts) / (2 * RHO0_HALF_WIDTH)
    return rho0, 2 * pi * rho0 / 2
end

function main_level_statistics(sff_N::Integer=24)
    rows = r_vs_N()
    sff = spectral_form_factor(sff_N)
    dip = dip_and_plateau(sff)
    dim = 2^div(sff_N, 2)
    @printf("  SFF N=%d (%d samples): plateau(beta=0) = %.3e (1/2^%d = %.3e), dip g = %.1e near Jt ~ %.0f, plateau reached (90 %%) at Jt ~ %.0f\n",
            sff_N, sff.samples, sff.plateau[1], div(sff_N, 2), 1 / dim, dip.g_dip, dip.t_dip, dip.t_plateau)
    rho0, t_H = heisenberg_time_one_block(sff_N)
    @printf("  N=%d: rho(E=0) = %.0f levels per unit energy -> t_H(one block) = 2 pi rho/2 = %.0f\n", sff_N, rho0, t_H)
    path = save_result("syk_levelstats", (r_vs_N = rows,
        sff = (N = sff.N, samples = sff.samples, plateau_beta0 = sff.plateau[1], plateau_beta5 = sff.plateau[2],
               t_dip_beta0 = dip.t_dip, g_dip_beta0 = dip.g_dip, t_plateau_beta0 = dip.t_plateau, rho0 = rho0, t_H_block = t_H)))
    save_result("syk_sff_N$(sff_N)", sff)
    println("wrote ", path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_level_statistics(isempty(ARGS) ? 24 : parse(Int, ARGS[1]))
end
