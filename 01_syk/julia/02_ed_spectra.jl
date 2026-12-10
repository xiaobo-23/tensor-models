# 02 - Exact diagonalisation of Majorana SYK_4 for N = 8 ... 26, averaged over disorder samples.
# Julia version of code/02_ed_spectra.py (without the density-of-states figure).
#
# Each disorder sample s at size N (seed 10 000 N + s) is diagonalised exactly, separately in the two
# fermion-parity blocks (dimension 2^(N/2-1) each).  For each N the summary contains
#   * E0/N, the lowest level of both blocks (mean, sample s.d., standard error)
#   * Tr H^2/(dim N) against its exact disorder average (N-1)(N-2)(N-3)/(64 N^3)
#   * the N mod 8 checks: degeneracy inside each block (sample 0), isospectral blocks for N mod 8 = 2, 6
#   * the moment ratio <m4>/<m2>^2 (m_k = Tr H^k / dim) against Wick's 2 + eta_N
#   * disorder-averaged canonical E/N, S/N, C/N on a grid of beta J (0 = infinite temperature)
#
#     julia 02_ed_spectra.jl            the full plan, N = 8 ... 26 (N = 24 and 26 take minutes per sample)
#     julia 02_ed_spectra.jl 20         only N <= 20 (about a minute)
#
# Writes data_julia/syk_spectra_N{N}.jls (cache: reused and extended by later runs) and syk_ed_summary.json.

isdefined(@__MODULE__, :SYKLib) || include(joinpath(@__DIR__, "syklib.jl"))
using .TMCore
using .SYKLib
using LinearAlgebra
using Statistics
using Printf

# Run plan: disorder samples per N.  To scale up, raise the numbers; cached samples are reused and extended.
const SAMPLES = [8 => 400, 10 => 400, 12 => 400, 14 => 300, 16 => 200, 18 => 200, 20 => 200, 22 => 100, 24 => 40, 26 => 12]
const SUMMARY_BETAS = vcat(0.0, 10 .^ range(-1.5, log10(300.0), length=90))      # beta J grid of the thermodynamics

"""
Fourth-moment ratio of the spectrum, with m_k = Tr H^k / dim of each sample.

ratio = <m4> / <m2>^2 (ratio of disorder averages; Wick's theorem predicts exactly 2 + eta_N for Gaussian
couplings), with a jackknife standard error.  per_sample_mean = <m4 / m2^2> is a different quantity (the
mean kurtosis of single samples); it lies below 2 + eta_N at small N.
"""
function spectral_moment_ratio(full_spectra)
    m2 = [mean(E .^ 2) for E in full_spectra]
    m4 = [mean(E .^ 4) for E in full_spectra]
    n = length(m2)
    leave_one_out = ((sum(m4) .- m4) ./ (n - 1)) ./ ((sum(m2) .- m2) ./ (n - 1)) .^ 2
    jackknife_err = sqrt((n - 1) / n * sum((leave_one_out .- mean(leave_one_out)) .^ 2))
    return (ratio = mean(m4) / mean(m2)^2, ratio_err = jackknife_err, per_sample_mean = mean(m4 ./ m2 .^ 2))
end

"How many levels have degeneracy 0, 1, 2, ... (like numpy.bincount)."
degeneracy_counts(degeneracies) = [count(==(k), degeneracies) for k in 0:maximum(degeneracies)]

"""
The N mod 8 rule on the computed spectra.

(i) Sample 0, both blocks: levels inside a block are simple for GOE and GUE and come in Kramers pairs for
    GSE (checked inside each block: levels of two unrelated blocks may coincide by accident).
(ii) GUE sizes: max |E_even - E_odd| over the samples whose odd block was diagonalised (`nothing` if it was
    copied for every sample; see SYKLib.spectra).
"""
function parity_block_checks(N::Integer, d)
    cls = rmt_class(N)
    block_degeneracies = [unique_levels(E)[2] for E in (d.E_even[1], d.E_odd[1])]
    if !all(all(g .== cls.block_degeneracy) for g in block_degeneracies)
        error("N=$(N): level degeneracies inside a parity block differ from the $(cls.ensemble) rule")
    end
    max_difference = nothing
    n_checked = 0
    if cls.isospectral_blocks
        computed = findall(d.odd_computed)
        n_checked = length(computed)
        if n_checked > 0
            max_difference = maximum(maximum(abs.(d.E_even[s] .- d.E_odd[s])) for s in computed)
        end
    end
    return (block_degeneracy_counts = degeneracy_counts(block_degeneracies[1]),
            full_degeneracy_counts = degeneracy_counts(unique_levels(full_spectrum(d, 1))[2]),
            max_block_difference = max_difference, isospectral_samples_checked = n_checked)
end

function summarise(N::Integer, d)
    n_samples = length(d.seeds)
    full = [full_spectrum(d, s) for s in 1:n_samples]
    e0 = [E[1] for E in full] ./ N                         # ground-state energy per Majorana of each sample
    m2 = d.second_moment ./ N                              # Tr H^2 / (dim N) of each sample
    moments = spectral_moment_ratio(full)
    thermo = averaged_thermodynamics(full, SUMMARY_BETAS, N)
    head = (N = N, samples = n_samples, block_dim = length(d.E_even[1]), rmt = rmt_class(N),
            E0_mean = mean(e0), E0_std = std(e0), E0_err = std(e0) / sqrt(n_samples),
            m2_mean = mean(m2), m2_exact = mean_second_moment_exact(N))
    tail = (moment_ratio = moments.ratio, moment_ratio_err = moments.ratio_err,
            moment_ratio_per_sample_mean = moments.per_sample_mean, moment_ratio_wick = 2 + eta_commute(N),
            seconds = d.seconds, beta = thermo.beta, E = thermo.E, S = thermo.S, C = thermo.C,
            E_err = thermo.E_err, S_err = thermo.S_err, C_err = thermo.C_err)
    return merge(head, parity_block_checks(N, d), tail)
end

function print_summary(summary)
    @printf("%3s %-5s %7s %9s %8s  %12s %9s  %11s %7s %7s  isospectral blocks\n", "N", "class", "samples", "E0/N",
            "s.e.", "TrH2/(dim N)", "exact", "<m4>/<m2>^2", "s.e.", "Wick")
    for s in summary
        iso = "-"
        if s.rmt.isospectral_blocks
            if s.max_block_difference === nothing
                iso = "assumed (odd blocks copied)"
            else
                iso = @sprintf("max|E_even-E_odd| = %.1e (%d sample%s)", s.max_block_difference,
                               s.isospectral_samples_checked, s.isospectral_samples_checked == 1 ? "" : "s")
            end
        end
        @printf("%3d %-5s %7d %9.5f %8.5f  %12.6f %9.6f  %11.4f %7.4f %7.4f  %s\n", s.N, s.rmt.ensemble, s.samples,
                s.E0_mean, s.E0_err, s.m2_mean, s.m2_exact, s.moment_ratio, s.moment_ratio_err, s.moment_ratio_wick, iso)
    end
end

function main_spectra(n_max::Integer=26)
    check_threads()
    summary = []
    for (N, n) in SAMPLES
        N <= n_max || continue
        push!(summary, summarise(N, spectra(N, n)))
    end
    print_summary(summary)
    path = save_result("syk_ed_summary", summary)
    println("wrote ", path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_spectra(isempty(ARGS) ? 26 : parse(Int, ARGS[1]))
end
