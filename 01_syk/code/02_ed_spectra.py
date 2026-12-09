"""02 - Exact diagonalisation of Majorana SYK_4 for N = 8 ... 26, averaged over disorder samples.

Each disorder sample s at size N (seed 10 000 N + s) is diagonalised exactly, separately in the two
fermion-parity blocks (dimension 2^(N/2-1) each).  For each N the summary contains
  * E0/N, the lowest level of both blocks (mean, sample s.d., standard error)
  * Tr H^2/(dim N) against its exact disorder average (N-1)(N-2)(N-3)/(64 N^3)
  * the N mod 8 checks: degeneracy inside each block (sample 0), isospectral blocks for N mod 8 = 2, 6
  * the moment ratio <m4>/<m2>^2 (m_k = Tr H^k / dim) against Wick's 2 + eta_N
  * disorder-averaged canonical E/N, S/N, C/N on a grid of beta J (0 = infinite temperature)

Writes
  data/syk_spectra_N{N}.npz      spectra of every sample (cache: reused and extended by later runs)
  data/syk_ed_summary.json       the summary above
  slides/figures/syk_dos.pdf     disorder-averaged density of states
Cost (2 threads): ~6 min idle, 12 min measured on the shared machine (N = 24: 3 min, N = 26: 7 min); ~2 s when cached.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from syklib import (E0_LARGE_N, averaged_thermodynamics, check_threads, eta_commute, full_spectrum,
                    mean_second_moment_exact, rmt_class, save_json, savefig, spectra)
from tmcore import ed, style

# Run plan: disorder samples per N.  To scale up, raise the numbers; cached samples are reused and extended.
SAMPLES = {8: 400, 10: 400, 12: 400, 14: 300, 16: 200, 18: 200, 20: 200, 22: 100, 24: 40, 26: 12}
BETAS = np.r_[0.0, np.logspace(-1.5, np.log10(300.0), 90)]      # beta J grid of the thermodynamics
DOS_SIZES = {16: "sky", 20: "syk", 24: "theory"}                   # density-of-states figure: N -> colour


def moment_ratio(full_spectra) -> dict:
    """Fourth-moment ratio of the spectrum, with m_k = Tr H^k / dim of each sample.

    ratio = <m4> / <m2>^2 (ratio of disorder averages; Wick's theorem predicts exactly 2 + eta_N for Gaussian
    couplings), with a jackknife standard error.  per_sample_mean = <m4 / m2^2> is a different quantity (the mean
    kurtosis of single samples); it lies below 2 + eta_N at small N."""
    m2 = np.array([np.mean(E**2) for E in full_spectra])
    m4 = np.array([np.mean(E**4) for E in full_spectra])
    n = m2.size
    leave_one_out = ((m4.sum() - m4) / (n - 1)) / ((m2.sum() - m2) / (n - 1)) ** 2
    jackknife_err = np.sqrt((n - 1) / n * np.sum((leave_one_out - leave_one_out.mean()) ** 2))
    return dict(ratio=m4.mean() / m2.mean() ** 2, ratio_err=jackknife_err, per_sample_mean=np.mean(m4 / m2**2))


def parity_block_checks(N: int, d: dict) -> dict:
    """The N mod 8 rule on the computed spectra.

    (i) Sample 0, both blocks: levels inside a block are simple for GOE and GUE and come in Kramers pairs for GSE
        (checked inside each block: levels of two unrelated blocks may coincide by accident).
    (ii) GUE sizes: max |E_even - E_odd| over the samples whose odd block was diagonalised (None if it was copied
        for every sample; see syklib.spectra)."""
    cls = rmt_class(N)
    block_degeneracies = [ed.unique_levels(d[key][0])[1] for key in ("E_even", "E_odd")]
    if not all(np.all(g == cls["block_degeneracy"]) for g in block_degeneracies):
        raise RuntimeError(f"N={N}: level degeneracies inside a parity block differ from the {cls['ensemble']} rule")
    max_difference, n_checked = None, 0
    if cls["isospectral_blocks"]:
        computed = d["odd_computed"].astype(bool)
        n_checked = int(computed.sum())
        if n_checked:
            max_difference = float(np.max(np.abs(d["E_even"][computed] - d["E_odd"][computed])))
    return dict(block_degeneracy_counts=np.bincount(block_degeneracies[0]),
                full_degeneracy_counts=np.bincount(ed.unique_levels(full_spectrum(d, 0))[1]),
                max_block_difference=max_difference, isospectral_samples_checked=n_checked)


def summarise(N: int, d: dict) -> dict:
    n_samples = d["E_even"].shape[0]
    full = [full_spectrum(d, s) for s in range(n_samples)]
    e0 = np.array([E[0] for E in full]) / N               # ground-state energy per Majorana of each sample
    m2 = d["second_moment"] / N                            # Tr H^2 / (dim N) of each sample
    moments = moment_ratio(full)
    thermo = averaged_thermodynamics(full, BETAS, N)
    return dict(N=N, samples=n_samples, block_dim=int(d["E_even"].shape[1]), rmt=rmt_class(N),
                E0_mean=e0.mean(), E0_std=e0.std(ddof=1), E0_err=e0.std(ddof=1) / np.sqrt(n_samples),
                m2_mean=m2.mean(), m2_exact=mean_second_moment_exact(N),
                **parity_block_checks(N, d),
                moment_ratio=moments["ratio"], moment_ratio_err=moments["ratio_err"],
                moment_ratio_per_sample_mean=moments["per_sample_mean"], moment_ratio_wick=2 + eta_commute(N),
                seconds=float(d["seconds"]),
                beta=thermo["beta"], E=thermo["E"], S=thermo["S"], C=thermo["C"],
                E_err=thermo["E_err"], S_err=thermo["S_err"], C_err=thermo["C_err"])


def print_summary(summary: dict) -> None:
    print(f"{'N':>3} {'class':5} {'samples':>7} {'E0/N':>9} {'s.e.':>8}  {'TrH2/(dim N)':>12} {'exact':>9}"
          f"  {'<m4>/<m2>^2':>11} {'s.e.':>7} {'Wick':>7}  isospectral blocks")
    for N, s in summary.items():
        if s["rmt"]["isospectral_blocks"]:
            n_checked = s["isospectral_samples_checked"]
            iso = (f"max|E_even-E_odd| = {s['max_block_difference']:.1e} ({n_checked} sample{'s' * (n_checked != 1)})"
                   if s["max_block_difference"] is not None else "assumed (odd blocks copied)")
        else:
            iso = "-"
        print(f"{N:3d} {s['rmt']['ensemble']:5} {s['samples']:7d} {s['E0_mean']:9.5f} {s['E0_err']:8.5f}"
              f"  {s['m2_mean']:12.6f} {s['m2_exact']:9.6f}  {s['moment_ratio']:11.4f} {s['moment_ratio_err']:7.4f}"
              f" {s['moment_ratio_wick']:7.4f}  {iso}")


def dos_figure(spec: dict):
    """Disorder-averaged density of states of E/N against a Gaussian with the exact second moment
    (log scale: the edge of the spectrum lies near the large-N E0/N)."""
    style.use()
    fig, ax = plt.subplots(figsize=style.HALF)
    bins = np.linspace(-0.056, 0.056, 113)
    x = np.linspace(-0.056, 0.056, 400)
    for N, colour_key in DOS_SIZES.items():
        colour = style.COLORS[colour_key]
        d = spec[N]
        E = np.concatenate([full_spectrum(d, s) for s in range(d["E_even"].shape[0])]) / N
        density, edges = np.histogram(E, bins=bins, density=True)
        ax.step(0.5 * (edges[1:] + edges[:-1]), density, where="mid", color=colour, lw=1.0, label=f"$N={N}$")
        var = mean_second_moment_exact(N) / N          # Var(E/N) = <Tr H^2 / dim> / N^2
        ax.plot(x, np.exp(-x**2 / (2 * var)) / np.sqrt(2 * np.pi * var), color=colour, lw=0.7, ls=":")
    ax.axvline(E0_LARGE_N, color=style.COLORS["kt"], ls="--", lw=1.0, label=r"large-$N$ $E_0/N$")
    ax.set_yscale("log")
    ax.set_ylim(3e-2, 80)
    ax.set_xlim(-0.056, 0.056)
    ax.set_xlabel(r"$E/N$  ($J=1$)")
    ax.set_ylabel(r"$\rho(E/N)$ (normalised)")
    ax.legend(loc="lower center", handlelength=1.4, fontsize=7)
    savefig(fig, "syk_dos.pdf")
    plt.close(fig)


def main():
    check_threads()
    spec = {N: spectra(N, n) for N, n in SAMPLES.items()}
    summary = {N: summarise(N, d) for N, d in spec.items()}
    print_summary(summary)
    save_json("syk_ed_summary.json", summary)
    dos_figure(spec)


if __name__ == "__main__":
    main()
