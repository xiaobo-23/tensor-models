"""08 - Finite N (exact diagonalisation) versus large N (Schwinger-Dyson) for SYK_4.

* Thermodynamics: disorder-averaged E(T)/N and S(T)/N for N = 16, 20, 24 (+ 28 if 03 has run) against the SD
  solution.  They agree only for T >~ 0.3 J (up to the (1-1/N)(1-2/N)(1-3/N) factor in Tr H^2).  At beta J = 10
  the N = 24 values still differ by 6 % (E) and 11 % (S); at low T the finite-N entropy collapses towards 0
  (S0 = 0.2324 needs N -> infinity first).  The point comparisons use exactly the same beta for ED and SD.
* Ground state: E0/N versus 1/N for N = 8 ... 30 (dense ED for N <= 26 from 02, Lanczos for N = 28, 30 from 04)
  and its extrapolation, both in units of J and in the "moment-matched" units J_eff = J [(N-1)(N-2)(N-3)/N^3]^(1/2)
  for which Tr H^2 / (dim N) equals its large-N value J^2/64 on average.

Reads data/syk_ed_summary.json (02), syk_spectra_N*.npz (02, 03), syk_lanczos_e0.json (04), syk_sd_thermo.json (05).
Writes data/syk_ed_vs_sd.json, figures syk_ed_vs_sd.pdf, syk_e0_vs_invN.pdf.   Cost: ~10 s.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from syklib import (DATA, E0_LARGE_N, ENSEMBLE_COLORS, S0_LARGE_N, averaged_thermodynamics, first_samples,
                    full_spectrum, load_json, load_spectra, rmt_class, save_json, savefig)
from tmcore import style

DENSE_SIZES = range(8, 28, 2)            # E0 from dense ED (02): N = 8 ... 26
LANCZOS_SIZES = (28, 30)                 # E0 from Lanczos (04)
LANCZOS_FILE = "syk_lanczos_e0.json"
THERMO_SIZES = (16, 20, 24, 28)          # thermodynamic curves; N = 28 only if 03 has run
COMPARE_BETAS = (10.0, 100.0)            # ED vs SD at exactly these beta J (must lie on the SD scan grid)
OFFSET_SIZES = (8, 12, 16, 20, 24)       # N mod 8 in {0, 4}: min over blocks vs even block (see e0_table)
FIT_NMIN = 12
CURVE_COLOURS = {16: style.COLORS["sky"], 20: style.COLORS["syk"], 24: "#1B3A6B", 28: style.COLORS["kt"]}


def jeff(N):
    """J_eff / J = [(N-1)(N-2)(N-3)/N^3]^(1/2): the coupling with <Tr H^2/(dim N)> = J_eff^2/64."""
    return np.sqrt((N - 1) * (N - 2) * (N - 3) / N**3)


def _row(N, energies, method):
    e = np.asarray(energies, float) / N
    return dict(N=N, mean=e.mean(), err=e.std(ddof=1) / np.sqrt(e.size), std=e.std(ddof=1), samples=int(e.size),
                method=method)


def e0_table():
    """Disorder-averaged ground-state energy per Majorana for every N, with two estimators per sample:
    E0 = lowest level of both parity blocks (the true ground state) and E0(+) = lowest level of the even block.

    For N mod 8 in {2, 6} the blocks are isospectral, so E0 = E0(+).  For N mod 8 in {0, 4} the blocks are not
    related by symmetry and E0 = min(E0(+), E0(-)) lies below E0(+).  The two block ground states are correlated
    (they share the couplings), so the offset is smaller than the 1/sqrt(pi) = 0.56 sample s.d. of two independent
    Gaussians and shrinks with N; block_minimum_offsets() measures it.  This N mod 4 wiggle has nothing to do with
    1/N, so the extrapolations use either E0(+) or only the GUE sizes."""
    rows_min, rows_even = {}, {}
    for N in DENSE_SIZES:
        d = load_spectra(N)
        if d is None:
            continue
        rows_min[N] = _row(N, np.minimum(d["E_even"][:, 0], d["E_odd"][:, 0]), "dense")
        rows_even[N] = _row(N, d["E_even"][:, 0], "dense")
    lanczos = load_json(LANCZOS_FILE) if (DATA / LANCZOS_FILE).exists() else {}
    for N in LANCZOS_SIZES:
        results = lanczos.get(str(N), [])
        if len(results) >= 2:
            rows_min[N] = _row(N, [r["E0"] for r in results], "lanczos")
            rows_even[N] = _row(N, [r["E0_blocks"]["0"] for r in results], "lanczos")
    return [rows_min[N] for N in sorted(rows_min)], [rows_even[N] for N in sorted(rows_even)]


def block_minimum_offsets() -> list:
    """For N mod 8 in {0, 4}: correlation rho of the even- and odd-block ground-state energies, and the offset
    (mean E0(+) - mean E0) in sample s.d., against the Gaussian value sqrt((1 - rho)/pi)."""
    rows = []
    for N in OFFSET_SIZES:
        d = load_spectra(N)
        if d is None:
            continue
        even, odd = d["E_even"][:, 0] / N, d["E_odd"][:, 0] / N
        rho = np.corrcoef(even, odd)[0, 1]
        rows.append(dict(N=N, ensemble=rmt_class(N)["ensemble"], samples=even.size, correlation=rho,
                         offset_in_sd=(even.mean() - np.minimum(even, odd).mean()) / even.std(ddof=1),
                         gaussian_offset=np.sqrt((1 - rho) / np.pi)))
    return rows


def fit_invN(rows, scale=False, nmin=FIT_NMIN, gue_only=False):
    """Weighted fit E0/N = e_inf + a/N + b/N^2 (N >= nmin); returns e_inf and its standard error."""
    r = [x for x in rows if x["N"] >= nmin and (not gue_only or x["N"] % 4 == 2)]
    N = np.array([x["N"] for x in r], float)
    y = np.array([x["mean"] for x in r]) / (jeff(N) if scale else 1.0)
    s = np.array([x["err"] for x in r]) / (jeff(N) if scale else 1.0)
    A = np.vstack([np.ones_like(N), 1 / N, 1 / N**2]).T
    W = 1 / s
    coef, *_ = np.linalg.lstsq(A * W[:, None], y * W, rcond=None)
    cov = np.linalg.inv((A * W[:, None]).T @ (A * W[:, None]))
    chi2 = float(np.sum(((A @ coef - y) / s) ** 2))
    return dict(e_inf=coef[0], e_inf_err=float(np.sqrt(cov[0, 0])), a=coef[1], a_err=float(np.sqrt(cov[1, 1])),
                b=coef[2], b_err=float(np.sqrt(cov[2, 2])), chi2=chi2, dof=len(N) - 3,
                nmin=nmin, scaled=scale, gue_only=gue_only, Ns=[int(n) for n in N])


def thermo_spectra(N: int, summary: dict) -> list | None:
    """Full spectra behind the ED thermodynamics at size N: the samples summarised by 02, or all cached samples
    for N = 28 (from 03)."""
    d = load_spectra(N)
    if d is None:
        return None
    if str(N) in summary:
        d = first_samples(d, summary[str(N)]["samples"])
    return [full_spectrum(d, s) for s in range(d["E_even"].shape[0])]


def thermo_curves(summary: dict) -> dict:
    """E/N and S/N on the beta grid of 02 for every N in THERMO_SIZES that has data."""
    curves = {}
    beta_grid = np.array(summary["24"]["beta"])
    for N in THERMO_SIZES:
        if str(N) in summary:
            s = summary[str(N)]
            curves[N] = dict(beta=np.array(s["beta"]), E=np.array(s["E"]), S=np.array(s["S"]), samples=s["samples"])
        else:
            spectra_N = thermo_spectra(N, summary)
            if spectra_N is not None:
                th = averaged_thermodynamics(spectra_N, beta_grid, N)
                curves[N] = dict(beta=beta_grid, E=th["E"], S=th["S"], samples=th["samples"])
    return curves


def compare_at_betas(summary: dict, sd_scan: dict) -> tuple[dict, dict]:
    """ED (disorder averaged, from the cached spectra) and SD at exactly the same beta J in COMPARE_BETAS."""
    sd_beta = np.asarray(sd_scan["beta"])
    sd_at = {}
    for beta in COMPARE_BETAS:
        k = int(np.argmin(np.abs(sd_beta - beta)))
        if abs(sd_beta[k] - beta) > 1e-9 * beta:
            raise ValueError(f"beta J = {beta:g} is not on the SD scan grid of 05_sd_thermo.py")
        sd_at[f"beta_{beta:g}"] = dict(beta=beta, E=sd_scan["E"][k], S=sd_scan["S"][k])
    ed_at = {}
    for N in THERMO_SIZES:
        spectra_N = thermo_spectra(N, summary)
        if spectra_N is None:
            continue
        th = averaged_thermodynamics(spectra_N, COMPARE_BETAS, N)
        ed_at[N] = {f"beta_{beta:g}": dict(beta=beta, E=th["E"][i], S=th["S"][i], E_err=th["E_err"][i],
                                            S_err=th["S_err"][i])
                    for i, beta in enumerate(COMPARE_BETAS)}
        ed_at[N]["samples"] = th["samples"]
    return ed_at, sd_at


def fig_thermodynamics(curves: dict, sd_scan: dict):
    style.use()
    fig, axs = plt.subplots(1, 2, figsize=style.FULL)
    T_sd = 1 / np.asarray(sd_scan["beta"])
    for ax, key in zip(axs, ("E", "S")):
        for N, c in curves.items():
            ax.plot(1 / c["beta"][1:], c[key][1:], color=CURVE_COLOURS[N], lw=1.0, label=f"ED $N={N}$")
        ax.plot(T_sd, sd_scan[key], color=style.COLORS["theory"], ls="--", lw=1.0, label=r"SD ($N\to\infty$)")
        ax.set_xscale("log")
        ax.set_xlim(3.3e-3, 3)
        ax.set_xlabel(r"$T/J$")
    axs[0].axhline(E0_LARGE_N, color=style.COLORS["grey"], ls=":", lw=0.8)
    axs[0].set_ylabel(r"$E/N$")
    axs[0].set_ylim(-0.05, 0.0)
    axs[0].legend(loc="upper left", fontsize=6.5)
    axs[1].axhline(S0_LARGE_N, color=style.COLORS["grey"], ls=":", lw=0.8)
    axs[1].text(4e-3, 0.243, rf"$S_0={S0_LARGE_N:.4f}$", fontsize=7, color=style.COLORS["grey"])
    axs[1].axhline(0.5 * np.log(2), color=style.COLORS["grey"], ls=":", lw=0.8)
    axs[1].text(4e-3, 0.325, r"$\frac{1}{2}\log 2$", fontsize=7, color=style.COLORS["grey"])
    axs[1].set_ylabel(r"$S/N$")
    axs[1].set_ylim(0, 0.37)
    savefig(fig, "syk_ed_vs_sd.pdf")
    plt.close(fig)


def fig_e0_vs_invN(rows_min: list, gue_fit: dict):
    style.use()
    fig, ax = plt.subplots(figsize=style.HALF)
    for ensemble, colour in ENSEMBLE_COLORS.items():
        rows = [r for r in rows_min if rmt_class(r["N"])["ensemble"] == ensemble]
        ax.errorbar([1 / r["N"] for r in rows], [r["mean"] for r in rows], yerr=[r["err"] for r in rows], fmt="o",
                    ms=3.2, color=colour, lw=0.8, capsize=1.2, label=ensemble)
    x = np.linspace(0, 1 / 14, 100)
    ax.plot(x, gue_fit["e_inf"] + gue_fit["a"] * x + gue_fit["b"] * x**2, color=style.COLORS["kt"], lw=0.8)
    ax.plot([0], [E0_LARGE_N], "*", ms=8, color=style.COLORS["theory"], label=r"SD $N=\infty$")
    ax.set_xlabel(r"$1/N$")
    ax.set_ylabel(r"$E_0/N$  ($J=1$)")
    ax.set_xlim(-0.004, 0.13)
    ax.set_ylim(-0.0505, -0.0395)
    ax.legend(loc="upper right", fontsize=6.5, ncol=2, columnspacing=0.8, handletextpad=0.3)
    savefig(fig, "syk_e0_vs_invN.pdf")
    plt.close(fig)


def main():
    rows_min, rows_even = e0_table()
    fits = {"GUE_sizes": fit_invN(rows_min, nmin=14, gue_only=True),
            "GUE_sizes_Jeff": fit_invN(rows_min, nmin=14, gue_only=True, scale=True),
            "all_N_ge12_even_block": fit_invN(rows_even), "all_N_ge12_min": fit_invN(rows_min)}
    print(f"{'N':>3} {'method':8} {'samples':>7} {'E0/N':>9} {'s.e.':>8} {'E0(+)/N':>9} {'s.e.':>8} {'E0/(N J_eff)':>12}")
    for r_even, r_min in zip(rows_even, rows_min):
        print(f"{r_min['N']:3d} {r_min['method']:8} {r_min['samples']:7d} {r_min['mean']:9.5f} {r_min['err']:8.5f}"
              f" {r_even['mean']:9.5f} {r_even['err']:8.5f} {r_min['mean'] / jeff(r_min['N']):12.5f}")
    for name, f in fits.items():
        print(f"  fit {name:22s}: e_inf = {f['e_inf']:.5f} +- {f['e_inf_err']:.5f}  (a={f['a']:.4f}, b={f['b']:.3f},"
              f" chi2/dof = {f['chi2']:.1f}/{f['dof']})   SD: {E0_LARGE_N}")
    offsets = block_minimum_offsets()
    print("  min over blocks vs even block (N mod 8 in {0, 4}):")
    for o in offsets:
        print(f"    N={o['N']:2d} ({o['ensemble']}): block correlation {o['correlation']:+.3f}, offset"
              f" {o['offset_in_sd']:.3f} s.d. (correlated Gaussians: {o['gaussian_offset']:.3f})")
    summary = load_json("syk_ed_summary.json")
    sd_scan = load_json("syk_sd_thermo.json")["scan"]
    curves = thermo_curves(summary)
    lowT, lowT_SD = compare_at_betas(summary, sd_scan)
    print("  ED vs SD at exactly the same beta J:")
    print(f"  {'':9}" + "".join(f"{f'E/N, bJ={b:g}':>14}{f'S/N, bJ={b:g}':>14}" for b in COMPARE_BETAS))
    for label, values in [(f"ED N={N}", v) for N, v in lowT.items()] + [("SD", lowT_SD)]:
        print(f"  {label:9}" + "".join(f"{values[f'beta_{b:g}']['E']:14.5f}{values[f'beta_{b:g}']['S']:14.4f}"
                                       for b in COMPARE_BETAS))
    save_json("syk_ed_vs_sd.json", dict(E0_rows=rows_min, E0_even_rows=rows_even, fits=fits,
                                        block_minimum_offsets=offsets, lowT=lowT, lowT_SD=lowT_SD,
                                        E0_SD=E0_LARGE_N))
    fig_thermodynamics(curves, sd_scan)
    fig_e0_vs_invN(rows_min, fits["GUE_sizes"])


if __name__ == "__main__":
    main()
