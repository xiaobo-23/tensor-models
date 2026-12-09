"""06 - Spectral statistics of SYK_4: the N mod 8 rule, adjacent-gap ratios and the spectral form factor.

* <r~> with r~_n = min(s_n, s_{n+1}) / max(s_n, s_{n+1}) (s_n: gaps between distinct levels) in ONE parity block,
  central half of the spectrum, exact degeneracies removed, averaged over disorder: GOE / GUE / GSE for
  N mod 8 = 0 / {2, 6} / 4.  For GUE sizes only the even blocks enter (the odd blocks have the same levels).
* P(r~) for N = 24, 26, 28 against the surmise of Atas et al. (2013):
      P(r) = (1/Z_b) (r + r^2)^b / (1 + r + r^2)^(1 + 3b/2),  b = 1, 2, 4;   P(r~) = 2 P(r) on [0, 1].
* Disorder-averaged spectral form factor g(t) = <|Z(beta + i t)|^2> / <Z(beta)>^2 (Cotler et al. 2016) at N = 24,
  its late-time plateau sum_k d_k^2 e^{-2 beta E_k} / <Z(beta)>^2 (d_k: degeneracies) and the Heisenberg time.

Reads data/syk_spectra_N*.npz (02, 03).  Writes data/syk_levelstats.json, data/syk_sff_N24.npz,
figures syk_rstat.pdf, syk_sff.pdf.   Cost: ~30 s.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from scipy.ndimage import uniform_filter1d

from syklib import DATA, ENSEMBLE_COLORS, R_POISSON, RMT, full_spectrum, load_spectra, rmt_class, save_json, savefig
from tmcore import ed, style

R_STAT_SIZES = range(12, 30, 2)
HISTOGRAM_SIZES = (24, 26, 28)
SFF_N = 24
SFF_BETAS = (0.0, 5.0)
SFF_TIMES = np.geomspace(0.1, 3e5, 700)
SMOOTH_POINTS = 9                       # running average of log g over 9 log-spaced times (dip, plateau, figure)
PLATEAU_FRACTION = 0.9                  # "plateau reached" = smoothed g(t) >= 90 % of the plateau
RHO0_HALF_WIDTH = 0.1                   # density of states at E = 0 from the levels with |E| < 0.1 J
Z_SURMISE = {1: 8 / 27, 2: 4 * np.pi / (81 * np.sqrt(3)), 4: 4 * np.pi / (729 * np.sqrt(3))}


def gap_ratios(E: np.ndarray, window: float = 0.5) -> np.ndarray:
    """r~ for consecutive gaps of the distinct levels of one block, central `window` fraction of the spectrum."""
    levels = ed.unique_levels(E)[0]
    n = levels.size
    lo, hi = int(n * (1 - window) / 2), int(n * (1 + window) / 2)
    gaps = np.diff(levels[lo:hi])
    return np.minimum(gaps[1:], gaps[:-1]) / np.maximum(gaps[1:], gaps[:-1])


def blocks_for_statistics(N: int, d: dict) -> list:
    """Parity blocks entering the level statistics: both if they are unrelated, only the even ones if isospectral."""
    blocks = list(d["E_even"])
    return blocks if rmt_class(N)["isospectral_blocks"] else blocks + list(d["E_odd"])


def surmise(r, dyson_beta):
    P = (r + r * r) ** dyson_beta / (1 + r + r * r) ** (1 + 1.5 * dyson_beta) / Z_SURMISE[dyson_beta]
    return 2 * P


def r_vs_N(sizes) -> list:
    """Disorder-averaged <r~> per N: mean over blocks of the block averages, with its standard error."""
    rows = []
    for N in sizes:
        d = load_spectra(N)
        if d is None:
            continue
        per_block = np.array([gap_ratios(E).mean() for E in blocks_for_statistics(N, d)])
        cls = rmt_class(N)
        r_err = per_block.std(ddof=1) / np.sqrt(per_block.size) if per_block.size > 1 else np.nan
        rows.append(dict(N=N, ensemble=cls["ensemble"], r=per_block.mean(), r_err=r_err, n_blocks=per_block.size,
                         r_ref=cls["r_ref"]))
        print(f"  N={N:2d} ({cls['ensemble']}): <r~> = {per_block.mean():.4f} +- {r_err:.4f}  [{cls['r_ref']}]"
              f"  ({per_block.size} blocks)")
    return rows


def spectral_form_factor(N: int, betas=SFF_BETAS, times=SFF_TIMES) -> dict:
    """g(t) = <|Z(beta + i t)|^2> / <Z(beta)>^2 averaged over all cached samples, and its plateau."""
    d = load_spectra(N)
    n_samples = d["E_even"].shape[0]
    spectra_full = [full_spectrum(d, s) for s in range(n_samples)]
    out = dict(N=N, t=times, samples=n_samples)
    for beta in betas:
        abs_Z_squared = np.zeros(times.size)
        Z_beta = 0.0
        for E in spectra_full:
            weights = np.exp(-beta * E)
            Z_t = np.exp(-1j * np.outer(times, E)) @ weights
            abs_Z_squared += np.abs(Z_t) ** 2
            Z_beta += weights.sum()
        mean_Z = Z_beta / n_samples
        out[f"g_beta{beta:g}"] = (abs_Z_squared / n_samples) / mean_Z**2
        levels = [ed.unique_levels(E) for E in spectra_full]                 # plateau: sum_k d_k^2 e^{-2 beta E_k}
        out[f"plateau_beta{beta:g}"] = np.mean([np.sum(deg**2 * np.exp(-2 * beta * lev)) for lev, deg in levels]) / mean_Z**2
    return out


def smooth_log(y, k=SMOOTH_POINTS):
    """Running average of log y over k neighbouring (log-spaced) times; edges handled by repetition."""
    return np.exp(uniform_filter1d(np.log(y), k, mode="nearest"))


def dip_and_plateau(sff: dict) -> dict:
    """Dip of the smoothed beta = 0 form factor and the first later time at which it reaches 90 % of the plateau."""
    t, g = sff["t"], smooth_log(sff["g_beta0"])
    i_dip = int(np.argmin(g))
    reached = np.nonzero(g[i_dip:] >= PLATEAU_FRACTION * sff["plateau_beta0"])[0]
    if reached.size == 0:
        raise RuntimeError("the form factor never reaches 90 % of its plateau: extend SFF_TIMES")
    return dict(t_dip=t[i_dip], g_dip=g[i_dip], t_plateau=t[i_dip + reached[0]])


def heisenberg_time_one_block(N: int) -> tuple[float, float]:
    """Density of states at E = 0 (full spectrum, all samples) and t_H = 2 pi rho_block(0) of one parity block
    (each block holds half of the levels)."""
    d = load_spectra(N)
    counts = [np.sum(np.abs(full_spectrum(d, s)) < RHO0_HALF_WIDTH) for s in range(d["E_even"].shape[0])]
    rho0 = np.mean(counts) / (2 * RHO0_HALF_WIDTH)
    return rho0, 2 * np.pi * rho0 / 2


def fig_r(rows, distributions):
    style.use()
    fig, axs = plt.subplots(1, 2, figsize=style.FULL)
    ax = axs[0]
    for cls in ("GOE", "GUE", "GSE"):
        r_ref = next(c["r_ref"] for c in RMT.values() if c["ensemble"] == cls)
        ax.axhline(r_ref, color=ENSEMBLE_COLORS[cls], ls="--", lw=0.8)
        ax.text(27.8, r_ref + 0.004, cls, color=ENSEMBLE_COLORS[cls], fontsize=7, ha="right", va="bottom")
    ax.axhline(R_POISSON, color=style.COLORS["grey"], ls=":", lw=0.8)
    ax.text(27.8, 0.390, "Poisson", color=style.COLORS["grey"], fontsize=7, ha="right", va="bottom")
    for r in rows:
        ax.errorbar(r["N"], r["r"], yerr=r["r_err"], fmt="o", ms=4, color=ENSEMBLE_COLORS[r["ensemble"]],
                    capsize=1.5, lw=0.8)
    ax.set_xlabel(r"$N$")
    ax.set_ylabel(r"$\langle \tilde r\rangle$ (one parity block)")
    ax.set_xticks([r["N"] for r in rows])
    ax.set_ylim(0.36, 0.70)
    ax = axs[1]
    r_line = np.linspace(0, 1, 200)
    for N, (cls, r_values) in distributions.items():
        density, edges = np.histogram(r_values, bins=25, range=(0, 1), density=True)
        ax.step(0.5 * (edges[1:] + edges[:-1]), density, where="mid", color=ENSEMBLE_COLORS[cls], lw=1.0,
                label=f"$N={N}$ ({cls})")
        ax.plot(r_line, surmise(r_line, rmt_class(N)["dyson_beta"]), color=ENSEMBLE_COLORS[cls], ls="--", lw=0.8)
    ax.plot(r_line, 2 / (1 + r_line) ** 2, color=style.COLORS["grey"], ls=":", lw=0.8, label="Poisson")
    ax.set_xlabel(r"$\tilde r$")
    ax.set_ylabel(r"$P(\tilde r)$")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 2.6)
    ax.legend(loc="upper right", fontsize=6.5)
    savefig(fig, "syk_rstat.pdf")
    plt.close(fig)


def fig_sff(sff: dict):
    style.use()
    fig, ax = plt.subplots(figsize=style.HALF)
    t = sff["t"]
    for beta, colour in zip(SFF_BETAS, (style.COLORS["syk"], style.COLORS["kt"])):
        ax.loglog(t, smooth_log(sff[f"g_beta{beta:g}"]), color=colour, lw=1.0, label=fr"$\beta J={beta:g}$")
        ax.axhline(sff[f"plateau_beta{beta:g}"], color=colour, ls=":", lw=0.8)
    ax.set_xlabel(r"$Jt$")
    ax.set_ylabel(r"$g(t)=\langle|Z(\beta+it)|^2\rangle/\langle Z(\beta)\rangle^2$", fontsize=7.5)
    ax.set_xlim(0.1, 3e5)
    ax.set_ylim(1e-7, 1.5)
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.legend(loc="lower left", fontsize=7)
    savefig(fig, "syk_sff.pdf")
    plt.close(fig)


def main():
    rows = r_vs_N(R_STAT_SIZES)
    distributions = {}
    for N in HISTOGRAM_SIZES:
        d = load_spectra(N)
        if d is not None:
            distributions[N] = (rmt_class(N)["ensemble"],
                                np.concatenate([gap_ratios(E) for E in blocks_for_statistics(N, d)]))
    sff = spectral_form_factor(SFF_N)
    dip = dip_and_plateau(sff)
    dim = 2 ** (SFF_N // 2)
    print(f"  SFF N={SFF_N} ({sff['samples']} samples): plateau(beta=0) = {sff['plateau_beta0']:.3e}"
          f" (1/2^{SFF_N // 2} = {1 / dim:.3e}), dip g = {dip['g_dip']:.1e} near Jt ~ {dip['t_dip']:.0f},"
          f" plateau reached (90 %) at Jt ~ {dip['t_plateau']:.0f}")
    rho0, t_H = heisenberg_time_one_block(SFF_N)
    print(f"  N={SFF_N}: rho(E=0) = {rho0:.0f} levels per unit energy -> t_H(one block) = 2 pi rho/2 = {t_H:.0f}")
    save_json("syk_levelstats.json", dict(
        r_vs_N=rows,
        sff=dict(N=sff["N"], samples=sff["samples"], plateau_beta0=sff["plateau_beta0"],
                 plateau_beta5=sff["plateau_beta5"], t_dip_beta0=dip["t_dip"], g_dip_beta0=dip["g_dip"],
                 t_plateau_beta0=dip["t_plateau"], rho0=rho0, t_H_block=t_H)))
    np.savez_compressed(DATA / f"syk_sff_N{SFF_N}.npz", **{k: v for k, v in sff.items() if isinstance(v, np.ndarray)})
    fig_r(rows, distributions)
    fig_sff(sff)


if __name__ == "__main__":
    main()
