"""Conformal ladder-kernel eigenvalues k_c(h), MS (3.73), and what they mean for the SD Jacobian.

(a) k_c(h) on real h for q = 4, 6: k_c = 1 gives the operator dimensions h = 2, 3.77, 5.68, ... (q = 4).
(b) principal series h = 1/2 + i s: the translation-invariant band [k_c(1/2), 0); q = 2 collapses to -1.
(c) lowest Jacobian eigenvalue measured by numerics (data/num_stability.json, dtau <= 0.02) vs beta J,
    approaching the band edge -3 pi/4 (q = 4) and -1 (q = 2, exact: J^2 G(i pi/beta)^2).
    Heuristic (labelled as such): the conformal window 1/J << tau << beta has length L = log(beta J / a)
    in log tau, so the smallest principal-series "momentum" is s ~ pi/L and, to leading order in 1/L^2,
    k_min ~ k_c(1/2) [1 - c2 (pi/L)^2] with k_c(1/2 + i s) = k_c(1/2)(1 - c2 s^2 + ...) (q = 4: c2 = pi^2/12).
    One parameter a is fitted at the largest beta J; the un-expanded k_c(1/2 + i pi/L) is also recorded.
Outputs: ../data/th_kc.json, ../slides/figures/sd_th_kc.pdf.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

import sdtheory as T
from tmcore import style

DATA, FIG = Path("../data"), Path("../slides/figures")


def c2(q=4, ds=1e-4):
    return -(T.k_c_principal(ds, q) - T.kc_edge(q)) / (T.kc_edge(q) * ds**2)


def heuristic(bJ, a, q=4):
    return T.kc_edge(q) * (1 - c2(q) * (np.pi / np.log(bJ / a)) ** 2)


def heuristic_full(bJ, a, q=4):
    return T.k_c_principal(np.pi / np.log(bJ / a), q)


def main():
    style.use()
    out = {"edge": {str(q): T.kc_edge(q) for q in (2, 4, 6, 8, 10, 100)}, "edge_inf": -8.0,
           "roots_k1": {str(q): T.roots_kc(1.0, q, hmax=8.0).tolist() for q in (4, 6)},
           "x_max": {str(q): T.x_max(q) for q in (4, 6, 8)}, "x_opt": {str(q): T.x_opt(q) for q in (4, 6, 8)},
           "rate_opt": {str(q): T.rate_opt(q) for q in (4, 6, 8)}}
    num = json.loads((DATA / "num_stability.json").read_text())["spectra"]
    q4 = sorted([(r["beta"], r["k_min"]) for r in num if r["q"] == 4 and r["converged"]])
    q2 = sorted([(r["beta"], r["k_min"]) for r in num if r["q"] == 2 and r["converged"]])
    bJ4, k4 = map(np.array, zip(*q4))
    a = brentq(lambda a: heuristic(bJ4[-1], a) - k4[-1], 1e-3, 5.0)
    af = brentq(lambda a: heuristic_full(bJ4[-1], a) - k4[-1], 1e-3, 5.0)
    out["c2_q4"], out["c2_q4_exact"] = c2(4), np.pi**2 / 12
    out["heuristic_a"], out["heuristic_full_a"] = a, af
    out["heuristic_check"] = [dict(beta=b, measured=k, heuristic=float(heuristic(b, a)),
                                   heuristic_full=float(heuristic_full(b, af))) for b, k in q4 if b >= 30]

    fig, ax = plt.subplots(1, 3, figsize=(6.2, 2.25))
    h = np.linspace(0.0, 6.6, 6000)
    for q, ls in ((4, "-"), (6, "--")):
        k = T.k_c(h, q)
        k[np.abs(k) > 50] = np.nan
        k[np.r_[False, np.abs(np.diff(k)) > 2]] = np.nan
        ax[0].plot(h, k, ls, color=style.COLORS["syk"] if q == 4 else style.COLORS["num"], lw=1, label=rf"$q={q}$")
    ax[0].axhline(1, color="k", lw=0.6, ls=":")
    r4 = np.array(out["roots_k1"]["4"])
    r4 = r4[r4 < 6.6]
    ax[0].plot(r4, np.ones_like(r4), "o", ms=3.5, color=style.COLORS["syk"])
    for r in r4:
        ax[0].annotate(f"{r:.2f}", (r, 1), xytext=(r + 0.12, 1.9), fontsize=6)
    ax[0].plot([0.5], [T.kc_edge(4)], "s", ms=3.5, color=style.COLORS["syk"])
    ax[0].set_ylim(-4, 3)
    ax[0].set_xlabel(r"real $h$")
    ax[0].set_ylabel(r"$k_c(h)$")
    ax[0].legend(fontsize=6, loc="lower right")
    s = np.linspace(0, 6, 400)
    for q, c in ((2, style.COLORS["grey"]), (4, style.COLORS["syk"]), (6, style.COLORS["num"])):
        ax[1].plot(s, T.k_c_principal(s, q) * np.ones_like(s), color=c, lw=1, label=rf"$q={q}$")
    ax[1].plot(s, T.k_c_large_q(0.5 + 1j * s).real, color="k", lw=0.8, ls=":", label=r"$q\to\infty$")
    ax[1].set_ylim(-8.3, 0.3)
    ax[1].set_xlabel(r"$s$, $h=\frac{1}{2}+is$")
    ax[1].set_ylabel(r"$k_c(\frac{1}{2}+is)$")
    ax[1].legend(fontsize=6, loc="lower right")
    bJ2, k2 = map(np.array, zip(*q2))
    bb = np.logspace(0, 4, 200)
    ax[2].semilogx(bJ4, k4, "o", ms=3.5, color=style.COLORS["syk"], label=r"$q=4$ (measured)")
    ax[2].semilogx(bJ2, k2, "s", ms=3, mfc="none", color=style.COLORS["grey"], label=r"$q=2$ (measured)")
    ax[2].semilogx(bb, T.q2_kernel_eigs(np.pi / bb), "-", lw=0.7, color=style.COLORS["grey"])
    bh = bb[bb > 30]
    ax[2].semilogx(bh, heuristic(bh, a), "-", lw=0.8, color=style.COLORS["syk"], label="heuristic")
    ax[2].axhline(T.kc_edge(4), color=style.COLORS["syk"], lw=0.6, ls=":")
    ax[2].axhline(-1, color=style.COLORS["grey"], lw=0.6, ls=":")
    ax[2].text(1.2e4, T.kc_edge(4) - 0.2, r"$-3\pi/4$", fontsize=6.5, ha="right", color=style.COLORS["syk"])
    ax[2].set_ylim(-2.85, 0.05)
    ax[2].set_xlabel(r"$\beta J$")
    ax[2].set_ylabel(r"lowest Jacobian eigenvalue")
    ax[2].legend(fontsize=5.5, loc="lower left")
    for axi, t in zip(ax, "abc"):
        axi.text(0.04, 0.93, f"({t})", transform=axi.transAxes, fontsize=7)
    fig.savefig(FIG / "sd_th_kc.pdf")
    (DATA / "th_kc.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
