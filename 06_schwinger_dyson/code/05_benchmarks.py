"""Three analytic benchmarks for any SD solver (here sdlib, Anderson, RMS tol 1e-14).

(a) q = 2 exact solution (MS 2.21/2.24): max|G - G_exact| and |E - E_exact| vs dtau, slope 2.
(b) high temperature (q = 4): |E_SD - E_series| vs beta J, series through beta^3 -> remainder slope 5.
(c) large q at fixed beta calJ = 5: q^2 (log Z - log2/2) -> MS (2.30) with an O(1/q) remainder.
Outputs: ../data/th_benchmarks.json, ../slides/figures/sd_th_benchmarks.pdf.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import sdtheory as T
from sdlib import solve
from tmcore import style

DATA, FIG = Path("../data"), Path("../slides/figures")


def q2_errors(beta, Ms):
    rows = []
    for M in Ms:
        s = solve(beta, mult=(2,), M=M, tol=1e-14)
        rows.append(dict(M=M, dtau=s.dtau, errG=float(np.max(np.abs(s.G[0] - T.q2_G_tau(s.tau, beta)))),
                         errE=abs(s.energy() - T.q2_energy(beta)),
                         errlogZ=abs(s.log_z(improved=True) - T.q2_log_z(beta))))
    return rows


def high_T(betas, M=4096):
    rows = []
    for b in betas:
        s = solve(b, mult=(4,), M=M, tol=1e-15)
        rows.append(dict(beta=b, E=s.energy(), E_series=T.high_T_energy(b, 1.0, 4),
                         err=abs(s.energy() - T.high_T_energy(b, 1.0, 4)),
                         err_lowest=abs(s.energy() + b / 64)))
    return rows


def large_q(qs, bJc=5.0, M=4096):
    rows, init = [], None
    for q in qs:
        J = 1.0 / T.calJ(1.0, q)
        s = solve(bJc, J=J, mult=(q,), M=M, tol=1e-13)
        lz = s.log_z(improved=True)
        rows.append(dict(q=q, J=J, q2_logz=q**2 * (lz - 0.5 * np.log(2)),
                         q2_logz_largeq=q**2 * (T.large_q_log_z(bJc, J, q) - 0.5 * np.log(2)),
                         q2_E=q**2 * s.energy(), q2_E_largeq=q**2 * T.large_q_energy(bJc, J, q)))
    return rows


def slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def main():
    style.use()
    out = {}
    Ms = [128, 256, 512, 1024, 2048, 4096, 8192]
    out["q2"] = {b: q2_errors(b, [int(M * b / 10) for M in Ms]) for b in (10.0, 50.0)}
    for b, rows in out["q2"].items():
        dt = [r["dtau"] for r in rows]
        out["q2_slopes_" + str(int(b))] = dict(G=slope(dt[2:], [r["errG"] for r in rows[2:]]),
                                               E=slope(dt[2:], [r["errE"] for r in rows[2:]]))
    betas = [0.1, 0.2, 0.4, 0.8, 1.6]
    out["highT"] = high_T(betas)
    out["highT_slope"] = slope(betas, [r["err"] for r in out["highT"]])
    out["highT_slope_lowest"] = slope(betas, [r["err_lowest"] for r in out["highT"]])
    qs = [4, 6, 8, 12, 16, 24, 32]
    out["largeq"] = large_q(qs)
    d = np.array([r["q2_logz"] - r["q2_logz_largeq"] for r in out["largeq"]])
    out["largeq_q_times_diff"] = (np.array(qs) * d).tolist()

    fig, ax = plt.subplots(1, 3, figsize=(6.0, 2.2))
    for b, mk in ((10.0, "o"), (50.0, "s")):
        rows = out["q2"][b]
        dt = np.array([r["dtau"] for r in rows])
        ax[0].loglog(dt, [r["errG"] for r in rows], mk, mfc="none", color=style.COLORS["syk"],
                     ms=3.5, label=rf"$\max|\Delta G|$, $\beta J={b:g}$")
        ax[0].loglog(dt, [r["errE"] for r in rows], mk, ms=2.5, color=style.COLORS["num"],
                     label=rf"$|\Delta E|$, $\beta J={b:g}$")
    dt = np.array([r["dtau"] for r in out["q2"][10.0]])
    ax[0].loglog(dt, 0.02 * dt**2, "k:", lw=0.8, label=r"$\propto d\tau^2$")
    ax[0].set_xlabel(r"$J\,d\tau$")
    ax[0].set_ylabel(r"error vs exact $q=2$")
    ax[0].legend(fontsize=5.5, loc="upper left")
    bb = np.array(betas)
    ax[1].loglog(bb, [r["err_lowest"] for r in out["highT"]], "o", mfc="none", ms=3.5,
                 color=style.COLORS["grey"], label=r"series to $\beta$")
    ax[1].loglog(bb, [r["err"] for r in out["highT"]], "o", ms=3.5, color=style.COLORS["syk"],
                 label=r"series to $\beta^3$")
    e0 = out["highT"][2]
    ax[1].loglog(bb, e0["err"] * (bb / e0["beta"]) ** 5, "k:", lw=0.8, label=r"$\propto\beta^5$")
    ax[1].loglog(bb, e0["err_lowest"] * (bb / e0["beta"]) ** 3, "k--", lw=0.6, label=r"$\propto\beta^3$")
    ax[1].set_xlabel(r"$\beta J$ ($q=4$)")
    ax[1].set_ylabel(r"$|E_{\rm SD}-E_{\rm series}|$")
    ax[1].legend(fontsize=5.5, loc="upper left")
    iq = 1 / np.array(qs, float)
    ax[2].plot(iq, [r["q2_logz"] for r in out["largeq"]], "o", ms=3.5, color=style.COLORS["syk"],
               label=r"SD solution")
    ax[2].axhline(out["largeq"][0]["q2_logz_largeq"], color="k", lw=0.8, ls=":", label=r"large-$q$ limit")
    ax[2].set_xlim(0, 0.31)
    ax[2].set_xlabel(r"$1/q$ ($\beta\mathcal{J}=5$)")
    ax[2].set_ylabel(r"$q^2(\log Z/N-\log\sqrt{2})$")
    ax[2].legend(fontsize=5.5, loc="lower left")
    for a, t in zip(ax, "abc"):
        a.text(0.97, 0.05, f"({t})", transform=a.transAxes, ha="right", fontsize=7)
    fig.savefig(FIG / "sd_th_benchmarks.pdf")
    (DATA / "th_benchmarks.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if "slope" in k or "times" in k}, indent=1))
    print([(r["q"], r["q2_logz"], r["q2_logz_largeq"], r["q2_E"], r["q2_E_largeq"]) for r in out["largeq"]])


if __name__ == "__main__":
    main()
