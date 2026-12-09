"""Leading non-conformal correction at q = 4: delta G / G_c = -(alpha_G / beta calJ) f0(theta), MS (3.121)-(3.122).

Solve the SD equation (sdlib, continuation in beta) at dtau = 0.005, form y = -beta calJ (G/G_c - 1),
fit y = alpha f0(theta) on pi/2 <= theta <= pi (the fitting window of MS App. G), and extrapolate
alpha(beta) to beta calJ -> infinity with alpha + c1/(beta calJ) + c2/(beta calJ)^2.
Outputs: ../data/th_alphaG.json, ../slides/figures/sd_th_alphaG.pdf.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import sdtheory as T
from sdlib import scan, solve
from tmcore import style

DATA, FIG = Path("../data"), Path("../slides/figures")
Q = 4


def main():
    style.use()
    betas = [25.0, 50.0, 100.0, 200.0, 400.0, 800.0]
    sols = scan(betas, mult=(Q,), dtau=0.005, tol=1e-12)
    fine = solve(betas[-1], mult=(Q,), dtau=0.0025, tol=1e-12, init=sols[-1])
    Jc = T.calJ(1.0, Q)
    rows, curves = [], {}
    for s in sols + [fine]:
        th = 2 * np.pi * s.tau / s.beta
        m = (th > 0) & (th < 2 * np.pi)
        y = -s.beta * Jc * (s.G[0][m] / T.G_conf(s.tau[m], s.beta, 1.0, Q) - 1)
        w = (th[m] >= np.pi / 2) & (th[m] <= np.pi)
        f = T.f0(th[m][w])
        alpha = float(np.dot(f, y[w]) / np.dot(f, f))
        resid = float(np.max(np.abs(y[w] - alpha * f)))
        rows.append(dict(beta=s.beta, bJc=s.beta * Jc, M=s.grid.M, dtau=s.dtau, alpha=alpha, max_fit_resid=resid))
        if s is fine:
            break
        keep = (th[m] <= np.pi) & (np.arange(m.sum()) % max(1, m.sum() // 600) == 0)
        curves[s.beta] = (th[m][keep], y[keep])
    grid_check = rows.pop()
    x = np.array([1 / r["bJc"] for r in rows])
    a = np.array([r["alpha"] for r in rows])
    p2 = np.polyfit(x[1:], a[1:], 2)
    p1 = np.polyfit(x[-3:], a[-3:], 1)
    out = dict(q=Q, dtau=0.005, window="pi/2<=theta<=pi", rows=rows, alpha_extrap_quadratic=float(p2[-1]),
               alpha_extrap_linear_last3=float(p1[-1]), alpha_MS=T.ALPHA_G_MS[Q],
               grid_check=grid_check, grid_shift=grid_check["alpha"] - rows[-1]["alpha"])

    fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.4))
    thg = np.linspace(0.02, np.pi, 400)
    for i, (b, (th, y)) in enumerate(sorted(curves.items())):
        if b in (25.0, 100.0, 800.0):
            ax[0].plot(th, y, color=style.CYCLE[i % len(style.CYCLE)], lw=1.1,
                       label=rf"$\beta\mathcal{{J}}={b * Jc:.0f}$")
    ax[0].plot(thg, T.ALPHA_G_MS[Q] * T.f0(thg), "k:", lw=1, label=r"$0.1872\,f_0(\theta)$")
    ax[0].axvspan(np.pi / 2, np.pi, color="0.92", zorder=0)
    ax[0].set_ylim(0, 2.0)
    ax[0].set_xlim(0, np.pi)
    ax[0].set_xticks([0, np.pi / 2, np.pi], ["0", r"$\pi/2$", r"$\pi$"])
    ax[0].set_xlabel(r"$\theta=2\pi\tau/\beta$")
    ax[0].set_ylabel(r"$-\beta\mathcal{J}\,(G/G_c-1)$")
    ax[0].legend(fontsize=6, loc="upper right")
    xx = np.linspace(0, x.max() * 1.05, 100)
    ax[1].plot(x, a, "o", ms=4, color=style.COLORS["syk"], label="fit on shaded window")
    ax[1].plot(xx, np.polyval(p2, xx), "-", lw=0.8, color=style.COLORS["syk"])
    ax[1].plot([0], [T.ALPHA_G_MS[Q]], "k*", ms=7, label=r"$\alpha_G=0.1872$")
    ax[1].set_xlabel(r"$1/(\beta\mathcal{J})$")
    ax[1].set_ylabel(r"fitted $\alpha$")
    ax[1].legend(fontsize=6, loc="best")
    fig.savefig(FIG / "sd_th_alphaG.pdf")
    (DATA / "th_alphaG.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
