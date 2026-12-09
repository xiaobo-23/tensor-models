"""Real-frequency SD solutions (numerics' sdlib.solve_real, rho = -Im G^R / pi) against analytic results.

(a) q = 2 at beta J = 20 with broadening eta = 0.02: rho vs the exact G^R(w + i eta) (semicircle); q = 4, beta J = 50.
(b) q = 4 low-frequency scaling: rho(w)/rho_c(0) vs beta w/(2 pi) for beta J = 50, 200, 800 collapses onto the
    conformal scaling function cosh(beta w/2)|Gamma(1/4 + i beta w/2pi)|^2/Gamma(1/4)^2 (sdtheory.rho_conf);
    rho(0)/rho_c(0) - 1 -> (q-2) alpha_G/(beta calJ): the h=2 correction is (alpha_G/(D calJ))(d_beta + d_tau/2) G_c
    (sdtheory.f0_generator), so its spectral weight at w = 0 is (1-2D)/D alpha_G/(beta calJ) times rho_c(0).
Outputs: ../data/th_spectral.json, ../slides/figures/sd_th_spectral.pdf.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import sdtheory as T
from sdlib import solve_real
from tmcore import style

DATA, FIG = Path("../data"), Path("../slides/figures")


def main():
    style.use()
    out = {}
    eta = 0.02
    r2 = solve_real(20.0, q=2, N=2**16, dt=0.05, eta=eta)
    w2, rho2 = r2.omega, r2.rho()
    exact = -T.q2_GR(w2 + 1j * eta).imag / np.pi
    out["q2"] = dict(beta=20.0, eta=eta, converged=bool(r2.converged), n_iter=int(r2.n_iter),
                     max_err=float(np.max(np.abs(rho2 - exact))), sum_rule=float(np.sum(rho2) * r2.grid.dw))
    fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.4))
    ww = np.linspace(-2.6, 2.6, 600)
    ax[0].plot(w2[np.abs(w2) < 2.6], rho2[np.abs(w2) < 2.6], color=style.COLORS["grey"], lw=1.6, label=r"$q=2$, SD ($\eta=0.02$)")
    ax[0].plot(ww, -T.q2_GR(ww + 1j * eta).imag / np.pi, "k:", lw=0.9, label="exact")
    rows = []
    for beta, N, c in ((50.0, 2**18, style.CYCLE[0]), (200.0, 2**19, style.CYCLE[1]), (800.0, 2**20, style.CYCLE[2])):
        r = solve_real(beta, q=4, N=N, dt=0.05)
        w, rho = r.omega, r.rho()
        i0 = np.argmin(np.abs(w))
        rc0 = float(T.rho_conf(0.0, beta))
        rows.append(dict(beta=beta, N=N, converged=bool(r.converged), n_iter=int(r.n_iter),
                         sum_rule=float(np.sum(rho) * r.grid.dw), rho0=float(rho[i0]), rho_conf0=rc0,
                         ratio_minus_1=float(rho[i0] / rc0 - 1), bJc_times=float((rho[i0] / rc0 - 1) * beta * T.calJ(1, 4))))
        if beta == 50.0:
            k = np.abs(w) < 2.6
            ax[0].plot(w[k], rho[k], color=style.COLORS["syk"], lw=1.1, label=r"$q=4$, $\beta J=50$")
        x = beta * w / (2 * np.pi)
        k = np.abs(x) < 4
        ax[1].plot(x[k], rho[k] / rc0, color=c, lw=1.1, label=rf"$\beta J={beta:g}$")
    out["q4"] = rows
    x = np.array([1 / (r["beta"] * T.calJ(1, 4)) for r in rows])
    c = np.array([r["bJc_times"] for r in rows])
    out["bJc_times_extrap"] = float(np.polyval(np.polyfit(x[1:], c[1:], 1), 0.0))
    out["prediction_q_minus_2_alphaG"] = 2 * T.ALPHA_G_MS[4]
    xx = np.linspace(-4, 4, 400)
    ax[1].plot(xx, T.rho_conf(2 * np.pi * xx / 50.0, 50.0) / T.rho_conf(0.0, 50.0), "k:", lw=1, label="conformal")
    ax[0].set_xlabel(r"$\omega/J$")
    ax[0].set_ylabel(r"$J\rho(\omega)$")
    ax[0].legend(fontsize=6, loc="upper right")
    ax[1].set_xlabel(r"$\beta\omega/2\pi$")
    ax[1].set_ylabel(r"$\rho(\omega)/\rho_c(0)$")
    ax[1].legend(fontsize=6, loc="upper right")
    ax[0].set_ylim(0, None)
    fig.savefig(FIG / "sd_th_spectral.pdf")
    (DATA / "th_spectral.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
