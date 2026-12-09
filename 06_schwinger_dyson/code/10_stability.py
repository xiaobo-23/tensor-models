"""Measure local SD stability; nothing in this script assumes the proposed threshold.

Outputs: num_stability.json, sd_num_plain/jacobian/mixing.pdf.
Refresh with --refresh. A fixed seed makes mode/rate comparisons reproducible.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq

from sdlib import _hermitian_jacobian, jacobian_spectrum, sd_map, solve
from tmcore import style

DATA, FIG = Path("../data"), Path("../slides/figures")
CACHE = DATA / "num_stability.json"


def compute():
    start = perf_counter()
    out = {"residual_norm": "RMS Matsubara unmixed map residual", "spectra": [], "plain": []}
    for q in (2, 4):
        for beta in (1, 2, 5, 10, 20, 50, 100, 300, 1000, 3000, 10000):
            sol = solve(beta, mult=(q,), dtau=0.02, tol=1e-12, init_kind="conformal")
            ev = jacobian_spectrum(sol, k=6, which="SA")
            rec = dict(q=q, beta=beta, M=sol.M, dtau=sol.dtau, converged=sol.converged,
                       residual=sol.residual, k_min=float(ev[0]), lowest=ev.tolist())
            if q == 2:
                w = np.pi / beta
                rec["k_min_continuum"] = -4 / (np.sqrt(w*w + 4) + w)**2
                rec["k_min_discrete_exact"] = -abs(sol.Gw[0, 0])**2
            out["spectra"].append(rec)
            print(f"q={q} beta={beta:g} k_min={ev[0]:.10f}", flush=True)

    def threshold(dtau):
        def f(beta):
            s = solve(beta, dtau=dtau, tol=1e-13)
            return jacobian_spectrum(s, k=1, which="SA")[0] + 1
        return brentq(f, 8, 11, xtol=2e-9)

    out["threshold"] = {"dtau_0.005": threshold(0.005), "dtau_0.0025": threshold(0.0025)}
    for beta in (5, 8, 9.0, 9.5, 12, 20):
        sol = solve(beta, M=4096, method="plain", tol=1e-12, maxiter=500)
        out["plain"].append(dict(beta=beta, converged=sol.converged, n_iter=sol.n_iter,
                                 residual=sol.residual, history=sol.history.tolist()))

    sol = solve(100, M=1024, tol=1e-14)
    H = _hermitian_jacobian(sol)
    dense = H.matmat(np.eye(H.shape[0]))
    ev, vec = eigh((dense + dense.T) / 2)
    modes = []
    for j in (0, -1):
        h = vec[:, j][None, :]
        h = np.concatenate((h, h[:, ::-1]), axis=1) / np.sqrt(2)
        v = sol.grid.w2t(abs(sol.Gw) * sol.grid.t2w(h)).real
        modes.append(v / np.linalg.norm(v))
    kmin, kmax = float(ev[0]), float(ev[-1])
    optimal = 2 / (2 - kmin - kmax)
    mixing = {"beta": 100, "M": sol.M, "k_min": kmin, "k_max": kmax,
              "x_stable_max": 2 / (1 - kmin), "x_optimal": optimal, "runs": []}
    for x in (0.3, 0.5, optimal, 0.68, 0.72, 0.8):
        G = sol.G + 1e-6 * (modes[0] + modes[1])
        errors, residuals = [], []
        for _ in range(100):
            F = sd_map(G, grid=sol.grid)
            errors.append(float(np.linalg.norm(G - sol.G)))
            residuals.append(float(np.linalg.norm(F - G)))
            G = (1 - x) * G + x * F
        e = np.asarray(errors)
        select = (e[:-1] < 5e-7) & (e[:-1] > 1e-9) & (np.arange(99) >= 5)
        if not select.any():
            select = np.arange(99) >= 5
            select &= np.arange(99) < 20
        measured = float(np.median(e[1:][select] / e[:-1][select]))
        predicted = max(abs(1-x*(1-kmin)), abs(1-x*(1-kmax)))
        mixing["runs"].append(dict(x=x, predicted=predicted, measured=measured,
                                   errors=errors, residuals=residuals))
    out["mixing"] = mixing
    out["conformal"] = {"q4_lower_edge": -3*np.pi/4, "x_stable_max": 2/(1+3*np.pi/4),
                        "x_optimal": 2/(2+3*np.pi/4), "optimal_rate": (3*np.pi/4)/(2+3*np.pi/4)}
    out["wall"] = perf_counter() - start
    return out


def plot(out):
    style.use()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=style.FULL)
    for r in out["plain"]:
        ax.semilogy(np.arange(len(r["history"])) + 1, r["history"], label=rf"$\beta J={r['beta']:g}$")
    ax.set(xlabel="plain-map evaluations", ylabel="unmixed Matsubara RMS residual",
           xlim=(1, 250), ylim=(1e-13, 1))
    ax.legend(ncol=3, fontsize=8)
    fig.savefig(FIG / "sd_num_plain.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=style.FULL)
    for q, color in ((2, "grey"), (4, "syk")):
        rows = [r for r in out["spectra"] if r["q"] == q]
        ax.semilogx([r["beta"] for r in rows], [r["k_min"] for r in rows], "o-",
                    color=style.COLORS[color], label=rf"grid, $q={q}$")
        if q == 2:
            ax.semilogx([r["beta"] for r in rows], [r["k_min_continuum"] for r in rows], "--",
                        color=style.COLORS["theory"], lw=0.8, label=r"$q=2$ exact")
        else:
            for j, r in enumerate(rows):
                ax.scatter(np.repeat(r["beta"], 5), r["lowest"][1:], marker="_",
                           color=style.COLORS["sky"], s=30,
                           label="next five $q=4$ modes" if j == 0 else None)
    ax.axhline(-1, color=style.COLORS["kt"], ls=":", label="plain-map stability boundary")
    ax.axhline(-3*np.pi/4, color=style.COLORS["num"], ls="--", label=r"$-3\pi/4$ (conformal edge)")
    ax.set(xlabel=r"$\beta J$", ylabel="Jacobian eigenvalue", ylim=(-2.5, 0.05))
    ax.legend(fontsize=7, ncol=2, loc="upper right")
    fig.savefig(FIG / "sd_num_jacobian.pdf")
    plt.close(fig)

    m = out["mixing"]
    fig, ax = plt.subplots(1, 2, figsize=style.WIDE)
    x = np.linspace(0.1, 0.85, 300)
    rate = np.maximum(abs(1-x*(1-m["k_min"])), abs(1-x*(1-m["k_max"])))
    ax[0].plot(x, rate, color=style.COLORS["theory"], label="spectral prediction")
    ax[0].plot([r["x"] for r in m["runs"]], [r["measured"] for r in m["runs"]],
               "o", color=style.COLORS["syk"], label="two-edge perturbation")
    ax[0].axhline(1, color=style.COLORS["kt"], ls=":")
    ax[0].axvline(m["x_optimal"], color=style.COLORS["num"], ls="--")
    ax[0].set(xlabel=r"mixing $x$", ylabel="contraction per step", ylim=(0.2, 1.5))
    ax[0].legend(fontsize=7)
    for r in m["runs"][:4]:
        ax[1].semilogy(r["residuals"], label=rf"$x={r['x']:.3f}$")
    ax[1].set(xlabel="iteration", ylabel=r"$\|F[G]-G\|_2$", xlim=(0, 55), ylim=(1e-14, 1e-5))
    ax[1].legend(fontsize=7)
    fig.savefig(FIG / "sd_num_mixing.pdf")
    plt.close(fig)


def compare_theory(out):
    from sdtheory import k_c_principal, kc_edge
    s = np.r_[0.0, np.geomspace(1e-4, 20, 200)]
    closed = np.r_[-3*np.pi/4, -1.5*np.tanh(np.pi*s[1:]/2)/s[1:]]
    out["theory_comparison"] = {
        "module": "sdtheory v1 conformal kernel",
        "q4_principal_max_abs_difference": float(abs(k_c_principal(s, 4)-closed).max()),
        "q2_principal_max_abs_difference": float(abs(k_c_principal(s, 2)+1).max()),
        "q4_edge": kc_edge(4),
        "q2_edge": kc_edge(2),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    if CACHE.exists() and not args.refresh:
        result = json.loads(CACHE.read_text())
    else:
        result = compute()
    compare_theory(result)
    CACHE.write_text(json.dumps(result, indent=2))
    plot(result)
    print("threshold:", result["threshold"], "wall:", result["wall"])
