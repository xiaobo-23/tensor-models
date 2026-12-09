"""07 - Large-q SYK: the exact large-q solution versus the numerical SD solution at q = 4, 8, 16,
and the large-q chaos exponent.

Large q (Maldacena-Stanford 2016, eqs. 2.16-2.19, 2.30, 3.160), with the q-independent coupling
    calJ^2 = q J^2 / 2^(q-1)                       (q = 4: calJ = J / sqrt 2)
    G(tau) = (1/2) sgn(tau) [1 + g(tau)/q + ...],   e^{g(tau)} = [cos(pi v/2) / cos(pi v (1/2 - |tau|/beta))]^2,
    beta calJ = pi v / cos(pi v / 2),               log Z/N = (1/2) log 2 + (1/q^2) pi v [tan(pi v/2) - pi v/4],
    lambda_L = 2 pi v / beta                        (v -> 1: maximal chaos; v ~ 1 - 2/(beta calJ)).
For q = 4 the leading strong-coupling correction is lambda_L = (2 pi / beta)(1 - 4.28/(beta calJ)) (MS eq. 3.167).

Units here: calJ = 1, i.e. J_q = 2^((q-1)/2) / sqrt(q) in tmcore's normalisation <J^2> = (q-1)! J^2 / N^(q-1).
Writes data/syk_large_q.json, figure syk_large_q.pdf.  Cost: ~30 s.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq

from syklib import save_json, savefig
from tmcore import sd, style

QS = (4, 8, 16)
BJ_G = 10.0                                            # beta calJ of the G(tau) comparison
BJ_SCAN = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0)       # beta calJ of the free-energy comparison
DTAU = 0.002
Q_COLOURS = {4: style.COLORS["syk"], 8: style.COLORS["kt"], 16: style.COLORS["gw"]}


def v_of(bJ: float) -> float:
    """Solve beta calJ = pi v / cos(pi v / 2) for v in (0, 1)."""
    return brentq(lambda v: np.pi * v / np.cos(np.pi * v / 2) - bJ, 0.0, 1.0 - 1e-15)


def g_large_q(u, bJ):
    """g(tau) at tau = u beta, 0 < u < 1."""
    v = v_of(bJ)
    return 2 * np.log(np.cos(np.pi * v / 2) / np.cos(np.pi * v * (0.5 - u)))


def logz_large_q(bJ):
    """q^2 (log Z/N - 1/2 log 2) at leading order in 1/q."""
    v = v_of(bJ)
    return np.pi * v * (np.tan(np.pi * v / 2) - np.pi * v / 4)


def J_of_q(q):
    """tmcore coupling J that gives calJ = 1 at this q."""
    return 2 ** ((q - 1) / 2) / np.sqrt(q)


def solve(beta, q, init=None) -> sd.SDResult:
    result = sd.solve_sd(beta, J=J_of_q(q), mult=(q,), dtau=DTAU, init=init)
    if not result.converged:
        raise RuntimeError(f"SD equations not converged at q = {q}, beta calJ = {beta:g}")
    return result


def compare_q(q: int) -> tuple[dict, list]:
    """g(tau) at beta calJ = BJ_G and q^2 (log Z/N - log 2 / 2) along BJ_SCAN: SD at this q versus large q."""
    r = solve(BJ_G, q)
    u = r.tau / r.beta
    g_num = q * (2 * r.G[0] - 1)
    g_th = g_large_q(u, BJ_G)
    curve = dict(g_mid_num=float(q * (2 * r.G_half()[0] - 1)), g_mid_th=float(g_large_q(0.5, BJ_G)),
                 max_abs_diff=float(np.max(np.abs(g_num - g_th))), u=u[::20], g=g_num[::20])
    rows, prev = [], None
    for bJ in BJ_SCAN:
        r_bJ = solve(bJ, q, init=prev)
        prev = r_bJ
        rows.append(dict(bJ=bJ, q2_logz=q * q * (r_bJ.log_z() - 0.5 * np.log(2)), large_q=logz_large_q(bJ)))
    return curve, rows


def figure(out: dict, bJs: np.ndarray, v: np.ndarray):
    style.use()
    fig, axs = plt.subplots(1, 3, figsize=(5.8, 2.3))
    ax = axs[0]
    u_line = np.linspace(0, 1, 400)
    for q in QS:
        curve = out["curves"][q]
        ax.plot(curve["u"], curve["g"], color=Q_COLOURS[q], lw=1.0, label=f"$q={q}$")
    ax.plot(u_line, g_large_q(u_line, BJ_G), color=style.COLORS["theory"], ls="--", lw=0.9, label=r"$q\to\infty$")
    ax.set_xlabel(r"$\tau/\beta$")
    ax.set_ylabel(r"$q\,[2G(\tau)-1]$")
    ax.legend(loc="upper center", fontsize=6, ncol=2, handlelength=1.4, columnspacing=0.8)
    ax.set_ylim(-2.9, 0.75)
    ax = axs[1]
    for q in QS:
        rows = out["logz"][q]
        ax.plot([r["bJ"] for r in rows], [r["q2_logz"] / r["large_q"] for r in rows], "o-", ms=3, lw=0.8,
                color=Q_COLOURS[q], label=f"$q={q}$")
    ax.axhline(1, color=style.COLORS["theory"], ls="--", lw=0.9)
    ax.set_xscale("log")
    ax.set_ylim(0.9, 1.01)
    ax.set_xlabel(r"$\beta\mathcal{J}$")
    ax.set_ylabel(r"$\Delta\log Z$: SD / large-$q$")
    ax.legend(loc="lower left", fontsize=6.5)
    ax = axs[2]
    ax.plot(bJs, v, color=style.COLORS["theory"], lw=1.0, label=r"large $q$: $v$")
    strong = bJs > 3
    ax.plot(bJs[strong], 1 - 2 / bJs[strong], color=style.COLORS["theory"], ls=":", lw=0.8,
            label=r"$1-2/\beta\mathcal{J}$")
    strong = bJs > 8
    ax.plot(bJs[strong], 1 - 4.28 / bJs[strong], color=style.COLORS["syk"], ls="--", lw=0.9,
            label=r"$q=4$: $1-4.28/\beta\mathcal{J}$")
    ax.axhline(1, color=style.COLORS["grey"], lw=0.6)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.08)
    ax.set_xlabel(r"$\beta\mathcal{J}$")
    ax.set_ylabel(r"$\lambda_L\,\beta/2\pi$")
    ax.legend(loc="lower right", fontsize=6)
    savefig(fig, "syk_large_q.pdf")
    plt.close(fig)


def main():
    out = dict(BJ_G=BJ_G, curves={}, logz={})
    for q in QS:
        out["curves"][q], out["logz"][q] = compare_q(q)
        curve = out["curves"][q]
        at_BJ_G = {row["bJ"]: row for row in out["logz"][q]}[BJ_G]
        print(f"  q={q:2d}: g(beta/2) SD = {curve['g_mid_num']:+.4f}  large-q = {curve['g_mid_th']:+.4f};"
              f"  q^2(logZ/N - log2/2) at beta calJ = {BJ_G:g}: SD {at_BJ_G['q2_logz']:.4f}"
              f"  large-q {at_BJ_G['large_q']:.4f}")
    bJs = np.geomspace(0.05, 1e3, 300)
    v = np.array([v_of(x) for x in bJs])
    out["v_examples"] = {f"{x:g}": v_of(x) for x in (1.0, 10.0, 100.0)}
    print("  v(beta calJ):", {k: round(x, 5) for k, x in out["v_examples"].items()})
    save_json("syk_large_q.json", out)
    figure(out, bJs, v)


if __name__ == "__main__":
    main()
