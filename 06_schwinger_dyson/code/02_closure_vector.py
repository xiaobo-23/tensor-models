"""Exact SD equation of a 0-d O(N) integral and its large-N closure.

S = phi^2/2 + g (phi.phi)^2/(4N).  Exact Ward identity (integral of a total derivative):
  1 = G_N + g <(phi.phi)^2>/N^2,  G_N = <phi.phi>/N   -> involves the 4-point function.
Large N factorises <(phi.phi)^2> = <phi.phi>^2 + O(N):  1 = G + g G^2 (closed equation).
Exact G_N from a 1-d radial integral.  Outputs: ../data/th_closure.json, ../slides/figures/sd_th_closure.pdf.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad

from tmcore import style

DATA, FIG = Path("../data"), Path("../slides/figures")


def moments(N, g):
    """<(phi.phi)/N>, <(phi.phi)^2/N^2> exactly, via r^2 = N t (Laplace-safe log-integrand)."""
    def logf(t, k):
        return N * (-t / 2 - g * t * t / 4) + (N / 2 - 1 + k) * np.log(t)
    tstar = (-1 + np.sqrt(1 + 4 * g)) / (2 * g)       # saddle of the exponent at large N
    ref = logf(tstar, 0)
    vals = []
    for k in (0, 1, 2):
        f = lambda t: np.exp(logf(t, k) - ref)
        v1, _ = quad(f, 0, tstar, limit=400, epsabs=0, epsrel=1e-13)
        v2, _ = quad(f, tstar, 20 * tstar + 20, limit=400, epsabs=0, epsrel=1e-13)
        vals.append(v1 + v2)
    return vals[1] / vals[0], vals[2] / vals[0]


def main():
    style.use()
    g = 1.0
    G_inf = (np.sqrt(1 + 4 * g) - 1) / (2 * g)
    Ns = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024])
    rows = []
    for N in Ns:
        G, G4 = moments(int(N), g)
        rows.append(dict(N=int(N), G=G, ward=G + g * G4, closure_residual=1 - G - g * G * G,
                         connected=G4 - G * G, err=G - G_inf))
    out = {"g": g, "G_inf": G_inf, "rows": rows,
           "N_times_err_at_1024": 1024 * rows[-1]["err"],
           "max_ward_violation": max(abs(r["ward"] - 1) for r in rows)}
    fig, ax = plt.subplots(figsize=style.HALF)
    err = np.array([abs(r["err"]) for r in rows])
    con = np.array([g * r["connected"] for r in rows])
    ax.loglog(Ns, err, "o-", label=r"$|G_N-G_\infty|$")
    ax.loglog(Ns, con, "s-", label=r"$g\langle(\phi^2)^2\rangle_c/N^2$")
    ax.loglog(Ns, err[-1] * Ns[-1] / Ns, "k:", lw=1, label=r"$\propto 1/N$")
    ax.set_xlabel("$N$")
    ax.legend()
    fig.savefig(FIG / "sd_th_closure.pdf")
    (DATA / "th_closure.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
