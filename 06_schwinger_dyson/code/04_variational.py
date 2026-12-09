"""Variational (stationarity) test: log Z error is O(dG^2), energy error O(dG).

Perturb the discrete SD solution G* -> G* + eps*eta, eta = sin(pi tau/beta) (reflection even), q = 4, beta J = 10.
  matched functional  : sdtheory.action_LW (exactly stationary at the discrete fixed point) -> slope 2,
                        coefficient predicted by the Hessian (beta dtau/2)(D C D - D);
  sdlib.log_z(improved=True) used off-shell : saddle-only formula -> O(dtau^2) linear defect at small eps;
  energy E[G] = -(J^2/q) int G^q : slope 1.
Outputs: ../data/th_variational.json, ../slides/figures/sd_th_variational.pdf.
"""
import dataclasses
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import sdtheory as T
from sdlib import solve
from tmcore import style

DATA, FIG = Path("../data"), Path("../slides/figures")


def main():
    style.use()
    q, beta = 4, 10.0
    eps = np.logspace(-1, -7, 13)
    out = {"q": q, "beta": beta, "eta": "sin(pi tau/beta)", "eps": eps.tolist(), "grids": {}}
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for M, mk in ((1024, "o"), (4096, "s")):
        s = solve(beta, mult=(q,), M=M, tol=1e-14)
        G = s.G[0]
        eta = np.sin(np.pi * s.tau / beta)
        L0, l0, E0 = T.action_LW(G, beta, 1.0, q), s.log_z(improved=True), s.energy()
        C, D = T.kernel_blocks(G, beta, 1.0, q)
        H = 0.5 * beta * s.dtau * (D[:, None] * C * D[None, :] - np.diag(D))
        c2 = 0.5 * eta @ H @ eta
        dL, dl, dE = [], [], []
        for e in eps:
            Gp = G + e * eta
            sp = dataclasses.replace(s, G=Gp[None, :])
            dL.append(T.action_LW(Gp, beta, 1.0, q) - L0)
            dl.append(sp.log_z(improved=True) - l0)
            dE.append(sp.energy() - E0)
        dL, dl, dE = map(np.array, (dL, dl, dE))
        defect = (dl - c2 * eps**2)[-3:] / eps[-3:]
        out["grids"][M] = dict(dtau=s.dtau, c2_predicted=c2, c2_measured=float(dL[-6] / eps[-6] ** 2),
                               max_rel_dev_matched=float(np.max(np.abs(dL / (c2 * eps**2) - 1))),
                               sdlib_linear_defect=float(np.mean(defect)),
                               dE_slope=float(np.mean(dE[-3:] / eps[-3:])),
                               hessian_max_eig=float(np.linalg.eigvalsh(H).max()),
                               dL=dL.tolist(), dlogz_sdlib=dl.tolist(), dE=dE.tolist())
        lab = rf"$M={M}$"
        if M == 1024:
            ax.loglog(eps, np.abs(dE), "^", color=style.COLORS["grey"], ms=3.5, label=r"$|\Delta E|$")
            ax.loglog(eps, np.abs(c2) * eps**2, "k-", lw=0.8, label="Hessian prediction")
        ax.loglog(eps, np.abs(dL), mk, mfc="none", color=style.COLORS["syk"], label=r"matched $L$, " + lab)
        ax.loglog(eps, np.abs(dl), mk, ms=2.5, color=style.COLORS["num"], label=r"sdlib $\log Z$ formula, " + lab)
    ax.set_xlabel(r"perturbation size $\varepsilon$")
    ax.set_ylabel(r"change of the functional")
    ax.legend(fontsize=6, loc="lower right")
    fig.savefig(FIG / "sd_th_variational.pdf")
    (DATA / "th_variational.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({M: {k: v for k, v in g.items() if not isinstance(v, list)} for M, g in out["grids"].items()},
                     indent=1))


if __name__ == "__main__":
    main()
