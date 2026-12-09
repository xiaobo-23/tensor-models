"""Separate discretisation, tail-cut and nonlinear-solve errors at beta=100,1000.

Richardson limits are numerical reference estimates, not exact answers. The
reported tail sensitivity is a change under varying the cut, not a rigorous bound.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.fft import next_fast_len

from sdlib import solve
from tmcore import style

DATA, FIG = Path("../data"), Path("../slides/figures")
CACHE = DATA / "num_errors.json"


def observables(sol, cut=0.125, improved=True):
    return [sol.energy(), sol.entropy(cut=cut, stable=True, improved=improved), float(sol.G_half()[0])]


def naive_entropy(sol, cut=0.125):
    S, d = sol.sigma_tau(), sol.dtau
    sw = 1j * sol.grid.t2w(S).imag
    keep = abs(sol.wn) < cut*np.pi/d
    value = 0.5*np.log(2) + sol.beta*d*np.sum(sol.G[0]**4)/8
    value += 0.5*np.sum(np.log((1+sw[0, keep]/(1j*sol.wn[keep])).real))
    value -= 0.5*sol.beta*d*np.sum(S*sol.G)
    return float(value + sol.beta*sol.energy())


def compute():
    start = perf_counter()
    out = {"labels": ["E/N", "S/N", "G(beta/2)"], "budgets": []}
    for beta in (100, 1000):
        M0 = 2*next_fast_len(int(beta/0.08/2))
        prev, grid_rows, sols = None, [], []
        for factor in (1, 2, 4, 8, 16):
            sol = solve(beta, M=M0*factor, init=prev, tol=1e-13, init_kind="conformal")
            row = dict(M=sol.M, dtau=sol.dtau, values=observables(sol),
                       values_default=observables(sol, improved=False),
                       S_naive=naive_entropy(sol), converged=sol.converged)
            grid_rows.append(row)
            sols.append(sol)
            prev = sol
        vals = np.array([r["values"] for r in grid_rows])
        ref = (4*vals[-1]-vals[-2])/3
        ref_coarse = (4*vals[-2]-vals[-3])/3
        for row in grid_rows:
            row["abs_error"] = abs(np.array(row["values"])-ref).tolist()
        finest = sols[-1]
        tail_rows = [dict(cut=cut, values=observables(finest, cut=cut),
                          values_default=observables(finest, cut=cut, improved=False))
                     for cut in (0.0625, 0.125, 0.25, 0.5)]
        base = solve(beta, M=M0*4, tol=1e-14, init_kind="conformal")
        tol_rows = []
        for tol in (1e-6, 1e-8, 1e-10, 1e-12):
            sol = solve(beta, M=base.M, tol=tol, init_kind="conformal")
            tol_rows.append(dict(tol=tol, n_iter=sol.n_iter, residual=sol.residual,
                                 values=observables(sol),
                                 abs_error=abs(np.array(observables(sol))-observables(base)).tolist()))
        out["budgets"].append(dict(beta=beta, grids=grid_rows, reference=ref.tolist(),
                                   richardson_spread=abs(ref-ref_coarse).tolist(),
                                   tails=tail_rows, tolerances=tol_rows, tolerance_M=base.M))
        print(f"beta={beta} Richardson(E,S,Ghalf)={ref}; spread={abs(ref-ref_coarse)}", flush=True)
    out["wall"] = perf_counter()-start
    return out


def plot(out):
    style.use()
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator
    fig, ax = plt.subplots(1, 2, figsize=style.WIDE)
    for a, b in zip(ax, out["budgets"]):
        dt = [r["dtau"] for r in b["grids"]]
        err = np.array([r["abs_error"] for r in b["grids"]])
        for j, (name, color, marker) in enumerate(zip((r"$E/N$", r"$S/N$", r"$G(\beta/2)$"),
                                                     ("syk", "num", "gw"), "os^")):
            a.loglog(dt, err[:, j], marker+"-", color=style.COLORS[color], label=name)
        # label only the grid steps: log-axis minor labels overlap within one decade
        a.set_xticks(dt, [f"{x:g}" for x in dt])
        a.xaxis.set_minor_locator(NullLocator())
        a.set(xlabel=rf"$J\,d\tau$ ($\beta J={b['beta']}$)", ylabel="absolute error vs Richardson")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncol=3, fontsize=7)
    fig.savefig(FIG / "sd_num_errors.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    if CACHE.exists() and not args.refresh:
        result = json.loads(CACHE.read_text())
    else:
        result = compute()
        CACHE.write_text(json.dumps(result, indent=2))
    plot(result)
