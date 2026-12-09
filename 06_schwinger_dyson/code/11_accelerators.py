"""Benchmark outer steps AND map evaluations, with reproducible start choices.

Timings are observations on a shared workstation, not regression-test targets.
The benchmark intentionally includes cold-start failures instead of hiding them.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

from scipy.fft import next_fast_len

from sdlib import solve
from tmcore import style

DATA, FIG = Path("../data"), Path("../slides/figures")
CACHE = DATA / "num_accelerators.json"


def record(sol, beta, start):
    return dict(beta=beta, start=start, method=sol.info["method"], M=sol.M, dtau=sol.dtau,
                n_iter=sol.n_iter, n_map=sol.info["n_map"], wall=sol.wall,
                converged=sol.converged, residual=sol.residual, energy=sol.energy(),
                physical=bool(sol.diagnostics()["physical_per_class"].all()),
                history=sol.history.tolist(), mixing=sol.info["mix_history"].tolist())


def compute():
    start_time = perf_counter()
    out = {"tol": 1e-10, "target_dtau": 0.02, "runs": [], "starts": [],
           "continuation_bridges": [], "newton_guarded": []}
    prev = None
    for beta in (10, 100, 1000, 10000):
        M = 2 * next_fast_len(max(512, int(beta / 0.02 / 2)))
        for method in ("linear", "adaptive", "anderson", "newton"):
            sol = solve(beta, M=M, method=method, mix=0.5,
                        maxiter=160, tol=out["tol"])
            out["runs"].append(record(sol, beta, "free"))
            physical = bool(sol.diagnostics()["physical_per_class"].all())
            print(f"{method:9s} beta={beta:g} converged={sol.converged} physical={physical} outer={sol.n_iter} "
                  f"maps={sol.info['n_map']} wall={sol.wall:.3f}s residual={sol.residual:.2g}", flush=True)
        guarded = solve(beta, M=M, method="newton", init_kind="conformal", tol=out["tol"], maxiter=160)
        out["newton_guarded"].append(record(guarded, beta, "conformal"))
        for kind in ("free", "conformal", "continuation"):
            if kind == "continuation" and prev is not None:
                old_beta = prev.beta
                for bridge in (2*old_beta, 5*old_beta):
                    if bridge >= beta:
                        continue
                    bridge_M = 2*next_fast_len(max(512, int(bridge/0.02/2)))
                    prev = solve(bridge, M=bridge_M, init=prev, tol=out["tol"])
                    out["continuation_bridges"].append(record(prev, bridge, "bridge"))
            sol = solve(beta, M=M, method="anderson", tol=out["tol"], maxiter=160,
                        init=prev if kind == "continuation" else None,
                        init_kind="conformal" if kind == "conformal" else "free")
            out["starts"].append(record(sol, beta, kind))
            if kind == "continuation":
                next_prev = sol
        prev = next_prev
    out["wall"] = perf_counter() - start_time
    return out


def plot(out):
    style.use()
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter
    fig, ax = plt.subplots(1, 2, figsize=style.WIDE)
    methods = ("linear", "adaptive", "anderson", "newton")
    for method, color, marker in zip(methods, ("grey", "num", "syk", "gw"), "so^d"):
        rows = [r for r in out["runs"] if r["method"] == method]
        ax[0].loglog([r["beta"] for r in rows], [r["n_map"] for r in rows], marker+"-",
                     color=style.COLORS[color], label=method)
        ax[1].loglog([r["beta"] for r in rows], [r["wall"] for r in rows], marker+"-",
                     color=style.COLORS[color])
        for a, field in ((ax[0], "n_map"), (ax[1], "wall")):
            failed = [r for r in rows if not r["converged"] or not r["physical"]]
            a.plot([r["beta"] for r in failed], [r[field] for r in failed], "x",
                   color=style.COLORS["kt"], ms=9, mew=2)
    rows = out["newton_guarded"]
    ax[0].loglog([r["beta"] for r in rows], [r["n_map"] for r in rows], "d--",
                 color=style.COLORS["conn"], label="Newton, IR start")
    ax[1].loglog([r["beta"] for r in rows], [r["wall"] for r in rows], "d--",
                 color=style.COLORS["conn"])
    ax[0].set(xlabel=r"$\beta J$", ylabel="map evaluations (FFT pairs)")
    ax[1].set(xlabel=r"$\beta J$", ylabel="wall time (s)")
    ax[0].set_yticks([20, 50, 100, 200], ["20", "50", "100", "200"])
    ax[0].yaxis.set_minor_formatter(NullFormatter())
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncol=5, fontsize=7)
    fig.savefig(FIG / "sd_num_accelerators.pdf")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=style.FULL)
    for kind, color, marker in zip(("free", "conformal", "continuation"), ("grey", "syk", "num"), "so^"):
        rows = [r for r in out["starts"] if r["start"] == kind]
        ax.semilogx([r["beta"] for r in rows], [r["n_iter"] for r in rows], marker+"-",
                    color=style.COLORS[color], label=kind)
    ax.set(xlabel=r"$\beta J$", ylabel="Anderson outer iterations")
    ax.legend()
    fig.savefig(FIG / "sd_num_starts.pdf")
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
