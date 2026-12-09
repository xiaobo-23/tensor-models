"""Low-T SD with mesh refinement BEFORE temperature fitting.

E=E0+c*T^2/2+b*T^3; S=S0+c*T+d*T^2. The reported uncertainty is a
conservative mesh/window envelope, not a statistical confidence interval.
The beta=10^4 point demonstrates reach and is not forced into the c fit.
"""
import argparse
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
from scipy.fft import next_fast_len

from sdlib import solve, zero_T_entropy
from tmcore import style

DATA, FIG = Path("../data"), Path("../slides/figures")
CACHE = DATA / "num_low_temperature.json"


def fit(betas, values, field, lo, hi):
    use = (betas >= lo) & (betas <= hi)
    T = 1/betas[use]
    X = np.c_[T*0+1, T**2, T**3] if field == "E" else np.c_[T*0+1, T, T**2]
    c = np.linalg.lstsq(X, values[use], rcond=None)[0]
    return [float(c[0]), float((2 if field == "E" else 1)*c[1]), float(c[2])]


def compute(beta_max=10000):
    start = perf_counter()
    betas = np.array([50, 75, 100, 150, 200, 300, 500, 750, 1000, 2000, 5000, 10000], float)
    betas = betas[betas <= beta_max]
    if len(betas) < 7:
        raise ValueError("beta_max must be at least 500 for the documented fit windows")
    previous = [None]*3
    rows = []
    for beta in betas:
        M0 = 2*next_fast_len(max(512, int(beta/0.02/2)))
        levels = []
        for level, factor in enumerate((1, 2, 4)):
            sol = solve(beta, M=M0*factor, init=previous[level], tol=5e-13, init_kind="conformal")
            if not sol.converged:
                raise RuntimeError(f"unconverged low-T point beta={beta}, M={sol.M}")
            previous[level] = sol
            levels.append(dict(M=sol.M, dtau=sol.dtau, E=sol.energy(),
                               S=sol.entropy(improved=True), S_default=sol.entropy(stable=True),
                               G_half=float(sol.G_half()[0]),
                               n_iter=sol.n_iter, n_map=sol.info["n_map"], wall=sol.wall,
                               residual=sol.residual))
        values = np.array([[r[k] for k in ("E", "S", "G_half")] for r in levels])
        fine = (4*values[2]-values[1])/3
        coarse = (4*values[1]-values[0])/3
        rows.append(dict(beta=beta, levels=levels, extrapolated=fine.tolist(),
                         coarse_extrapolated=coarse.tolist(), mesh_spread=abs(fine-coarse).tolist()))
        print(f"beta={beta:g} E={fine[0]:.10f} S={fine[1]:.9f} "
              f"mesh spread E,S={abs(fine-coarse)[:2]}", flush=True)
    E = np.array([r["extrapolated"][0] for r in rows])
    S = np.array([r["extrapolated"][1] for r in rows])
    fits = []
    for mesh in ("extrapolated", "coarse_extrapolated"):
        vals = np.array([r[mesh] for r in rows])
        for lo, hi in ((50, 500), (75, 750), (100, 1000), (150, 1000), (200, 2000)):
            if hi > beta_max or np.count_nonzero((betas >= lo) & (betas <= hi)) < 4:
                continue
            fits.append(dict(mesh=mesh, window=[lo, hi], E=fit(betas, vals[:, 0], "E", lo, hi),
                             S=fit(betas, vals[:, 1], "S", lo, hi)))
    central = next(f for f in fits if f["mesh"] == "extrapolated" and f["window"] == [100, 1000]) \
        if beta_max >= 1000 else fits[0]
    summary = {}
    for name, field, idx in (("E0", "E", 0), ("S0", "S", 0), ("c_from_E", "E", 1), ("c_from_S", "S", 1)):
        center = central[field][idx]
        spread = max(abs(f[field][idx]-center) for f in fits)
        summary[name] = dict(value=center, envelope=spread)
    return dict(rows=rows, fits=fits, central_window=central["window"], summary=summary,
                S0_exact=zero_T_entropy(4), wall=perf_counter()-start,
                peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                error_definition="maximum spread over two mesh extrapolations and documented fit windows",
                beta_max=beta_max)


def plot(out):
    style.use()
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    rows = [r for r in out["rows"] if 75 <= r["beta"] <= 1000]
    T = 1/np.array([r["beta"] for r in rows])
    E = np.array([r["extrapolated"][0] for r in rows])
    S = np.array([r["extrapolated"][1] for r in rows])
    dE = np.array([r["mesh_spread"][0] for r in rows])
    dS = np.array([r["mesh_spread"][1] for r in rows])
    central = next(f for f in out["fits"] if f["mesh"] == "extrapolated"
                   and f["window"] == out["central_window"])
    tt = np.linspace(0, T.max(), 200)
    fig, ax = plt.subplots(1, 2, figsize=style.WIDE)
    E0, c, b = central["E"]
    ax[0].errorbar(T*T*1e4, (E-E0)*1e6, yerr=dE*1e6, fmt="o", color=style.COLORS["syk"],
                   label="mesh-extrapolated SD")
    ax[0].plot(tt*tt*1e4, (c/2*tt**2+b*tt**3)*1e6, color=style.COLORS["theory"], label="low-T fit")
    ax[0].set(xlabel=r"$10^4\,(T/J)^2$", ylabel=r"$10^6(E/N-E_0/N)/J$")
    ax[0].legend(fontsize=7)
    S0, cS, d = central["S"]
    ax[1].errorbar(T, S-out["S0_exact"], yerr=dS, fmt="o", color=style.COLORS["num"],
                   label="mesh-refinement errors")
    ax[1].plot(tt, S0-out["S0_exact"]+cS*tt+d*tt**2, color=style.COLORS["theory"])
    ax[1].set(xlabel=r"$T/J$", ylabel=r"$S/N-S_0^{\rm exact}$")
    ax[1].xaxis.set_major_locator(MaxNLocator(4))
    ax[1].legend(fontsize=7)
    fig.savefig(FIG / "sd_num_low_temperature.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--beta-max", type=float, default=10000)
    args = parser.parse_args()
    cache = CACHE if args.beta_max == 10000 else DATA / f"num_low_temperature_beta{args.beta_max:g}.json"
    if cache.exists() and not args.refresh:
        result = json.loads(cache.read_text())
    else:
        result = compute(args.beta_max)
        cache.write_text(json.dumps(result, indent=2))
    plot(result)
    print(json.dumps(result["summary"], indent=2))
