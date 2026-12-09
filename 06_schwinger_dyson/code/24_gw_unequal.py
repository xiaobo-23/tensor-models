"""24 -- Unequal GW ranks: correlators, IR dimensions, and weighted thermodynamics.

The family has edge ranks L*(1,1,1,r,r,r), L -> infinity at fixed r.
For the detailed IR example r=6/5, this means ranks proportional to
(5,5,5,6,6,6), not an ED prediction at those finite ranks.

Gross--Rosenhaus, arXiv:1610.01569v2, eqs. (2.20),(2.22) give the IR
dimensions. Their footnote 4 excludes r>=sqrt(3) from the interior
interacting power-law branch. Finite-temperature UV-complete SD still
has solutions there; no fictitious IR exponent is fitted to that example.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from tmcore import style

from sdlib import solve
from sdmodels import (
    chord_log_slopes, gw_input, gw_one_vs_three_dimensions,
    high_temperature_energy, ir_dimensions,
)

DATA, FIG = Path("../data"), Path("../slides/figures")
RATIO = 1.2
RANKS = (5, 5, 5, 6, 6, 6)
IR_BETAS = (100., 200., 400., 800., 1200., 2000.)
WINDOW = (0.12, 0.35)


def weights_of_ratio(r):
    return np.array([1., r * r, r * r, r * r]) / (1 + 3 * r * r)


def physical(sol):
    return (
        sol.converged and np.min(sol.G) > 0 and np.max(sol.G) <= 0.5 + 1e-8
        and np.all(sol.Gw.imag * sol.wn > 0)
    )


def compute():
    start = perf_counter()
    spec = gw_input(RANKS)
    delta = ir_dimensions(spec.mult, spec.weights)
    np.testing.assert_allclose(delta, gw_one_vs_three_dimensions(RATIO), atol=1e-12)
    ir_rows = []
    previous = solve(20, M=4096, tol=1e-12, **spec.solve_kwargs())
    example = dict(
        beta=20, M=4096, energy=previous.energy(), entropy=previous.entropy(improved=True),
        G_half=previous.G_half().tolist(), n_iter=previous.n_iter,
    )
    for beta in IR_BETAS:
        sol = solve(beta, dtau=0.02, init=previous, tol=1e-12, **spec.solve_kwargs())
        if not physical(sol):
            raise RuntimeError(f"unphysical/nonconverged IR solution at beta={beta}")
        ir_rows.append(dict(
            beta=beta, M=sol.M, dtau=sol.dtau, n_iter=sol.n_iter, residual=sol.residual,
            Delta_fit=chord_log_slopes(sol.tau, sol.G, beta, window=WINDOW).tolist(),
            Delta_fit_window2=chord_log_slopes(sol.tau, sol.G, beta, window=(0.16, 0.4)).tolist(),
        ))
        previous = sol
    fine = solve(IR_BETAS[-1], dtau=0.01, init=previous, tol=1e-12, **spec.solve_kwargs())
    if not physical(fine):
        raise RuntimeError("fine-grid IR check failed")
    fine_slopes = chord_log_slopes(fine.tau, fine.G, fine.beta, window=WINDOW)
    np.savez_compressed(DATA / "mod_gw_unequal.npz", tau=fine.tau, G=fine.G, beta=fine.beta, delta=delta)

    ratios = np.linspace(0.6, 1.6, 21)
    thermo = []
    for beta in (20., 100.):
        previous = None
        for r in ratios:
            w = weights_of_ratio(r)
            kw = dict(mult=(1, 3), weights=(w[0], 3 * w[1]), tol=1e-12)
            coarse = solve(beta, dtau=0.01, init=previous, **kw)
            fine_t = solve(beta, dtau=0.005, init=coarse, **kw)
            if not physical(coarse) or not physical(fine_t):
                raise RuntimeError(f"unphysical thermodynamic solution beta={beta}, r={r}")
            e0, e1 = coarse.energy(), fine_t.energy()
            s0, s1 = coarse.entropy(improved=True), fine_t.entropy(improved=True)
            thermo.append(dict(
                ratio=float(r), beta=beta, weights=w.tolist(), energy=(4 * e1 - e0) / 3,
                entropy=(4 * s1 - s0) / 3, E_coarse=e0, E_fine=e1, S_coarse=s0, S_fine=s1,
                energy_grid_shift=abs(e1 - e0) / 3, entropy_grid_shift=abs(s1 - s0) / 3,
            ))
            previous = fine_t

    extreme = gw_input((1, 1, 1, 2, 2, 2))
    sol_ext = solve(20, M=4096, tol=1e-12, **extreme.solve_kwargs())
    if not physical(sol_ext):
        raise RuntimeError("extreme-weight finite-temperature solution failed")
    highT = []
    for r in (0.6, 1., 1.2, 1.6, 2.):
        w = weights_of_ratio(r)
        sol = solve(0.01, M=2048, mult=(1, 1, 1, 1), weights=w, tol=1e-13)
        highT.append(dict(
            ratio=r, beta=0.01, energy=sol.energy(), leading=float(high_temperature_energy(0.01)),
        ))
    return dict(
        schema=2, entropy_method="sdlib improved=True, pairwise dtau^2 extrapolation",
        ranks_ratio=RANKS, ratio=RATIO, weights=spec.weights,
        class_J2=spec.class_J2.tolist(), Delta_IR=delta.tolist(), fit_window=WINDOW,
        ir=ir_rows, fine_ir=dict(beta=fine.beta, dtau=fine.dtau, Delta_fit=fine_slopes.tolist(),
                               grid_shift=np.abs(fine_slopes - ir_rows[-1]["Delta_fit"]).tolist()),
        example=example, thermo=thermo, high_temperature=highT,
        extreme=dict(
            ranks_ratio=(1, 1, 1, 2, 2, 2), weights=extreme.weights,
            interacting_IR_exists=False, critical_weight=0.1, critical_ratio=np.sqrt(3),
            beta=20, energy=sol_ext.energy(), entropy=sol_ext.entropy(improved=True),
            G_half=sol_ext.G_half().tolist(), n_iter=sol_ext.n_iter,
        ),
        runtime_s=perf_counter() - start,
    )


def plot(out):
    style.use()
    cache = np.load(DATA / "mod_gw_unequal.npz")
    tau, G, beta = cache["tau"], cache["G"], float(cache["beta"])
    chord = beta / np.pi * np.sin(np.pi * tau / beta)
    keep = tau < beta / 2
    normalise = (tau / beta >= WINDOW[0]) & (tau / beta <= WINDOW[1])
    colours = [style.COLORS["gw"], style.COLORS["conn"]]
    fig, ax = plt.subplots(figsize=style.HALF)
    for a, label in [(0, r"$A=0$"), (1, r"$A=1,2,3$")]:
        ax.loglog(chord[keep], G[a, keep], color=colours[a], label=label)
        d = out["Delta_IR"][a]
        amplitude = np.exp(np.mean(np.log(G[a, normalise]) + 2 * d * np.log(chord[normalise])))
        irkeep = keep & (chord > 20)
        ax.loglog(chord[irkeep], amplitude * chord[irkeep]**(-2 * d), "--", color=colours[a], lw=1.2)
    ax.set_xlabel(r"thermal chord $J\beta\sin(\pi\tau/\beta)/\pi$")
    ax.set_ylabel(r"$G_A(\tau)$")
    ax.legend(fontsize=9)
    fig.savefig(FIG / "sd_mod_gw_unequal.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=style.FULL)
    betas = np.array([r["beta"] for r in out["ir"]])
    for a, ax in enumerate(axes):
        values = np.array([r["Delta_fit"][a] for r in out["ir"]])
        ax.plot(1 / betas, values, "o-", color=colours[a], label="chord-distance fit")
        ax.axhline(out["Delta_IR"][a], color=style.COLORS["theory"], ls="--", label="IR prediction")
        ax.set_xlabel(r"$1/(\beta J)$")
        ax.set_ylabel(r"$\Delta_0^{\rm eff}$" if a == 0 else r"$\Delta_{1,2,3}^{\rm eff}$")
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
        ax.legend(fontsize=8, loc="lower left")
    fig.savefig(FIG / "sd_mod_gw_dimensions.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=style.FULL)
    for beta, colour in [(20, style.COLORS["gw"]), (100, style.COLORS["conn"])]:
        rows = [r for r in out["thermo"] if r["beta"] == beta]
        for ax, quantity in zip(axes, ("energy", "entropy")):
            ax.plot([r["ratio"] for r in rows], [r[quantity] for r in rows], "o-", ms=3,
                    color=colour, label=fr"$\beta J={beta}$")
    axes[0].set_ylabel(r"$E/(N_{\rm maj}J)$")
    axes[1].set_ylabel(r"$S/N_{\rm maj}$")
    for ax in axes:
        ax.axvline(1, color=style.COLORS["grey"], ls=":", lw=1)
        ax.set_xlabel(r"edge-rank ratio $r$")
        ax.legend(fontsize=8)
    fig.savefig(FIG / "sd_mod_gw_thermo.pdf")
    plt.close(fig)


def main():
    DATA.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    path = DATA / "mod_gw_unequal.json"
    cached = json.loads(path.read_text()) if path.exists() else None
    missing_samples = not (DATA / "mod_gw_unequal.npz").exists()
    out = compute() if args.refresh or cached is None or cached.get("schema") != 2 or missing_samples else cached
    path.write_text(json.dumps(out, indent=2) + "\n")
    plot(out)
    print("IR dimensions:", out["Delta_IR"])
    print("Measured at beta=2000:", out["fine_ir"]["Delta_fit"])
    print(f"Unequal-rank caches/figures ready; recorded compute time {out['runtime_s']:.1f} s")


if __name__ == "__main__":
    main()
