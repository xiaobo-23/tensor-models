"""21 -- One shared solver for SYK_q, q=2,4,6,8; independent E0/S0 fits."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from tmcore import style
from tmcore.sd import zero_T_entropy

from sdlib import solve
from sdmodels import syk_input

DATA, FIG = Path("../data"), Path("../slides/figures")
QS = (2, 4, 6, 8)
BETAS = np.array([100., 150., 225., 350., 500., 700., 1000.])
DTAUS = (0.01, 0.005, 0.0025)


def extrapolate(betas, energy, entropy, start=0):
    t = 1 / np.asarray(betas)[start:]
    efit = np.linalg.lstsq(np.c_[np.ones_like(t), t**2, t**3], np.asarray(energy)[start:], rcond=None)[0]
    sfit = np.polynomial.polynomial.polyfit(t, np.asarray(entropy)[start:], 2)
    return efit, sfit


def compute():
    start = perf_counter()
    rows = []
    for q in QS:
        energies, entropies, other_cut, iterations, residuals = [], [], [], [], []
        for dtau in DTAUS:
            previous = solve(20, dtau=dtau, tol=1e-12, **syk_input(q).solve_kwargs())
            e, s, scut, nit, err = [], [], [], [], []
            for beta in BETAS:
                sol = solve(beta, dtau=dtau, init=previous, tol=1e-12, **syk_input(q).solve_kwargs())
                if (
                    not sol.converged or np.min(sol.G) <= 0 or np.max(sol.G) > 0.5 + 1e-8
                    or np.any(sol.Gw.imag * sol.wn <= 0)
                ):
                    raise RuntimeError(f"q={q}, beta={beta}: SD failed, residual={sol.residual}")
                e.append(sol.energy())
                s.append(sol.entropy(improved=True))
                scut.append(sol.entropy(improved=True, cut=0.25))
                nit.append(sol.n_iter)
                err.append(sol.residual)
                previous = sol
            energies.append(e)
            entropies.append(s)
            other_cut.append(scut)
            iterations.append(nit)
            residuals.append(err)
        er = (4 * np.array(energies[2]) - energies[1]) / 3
        sr = (4 * np.array(entropies[2]) - entropies[1]) / 3
        cut_sr = (4 * np.array(other_cut[2]) - other_cut[1]) / 3
        ef, sf = extrapolate(BETAS, er, sr)
        late_e, late_s = extrapolate(BETAS, er, sr, start=2)
        coarse_e, coarse_s = extrapolate(
            BETAS, (4 * np.array(energies[1]) - energies[0]) / 3,
            (4 * np.array(entropies[1]) - entropies[0]) / 3,
        )
        _, cut_s = extrapolate(BETAS, er, cut_sr)
        row = dict(
            q=q, Delta=1 / q, curly_J=np.sqrt(q / 2**(q - 1)),
            energy=energies, entropy=entropies, energy_richardson=er.tolist(),
            entropy_richardson=sr.tolist(), iterations=iterations, residuals=residuals,
            entropy_other_cut=other_cut,
            E0=float(ef[0]), S0_fit=float(sf[0]), S0_exact=zero_T_entropy(q),
            E_coefficients=ef.tolist(), S_coefficients=sf.tolist(),
            E0_fit_window_shift=float(abs(late_e[0] - ef[0])),
            S0_fit_window_shift=float(abs(late_s[0] - sf[0])),
            E0_grid_shift=float(abs(coarse_e[0] - ef[0])),
            S0_grid_shift=float(abs(coarse_s[0] - sf[0])),
            S0_cut_shift=float(abs(cut_s[0] - sf[0])),
        )
        row["E0_systematic_envelope"] = max(row["E0_fit_window_shift"], row["E0_grid_shift"])
        row["S0_systematic_envelope"] = max(
            row["S0_fit_window_shift"], row["S0_grid_shift"], row["S0_cut_shift"],
        )
        if q == 2:
            row["E0_exact"] = -2 / (3 * np.pi)
        rows.append(row)
        print(f"q={q}: E0/(Nmaj*J)={row['E0']:.9f}, S0fit={row['S0_fit']:.8f}, exact={row['S0_exact']:.8f}")
    return dict(
        schema=4, J=1, betas=BETAS.tolist(), dtaus=DTAUS,
        entropy_method="sdlib improved=True: exact jump subtraction and omega^-4 tail",
        grid_extrapolation="pairwise (4*fine-coarse)/3, compare adjacent mesh pairs",
        cuts=[0.125, 0.25], fit="E0+a*T^2+b*T^3; S0+c*T+d*T^2",
        rows=rows, runtime_s=perf_counter() - start,
    )


def plot(out):
    style.use()
    fig, axes = plt.subplots(1, 2, figsize=style.FULL)
    rows = out["rows"]
    q = np.array([r["q"] for r in rows])
    axes[0].plot(q, [-r["E0"] for r in rows], "o-", color=style.COLORS["syk"], label="SD extrapolation")
    axes[0].plot(2, 2 / (3 * np.pi), "x", color=style.COLORS["theory"], ms=8, label="exact $q=2$")
    axes[0].set_yscale("log")
    axes[0].set_ylabel(r"$-E_0/(N_{\rm maj}J)$")
    axes[0].legend(fontsize=8)
    qdense = np.arange(2, 9)
    axes[1].plot(qdense, [zero_T_entropy(int(x)) for x in qdense], color=style.COLORS["theory"], label=r"exact $S_0(q)$")
    axes[1].plot(q, [r["S0_fit"] for r in rows], "o", color=style.COLORS["syk"], label="independent SD fit")
    axes[1].set_ylabel(r"$S_0$ (per Majorana)")
    axes[1].legend(fontsize=8, loc="lower right")
    for ax in axes:
        ax.set_xlabel(r"interaction order $q$")
        ax.set_xticks(QS)
    fig.savefig(FIG / "sd_mod_syk_family.pdf")
    plt.close(fig)


def main():
    DATA.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="recompute cached SD solutions")
    args = parser.parse_args()
    path = DATA / "mod_syk_family.json"
    cached = json.loads(path.read_text()) if path.exists() else None
    out = compute() if args.refresh or cached is None or cached.get("schema") != 4 else cached
    path.write_text(json.dumps(out, indent=2) + "\n")
    plot(out)
    print(f"SYK family cache/figure ready; recorded compute time {out['runtime_s']:.1f} s")


if __name__ == "__main__":
    main()
