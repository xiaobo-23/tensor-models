"""Direct real-frequency SD versus unregularised multipoint Padé.

The same eta broadening is applied to the direct spectral reference and Padé.
Noise is seeded, multiplicative and imaginary-axis particle-hole symmetric.
No continuation is clipped or renormalised to hide an unphysical result.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from sdlib import pade, solve, solve_real
from tmcore import style

DATA, FIG = Path("../data"), Path("../slides/figures")
CACHE = DATA / "num_real_frequency.json"
CURVES = DATA / "num_real_frequency.npz"


def compute():
    start = perf_counter()
    beta, eta = 20.0, 0.015
    real = solve_real(beta, N=2**16, dt=0.1, tol=1e-11)
    imag = solve(beta, M=65536, tol=1e-13)
    if not real.converged or not imag.converged:
        raise RuntimeError("reference SD solve failed")
    w, dw, rho = real.w, real.grid.dw, real.rho()
    lorentzian = eta/(np.pi*(w*w+eta*eta))
    broadened = np.fft.fftshift(np.fft.ifft(np.fft.fft(np.fft.ifftshift(rho))
                                         * np.fft.fft(np.fft.ifftshift(lorentzian)))).real*dw
    x = np.linspace(-2.5, 2.5, 2001)
    truth = np.interp(x, w, broadened)
    tau = beta*np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
    dG = real.euclidean(tau)-np.interp(tau, imag.tau, imag.G[0])
    out = dict(beta=beta, eta=eta, N=real.grid.N, dt=real.grid.dt, dw=dw,
               real_iterations=real.n_iter, real_wall=real.wall, real_residual=real.residual,
               sum_rule=float(rho.sum()*dw), min_rho=float(rho.min()),
               max_dG=float(abs(dG).max()), tau=tau.tolist(), rows=[])
    curves = {"omega": x, "rho_direct": truth, "rho_unbroadened": np.interp(x, w, rho)}
    for n in (16, 24, 32, 48, 64, 96):
        for noise in (0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4):
            samples = -imag.Gw[0, :n]*(1+noise*np.random.default_rng(7).normal(size=n))
            spectral = -pade(1j*imag.wn[:n], samples, x+1j*eta).imag/np.pi
            row = dict(n=n, noise=noise, L1=float(np.trapezoid(abs(spectral-truth), x)),
                       min_rho=float(spectral.min()), integral_window=float(np.trapezoid(spectral, x)),
                       negative_weight=float(np.trapezoid(np.maximum(0, -spectral), x)))
            out["rows"].append(row)
            curves[f"pade_n{n}_eps{noise:g}"] = spectral
            print(f"Npoint={n:2d} noise={noise:.0e} L1={row['L1']:.6g} minrho={row['min_rho']:.6g}", flush=True)
    out["wall"] = perf_counter()-start
    return out, curves


def plot(out, curves):
    style.use()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=style.WIDE)
    x = curves["omega"]
    ax[0].plot(x, curves["rho_direct"], color=style.COLORS["theory"], label="direct SD, same broadening")
    ax[0].plot(x, curves["pade_n64_eps0"], "--", color=style.COLORS["syk"], label="Padé, 64 points")
    ax[0].plot(x, curves["pade_n64_eps0.0001"], ":", color=style.COLORS["kt"], label=r"Padé + $10^{-4}$ noise")
    ax[0].set(xlabel=r"$\omega/J$", ylabel=r"$\rho_\eta(\omega)$", xlim=(-0.45, 0.45), ylim=(-0.1, 2.5))
    ax[0].legend(fontsize=6, loc="upper right")
    for n, color, marker in ((16, "gw", "o"), (32, "syk", "s"), (64, "num", "^")):
        rows = [r for r in out["rows"] if r["n"] == n and r["noise"] > 0]
        ax[1].loglog([r["noise"] for r in rows], [r["L1"] for r in rows], marker+"-",
                     color=style.COLORS[color], label=f"{n} points")
    ax[1].set(xlabel="relative Matsubara noise", ylabel=r"$\int_{-2.5J}^{2.5J}|\Delta\rho_\eta|\,d\omega$")
    ax[1].legend(fontsize=7)
    fig.savefig(FIG / "sd_num_real_frequency.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    if CACHE.exists() and CURVES.exists() and not args.refresh:
        result, curves = json.loads(CACHE.read_text()), dict(np.load(CURVES))
    else:
        result, curves = compute()
        CACHE.write_text(json.dumps(result, indent=2))
        np.savez_compressed(CURVES, **curves)
    plot(result, curves)
