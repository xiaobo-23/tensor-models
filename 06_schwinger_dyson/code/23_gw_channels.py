"""23 -- Reproduce Part 3's colour flow and predict its numerical decay rate.

The initial functions and stopping rule are from
03_gurau_witten/code/02_sd_coloured.py. The independent new check compares
the late-iteration decay with the shared solver's Jacobian eigenvalue.
An iteration index is NOT a real time or a physical relaxation time.
"""
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from tmcore import style
from tmcore.sd import MatsubaraGrid

from sdlib import jacobian, jacobian_spectrum, sd_map, solve

DATA, FIG = Path("../data"), Path("../slides/figures")
BETA, M, MIX = 20., 4096, 0.3
KAPPA = (0., 0.3, 1., 3.)


def coloured_flow(beta=BETA, M=M, mix=MIX, maxiter=400):
    grid = MatsubaraGrid(beta, M)
    G = np.array([0.5 * np.cosh(k * (beta / 2 - grid.tau)) / np.cosh(k * beta / 2) for k in KAPPA])
    initial = G.copy()
    history = []
    at160 = None
    for it in range(1, maxiter + 1):
        FG = sd_map(G, grid=grid, mult=(1, 1, 1, 1))
        step = float(np.max(np.abs(FG - G)))
        G = (1 - mix) * G + mix * FG
        history.append([it, float(np.max(np.abs(G - G.mean(axis=0)))), step])
        if it == 160:
            at160 = G.copy()
        if step < 1e-13:
            break
    return grid.tau, initial, G, np.asarray(history), at160


def main():
    start = perf_counter()
    DATA.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    tau, initial, G, hist, at160 = coloured_flow()
    if at160 is None:
        raise RuntimeError("Part-3 reproduction stopped before the expected 160 iterations")
    ref = solve(BETA, M=M, tol=1e-13)
    ref4 = solve(BETA, M=M, mult=(1, 1, 1, 1), tol=1e-13)
    kmin = float(jacobian_spectrum(ref, k=1, which="SA")[0])
    prediction = 1 - MIX * (1 + kmin / 3)
    fitmask = (hist[:, 0] >= 70) & (hist[:, 0] <= 125)
    measured = float(np.exp(np.polyfit(hist[fitmask, 0], np.log(hist[fitmask, 1]), 1)[0]))
    rng = np.random.default_rng(2026)
    v = rng.normal(size=M)
    v = 0.5 * (v + v[::-1])
    tracefree = np.array([v, -v, np.zeros(M), np.zeros(M)])
    result = (jacobian(ref4) @ tracefree.ravel()).reshape(4, M)
    expected = -(jacobian(ref) @ v) / 3
    channel_error = float(np.max(np.abs(result[0] - expected)))
    singlet = (jacobian(ref4) @ np.tile(v, 4)).reshape(4, M)
    singlet_error = float(np.max(np.abs(singlet - (jacobian(ref) @ v)[None, :])))
    asym160 = float(np.max(np.abs(at160 - at160.mean(axis=0))))
    out = dict(
        schema=1, beta=BETA, M=M, mix=MIX, kappa=KAPPA,
        n_iter=int(hist[-1, 0]), asymmetry_at_160=asym160,
        final_asymmetry=float(hist[-1, 1]), final_step=float(hist[-1, 2]),
        max_dev_from_syk=float(np.max(np.abs(G - ref.G))),
        deviation_at_160=float(np.max(np.abs(at160 - ref.G))),
        colour_symmetric_deviation=float(np.max(np.abs(ref4.G - ref.G))),
        energy=ref.energy(), k_min=kmin, traceless_k_max=-kmin / 3,
        predicted_rate=prediction, measured_rate=measured, rate_fit_window=[70, 125],
        traceless_channel_error=channel_error, singlet_channel_error=singlet_error,
        runtime_s=perf_counter() - start,
    )
    assert abs(measured - prediction) < 3e-5
    assert max(channel_error, singlet_error) < 1e-10
    assert 8e-14 < asym160 < 2e-13
    np.savez_compressed(DATA / "mod_gw_channels.npz", tau=tau, initial=initial, G=G, G_at160=at160, history=hist)
    (DATA / "mod_gw_channels.json").write_text(json.dumps(out, indent=2) + "\n")
    style.use()
    fig, (left, right) = plt.subplots(1, 2, figsize=style.FULL)
    left.semilogy(hist[:, 0], hist[:, 1], color=style.COLORS["gw"], label=r"$\max_A|G_A-\bar G|$")
    n = hist[:, 0]
    anchor = 80
    predicted = hist[anchor - 1, 1] * prediction**(n - anchor)
    left.semilogy(n, predicted, "--", color=style.COLORS["theory"], label=r"Jacobian prediction $\propto\lambda_\perp^n$")
    left.set_xlabel("iteration $n$")
    left.set_ylabel("colour asymmetry")
    left.set_ylim(5e-15, 1)
    left.legend(fontsize=8)
    right.plot(n[1:], hist[1:, 1] / hist[:-1, 1], color=style.COLORS["gw"], label="measured ratio")
    right.axhline(prediction, color=style.COLORS["theory"], ls="--", label=r"$1-x(1+k_{\min}/3)$")
    right.set_xlabel("iteration $n$")
    right.set_ylabel(r"asymmetry$(n+1)$/asymmetry$(n)$")
    right.set_ylim(0.7, 0.95)
    right.legend(fontsize=8)
    fig.savefig(FIG / "sd_mod_gw_channels.pdf")
    plt.close(fig)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
