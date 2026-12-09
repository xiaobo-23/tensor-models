"""0-d melonic toy model: melons = trees, and what the SD iteration does below/at/above u_c.

G = 1 + u G^4 (Bonzom et al. 1105.3122, eq. 4.25 with D = 3) is iterated in its Dyson form
G <- 1/(1 - u G^3), the 0-d analogue of G <- (G0^{-1} - Sigma[G])^{-1}.
Outputs: ../data/th_toy.json, ../slides/figures/sd_th_toy.pdf.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import sdtheory as T
from tmcore import style

DATA, FIG = Path("../data"), Path("../slides/figures")


def main():
    style.use()
    out = {"map": "G <- 1/(1 - u G^3) (Dyson form), G0 = 1", "u_c": T.U_C, "G_c": T.G_C}
    out["fuss_catalan"] = T.toy_coeffs(8)
    exact = T.toy_coeffs(8)
    out["iterate_exact_through_order"] = {}
    for k in range(1, 6):
        s = T.toy_series_iterate(k, 7)
        out["iterate_exact_through_order"][k] = max(n for n in range(8) if s[:n + 1] == exact[:n + 1])
    out["iterate_coeffs"] = {k: T.toy_series_iterate(k, 7) for k in range(1, 6)}

    fig, (a1, a2) = plt.subplots(1, 2, figsize=style.FULL)
    nk = 200
    ks = np.arange(nk + 1)
    out["rates"] = {}
    for i, f in enumerate((0.5, 0.9, 0.99, 1.0)):
        u = f * T.U_C
        Gs = T.toy_solution(u)
        err = np.abs(T.toy_iterate(u, nk) - Gs)
        a1.semilogy(ks, err, color=style.CYCLE[i], label=rf"$u/u_c={f:g}$")
        if f < 1:
            r = T.toy_rung(u)
            k1 = int(np.argmax(err < 1e-3))
            kk = np.arange(k1, nk + 1)
            a1.semilogy(kk, 3 * err[k1] * r ** (kk - k1), ":", color=style.CYCLE[i], lw=1)
            meas = (err[k1 + 5] / err[k1]) ** (1 / 5)
            out["rates"][str(f)] = {"G_star": Gs, "predicted_3(G-1)": r, "measured": meas}
        else:
            a1.semilogy(ks[5:], 2 / (3 * ks[5:]), ":", color=style.CYCLE[i], lw=1)
            out["critical_k_times_error_k200"] = float(ks[-1] * err[-1])
    a1.set_ylim(1e-12, 1)
    a1.set_xlabel("iteration $k$")
    a1.set_ylabel(r"$|G_k - G_\ast|$")
    a1.legend(loc="upper right", fontsize=6.5)

    # above u_c: no fixed point; the iteration lingers near G_c and then escapes
    out["escape"] = {}
    for i, f in enumerate((1.001, 1.01, 1.1)):
        u = f * T.U_C
        Gk = T.toy_iterate(u, 600)
        n_esc = int(np.argmax(~np.isfinite(Gk))) if np.any(~np.isfinite(Gk)) else None
        delta = T.G_C**5 * (u - T.U_C)            # f(G_c) - G_c,  f''(G_c)/2 = 3/2
        pred = np.pi / np.sqrt(1.5 * delta)
        out["escape"][str(f)] = {"steps_measured": n_esc, "pi/sqrt(a delta)": pred}
        a2.plot(np.arange(len(Gk)), Gk, color=style.CYCLE[i + 4], label=rf"$u/u_c={f:g}$")
    a2.axhline(T.G_C, color="k", lw=0.8, ls="--")
    a2.text(140, T.G_C - 0.07, r"$G_c=4/3$", fontsize=8, ha="right")
    a2.set_ylim(0.9, 2.2)
    a2.set_xlim(0, 150)
    a2.set_xlabel("iteration $k$")
    a2.set_ylabel(r"$G_k$")
    a2.legend(loc="center right", fontsize=6.5)
    fig.savefig(FIG / "sd_th_toy.pdf")
    (DATA / "th_toy.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
