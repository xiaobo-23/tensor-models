"""04 - Unequal ranks O(N1) x O(N2) x O(N3) and finite-N trends of the ground-state energy.

(i)  O(N1) x O(N2) x O(2) (KMPT 1802.10263, Sec. 6.3): H is a combination of Casimirs [their eq. (6.23)], so
     all eigenvalues of 4H/g are integers; for even N1, N2 the ground state is a singlet with
     E0 = -(g/8)(N1 + N2) N1 N2  (saturating their bound (3.23)).  Checked by full ED for N1, N2 in {2, 3, 4}
     (both parity blocks) and by Lanczos for O(4)^2 x O(2); for O(4)^2 x O(2) we also find the 4 singlets
     (KMPT: energies +-16g, +-4g) as the null space of C_a + C_b + C_c.
(ii) E0 per Majorana for all small rank triples, in natural units (J^2 = g^2 N1 N2 N3 = 1) and moment-matched
     units (J_eff^2 = r J^2 so that Tr H^2/(d N_maj) = J_eff^2/64), compared with large-N SYK.
Outputs: data/kt_unequal.json, slides/figures/kt_unequal_spectra.pdf, slides/figures/kt_e0_trend.pdf
"""
import time

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.sparse.linalg import eigsh

from tmcore import style
import ktlib

E0_SYK = -0.04063                       # large-N SYK_4, J = 1 (common/README.md)
E0_PAKROUSKI_N4 = -np.sqrt(32 * (447 + np.sqrt(125601))) / 4 / 8   # PRL 122, 011601: E0 in g = 4 units -> J
FULL_ED_MAX_MAJ = 24
# KMPT Table 6 (direct diagonalisation, O(N1) x O(N2) x O(2)): {4E/g: degeneracy}, transcribed from the PDF
KMPT_TABLE6 = {
    (2, 2): {-8: 1, 0: 14, 8: 1},
    (2, 3): {-13: 2, -7: 6, -3: 2, -1: 22, 1: 22, 3: 2, 7: 6, 13: 2},
    (3, 3): {-20: 6, -16: 18, -12: 16, -8: 60, -4: 42, 0: 228, 4: 42, 8: 60, 12: 16, 16: 18, 20: 6},
    (2, 4): {-24: 1, -16: 2, -12: 16, -8: 23, -4: 16, 0: 140, 4: 16, 8: 23, 12: 16, 16: 2, 24: 1},
    (4, 3): {-34: 6, -28: 24, -24: 8, -22: 76, -20: 40, -18: 14, -16: 152, -14: 168, -12: 40, -10: 170,
             -8: 240, -6: 194, -4: 384, -2: 270, 0: 248, 2: 640, 4: 384, 6: 76, 8: 312, 10: 216, 14: 32,
             16: 128, 18: 168, 20: 64, 26: 10, 28: 24, 30: 6, 38: 2},
}


def full_spectrum(ranks, g):
    E = []
    for parity in (0, 1):
        s = ktlib.SectorED(ranks, g=g, parity=parity)
        E.append(s.solve(labels=False)[:, 0])
    return np.sort(np.concatenate(E))


def extreme_lanczos(ranks, g):
    """Lowest and highest eigenvalue, sector by sector (both parities)."""
    lo, hi = np.inf, -np.inf
    for parity in (0, 1):
        s = ktlib.SectorED(ranks, g=g, parity=parity)
        for two_q in s.sectors():
            idx = np.flatnonzero(s.charge2 == two_q)
            B = s.H[idx][:, idx].tocsr()
            if B.shape[0] < 200:
                e = np.linalg.eigvalsh(B.toarray())
                lo, hi = min(lo, e[0]), max(hi, e[-1])
            else:
                lo = min(lo, eigsh(B, k=1, which="SA", tol=1e-10)[0][0])
                hi = max(hi, eigsh(B, k=1, which="LA", tol=1e-10)[0][0])
    return float(lo), float(hi)


def singlets_442():
    """Singlet energies of O(4) x O(4) x O(2) (g = 1): null space of C_a + C_b + C_c in the Q^a_01 = 0 sectors."""
    found = []
    for parity in (0, 1):
        s = ktlib.SectorED((4, 4, 2), g=1.0, parity=parity)
        idx = np.flatnonzero(s.charge2 == 0)
        P = sum(C for C in s.casimirs.values())[idx][:, idx].tocsc()
        H = s.H[idx][:, idx].tocsc()
        vals, vecs = eigsh(P, k=10, sigma=-0.37, which="LM", tol=1e-12)
        V = vecs[:, np.abs(vals) < 1e-8]
        if V.shape[1]:
            U, sv, _ = np.linalg.svd(V, full_matrices=False)   # ARPACK's degenerate Ritz vectors are not
            V = U[:, sv > 1e-6 * sv.max()]                      # orthonormal: re-orthonormalise
            assert V.shape[1] == np.sum(np.abs(vals) < 1e-8) and np.abs(P @ V).max() < 1e-8
            found += np.linalg.eigvalsh(V.conj().T @ (H @ V)).tolist()
    return sorted(found)


def main():
    t0 = time.time()
    out = dict(o2_family=[], trend=[])
    spectra = {}
    # (i) N3 = 2 family: integer spectra, singlet ground states
    for N1 in (2, 3, 4):
        for N2 in (2, 3, 4):
            ranks = (N1, N2, 2)
            if np.prod(ranks) > FULL_ED_MAX_MAJ:        # (4,4,2): sectors of 8960 > 8192 -> Lanczos below
                continue
            E = full_spectrum(ranks, g=1.0)
            x = 4 * E
            levels, counts = np.unique(np.round(x).astype(int), return_counts=True)
            rec = dict(ranks=list(ranks), dim=int(E.size), integer_dev=float(np.max(np.abs(x - np.round(x)))),
                       E0_over_g=float(E[0]), symmetric=bool(np.allclose(E, -E[::-1], atol=1e-9)),
                       n_distinct=int(levels.size), levels_4E_over_g=levels.tolist(), degeneracies=counts.tolist())
            if N1 % 2 == 0 and N2 % 2 == 0:
                rec["E0_kmpt_over_g"] = -(N1 + N2) * N1 * N2 / 8
            if (N1, N2) in KMPT_TABLE6:
                rec["matches_kmpt_table6"] = dict(zip(levels.tolist(), counts.tolist())) == KMPT_TABLE6[(N1, N2)]
            out["o2_family"].append(rec)
            spectra[ranks] = (levels, counts)
            print(f"{ranks}: dim {E.size}, max|4E/g - int| = {rec['integer_dev']:.1e}, E0 = {E[0]:.4f} g, "
                  f"{levels.size} distinct, symmetric {rec['symmetric']}"
                  + (f", KMPT E0 = {rec['E0_kmpt_over_g']} g" if "E0_kmpt_over_g" in rec else "")
                  + (f", matches KMPT Table 6: {rec['matches_kmpt_table6']}" if "matches_kmpt_table6" in rec else ""))
    lo, hi = extreme_lanczos((4, 4, 2), g=1.0)
    out["o442"] = dict(E0_over_g=lo, Emax_over_g=hi, E0_kmpt_over_g=-16.0, singlets_over_g=singlets_442())
    print(f"(4,4,2) Lanczos: E0 = {lo:.8f} g, Emax = {hi:.8f} g; singlets {out['o442']['singlets_over_g']}")

    # (ii) E0 per Majorana for small rank triples (J = 1)
    triples = [(2, 2, 2), (2, 2, 3), (2, 2, 4), (2, 3, 3), (2, 2, 5), (2, 2, 6), (2, 3, 4), (3, 3, 3),
               (2, 2, 7), (2, 3, 5), (2, 2, 8), (2, 4, 4)]
    n3 = ktlib.load_json("kt_n3_levels.json")
    for ranks in triples:
        n_maj = int(np.prod(ranks))
        g = 1 / np.sqrt(n_maj)
        if ranks == (3, 3, 3):
            E0 = n3["E0_over_J"]
        elif n_maj <= FULL_ED_MAX_MAJ:
            E0 = float(full_spectrum(ranks, g)[0])
        else:
            E0 = extreme_lanczos(ranks, g)[0]
        r = ktlib.moment_ratio(ranks)
        out["trend"].append(dict(ranks=list(ranks), n_maj=n_maj, E0_over_J=E0, E0_per_maj=E0 / n_maj,
                                 moment_ratio=r, E0_per_maj_matched=E0 / n_maj / np.sqrt(r)))
        print(f"{ranks}: N_maj {n_maj}, E0/N_maj = {E0 / n_maj:.5f} (natural J), "
              f"{E0 / n_maj / np.sqrt(r):.5f} (moment-matched, r = {r:.4f})")
    r4 = ktlib.moment_ratio((4, 4, 4))
    out["pakrouski_n4"] = dict(E0_over_J=E0_PAKROUSKI_N4, E0_per_maj=E0_PAKROUSKI_N4 / 64,
                               E0_per_maj_matched=E0_PAKROUSKI_N4 / 64 / np.sqrt(r4), moment_ratio=r4)
    out["E0_syk_large_N"] = E0_SYK
    out["runtime_s"] = time.time() - t0
    ktlib.save_json("kt_unequal.json", out)

    style.use()
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.65), sharey=True)
    for ax, ranks in zip(axes, [(3, 3, 2), (4, 3, 2)]):
        lev, cnt = spectra[ranks]
        ax.vlines(lev, 0, cnt, color=style.COLORS["kt"], lw=1.6)
        ax.set_yscale("log")
        ax.set_ylim(0.7, None)
        ax.set_xlabel(r"$4E/g$")
        ax.text(0.03, 0.95, rf"$O({ranks[0]})\times O({ranks[1]})\times O(2)$", transform=ax.transAxes,
                va="top", fontsize=8)
    axes[0].set_ylabel("degeneracy")
    fig.savefig(ktlib.FIG / "kt_unequal_spectra.pdf")

    fig, ax = plt.subplots(figsize=(3.3, 2.45))
    tr = out["trend"]
    eq = [t for t in tr if len(set(t["ranks"])) == 1]          # filled: O(N)^3 (N = 4 from Pakrouski et al.)
    un = [t for t in tr if len(set(t["ranks"])) > 1]           # open: unequal ranks
    kt = style.COLORS["kt"]
    for key, mk in [("E0_per_maj", "s"), ("E0_per_maj_matched", "o")]:
        ax.plot([1 / t["n_maj"] for t in un], [t[key] for t in un], mk, mfc="none", color=kt, ms=4, mew=0.8)
        ax.plot([1 / t["n_maj"] for t in eq] + [1 / 64], [t[key] for t in eq] + [out["pakrouski_n4"][key]], mk,
                color=kt, ms=5)
    for t in eq:
        ax.annotate(f"$N={t['ranks'][0]}$", (1 / t["n_maj"], t["E0_per_maj"]), xytext=(-4, 5),
                    textcoords="offset points", fontsize=7, ha="right" if t["ranks"][0] == 2 else "center")
    ax.annotate(r"$N=4$", (1 / 64, out["pakrouski_n4"]["E0_per_maj"]), xytext=(0, 6),
                textcoords="offset points", fontsize=7, ha="center")
    ax.axhline(E0_SYK, color=style.COLORS["syk"], ls="--", lw=1.2)
    ax.set_xlim(0, 0.132)
    ax.set_xlabel(r"$1/N_{\rm maj}$")
    ax.set_ylabel(r"$E_0/(N_{\rm maj}J)$")
    ax.set_ylim(-0.14, -0.03)
    handles = [Line2D([], [], ls="none", marker="s", mfc="none", color=kt, ms=4, mew=0.8, label=r"natural $J$"),
               Line2D([], [], ls="none", marker="o", mfc="none", color=kt, ms=4, mew=0.8,
                      label=r"matched $J_{\rm eff}$"),
               Line2D([], [], color=style.COLORS["syk"], ls="--", lw=1.2, label=r"SYK, $N\to\infty$")]
    ax.legend(handles=handles, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3,
              handletextpad=0.3, columnspacing=0.9)
    fig.savefig(ktlib.FIG / "kt_e0_trend.pdf")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
