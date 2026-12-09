"""01 - Anatomy of the KT Hamiltonian: terms, constant, no bilinears, second moment.

Expands the raw tetrahedral sum  H = (g/4) sum psi^{a1b1c1} psi^{a1b2c2} psi^{a2b1c2} psi^{a2b2c1}
word by word with the Clifford algebra {psi_I, psi_J} = delta_IJ and checks:
  * only quartic monomials and a constant survive (no bilinears),
  * #distinct monomials = N1 N2 N3 [m1 m2 m3 + m1 m2 + m1 m3 + m2 m3] / 4,  m_i = N_i - 1,
  * every monomial is produced by exactly 4 index tuples (a Klein four-group orbit), so its coefficient is +-g,
  * the constant is (g/16) N1 N2 N3 (N1 - N2 + N3)   [= g N^4/16 for equal ranks; KMPT eq. (1.2)],
  * Tr H^2 / (dim N_maj) = (J^2/64) r  with  r = 4 #distinct / (N1 N2 N3)^2   (J^2 = g^2 N1 N2 N3).
Outputs: data/kt_counting.json, slides/figures/kt_moment_ratio.pdf
"""
from collections import defaultdict
from math import comb

import matplotlib.pyplot as plt
import numpy as np

from tmcore import models, style
import ktlib


def normal_form(word):
    """Reduce a product of Majoranas to (coefficient, sorted distinct indices) using psi_i psi_j = -psi_j psi_i
    (i != j) and psi_i^2 = 1/2."""
    w, coef, i = list(word), 1.0, 0
    while i < len(w) - 1:
        if w[i] == w[i + 1]:
            coef *= 0.5
            del w[i:i + 2]
            i = max(i - 1, 0)
        elif w[i] > w[i + 1]:
            w[i], w[i + 1] = w[i + 1], w[i]
            coef = -coef
            i = max(i - 1, 0)
        else:
            i += 1
    return coef, tuple(w)


def expand(ranks, g=1.0):
    """Brute-force expansion of the raw sum; returns {monomial: coefficient}, {monomial: [tuples]}."""
    N1, N2, N3 = ranks
    coef, origin = defaultdict(float), defaultdict(list)
    for t in ktlib.tetra_tuples(ranks):
        word = [models.kt_index(a, b, c, N2, N3) for a, b, c in ktlib.tetra_fields(t)]
        c, mono = normal_form(word)
        coef[mono] += 0.25 * g * c
        origin[mono].append(t)
    return coef, origin


def analyse(ranks):
    coef, origin = expand(ranks)
    quartic = {m: c for m, c in coef.items() if len(m) == 4}
    orbit_ok = all(sorted(origin[m]) == sorted(set(ktlib.klein_images(origin[m][0]))) for m in quartic)
    model = models.kt(ranks, g=1.0)
    Jsq = float(np.prod(ranks))                        # J^2 = g^2 N1 N2 N3 with g = 1
    r_code = model.second_moment() / (np.prod(ranks) * Jsq / 64.0)
    return dict(
        ranks=list(ranks), n_maj=int(np.prod(ranks)),
        raw_tuples=int(np.prod(ranks) ** 2),
        lengths=sorted({len(m) for m in coef}),
        n_distinct=len(quartic), n_distinct_formula=ktlib.distinct_terms_formula(ranks),
        n_syk=comb(int(np.prod(ranks)), 4),
        coef_abs=sorted({round(abs(c), 12) for c in quartic.values()}),
        tuples_per_monomial=sorted({len(origin[m]) for m in quartic}),
        klein_orbits=bool(orbit_ok),
        constant=coef.get((), 0.0), constant_formula=ktlib.constant_formula(ranks),
        constant_tmcore=float(model.trace_per_dim().real),
        moment_ratio=float(r_code), moment_ratio_formula=ktlib.moment_ratio(ranks),
    )


def main():
    cases = [(N, N, N) for N in (2, 3, 4, 5)] + [(2, 2, 3), (2, 3, 3), (3, 3, 2), (2, 3, 4), (3, 4, 2), (4, 4, 2)]
    rows = [analyse(r) for r in cases]
    for r in rows:
        print(f"{tuple(r['ranks'])}: distinct {r['n_distinct']} (formula {r['n_distinct_formula']}), "
              f"SYK {r['n_syk']}, |coef| {r['coef_abs']}, tuples/monomial {r['tuples_per_monomial']}, "
              f"Klein {r['klein_orbits']}, word lengths {r['lengths']}, const {r['constant']:.4f} "
              f"(formula {r['constant_formula']:.4f}, tmcore {r['constant_tmcore']:.4f}), "
              f"r {r['moment_ratio']:.6f} (formula {r['moment_ratio_formula']:.6f})")
        assert r["n_distinct"] == r["n_distinct_formula"] and r["lengths"] == [0, 4]
        assert r["coef_abs"] == [1.0] and r["tuples_per_monomial"] == [4] and r["klein_orbits"]
        assert abs(r["constant"] - r["constant_formula"]) < 1e-9 and abs(r["constant_tmcore"] - r["constant"]) < 1e-9
        assert abs(r["moment_ratio"] - r["moment_ratio_formula"]) < 1e-9
    # equal ranks beyond brute force: closed forms vs tmcore
    big = []
    for N in range(2, 11):
        big.append(dict(N=N, n_distinct=ktlib.distinct_terms_formula((N, N, N)),
                        n_distinct_tmcore=models.kt_distinct_quartic_terms(N),
                        n_syk=comb(N ** 3, 4), r=ktlib.moment_ratio((N, N, N)),
                        r_closed=1 - 3 / N ** 2 + 2 / N ** 3))
        assert big[-1]["n_distinct"] == big[-1]["n_distinct_tmcore"]
        assert abs(big[-1]["r"] - big[-1]["r_closed"]) < 1e-12
    ktlib.save_json("kt_counting.json", dict(cases=rows, equal_ranks=big))

    style.use()
    fig, ax = plt.subplots(figsize=(2.7, 2.2))
    x = np.linspace(2, 10, 200)
    ax.plot(x, 1 - 3 / x ** 2 + 2 / x ** 3, color=style.COLORS["theory"], lw=1.2, label=r"$1-3/N^2+2/N^3$")
    eq = [r for r in rows if len(set(r["ranks"])) == 1]
    ax.plot([r["ranks"][0] for r in eq], [r["moment_ratio"] for r in eq], "s", color=style.COLORS["kt"],
            label=r"KT, $\mathrm{Tr}\,H^2$ from code")
    ax.axhline(1.0, color=style.COLORS["syk"], ls="--", lw=1, label=r"SYK, $N\to\infty$")
    ax.set_xlabel(r"$N$")
    ax.set_ylabel(r"$64\,\mathrm{Tr}H^2/(d\,N_{\rm maj}J^2)$")
    ax.set_ylim(0.4, 1.08)
    ax.legend(loc="lower right")
    fig.savefig(ktlib.FIG / "kt_moment_ratio.pdf")
    print("wrote", ktlib.FIG / "kt_moment_ratio.pdf")


if __name__ == "__main__":
    main()
