"""01 - Majoranas as Pauli strings, the N = 4 worked example, and the normalisation of SYK_4.

* Jordan-Wigner: chi_2k = Z_0 ... Z_{k-1} X_k / sqrt 2,  chi_2k+1 = Z_0 ... Z_{k-1} Y_k / sqrt 2
* checks (N = 8): {chi_i, chi_j} = delta_ij, P = prod_k (-2i chi_2k chi_2k+1) = diag((-1)^popcount), [H, P] = 0
* N = 4: H = J_0123 chi_0 chi_1 chi_2 chi_3 = -(J_0123 / 4) P, so E = -J_0123/4 (even) and +J_0123/4 (odd)
* counting: C(N, 4) quartic terms and their Pauli weights for N = 8 ... 32
* Tr H^2 / (dim N) over 200 disorder samples versus its exact average (N-1)(N-2)(N-3) / (64 N^3)

Writes data/syk_basics.json and slides/figures/syk_second_moment.pdf.   Cost: 3-13 s.
"""
from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np
import matplotlib.pyplot as plt

from syklib import mean_second_moment_exact, save_json, savefig, second_moment_seed, syk_couplings
from tmcore import majorana as mj, models, style

WORKED_PRODUCTS = ((4, (0, 1)), (4, (0, 1, 2, 3)), (8, (0, 2, 4, 6)), (8, (1, 3, 4, 7)))   # (N, Majorana indices)
COUNTING_SIZES = (8, 12, 16, 20, 24, 28, 32)
SECOND_MOMENT_SIZES = (*range(8, 34, 2), 40, 48, 56, 64)
SECOND_MOMENT_SAMPLES = 200


def pauli_label(c, x: int, z: int, n_qubits: int) -> tuple[complex, str]:
    """Write c X^x Z^z (bit masks x, z) as (coefficient, 'Z0 Y1 ...'), using X_k Z_k = -i Y_k on each qubit."""
    ops, coef = [], complex(c)
    for k in range(n_qubits):
        has_x, has_z = (x >> k) & 1, (z >> k) & 1
        if has_x and has_z:
            ops.append(f"Y{k}")
            coef *= -1j
        elif has_x:
            ops.append(f"X{k}")
        elif has_z:
            ops.append(f"Z{k}")
    return coef, " ".join(ops) if ops else "1"


def format_coefficient(c) -> str:
    """Short text for a real, imaginary or general complex coefficient."""
    c = complex(c)
    if abs(c.imag) < 1e-12:
        return f"{c.real:+.4g}"
    if abs(c.real) < 1e-12:
        return f"{c.imag:+.4g}i"
    return f"{c:.4g}"


def worked_examples() -> dict:
    """Pauli strings of a few Majorana products, and the spectrum of the N = 4 model."""
    out = {}
    for n_maj, idx in WORKED_PRODUCTS:
        c, x, z = mj.monomial(idx, mj.majorana_strings(n_maj))
        coef, label = pauli_label(c, x, z, mj.n_qubits(n_maj))
        key = "chi" + "chi".join(str(i) for i in idx)
        out[key] = dict(n_maj=n_maj, coef=format_coefficient(coef), pauli=label)
        print(f"  {key:16s} = {format_coefficient(coef)} {label}")
    # N = 4 has a single term:  H = J0123 chi0 chi1 chi2 chi3 = -(J0123/4) Z0 Z1 = -(J0123/4) P
    model = models.syk(4, seed=1)
    J0123 = model.terms[0][0].real
    E_even = np.linalg.eigvalsh(model.matrix(0, sparse=False))
    E_odd = np.linalg.eigvalsh(model.matrix(1, sparse=False))
    out["N4_model"] = dict(J0123=J0123, E_even=E_even, E_odd=E_odd, predicted_even=-J0123 / 4)
    print(f"  N=4 SYK (seed 1): J0123 = {J0123:.4f}; even block {E_even}, odd block {E_odd}  (= -/+ J0123/4)")
    return out


def clifford_checks(n_maj: int = 8) -> dict:
    """Largest deviations (all should be ~1e-16) from
    {chi_i, chi_j} = delta_ij,  P = prod_k (-2i chi_2k chi_2k+1) = diag((-1)^popcount)  and  [H, P] = 0."""
    n_qubits = mj.n_qubits(n_maj)
    dim = 1 << n_qubits
    chi = [mj.majorana_matrix(i, n_maj).toarray() for i in range(n_maj)]
    anticommutator_err = max(np.abs(a @ b + b @ a - (i == j) * np.eye(dim)).max()
                             for i, a in enumerate(chi) for j, b in enumerate(chi))
    P = np.eye(dim, dtype=complex)
    for k in range(n_qubits):
        P = P @ (-2j * chi[2 * k] @ chi[2 * k + 1])
    parity_signs = 1 - 2 * (mj.popcount(np.arange(dim)) & 1)
    parity_err = np.abs(P - np.diag(parity_signs)).max()          # whole matrix: P must also be diagonal
    H = models.syk(n_maj, seed=1).matrix(sparse=False)
    commutator = np.abs(H @ P - P @ H).max()
    print(f"  N={n_maj}: max |{{chi_i,chi_j}} - delta_ij| = {anticommutator_err:.1e},"
          f" max |P - diag((-1)^popcount)| = {parity_err:.1e}, max |[H,P]| = {commutator:.1e}")
    return dict(n_maj=n_maj, anticommutator_err=anticommutator_err, parity_err=parity_err, H_P_commutator=commutator)


def counting(sizes=COUNTING_SIZES) -> list:
    """Hilbert-space sizes, number C(N, 4) of quartic terms, and Pauli weights (number of qubits on which the
    Jordan-Wigner image of a quartic term acts non-trivially)."""
    rows = []
    for N in sizes:
        maj = mj.majorana_strings(N)
        weights = np.array([bin(x | z).count("1") for _c, x, z in
                            (mj.monomial(idx, maj) for idx in combinations(range(N), 4))])
        rows.append(dict(N=N, qubits=N // 2, dim=2 ** (N // 2), parity_block=2 ** (N // 2 - 1), terms=comb(N, 4),
                         pauli_weight_mean=weights.mean(), pauli_weight_max=int(weights.max())))
        print(f"  N={N:2d}: {N // 2:2d} qubits, dim {2 ** (N // 2):6d}, C(N,4) = {comb(N, 4):6d} terms,"
              f" Pauli weight mean {weights.mean():.2f} max {weights.max()}")
    return rows


def second_moment(sizes=SECOND_MOMENT_SIZES, samples: int = SECOND_MOMENT_SAMPLES) -> list:
    """Tr H^2 / (dim N) for `samples` disorder samples at each N, against the exact disorder average.

    (chi_i chi_j chi_k chi_l)^2 = 1/16 and distinct quartic terms are trace-orthogonal, so Tr H^2 / dim =
    sum J_ijkl^2 / 16, whose average is C(N,4) (3!/N^3) / 16 = N (N-1)(N-2)(N-3) / (64 N^3).  The couplings are
    drawn exactly as in tmcore.models.syk; for N <= 14 the last sample is also checked against the full model."""
    rows = []
    for N in sizes:
        values = np.array([np.sum(syk_couplings(N, second_moment_seed(N, s)) ** 2) / 16 / N for s in range(samples)])
        if N <= 14:
            model = models.syk(N, seed=second_moment_seed(N, samples - 1))
            assert abs(model.second_moment() / N - values[-1]) < 1e-14
        rows.append(dict(N=N, mean=values.mean(), std=values.std(ddof=1), exact=mean_second_moment_exact(N)))
    return rows


def fig_second_moment(rows):
    style.use()
    fig, ax = plt.subplots(figsize=style.HALF)
    N = np.array([r["N"] for r in rows])
    ax.errorbar(N, 64 * np.array([r["mean"] for r in rows]), yerr=64 * np.array([r["std"] for r in rows]),
                fmt="o", color=style.COLORS["syk"], ms=3.5, capsize=1.5, lw=0.8,
                label=f"{SECOND_MOMENT_SAMPLES} samples (mean, sd)")
    N_line = np.linspace(7, 66, 300)
    ax.plot(N_line, (1 - 1 / N_line) * (1 - 2 / N_line) * (1 - 3 / N_line), color=style.COLORS["theory"], lw=1.0,
            label=r"$(1-\frac{1}{N})(1-\frac{2}{N})(1-\frac{3}{N})$")
    ax.axhline(1.0, color=style.COLORS["grey"], ls=":", lw=1.0)
    ax.set_xlabel(r"$N$")
    ax.set_ylabel(r"$64\,\mathrm{Tr}\,H^2/(2^{N/2} N J^2)$")
    ax.set_xlim(6, 66)
    ax.set_ylim(0.3, 1.08)
    ax.legend(loc="lower right", fontsize=7)
    savefig(fig, "syk_second_moment.pdf")
    plt.close(fig)


def main():
    print("worked examples (Jordan-Wigner, chi_2k = Z_<k X_k / sqrt2, chi_2k+1 = Z_<k Y_k / sqrt2):")
    examples = worked_examples()
    print("Clifford algebra and parity:")
    clifford = clifford_checks(8)
    print("counting:")
    counts = counting()
    moments = second_moment()
    print("Tr H^2 / (dim N) over disorder:")
    for r in moments:
        if r["N"] in (8, 16, 24, 32):
            print(f"  N={r['N']:2d}: mean {r['mean']:.6f}, sample s.d. {r['std']:.6f};  exact average {r['exact']:.6f}"
                  f"  (large N: 1/64 = {1 / 64:.6f})")
    save_json("syk_basics.json", dict(examples=examples, clifford=clifford, counting=counts, second_moment=moments))
    fig_second_moment(moments)


if __name__ == "__main__":
    main()
