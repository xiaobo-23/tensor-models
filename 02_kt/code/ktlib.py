"""Helpers for Part 2 (Klebanov-Tarnopolsky): term counting, U(1)-resolved ED with Casimir labels.

Conventions are those of tmcore (common/README.md): {psi, psi} = delta, so psi^2 = 1/2, and
    H = (g/4) sum_{all indices} psi^{a1 b1 c1} psi^{a1 b2 c2} psi^{a2 b1 c2} psi^{a2 b2 c1},
made traceless by dropping its identity component  (g/16) N1 N2 N3 (N1 - N2 + N3)  [KMPT eq. (1.2)].

Symmetry trick used for every spectrum in this part (same idea as Pakrouski et al. 2018):
re-order the Majoranas so that psi^{0bc} and psi^{1bc} sit on the SAME qubit.  Then the O(N1) generator
    Q^a_{01} = i sum_{bc} psi^{0bc} psi^{1bc} = -(1/2) sum_{k < N2 N3} Z_k
is diagonal, H is block diagonal in its eigenvalue q = popcount(s & mask) - N2 N3 / 2, and every block
is small enough for dense diagonalisation.  The three quadratic Casimirs commute with Q^a_{01} as well.
"""
from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh

from tmcore import majorana as mj, models

PART = Path(__file__).resolve().parents[1]
DATA = PART / "data"
FIG = PART / "slides" / "figures"
DATA.mkdir(exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------------- io
def save_json(name: str, obj) -> Path:
    path = DATA / name
    path.write_text(json.dumps(obj, indent=1, default=_np_default))
    return path


def load_json(name: str):
    return json.loads((DATA / name).read_text())


def _np_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


# ----------------------------------------------------------------------------------- counting
def tetra_tuples(ranks):
    """All N1^2 N2^2 N3^2 index tuples (a1, a2, b1, b2, c1, c2) of the raw tetrahedral sum."""
    N1, N2, N3 = ranks
    return product(range(N1), range(N1), range(N2), range(N2), range(N3), range(N3))


def tetra_fields(t):
    """The four fields of one raw term: every pair shares exactly one index (tetrahedron)."""
    a1, a2, b1, b2, c1, c2 = t
    return (a1, b1, c1), (a1, b2, c2), (a2, b1, c2), (a2, b2, c1)


def klein_images(t):
    """Images of a tuple under the Klein four-group {e, s_ab, s_ac, s_bc}; s_xy swaps x1<->x2 and y1<->y2."""
    a1, a2, b1, b2, c1, c2 = t
    return [t, (a2, a1, b2, b1, c1, c2), (a2, a1, b1, b2, c2, c1), (a1, a2, b2, b1, c2, c1)]


def distinct_terms_formula(ranks) -> int:
    """Distinct quartic monomials: tuples with at most one coincidence (a1=a2, b1=b2 or c1=c2), divided by 4."""
    N1, N2, N3 = ranks
    m1, m2, m3 = N1 - 1, N2 - 1, N3 - 1
    return N1 * N2 * N3 * (m1 * m2 * m3 + m1 * m2 + m1 * m3 + m2 * m3) // 4


def constant_formula(ranks, g=1.0) -> float:
    """Identity component Tr H_raw / dim = (g/16) N1 N2 N3 (N1 - N2 + N3)   [KMPT eq. (1.2)]."""
    N1, N2, N3 = ranks
    return g * N1 * N2 * N3 * (N1 - N2 + N3) / 16.0


def moment_ratio(ranks) -> float:
    """[Tr H^2 / (dim N_maj)] / (J^2/64) with J^2 = g^2 N1 N2 N3: each distinct monomial has coefficient
    +-g and square 1/16, so the ratio is 4 * (#distinct) / (N1 N2 N3)^2 -> 1 at large N."""
    N1, N2, N3 = ranks
    return 4 * distinct_terms_formula(ranks) / (N1 * N2 * N3) ** 2


# ----------------------------------------------------------------------------------- U(1)-resolved ED
def cartan_order(ranks):
    """Permutation old Majorana index -> new position, pairing psi^{0bc}, psi^{1bc} on qubit k = b N3 + c."""
    N1, N2, N3 = ranks
    perm = np.empty(N1 * N2 * N3, dtype=int)
    nxt = 2 * N2 * N3
    for a, b, c in product(range(N1), range(N2), range(N3)):
        old = models.kt_index(a, b, c, N2, N3)
        k = b * N3 + c
        if a == 0:
            perm[old] = 2 * k
        elif a == 1:
            perm[old] = 2 * k + 1
        else:
            perm[old] = nxt
            nxt += 1
    return perm


def permute_terms(terms, perm):
    return [(c, tuple(int(perm[i]) for i in idx)) for c, idx in terms]


class SectorED:
    """KT Hamiltonian (traceless) and the three quadratic Casimirs, block diagonal in Q^a_{01}.

    The Hilbert space is the parity-0 block of the Jordan-Wigner Fock space (one spectator Majorana
    is appended when N1 N2 N3 is odd), i.e. the irreducible representation of dimension 2^{floor(Nmaj/2)}.
    """

    def __init__(self, ranks, g=1.0, parity=0):
        self.ranks = tuple(ranks)
        self.model = models.kt(self.ranks, g=g)
        self.g = g
        self.n_maj = self.model.n_maj
        self.nq = self.model.n_qubits
        self.perm = cartan_order(self.ranks)
        ps = mj.pauli_sum(permute_terms(self.model.terms, self.perm), self.n_maj)
        self.constant = float(ps.pop((0, 0), 0.0).real)
        self.H = mj.to_sparse(ps, self.nq, parity)
        self.casimirs = {}
        for grp in ("a", "b", "c"):
            if grp in self.model.groups:
                cps = mj.pauli_sum(permute_terms(models.casimir_terms(self.model, grp), self.perm), self.n_maj)
                self.casimirs[grp] = mj.to_sparse(cps, self.nq, parity)
            else:                                   # O(1): no generators, Casimir = 0
                self.casimirs[grp] = None
        self.basis = mj.basis_states(self.nq, parity)
        npair = self.ranks[1] * self.ranks[2]
        self.mask = (1 << npair) - 1
        self.charge2 = 2 * mj.popcount(self.basis & self.mask) - npair     # 2 q  (q may be half-integer)

    @property
    def dim(self) -> int:
        return self.basis.size

    def sectors(self):
        return np.unique(self.charge2)

    def block(self, op, two_q):
        idx = np.flatnonzero(self.charge2 == two_q)
        B = op[idx][:, idx]
        leak = op[:, idx]
        leak = leak[np.flatnonzero(self.charge2 != two_q)]
        assert leak.nnz == 0 or abs(leak).max() < 1e-12, "operator does not conserve Q^a_01"
        return B.toarray()

    def solve(self, labels=True, eps=(0.0137, 0.0061, 0.0029)):
        """Eigenvalues of H in every Q^a_{01} sector; with labels=True, diagonalise H + sum eps_x C_x
        (all commute) so that every eigenvector carries definite Casimirs, then read <H> and <C_x>."""
        rows = []
        for two_q in self.sectors():
            Hb = self.block(self.H, two_q)
            if not labels:
                for e in np.linalg.eigvalsh(Hb):
                    rows.append((e, two_q / 2, np.nan, np.nan, np.nan))
                continue
            Cb = {x: (self.block(C, two_q) if C is not None else None) for x, C in self.casimirs.items()}
            A = Hb.copy()
            for e_x, x in zip(eps, ("a", "b", "c")):
                if Cb[x] is not None:
                    A += e_x * Cb[x]
            _, V = eigh(A)
            E = np.real(np.einsum("ij,ij->j", V.conj(), Hb @ V))
            cas = {x: (np.real(np.einsum("ij,ij->j", V.conj(), Cb[x] @ V)) if Cb[x] is not None
                       else np.zeros(len(E))) for x in ("a", "b", "c")}
            for k in range(len(E)):
                rows.append((E[k], two_q / 2, cas["a"][k], cas["b"][k], cas["c"][k]))
        return np.array(rows)


def spin_from_casimir(C):
    """j from C = j(j+1) (SO(3)/SU(2) normalisation of the KT generators)."""
    return 0.5 * (np.sqrt(1.0 + 4.0 * np.asarray(C)) - 1.0)


def group_levels(rows, tol=1e-7):
    """Collapse eigen-rows (E, q, Ca, Cb, Cc) into multiplets {(E, Ca, Cb, Cc): degeneracy}."""
    keys = {}
    for E, _q, Ca, Cb, Cc in rows:
        key = (round(E / tol) * tol, round(Ca, 6), round(Cb, 6), round(Cc, 6))
        keys[key] = keys.get(key, 0) + 1
    return keys
