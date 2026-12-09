"""
finite_n.py -- exact diagonalisation of the SYK, Klebanov-Tarnopolsky (KT) and Gurau-Witten (GW)
Hamiltonians at small size: thermal G(tau), energy and entropy, to compare with the large-N
Schwinger-Dyson solution.

All three models are written with Majoranas {chi_a, chi_b} = delta_ab and normalised so that the
leading large-N self-energy is Sigma = J^2 G^3 with the same J:

    SYK   N Majoranas          H = sum_{i<j<k<l} J_ijkl chi_i chi_j chi_k chi_l ,   <J_ijkl^2> = 6 J^2 / N^3
    KT    N^3 Majoranas        H = (g/4) psi^{a1b1c1} psi^{a1b2c2} psi^{a2b1c2} psi^{a2b2c1},   g = J / N^(3/2)
    GW    4 n^3 Majoranas      H = g sum psi_0^{a01 a02 a03} psi_1^{a01 a12 a13} psi_2^{a02 a12 a23} psi_3^{a03 a13 a23},
                                                                                             g = J / n^(3/2)
(constant terms of the KT Hamiltonian, from index coincidences, are dropped: H is traceless).

Symmetry is used to make the diagonalisation cheap.  The Majoranas are placed in the Jordan-Wigner
string so that some symmetry generators are diagonal in the occupation basis:
    SYK : fermion parity;
    KT  : the SO(2) rotation of the first index in its (0,1) plane becomes a particle number, and
          the rotations by pi of the second and third index become parities of qubit subsets;
    GW  : two SO(2) charges become particle numbers and four reflections become parities.
`diagonalize` checks that H is block diagonal in the resulting sectors before using them.
"""
import itertools
import math
from collections import Counter
import numpy as np
import scipy.sparse as sp

__all__ = ["syk_model", "kt_model", "gw_model", "hamiltonian", "diagonalize", "thermodynamics",
           "two_point", "ground_energy"]

_I = sp.identity(2, format="csr", dtype=complex)
_X = sp.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
_Y = sp.csr_matrix(np.array([[0, -1j], [1j, 0]], dtype=complex))
_Z = sp.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))


def _kron(ops):
    out = ops[0]
    for o in ops[1:]:
        out = sp.kron(out, o, format="csr")
    return out


def majorana_operators(n_majorana, slot=None):
    """Sparse gamma_m with gamma_m^2 = 1 and {gamma_m, gamma_m'} = 2 delta  (chi_m = gamma_m / sqrt 2).

    slot[m] is the position of Majorana m in the Jordan-Wigner string: slots 2k and 2k+1 sit on
    qubit k (qubit 0 = most significant bit) as Z..Z X_k and Z..Z Y_k.  For an odd number of
    Majoranas the last slot is represented by Z..Z on all qubits, which gives the irreducible
    representation of dimension 2^((n-1)/2)."""
    slot = list(range(n_majorana)) if slot is None else list(slot)
    assert sorted(slot) == list(range(n_majorana))
    nq = n_majorana // 2
    by_slot = []
    for s in range(n_majorana):
        k, y = divmod(s, 2)
        if k == nq:                                   # odd count: the extra Majorana
            by_slot.append(_kron([_Z] * nq))
        else:
            by_slot.append(_kron([_Z] * k + [_Y if y else _X] + [_I] * (nq - k - 1)))
    return [by_slot[slot[m]] for m in range(n_majorana)], nq


def _perm_sign(seq):
    sign = 1
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] > seq[j]:
                sign = -sign
    return sign


# ----------------------------------------------------------------------------- the three models
def syk_model(N, J=1.0, seed=0):
    rng = np.random.default_rng(seed)
    terms = list(itertools.combinations(range(N), 4))
    coeffs = rng.normal(0.0, math.sqrt(6.0 * J**2 / N**3), size=len(terms))
    return dict(name=f"SYK N={N}", n_majorana=N, terms=terms, coeffs=list(coeffs), slot=None,
                sectors=[("parity", list(range(N // 2)))], dense=True)


def kt_model(N, J=1.0):
    """Klebanov-Tarnopolsky O(N)^3 model; Majorana label m = a N^2 + b N + c."""
    idx = lambda a, b, c: a * N * N + b * N + c
    g = J / N**1.5
    acc = Counter()
    for a1, a2, b1, b2, c1, c2 in itertools.product(range(N), repeat=6):
        ms = (idx(a1, b1, c1), idx(a1, b2, c2), idx(a2, b1, c2), idx(a2, b2, c1))
        if len(set(ms)) == 4:                          # coincident fermions give constants: dropped
            acc[tuple(sorted(ms))] += _perm_sign(ms)
    terms = [t for t, mult in acc.items() if mult != 0]
    coeffs = [acc[t] * g / 4.0 for t in terms]
    # Jordan-Wigner order: pair (0,b,c) with (1,b,c); then the a >= 2 Majoranas, pairing (a,0,c),(a,1,c).
    order = [idx(a, b, c) for b in range(N) for c in range(N) for a in (0, 1)]
    n_pair = N * N
    rest = [(a, b, c) for a in range(2, N) for c in range(N) for b in (0, 1)]
    rest += [(a, b, c) for a in range(2, N) for b in range(2, N) for c in range(N)]
    order += [idx(*t) for t in rest]
    slot = [0] * N**3
    for s, m in enumerate(order):
        slot[m] = s
    qubit = lambda a, b, c: slot[idx(a, b, c)] // 2
    sectors = [("number", list(range(n_pair)))]
    if N == 3:        # rotations by pi in the (0,1) plane of the b index and of the c index
        sectors.append(("parity", sorted({qubit(a, b, c) for a in range(N) for b in (0, 1) for c in range(N)})))
        sectors.append(("parity", sorted({qubit(a, b, c) for a in range(N) for b in range(N) for c in (0, 1)})))
    return dict(name=f"KT N={N}", n_majorana=N**3, terms=terms, coeffs=coeffs, slot=slot, sectors=sectors, dense=False)


def gw_model(n, J=1.0):
    """Gurau-Witten model with 4 colours; Majorana label m = colour n^3 + i n^2 + j n + k, where the
    index triples are (a01,a02,a03), (a01,a12,a13), (a02,a12,a23), (a03,a13,a23) for colours 0..3."""
    idx = lambda col, i, j, k: col * n**3 + i * n * n + j * n + k
    g = J / n**1.5
    terms, coeffs = [], []
    for a01, a02, a03, a12, a13, a23 in itertools.product(range(n), repeat=6):
        ms = (idx(0, a01, a02, a03), idx(1, a01, a12, a13), idx(2, a02, a12, a23), idx(3, a03, a13, a23))
        terms.append(tuple(sorted(ms)))
        coeffs.append(g * _perm_sign(ms))
    slot, sectors = None, []
    if n == 2:
        # pair colours 0,1 along a01 (their first index) and colours 2,3 along a23 (their third index)
        order = [idx(col, a, j, k) for col in (0, 1) for j in range(2) for k in range(2) for a in (0, 1)]
        order += [idx(col, i, j, a) for col in (2, 3) for i in range(2) for j in range(2) for a in (0, 1)]
        slot = [0] * (4 * n**3)
        for s, m in enumerate(order):
            slot[m] = s
        qb = lambda col, i, j, k: slot[idx(col, i, j, k)] // 2
        sectors = [("number", list(range(8))), ("number", list(range(8, 16))),
                   ("parity", [qb(0, 0, 1, k) for k in range(2)] + [qb(2, 1, j, 0) for j in range(2)]),   # a02 = 1
                   ("parity", [qb(0, 0, j, 1) for j in range(2)] + [qb(3, 1, j, 0) for j in range(2)]),   # a03 = 1
                   ("parity", [qb(1, 0, 1, k) for k in range(2)] + [qb(2, i, 1, 0) for i in range(2)]),   # a12 = 1
                   ("parity", [qb(1, 0, j, 1) for j in range(2)] + [qb(3, i, 1, 0) for i in range(2)])]   # a13 = 1
    return dict(name=f"GW n={n}", n_majorana=4 * n**3, terms=terms, coeffs=coeffs, slot=slot, sectors=sectors, dense=False)


# ----------------------------------------------------------------------------- Hamiltonian and its blocks
def hamiltonian(model):
    """Returns (H, chi, labels): H dense or sparse, chi = list of sparse Majorana operators (chi^2 = 1/2),
    labels = symmetry-sector label of every basis state."""
    gam, nq = majorana_operators(model["n_majorana"], model["slot"])
    dim = 2**nq
    if model["dense"]:
        pair = {}
        H = np.zeros((dim, dim), dtype=complex)
        for (i, j, k, l), c in zip(model["terms"], model["coeffs"]):
            for key in ((i, j), (k, l)):
                if key not in pair:
                    pair[key] = (gam[key[0]] @ gam[key[1]]).tocsr()
            P = (pair[(i, j)] @ pair[(k, l)]).tocoo()
            H[P.row, P.col] += (c / 4.0) * P.data
    else:
        H = sp.csr_matrix((dim, dim), dtype=complex)
        for (i, j, k, l), c in zip(model["terms"], model["coeffs"]):
            H = H + (c / 4.0) * (gam[i] @ gam[j] @ gam[k] @ gam[l])
        H.eliminate_zeros()
    states = np.arange(dim)
    labels = np.zeros(dim, dtype=np.int64)
    for kind, qubits in model["sectors"]:
        count = sum((states >> (nq - 1 - k)) & 1 for k in qubits)
        labels = labels * (len(qubits) + 1) + (count % 2 if kind == "parity" else count)
    chi = [g / math.sqrt(2.0) for g in gam]
    return H, chi, labels


def diagonalize(H, labels):
    """Diagonalise H sector by sector.  Returns a list of (indices, eigenvalues, eigenvectors)."""
    if sp.issparse(H):
        coo = H.tocoo()
        keep = np.abs(coo.data) > 1e-12
        assert np.all(labels[coo.row[keep]] == labels[coo.col[keep]]), "H is not block diagonal in these sectors"
    else:
        off = np.abs(H) * (labels[:, None] != labels[None, :])
        assert off.max() < 1e-12, "H is not block diagonal in these sectors"
    blocks = []
    for lab in np.unique(labels):
        idx = np.flatnonzero(labels == lab)
        Hb = H[idx][:, idx].toarray() if sp.issparse(H) else H[np.ix_(idx, idx)]
        E, V = np.linalg.eigh(Hb)
        blocks.append((idx, E, V))
    return blocks


def ground_energy(blocks):
    return min(E[0] for _, E, _ in blocks)


def thermodynamics(blocks, n_majorana, temperatures):
    """E/N, S/N and log Z / N from the spectrum.  For an odd number of Majoranas the irreducible
    representation has dimension 2^((N-1)/2); log Z is shifted by (1/2) log 2 so that the
    infinite-temperature entropy is (N/2) log 2, as for N free Majoranas."""
    E_all = np.concatenate([E for _, E, _ in blocks])
    E0 = E_all.min()
    out = {"T": np.asarray(temperatures, float), "E": [], "S": [], "logZ": []}
    for T in out["T"]:
        w = np.exp(-(E_all - E0) / T)
        Z = w.sum()
        E = (w * E_all).sum() / Z
        logZ = math.log(Z) - E0 / T + (0.5 * math.log(2.0) if n_majorana % 2 else 0.0)
        out["E"].append(E / n_majorana)
        out["logZ"].append(logZ / n_majorana)
        out["S"].append((logZ + E / T) / n_majorana)
    return {k: np.asarray(v) for k, v in out.items()}


def two_point(blocks, chi, betas, x):
    """G(tau = x beta) = Tr[e^{-(beta - tau) H} chi e^{-tau H} chi] / Z for one Majorana operator chi.
    Returns an array of shape (len(betas), len(x))."""
    x = np.asarray(x, float)
    E0 = ground_energy(blocks)
    G = np.zeros((len(betas), len(x)))
    chi = chi.tocsr()
    block_of = np.empty(chi.shape[0], dtype=np.int64)
    for n, (idx, _, _) in enumerate(blocks):
        block_of[idx] = n
    for ia, Ea, Va in blocks:
        rows = chi[ia]
        for nb in np.unique(block_of[rows.indices]):                      # sectors that chi connects to this one
            ib, Eb, Vb = blocks[nb]
            sub = rows[:, ib]
            X2 = np.abs(Va.conj().T @ (sub @ Vb)) ** 2                    # |<a| chi |b>|^2
            for n, beta in enumerate(betas):
                Wa = np.exp(-np.outer(1.0 - x, beta * (Ea - E0)))
                Wb = np.exp(-np.outer(x, beta * (Eb - E0)))
                G[n] += np.einsum("xa,xa->x", Wa @ X2, Wb)
    Z = np.array([sum(np.exp(-beta * (E - E0)).sum() for _, E, _ in blocks) for beta in betas])
    return G / Z[:, None]


if __name__ == "__main__":
    import time
    for model in (kt_model(2), syk_model(16), kt_model(3), gw_model(2)):
        t0 = time.time()
        H, chi, labels = hamiltonian(model)
        blocks = diagonalize(H, labels)
        nm = model["n_majorana"]
        G = two_point(blocks, chi[0], [10.0], [0.0, 0.25, 0.5])
        print(f"{model['name']:10s}: {nm} Majoranas, dim {H.shape[0]}, {len(blocks)} sectors (largest {max(len(b[0]) for b in blocks)}), "
              f"E0/N = {ground_energy(blocks)/nm:+.5f} J, G(tau)/beta J=10 at x=0,1/4,1/2: {np.round(G[0], 5)}  [{time.time()-t0:.1f}s]")
