"""Helpers shared by the Part-1 (SYK) teaching scripts.

Model and units (as everywhere in the tutorial): N Majoranas with {chi_i, chi_j} = delta_ij and
    H = sum_{i<j<k<l} J_ijkl chi_i chi_j chi_k chi_l,    J_ijkl Gaussian, mean 0, variance 3! J^2 / N^3,
J = 1, energies and entropies per Majorana.  One disorder sample = one fixed draw of the C(N, 4) couplings.

Contents
  * paths and file I/O: outputs go to ../data and ../slides/figures, or to $SYK_DATA_DIR and $SYK_FIG_DIR
  * constants used by several scripts (large-N E0 and S0, Poisson <r~>, ensemble colours)
  * the N mod 8 classification of Majorana SYK_4 (You-Ludwig-Xu 2016; Cotler et al. 2016)
  * disorder seeds; exact parity-block spectra with a validated, resumable cache; disorder averages
  * exact disorder averages of Tr H^2 and of the fourth moment (Wick)
"""
from __future__ import annotations

import json
import os
import time
from math import comb
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.linalg import eigvalsh

from tmcore import ed, models, sd, style

# ------------------------------------------------------------------ paths and file I/O
CODE = Path(__file__).resolve().parent
PART = CODE.parent
DATA = Path(os.environ.get("SYK_DATA_DIR", PART / "data")).resolve()
FIG = Path(os.environ.get("SYK_FIG_DIR", PART / "slides" / "figures")).resolve()


def _to_builtin(o):
    """numpy scalars/arrays and non-string dict keys -> JSON-serialisable Python objects."""
    if isinstance(o, dict):
        return {str(k): _to_builtin(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_to_builtin(v) for v in o]
    if isinstance(o, np.ndarray):
        return _to_builtin(o.tolist())
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def save_json(name: str, obj) -> Path:
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / name
    path.write_text(json.dumps(_to_builtin(obj), indent=1))
    return path


def load_json(name: str):
    return json.loads((DATA / name).read_text())


def savefig(fig, name: str) -> Path:
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path)
    return path


# ------------------------------------------------------------------ constants used by several scripts
E0_LARGE_N = -0.04063027             # large-N ground-state energy per Majorana (SD fit of 05; checked in test_syk.py)
S0_LARGE_N = sd.zero_T_entropy(4)    # large-N zero-temperature entropy per Majorana, 0.2324238 (MS 2016 eq. 2.33)
R_POISSON = 2 * np.log(2) - 1        # <r~> of uncorrelated (Poisson) levels, 0.3863
ENSEMBLE_COLORS = {"GOE": style.COLORS["syk"], "GUE": style.COLORS["kt"], "GSE": style.COLORS["gw"]}

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def check_threads() -> None:
    """Print the BLAS/OpenMP thread settings.  They act only if set before numpy is imported, i.e. in the
    shell: run_all.sh sets all three (default 2), the Perlmutter job sets them to the allocated cores."""
    values = [os.environ.get(v) for v in THREAD_VARS]
    if None in values:
        print("note: OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS are not all set, so BLAS may use "
              "every core (run_all.sh sets them)")
    else:
        print("threads: " + ", ".join(f"{v}={x}" for v, x in zip(THREAD_VARS, values)))


# ------------------------------------------------------------------ N mod 8 classification (q = 4)
# The antiunitary particle-hole operator P (P H P^-1 = H) has P^2 = +1 for N mod 8 in {0, 2} and -1 for {4, 6};
# it preserves fermion parity for N mod 8 in {0, 4} and flips it for {2, 6}.  For one parity block this gives
#   N mod 8 = 0     GOE; the two blocks are not related by any symmetry; levels inside a block are simple
#   N mod 8 = 2, 6  GUE; P maps one block onto the other: the blocks are isospectral, every level of H is doubled
#   N mod 8 = 4     GSE; Kramers pairs: every level is doubly degenerate inside its block
# block_degeneracy: degeneracy of the levels inside one block; r_ref: large-matrix <r~> of the ensemble
# (Atas et al. 2013); dyson_beta: 1, 2, 4.
RMT = {
    0: dict(ensemble="GOE", dyson_beta=1, r_ref=0.5307, isospectral_blocks=False, block_degeneracy=1),
    2: dict(ensemble="GUE", dyson_beta=2, r_ref=0.5996, isospectral_blocks=True, block_degeneracy=1),
    4: dict(ensemble="GSE", dyson_beta=4, r_ref=0.6744, isospectral_blocks=False, block_degeneracy=2),
    6: dict(ensemble="GUE", dyson_beta=2, r_ref=0.5996, isospectral_blocks=True, block_degeneracy=1),
}


def rmt_class(N: int) -> dict:
    """Random-matrix class of SYK_4 with an even number N of Majoranas (see RMT)."""
    return RMT[N % 8]


# ------------------------------------------------------------------ disorder seeds and couplings
SEED_STRIDE = 10_000                 # seeds of different N never collide while sample < SEED_STRIDE


def seed_of(N: int, sample: int) -> int:
    """Disorder seed of sample number `sample` (0 <= sample < 10 000) at size N: 10 000 N + sample."""
    if not 0 <= sample < SEED_STRIDE:
        raise ValueError(f"sample must be in [0, {SEED_STRIDE}), got {sample}")
    return SEED_STRIDE * N + sample


def second_moment_seed(N: int, sample: int) -> int:
    """Seeds of the Tr H^2 sampling in 01_majorana_basics.py: 10 000 N + 50 000 + sample (the values of the
    original runs).  This equals seed_of(N + 5, sample); N + 5 is odd and only even N are diagonalised, so these
    samples never coincide with an exact-diagonalisation sample."""
    if not 0 <= sample < SEED_STRIDE:
        raise ValueError(f"sample must be in [0, {SEED_STRIDE}), got {sample}")
    return SEED_STRIDE * (N + 5) + sample


def syk_couplings(N: int, seed: int, J: float = 1.0) -> np.ndarray:
    """The C(N,4) couplings J_ijkl (i<j<k<l, lexicographic) exactly as drawn by tmcore.models.syk(N, seed=seed)."""
    return np.sqrt(6.0 / N**3) * J * np.random.default_rng(seed).normal(size=comb(N, 4))


# ------------------------------------------------------------------ exact spectra of one sample
class BlockSpectra(NamedTuple):
    E_even: np.ndarray        # eigenvalues in the even fermion-parity block, ascending
    E_odd: np.ndarray         # eigenvalues in the odd block, ascending
    second_moment: float      # Tr H^2 / dim (exact, from the Pauli coefficients)
    odd_computed: bool        # False if E_odd is a copy of E_even (isospectral blocks, see block_spectra)


def block_spectra(N: int, seed: int, diagonalise_isospectral_odd: bool = True) -> BlockSpectra:
    """Exact spectrum of one SYK_4 sample: one dense diagonalisation per fermion-parity block.

    H conserves fermion parity, so it is block diagonal with two blocks of dimension 2^(N/2 - 1).  For
    N mod 8 in {2, 6} the blocks are isospectral; with diagonalise_isospectral_odd=False the odd block is then
    copied from the even one instead of being diagonalised (half the cost at large N)."""
    model = models.syk(N, seed=seed)
    E_even = eigvalsh(model.matrix(0, sparse=False))
    if diagonalise_isospectral_odd or not rmt_class(N)["isospectral_blocks"]:
        E_odd = eigvalsh(model.matrix(1, sparse=False))
        return BlockSpectra(E_even, E_odd, model.second_moment(), True)
    return BlockSpectra(E_even, E_even.copy(), model.second_moment(), False)


# ------------------------------------------------------------------ cached spectra of many samples
PER_SAMPLE_KEYS = ("E_even", "E_odd", "odd_computed", "second_moment", "seeds")


def spectra_path(N: int) -> Path:
    return DATA / f"syk_spectra_N{N}.npz"


def load_spectra(N: int) -> dict | None:
    """All samples cached in data/syk_spectra_N{N}.npz, or None if there is no valid cache.

    A cache is valid only if it holds the seeds seed_of(N, 0), seed_of(N, 1), ... in this order.  Caches written
    before the per-sample flag `odd_computed` existed get it reconstructed: an odd block identical to the even one
    in an isospectral class was copied, every other odd block was diagonalised."""
    path = spectra_path(N)
    if not path.exists():
        return None
    with np.load(path) as f:
        d = {k: f[k] for k in f.files}
    n = d["seeds"].size
    if int(d["N"]) != N or not np.array_equal(d["seeds"], [seed_of(N, s) for s in range(n)]):
        print(f"warning: {path.name} does not hold the seeds seed_of({N}, 0..{n - 1}); ignoring it")
        return None
    if "odd_computed" not in d:
        copied = np.all(d["E_even"] == d["E_odd"], axis=1) & rmt_class(N)["isospectral_blocks"]
        d["odd_computed"] = ~copied
    return d


def first_samples(d: dict, n: int) -> dict:
    """The first n samples of a spectra dict (per-sample arrays sliced, the rest unchanged)."""
    return {k: (v[:n] if k in PER_SAMPLE_KEYS else v) for k, v in d.items()}


def spectra(N: int, n_samples: int, isospectral_odd_up_to: int = 22, checkpoint_seconds: float = 60.0,
            verbose: bool = True) -> dict:
    """Exact parity-block spectra of disorder samples 0 ... n_samples-1 at size N (cached and resumable).

    Samples already in data/syk_spectra_N{N}.npz are reused, missing ones are computed and appended; the file is
    rewritten at least every `checkpoint_seconds`, so a killed run resumes where it stopped.
    For N mod 8 in {2, 6} the odd block is diagonalised for N <= isospectral_odd_up_to, and for larger N only for
    sample 0 (which checks the isospectrality); otherwise it is a copy of the even block.

    Returns a dict with the per-sample arrays E_even, E_odd (n_samples x 2^(N/2-1)), odd_computed, second_moment
    (Tr H^2 / dim) and seeds, plus N and seconds (total compute time of the cached samples)."""
    cached = load_spectra(N)
    have = 0 if cached is None else cached["seeds"].size
    if have >= n_samples:
        return first_samples(cached, n_samples)
    columns = {k: list(cached[k]) if cached is not None else [] for k in PER_SAMPLE_KEYS}
    seconds = float(cached["seconds"]) if cached is not None else 0.0

    def write() -> dict:
        out = {k: np.array(v) for k, v in columns.items()}
        out.update(N=np.array(N), seconds=np.array(seconds))
        DATA.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(spectra_path(N), **out)
        return out

    last_write = time.time()
    for s in range(have, n_samples):
        t0 = time.time()
        seed = seed_of(N, s)
        result = block_spectra(N, seed, diagonalise_isospectral_odd=(N <= isospectral_odd_up_to or s == 0))
        for key, value in (("E_even", result.E_even), ("E_odd", result.E_odd), ("odd_computed", result.odd_computed),
                           ("second_moment", result.second_moment), ("seeds", seed)):
            columns[key].append(value)
        seconds += time.time() - t0
        if s + 1 < n_samples and time.time() - last_write > checkpoint_seconds:
            write()
            last_write = time.time()
            if verbose:
                print(f"  N={N}: {s + 1}/{n_samples} samples ({seconds:.0f} s), checkpoint written", flush=True)
    out = write()
    if verbose:
        print(f"  N={N}: {n_samples} samples ({n_samples - have} new), block dim {out['E_even'].shape[1]}, "
              f"{seconds:.1f} s -> {spectra_path(N).name}", flush=True)
    return out


def full_spectrum(d: dict, s: int) -> np.ndarray:
    """Sorted spectrum of H (both parity blocks) of sample s."""
    return np.sort(np.concatenate([d["E_even"][s], d["E_odd"][s]]))


def averaged_thermodynamics(full_spectra, betas, N: int) -> dict:
    """Canonical E/N, S/N and C/N at each beta, averaged over disorder samples (average of the per-sample values,
    i.e. quenched), with standard errors of the mean (ddof = 1; NaN for a single sample)."""
    per_sample = [ed.thermodynamics(E, betas, N) for E in full_spectra]
    n = len(per_sample)
    out = {"beta": np.asarray(betas, float), "samples": n}
    for key in ("E", "S", "C"):
        values = np.array([t[key] for t in per_sample])
        out[key] = values.mean(axis=0)
        out[f"{key}_err"] = values.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.full(values.shape[1], np.nan)
    return out


# ------------------------------------------------------------------ exact disorder averages
def mean_second_moment_exact(N: int) -> float:
    """<Tr H^2 / dim> / N for SYK_4 with <J^2> = 3! J^2 / N^3:  (N-1)(N-2)(N-3) / (64 N^3)  ->  1/64."""
    return (N - 1) * (N - 2) * (N - 3) / (64.0 * N**3)


def eta_commute(N: int, q: int = 4) -> float:
    """Average sign from commuting two random q-body terms that share k Majoranas (even q):
    eta_N = sum_k (-1)^k C(q,k) C(N-q,q-k) / C(N,q).  Wick for Gaussian J: <m4>/<m2>^2 = 2 + eta_N."""
    return sum((-1) ** k * comb(q, k) * comb(N - q, q - k) for k in range(q + 1)) / comb(N, q)
