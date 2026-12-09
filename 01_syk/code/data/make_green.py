"""Export the imaginary-time Green function G(tau) of SYK and KT (exact diagonalisation) and of the large-N
Schwinger-Dyson (SD) solution as plain CSV tables, next to the thermodynamics written by make_data.py.

    G(tau) = (1/N_maj) sum_i <chi_i(tau) chi_i(0)>_beta,   0 <= tau <= beta,   G(0) = G(beta) = 1/2

Run (about 2 h with 12 threads, peak memory 7 GB; SYK N = 26 and N = 28 take about 50 min each):
    cd 01_syk/code/data && ../../../.venv/bin/python make_green.py
    ../../../.venv/bin/python make_green.py --add --sizes 10 18                         # add or redo SYK sizes only
    ../../../.venv/bin/python make_green.py --sizes 16 20 --max-samples 5 --out /tmp     # quick test
Outputs: syk_ed_green.csv, kt_ed_green.csv, syk_large_N_green.csv.
Columns, units and checks are explained in README.md.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_data import INTEGER_COLUMNS, T_GRID, moment_matching_scale  # noqa: E402
from tmcore import majorana as mj, models, sd  # noqa: E402

SYK_SIZES = tuple(range(8, 30, 2))                         # all sizes of syk_ed_thermo.csv
PROFILE_BETAS = (1.0, 5.0, 10.0, 20.0, 100.0)             # full tau profiles at these beta J
TAU_FRAC = np.round(np.linspace(0.0, 1.0, 101), 10)       # tau / beta of the profiles
SD_T_MIN = 1e-3                                           # SD solved for beta J <= 1000; below, use the conformal form
SD_DTAU = 0.004


def grid_points(T_values):
    """(T, beta, tau/beta) rows: tau = beta/2 at every T, the whole profile at the PROFILE_BETAS."""
    rows = []
    for T in T_values:
        beta = 1.0 / T
        fracs = TAU_FRAC if np.any(np.isclose(beta, PROFILE_BETAS, rtol=1e-12)) else (0.5,)
        rows += [(T, beta, f) for f in fracs]
    return np.array(rows)


def block(M, nq: int, p_row: int, p_col: int):
    """Rows in parity sector p_row, columns in sector p_col of a full-space sparse operator."""
    return M.tocsr()[mj.basis_states(nq, p_row)][:, mj.basis_states(nq, p_col)]


def eigh(H):
    return np.linalg.eigh(H.real if np.abs(H.imag).max() == 0 else H)


def green(Ee, Eo, A, beta, tau, n_avg: int):
    """G at (beta_k, tau_k) from the Lehmann sum over even (m) and odd (n) eigenstates, A[m, n] = sum |<m|chi|n>|^2."""
    E0 = min(Ee.min(), Eo.min())
    ee, eo = (Ee - E0)[:, None], (Eo - E0)[:, None]
    term = (np.exp(-(beta - tau) * ee) * (A @ np.exp(-tau * eo))).sum(0) \
        + (np.exp(-tau * ee) * (A @ np.exp(-(beta - tau) * eo))).sum(0)
    Z = np.exp(-beta * ee).sum(0) + np.exp(-beta * eo).sum(0)
    return term / (n_avg * Z)


def check_derivative(Ee, Eo, A, n_avg: int, n_maj: int, beta: float = 10.0) -> float:
    """Relative deviation from the exact identity G'(0+) = 4 <H> / N_maj (any 4-body Majorana Hamiltonian)."""
    E0 = min(Ee.min(), Eo.min())
    ee, eo = Ee - E0, Eo - E0
    we, wo = np.exp(-beta * ee), np.exp(-beta * eo)
    Z = we.sum() + wo.sum()
    dG = np.sum(A * (ee[:, None] - eo[None, :]) * (we[:, None] - wo[None, :])) / (n_avg * Z)
    H_mean = (we @ Ee + wo @ Eo) / Z
    return abs(dG - 4 * H_mean / n_maj) / abs(4 * H_mean / n_maj)


# ------------------------------------------------------------------ SYK: disorder average over the cached samples
def syk_sample(N: int, seed: int, cached: np.ndarray):
    m = models.syk(N, seed=seed)
    nq = m.n_qubits
    Ee, Ve = eigh(m.matrix(parity=0, sparse=False, traceless=True))
    Eo, Vo = eigh(m.matrix(parity=1, sparse=False, traceless=True))
    diff = np.abs(np.sort(np.r_[Ee, Eo]) - np.sort(cached)).max()
    if diff > 1e-9:
        raise RuntimeError(f"SYK N={N} seed={seed}: spectrum differs from spectra.npz by {diff:.1e}")
    VeH = Ve.conj().T
    del Ve
    A = np.zeros((Ee.size, Eo.size))
    for i in range(N):
        A += np.abs(VeH @ (block(mj.majorana_matrix(i, N), nq, 0, 1) @ Vo)) ** 2
    return Ee, Eo, A, m.second_moment()


def syk_tables(sizes, max_samples):
    sp = np.load(HERE / "spectra.npz")
    pts = grid_points(T_GRID)
    beta, tau = pts[:, 1], pts[:, 1] * pts[:, 2]
    cols = []
    for N in sizes:
        seeds = sp[f"syk_N{N}_seeds"][:max_samples]
        t0, per = time.time(), {"": [], "_mm": []}
        for s, seed in enumerate(seeds):
            Ee, Eo, A, m2 = syk_sample(N, int(seed), sp[f"syk_N{N}"][s])
            lam = moment_matching_scale(m2, N)
            if s == 0:
                print(f"  SYK N={N}: G'(0+) vs 4<H>/N, relative deviation {check_derivative(Ee, Eo, A, N, N):.1e}",
                      flush=True)
            per[""].append(green(Ee, Eo, A, beta, tau, N))
            per["_mm"].append(green(lam * Ee, lam * Eo, A, beta, tau, N))
        n = len(seeds)
        table = dict(N=np.full(len(pts), N), n_maj=np.full(len(pts), N), samples=np.full(len(pts), n),
                     T=pts[:, 0], beta=beta, tau_over_beta=pts[:, 2])
        for units, g in per.items():
            g = np.array(g)
            table[f"G{units}"] = g.mean(0)
            table[f"G{units}_err"] = g.std(0, ddof=1) / np.sqrt(n) if n > 1 else np.full(len(pts), np.nan)
        cols.append(table)
        print(f"  SYK N={N}: {n} samples in {time.time() - t0:.0f} s", flush=True)
    order = ["N", "n_maj", "samples", "T", "beta", "tau_over_beta", "G", "G_err", "G_mm", "G_mm_err"]
    return {c: np.concatenate([t[c] for t in cols]) for c in order}


# ------------------------------------------------------------------ KT N = 3: one spectrum, no disorder
def kt_table(N: int = 3):
    """Even parity block only: the spectator Majorana (index n_maj) commutes with H and maps it onto the odd block,
    V_odd = sqrt(2) chi_s V_even with the same energies.  All N^3 components psi^{abc} have the same G (O(N)^3
    symmetry), so psi^{000} is used."""
    t0 = time.time()
    m = models.kt(N)
    n, nq = m.n_maj, m.n_qubits
    E, V = eigh(m.matrix(parity=0, sparse=False, traceless=True))
    cached = np.load(HERE.parents[2] / "02_kt" / "data" / f"kt_n{N}_dense_eigs.npy") if N == 3 else None
    if cached is not None and np.abs(np.sort(E) - np.sort(cached)).max() > 1e-9:
        raise RuntimeError("KT spectrum differs from 02_kt/data/kt_n3_dense_eigs.npy")
    Vo = np.sqrt(2.0) * (block(mj.majorana_matrix(n, n), nq, 1, 0) @ V)
    A = np.abs(V.conj().T @ (block(mj.majorana_matrix(0, n), nq, 0, 1) @ Vo)) ** 2
    del V, Vo
    print(f"  KT N={N}: G'(0+) vs 4<H>/N_maj, relative deviation {check_derivative(E, E, A, 1, n):.1e}", flush=True)
    lam = moment_matching_scale(m.second_moment(), n)
    pts = grid_points(T_GRID)
    beta, tau = pts[:, 1], pts[:, 1] * pts[:, 2]
    table = dict(N=np.full(len(pts), N), n_maj=np.full(len(pts), n), T=pts[:, 0], beta=beta,
                 tau_over_beta=pts[:, 2], G=green(E, E, A, beta, tau, 1), G_mm=green(lam * E, lam * E, A, beta, tau, 1))
    print(f"  KT N={N}: {E.size}-dim block, lambda = {lam:.5f}, {time.time() - t0:.0f} s", flush=True)
    return table


# ------------------------------------------------------------------ large-N SYK = KT: Schwinger-Dyson solution
def sd_table():
    t0 = time.time()
    T_sd = T_GRID[T_GRID >= SD_T_MIN * (1 - 1e-12)]
    results = sd.scan_beta(1.0 / T_sd, J=1.0, mult=(4,), dtau=SD_DTAU)
    bad = [r.beta for r in results if not r.converged]
    if bad:
        print(f"  warning: SD not converged at beta J = {bad}", flush=True)
    rows = []
    for r in results:
        u = np.r_[0.0, r.tau / r.beta, 1.0]
        g = np.r_[0.5, r.G[0], 0.5]
        fracs = TAU_FRAC if np.any(np.isclose(r.beta, PROFILE_BETAS, rtol=1e-12)) else (0.5,)
        for f in fracs:
            rows.append((1.0 / r.beta, r.beta, f, float(r.G_half()[0]) if f == 0.5 else float(np.interp(f, u, g))))
    rows = np.array(sorted(rows))                          # increasing T, then tau/beta (as the ED tables)
    print(f"  SD: {len(results)} temperatures, T = {T_sd.min():g} ... {T_sd.max():g}, {time.time() - t0:.0f} s",
          flush=True)
    return dict(T=rows[:, 0], beta=rows[:, 1], tau_over_beta=rows[:, 2], G=rows[:, 3])


def write_csv(path: Path, columns: dict) -> None:
    names = list(columns)
    table = np.column_stack([np.asarray(columns[c], float) for c in names])
    fmt = ["%d" if c in INTEGER_COLUMNS else "%.12g" for c in names]
    np.savetxt(path, table, delimiter=",", fmt=fmt, header=",".join(names), comments="")


def merge_syk(path: Path, new: dict) -> dict:
    """Replace the rows of the newly computed sizes in an existing syk_ed_green.csv (sorted by N, T, tau/beta)."""
    if not path.exists():
        return new
    old = np.genfromtxt(path, delimiter=",", names=True)
    keep = ~np.isin(old["N"], np.unique(new["N"]))
    merged = {c: np.concatenate([old[c][keep], new[c]]) for c in new}
    order = np.lexsort((merged["tau_over_beta"], merged["T"], merged["N"]))
    return {c: v[order] for c, v in merged.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", type=int, nargs="+", default=list(SYK_SIZES), help="SYK sizes N (default 8 10 ... 28)")
    ap.add_argument("--add", action="store_true",
                    help="compute only these SYK sizes and merge them into the existing syk_ed_green.csv")
    ap.add_argument("--max-samples", type=int, default=None, help="use at most this many disorder samples per N")
    ap.add_argument("--out", type=Path, default=HERE, help="output directory (default: next to this file)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"temperature grid: {T_GRID.size} points; profiles at beta J = {PROFILE_BETAS}", flush=True)
    if args.add:
        path = args.out / "syk_ed_green.csv"
        write_csv(path, merge_syk(path, syk_tables(args.sizes, args.max_samples)))
        print(f"added SYK N = {args.sizes} to {path}", flush=True)
        return
    write_csv(args.out / "syk_large_N_green.csv", sd_table())
    write_csv(args.out / "kt_ed_green.csv", kt_table(3))
    write_csv(args.out / "syk_ed_green.csv", syk_tables(args.sizes, args.max_samples))
    print(f"wrote syk_ed_green.csv, kt_ed_green.csv, syk_large_N_green.csv in {args.out}", flush=True)


if __name__ == "__main__":
    main()
