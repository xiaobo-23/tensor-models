"""Export E(T) and S(T) of SYK and KT (exact diagonalisation) as plain CSV tables, for your own analysis.

Run (about 10 s):   cd 01_syk/code/data && ../../../.venv/bin/python make_data.py
Inputs (nothing is diagonalised when they exist):
    01_syk/data/syk_spectra_N{8..28}.npz   SYK spectra of Part 1 (02_ed_spectra.py, 03_ed_n28.py)
    02_kt/data/kt_n3_dense_eigs.npy        KT N = 3 spectrum of Part 2 (03_kt_n3_ed.py)
    01_syk/data/syk_sd_thermo.json         large-N SYK of Part 1 (05_sd_thermo.py)
Outputs, next to this file: syk_ed_thermo.csv, kt_ed_thermo.csv, syk_large_N_thermo.csv, spectra.npz.
Columns, units and conventions are explained in README.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TUTORIAL = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))                     # 01_syk/code, for syklib
import syklib  # noqa: E402
from tmcore import ed, models  # noqa: E402

SYK_SIZES = range(8, 30, 2)
KT_SIZES = (2, 3)
KT3_CACHE = TUTORIAL / "02_kt" / "data" / "kt_n3_dense_eigs.npy"
SD_RESULTS = syklib.DATA / "syk_sd_thermo.json"
ROUND_T = (1e-3, 2e-3, 5e-3, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0)
INTEGER_COLUMNS = ("N", "n_maj", "samples")


def temperature_grid(t_min: float = 1e-4, t_max: float = 20.0, n: int = 186) -> np.ndarray:
    """n log-spaced temperatures (35 per decade); the point nearest to each value in ROUND_T is moved onto it."""
    T = np.geomspace(t_min, t_max, n)
    for t in ROUND_T:
        T[np.argmin(np.abs(np.log(T / t)))] = t
    T = np.array([float(f"{t:.6g}") for t in T])
    assert np.all(np.diff(T) > 0)
    return T


T_GRID = temperature_grid()
BETAS = 1.0 / T_GRID


def moment_matching_scale(trH2_over_dim: float, n_maj: int) -> float:
    """lambda with lambda^2 Tr H^2 / (dim n_maj) = 1/64, the N -> infinity value of SYK."""
    return float(np.sqrt(n_maj / (64.0 * trH2_over_dim)))


def e_and_s(E: np.ndarray, n_maj: int, scale: float = 1.0, entropy_offset: float = 0.0):
    """E/n_maj and S/n_maj on T_GRID for the spectrum scale * E."""
    t = ed.thermodynamics(scale * np.asarray(E), BETAS, n_maj)
    return t["E"], t["S"] + entropy_offset


def write_csv(name: str, columns: dict) -> None:
    names = list(columns)
    table = np.column_stack([np.asarray(columns[c], float) for c in names])
    fmt = ["%d" if c in INTEGER_COLUMNS else "%.12g" for c in names]
    np.savetxt(HERE / name, table, delimiter=",", fmt=fmt, header=",".join(names), comments="")


def stack(tables: list[dict]) -> dict:
    """Concatenate per-size tables (scalars are repeated along the temperature grid)."""
    return {c: np.concatenate([np.broadcast_to(t[c], T_GRID.shape) for t in tables]) for c in tables[0]}


# ------------------------------------------------------------------ SYK: disorder average over the cached samples
def syk_tables():
    tables, spectra = [], {}
    for N in SYK_SIZES:
        d = syklib.load_spectra(N)
        if d is None:
            print(f"  SYK N={N}: no valid cache {syklib.spectra_path(N)}; skipped")
            continue
        n = d["seeds"].size
        full = np.array([syklib.full_spectrum(d, s) for s in range(n)])
        trH2 = np.asarray(d["second_moment"], float)
        table = dict(N=N, n_maj=N, samples=n, T=T_GRID, beta=BETAS)
        for units, scales in (("", np.ones(n)), ("_mm", [moment_matching_scale(m, N) for m in trH2])):
            per_sample = np.array([e_and_s(E, N, lam) for E, lam in zip(full, scales)])     # (sample, E|S, T)
            mean = per_sample.mean(axis=0)
            sem = per_sample.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.full_like(mean, np.nan)
            for k, q in enumerate(("E", "S")):
                table[f"{q}_per_maj{units}"] = mean[k]
                table[f"{q}_per_maj{units}_err"] = sem[k]
        tables.append(table)
        spectra.update({f"syk_N{N}": full, f"syk_N{N}_trH2_over_dim": trH2, f"syk_N{N}_seeds": d["seeds"]})
        print(f"  SYK N={N}: {n} samples x {full.shape[1]} states")
    order = ["N", "n_maj", "samples", "T", "beta"] + [f"{q}_per_maj{u}{e}" for u in ("", "_mm") for q in "ES"
                                                      for e in ("", "_err")]
    return {c: stack(tables)[c] for c in order}, spectra


# ------------------------------------------------------------------ KT: one spectrum per size, no disorder
def kt_spectrum(N: int):
    model = models.kt(N)
    if N == 3:
        if KT3_CACHE.exists():
            E = np.sort(np.load(KT3_CACHE))
            if (E.size == model.irrep_dim and abs(E.mean()) < 1e-10
                    and np.isclose(np.mean(E**2), model.second_moment(), rtol=1e-10, atol=0)):
                return E, model
            print(f"  warning: {KT3_CACHE} does not match the KT N=3 Hamiltonian; diagonalising again")
        print("  KT N=3: dense 8192 x 8192 diagonalisation (~4.5 min, 2-3 GB; 02_kt/code/03_kt_n3_ed.py caches it)")
    return np.sort(ed.spectrum(model, traceless=True)), model


def kt_tables():
    tables, spectra = [], {}
    for N in KT_SIZES:
        E, model = kt_spectrum(N)
        n_maj = model.n_maj
        offset = 0.5 * np.log(2) / n_maj if n_maj % 2 else 0.0     # odd n_maj: unpaired Majorana (README.md)
        lam = moment_matching_scale(model.second_moment(), n_maj)
        table = dict(N=N, n_maj=n_maj, T=T_GRID, beta=BETAS)
        table["E_per_maj"], table["S_per_maj"] = e_and_s(E, n_maj, 1.0, offset)
        table["E_per_maj_mm"], table["S_per_maj_mm"] = e_and_s(E, n_maj, lam, offset)
        tables.append(table)
        spectra[f"kt_N{N}"] = E
        levels, degeneracy = ed.unique_levels(E)
        print(f"  KT N={N}: {n_maj} Majoranas, {E.size} states in {levels.size} levels (ground level "
              f"{degeneracy[0]}-fold), Tr H^2/(dim n_maj) = {model.second_moment() / n_maj:.6f}, lambda = {lam:.5f}")
    return stack(tables), spectra


# ------------------------------------------------------------------ large-N SYK (Schwinger-Dyson), reference curve
def large_n_table() -> dict:
    scan = json.loads(SD_RESULTS.read_text())["scan"]
    beta = np.asarray(scan["beta"], float)
    order = np.argsort(-beta)                                  # increasing T
    return dict(T=1.0 / beta[order], beta=beta[order], E_per_maj=np.asarray(scan["E"], float)[order],
                S_per_maj=np.asarray(scan["S"], float)[order])


def main():
    print(f"temperature grid: {T_GRID.size} points, T = {T_GRID[0]:g} ... {T_GRID[-1]:g} J")
    syk, syk_spectra = syk_tables()
    kt, kt_spectra = kt_tables()
    write_csv("syk_ed_thermo.csv", syk)
    write_csv("kt_ed_thermo.csv", kt)
    write_csv("syk_large_N_thermo.csv", large_n_table())
    np.savez_compressed(HERE / "spectra.npz", **syk_spectra, **kt_spectra)
    print(f"wrote syk_ed_thermo.csv, kt_ed_thermo.csv, syk_large_N_thermo.csv, spectra.npz in {HERE}")


if __name__ == "__main__":
    main()
