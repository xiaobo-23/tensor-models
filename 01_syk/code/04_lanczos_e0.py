"""04 - Ground-state energy of SYK_4 at N = 28 and 30 by sparse Lanczos (scipy eigsh), several samples.

E0 = lowest eigenvalue over the two parity blocks.  For N mod 8 in {2, 6} (here N = 30) the blocks are
isospectral, so the even block suffices.  Lanczos converges the lowest eigenvalue to ~1e-10 (relative) but can miss
degenerate copies, so degeneracies are counted only from the dense spectra (02, 03).
Results are saved after every sample in data/syk_lanczos_e0.json; a rerun skips the samples already done.
Cost: ~6 min (2 threads).
"""
from __future__ import annotations

import time

from syklib import DATA, check_threads, load_json, rmt_class, save_json, seed_of
from tmcore import ed, models

PLAN = {28: 10, 30: 8}               # N -> number of disorder samples (raise to scale up)
RESULTS = "syk_lanczos_e0.json"


def main():
    check_threads()
    results = load_json(RESULTS) if (DATA / RESULTS).exists() else {}
    for N, n_samples in PLAN.items():
        rows = results.setdefault(str(N), [])
        done = {row["seed"] for row in rows}
        blocks = (0,) if rmt_class(N)["isospectral_blocks"] else (0, 1)
        for s in range(n_samples):
            seed = seed_of(N, s)
            if seed in done:
                continue
            t0 = time.time()
            model = models.syk(N, seed=seed)
            e0_blocks = {p: float(ed.lowest(model, 1, parity=p)[0][0]) for p in blocks}
            e0 = min(e0_blocks.values())
            rows.append(dict(seed=seed, E0=e0, E0_blocks=e0_blocks, seconds=time.time() - t0))
            print(f"  N={N} seed={seed}: E0/N = {e0 / N:.6f}  ({time.time() - t0:.0f} s)", flush=True)
            save_json(RESULTS, results)
    save_json(RESULTS, results)


if __name__ == "__main__":
    main()
