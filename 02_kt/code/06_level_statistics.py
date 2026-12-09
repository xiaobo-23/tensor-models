"""06 - Level statistics of the N = 3 KT spectrum: why symmetry sectors matter (and why N = 3 is too small).

Uses the labelled N = 3 spectrum from 03 (data/kt_n3_rows.npz).  The adjacent-gap ratio
r_n = min(s_n, s_{n+1}) / max(s_n, s_{n+1}) is computed for
  (a) all 8192 eigenvalues          - exact multiplet degeneracies give s = 0;
  (b) the distinct energies          - mixes unrelated symmetry sectors;
  (c) each O(3)^3 sector (C_a, C_b, C_c) separately, every multiplet counted once, ratios pooled.
Reference values (common/README.md): Poisson 0.386, GOE 0.5307, GUE 0.5996, GSE 0.6744.
Output: data/kt_level_stats.json
"""
from collections import defaultdict

import numpy as np

import ktlib

G = 3 ** -1.5


def ratios(E):
    s = np.diff(np.sort(E))
    a, b = s[:-1], s[1:]
    m = np.maximum(a, b)
    ok = m > 0
    return np.minimum(a, b)[ok] / m[ok], int(np.sum(~ok))


def main():
    rows = np.load(ktlib.DATA / "kt_n3_rows.npz")["rows"]
    E = rows[:, 0] / G
    s = np.diff(np.sort(E))
    r_all, undefined = ratios(E)
    distinct = np.unique(np.round(E, 6))
    r_distinct, _ = ratios(distinct)

    sectors = defaultdict(set)
    for e, _q, Ca, Cb, Cc in rows:
        sectors[(round(Ca, 6), round(Cb, 6), round(Cc, 6))].add(round(e / G, 6))
    pooled, sizes = [], []
    for key, levels in sectors.items():
        sizes.append(len(levels))
        if len(levels) >= 3:
            pooled += ratios(np.array(sorted(levels)))[0].tolist()
    pooled = np.array(pooled)
    out = dict(
        n_eigenvalues=int(E.size), fraction_zero_spacings=float(np.mean(s < 1e-9)),
        r_all_mean=float(r_all.mean()) if r_all.size else None, r_all_count=int(r_all.size),
        r_all_undefined=undefined,
        n_distinct=int(distinct.size), r_distinct_mean=float(r_distinct.mean()), r_distinct_count=int(r_distinct.size),
        n_sectors=len(sectors), max_levels_per_sector=int(max(sizes)),
        sector_size_histogram={int(k): int(v) for k, v in zip(*np.unique(sizes, return_counts=True))},
        r_sector_mean=float(pooled.mean()) if pooled.size else None, r_sector_count=int(pooled.size),
        r_sector_sem=float(pooled.std(ddof=1) / np.sqrt(pooled.size)) if pooled.size > 1 else None,
        reference=dict(Poisson=0.386, GOE=0.5307, GUE=0.5996, GSE=0.6744),
    )
    ktlib.save_json("kt_level_stats.json", out)
    for k, v in out.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
