# KT exact diagonalisation in Julia

Julia versions of the exact-diagonalisation files of `../code`. Overview, the step-by-step procedure
and the list of what to check are in [`../../common/julia/README.md`](../../common/julia/README.md).

```
julia runtests.jl          # first: about a minute, no data and no extra packages needed
```

| Python (`../code`) | Julia (here) | note |
|---|---|---|
| `tmcore` (not in the repository) | `../../common/julia/TMCore.jl` | written anew |
| `ktlib.py` | `ktlib.jl` | `SectorED(ranks; g, parity)`, `solve(s; labels)` |
| `01_counting.py` | `01_counting.jl` | |
| `02_kt_n2_exact.py` | `02_kt_n2_exact.jl` | |
| `03_kt_n3_ed.py` | `03_kt_n3_ed.jl [dense]` | the dense 8192 cross-check only on request |
| `04_unequal_ranks.py` | `04_unequal_ranks.jl` | own Lanczos; singlets by deflation instead of shift-invert |
| `06_level_statistics.py` | `06_level_statistics.jl` | reads `../data_julia/kt_n3_rows.jls` written by 03 |
| `test_kt.py` | `runtests.jl` | recomputes what the Python tests read from data files |

Not converted: `05_bilinear_spectrum.py` (roots of kernel equations, not exact diagonalisation) and the figures.
Labels start at 1: `psi^{abc}` with `a, b, c = 1..N`; the sector charge `Q^a_{12}` is `Q^a_{01}` of the Python files.
