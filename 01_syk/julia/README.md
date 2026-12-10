# SYK exact diagonalisation in Julia

Julia versions of the exact-diagonalisation files of `../code`. Overview, the step-by-step procedure
and the list of what to check are in [`../../common/julia/README.md`](../../common/julia/README.md).

```
julia runtests.jl          # first: about a minute, no data and no extra packages needed
```

| Python (`../code`) | Julia (here) | note |
|---|---|---|
| `tmcore` (not in the repository) | `../../common/julia/TMCore.jl`, `NumpyRandom.jl` | written anew; same seeds give the same couplings |
| `syklib.py` | `syklib.jl` | cache is `syk_spectra_N{N}.jls` in `../data_julia` |
| `01_majorana_basics.py` | `01_majorana_basics.jl` | labels from 1 |
| `02_ed_spectra.py` | `02_ed_spectra.jl [Nmax]` | optional largest N |
| `03_ed_n28.py` | `03_ed_n28.jl` | |
| `04_lanczos_e0.py` | `04_lanczos_e0.jl` | own Lanczos instead of scipy `eigsh` |
| `06_level_statistics.py` | `06_level_statistics.jl [N]` | optional N of the form factor |
| `08_ed_vs_sd.py` | `08_ed_vs_sd.jl` | large-N values read from `../code/data/syk_large_N_thermo.csv` |
| `data/make_data.py` | `make_data.jl` | prints the largest difference from `../code/data/*.csv` |
| `data/make_green.py` | `make_green.jl [sizes] [max=n] [kt]` | same |
| `test_syk.py` | `runtests.jl` | ED tests, plus numbers from `../code/data/spectra.npz` |

Not converted: `05_sd_thermo.py`, `07_large_q.py` (not exact diagonalisation) and the figures.
Sample numbers: Python sample `s` (from 0) is entry `s + 1` of the Julia arrays; the seed is `10 000 N + s` in both.
