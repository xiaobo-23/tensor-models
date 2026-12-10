# Exact diagonalisation of SYK and KT in Julia

Julia versions of the exact-diagonalisation (ED) code of `01_syk/code` and `02_kt/code`. The Python
files are untouched; the Julia files sit next to them:

```
common/julia/TMCore.jl          the core: Majoranas as Pauli strings, the two models, ED helpers
common/julia/NumpyRandom.jl     numpy's default_rng(seed).normal() stream, so seeds mean the same samples
01_syk/julia/                   syklib.jl, the scripts 01 02 03 04 06 08, make_data.jl, make_green.jl, runtests.jl
02_kt/julia/                    ktlib.jl, the scripts 01 02 03 04 06, runtests.jl
```

No package has to be installed: only the standard libraries are used (LinearAlgebra, SparseArrays,
Statistics, Random, Printf, Serialization, Test).

## Read this first

1. **`tmcore` is missing from the repository.** Every Python script imports `tmcore` from
   `<tutorial>/common`, and that folder is not here. `TMCore.jl` is therefore not a translation: it
   is a new implementation of the same operations, written from the conventions that the scripts and
   their tests state.
2. **What was verified, and how.** There was no Julia available where this was written, so the Julia
   files have not been executed. Instead, every routine was first written in Python with the same
   steps and run against the data in `01_syk/code/data`, which the original Python produced:

   | check (Python mirror of the Julia routines) | result |
   |---|---|
   | SYK eigenvalues, N = 8 to 16, against `spectra.npz` | agree to 3e-15 |
   | KT eigenvalues, N = 2 and N = 3 (8192 states), against `spectra.npz` | agree to 3e-14 |
   | E(T), S(T) with errors, natural and moment-matched units, against the two thermo CSV files | agree to 5e-13 (the 12 printed digits) |
   | Green function of SYK N = 8, 10 (400 samples each) against `syk_ed_green.csv` | agree to 5e-13 |
   | Green function of KT N = 3 (all 686 rows) against `kt_ed_green.csv` | agree to 5e-13 |
   | KT N = 3 by charge sectors with Casimir labels | 34 levels, 110 multiplets, E0 = -(5/4) sqrt(41) g, gap 0.13611 J, as in `test_kt.py` |
   | KT O(4) x O(4) x O(2): extremes and singlets by Lanczos | E0 = -16 g, singlets at -16, -4, 4, 16 g |
   | numpy's random stream reproduced | 1.4 million normal numbers identical, bit for bit |

   The Julia files were then checked for syntax with a Julia grammar (tree-sitter), and for
   undefined names. **Please run the two test files first** (below): they compare Julia with numbers
   taken from your data, so a pass means the translation step is right as well.
3. **Labels start at 1.** `chi_i` here is `chi_{i-1}` in Python, qubit `k` is qubit `k-1`, sample
   number `s` (0, 1, ...) is entry `s + 1` of the arrays. Seeds are unchanged: `10 000 N + s`.

## Run

```
cd 01_syk/julia && julia runtests.jl        # about a minute
cd 02_kt/julia  && julia runtests.jl        # about a minute

cd 01_syk/julia
julia 01_majorana_basics.jl
julia 02_ed_spectra.jl 20                    # N <= 20, about a minute; without the 20: up to N = 26
julia 06_level_statistics.jl 20              # form factor at N = 20 (default 24)
julia 08_ed_vs_sd.jl
julia make_data.jl                           # E(T), S(T) tables; compares them with code/data/*.csv
julia make_green.jl 8 10 12                  # G(tau) tables; compares them with code/data/*.csv

cd 02_kt/julia
julia 01_counting.jl; julia 02_kt_n2_exact.jl; julia 03_kt_n3_ed.jl; julia 06_level_statistics.jl
julia 04_unequal_ranks.jl                    # a few minutes
```

Results go to `01_syk/data_julia` and `02_kt/data_julia` (JSON to read, `.jls` for the later scripts),
never into the folders of the Python scripts. `make_data.jl` and `make_green.jl` print the largest
difference from the Python tables: this is the end-to-end check on your own data.

## The procedure, step by step

The same eight steps serve both models. For each step: where the code is, and what to check.

| # | step | code | what makes it right |
|---|---|---|---|
| 1 | **Majorana -> Pauli string.** `chi_{2k-1} = Z_1..Z_{k-1} X_k / sqrt 2`, `chi_{2k} = Z_1..Z_{k-1} Y_k / sqrt 2`. A string is stored as `c X^x Z^z` with bit masks `x`, `z`; `Y = i X Z`. | `TMCore.jl`: `gamma_string` (l. 63) | `{chi_i, chi_j} = delta_ij` (test "Jordan-Wigner worked example") |
| 2 | **Product of strings.** `(X^x1 Z^z1)(X^x2 Z^z2) = (-1)^popcount(z1 & x2) X^(x1 xor x2) Z^(z1 xor z2)`. This one sign rule is the whole fermionic algebra. | `Base.:*` (l. 70), `monomial` (l. 81) | `chi_1 chi_2 = (i/2) Z_1`, `chi_1 chi_2 chi_3 chi_4 = -(1/4) Z_1 Z_2` |
| 3 | **Hamiltonian = list of strings.** Each term `c chi chi chi chi` becomes one string; equal strings are added; the identity string is the constant of H and is removed. | `pauli_sum` (l. 95), `Model` (l. 222-238) | `Tr H^2 / dim = sum |c|^2` (`second_moment`, l. 241) |
| 4 | **The model.** SYK: `binomial(N,4)` couplings in lexicographic order of `i<j<k<l`, variance `3! J^2 / N^3`. KT: all `N1^2 N2^2 N3^2` index choices of the tetrahedron, coefficient `g/4`, `g = J / sqrt(N1 N2 N3)`. | `syk_couplings` (l. 266), `syk` (l. 275), `kt_terms` (l. 300), `kt` (l. 320); the random numbers: `NumpyRandom.jl` | SYK: stored eigenvalues reproduced. KT: 8, 135, 864 distinct terms; constant `(g/16) N1 N2 N3 (N1 - N2 + N3)` |
| 5 | **Matrix in one parity block.** A string sends basis state `s` to `s xor x` with sign `(-1)^popcount(s & z)`. H never changes the parity of the number of 1 bits, so only states of one parity are kept. | `basis_states` (l. 117), `dense_block` (l. 134), `sparse_block` (l. 156) | sparse = dense; H Hermitian and traceless; `[H, P] = 0` |
| 6 | **Diagonalise.** SYK: the two parity blocks, dense. KT: each parity block is split further by a conserved charge (next section). Large sizes, lowest level only: Lanczos. | `syklib.jl`: `block_spectra` (l. 104), `spectra` (l. 160); `ktlib.jl`: `SectorED` (l. 123-156), `solve` (l. 191); `TMCore.jl`: `lanczos_lowest` (l. 451) | N mod 8 degeneracies; KT spectra against exact values |
| 7 | **From the eigenvalues.** `Z = sum exp(-beta E)`, `E/N`, `S/N = (log Z + beta <H>)/N`, `C/N`; degeneracies; gap ratios; form factor. | `thermodynamics` (l. 412), `unique_levels` (l. 386); `01_syk/julia/06_level_statistics.jl`: `gap_ratios`, `spectral_form_factor` | `S -> (1/2) log 2` at high T; tables equal to the Python CSV files |
| 8 | **From the eigenvectors: G(tau).** With `A[m,n] = sum_i |<m|chi_i|n>|^2` between even (m) and odd (n) eigenstates, `G = sum A [e^{-(beta-tau)E_m - tau E_n} + e^{-tau E_m - (beta-tau)E_n}] / (N Z)`. | `01_syk/julia/make_green.jl`: `syk_sample` (l. 75), `green` (l. 45), `check_derivative` (l. 61) | `G(0) = 1/2`, `G(tau) = G(beta - tau)`, `G'(0+) = 4 <H>/N` |

Disorder average (SYK only): every quantity is computed per sample and then averaged (quenched),
with the standard error over samples: `syklib.jl`, `averaged_thermodynamics` (l. 207).

### The extra steps of KT

| # | step | code | what makes it right |
|---|---|---|---|
| K1 | **Order the Majoranas** so that `psi^{1bc}` and `psi^{2bc}` share qubit `k = (b-1) N3 + c`. Then `Q = i sum_bc psi^{1bc} psi^{2bc} = -(1/2) sum_k Z_k` is diagonal. | `ktlib.jl`: `cartan_order` (l. 94) | test "Cartan ordering and the sector charge" builds Q and compares it with the diagonal |
| K2 | **Sectors.** `q = (number of 1 bits among the first N2 N3 qubits) - N2 N3 / 2` labels the blocks of H. N = 3: ten blocks, the largest 2016, instead of one of 8192. | `SectorED` (l. 136-156), `block` (l. 172), which stops if an operator connects two sectors | sector spectrum = dense spectrum |
| K3 | **Casimirs.** `C_a = sum_{i<j} (i sum_bc psi^{ibc} psi^{jbc})^2`, likewise `C_b`, `C_c`. They commute with H and with Q. | `TMCore.jl`: `casimir_terms` (l. 347) | `[H, C] = 0`; for O(2), `C = Q^2`; for O(3), `C = j (j + 1)` |
| K4 | **Labels.** Diagonalise `H + sum eps_x C_x` with three small generic `eps`: degeneracies between different multiplets are lifted, so each eigenvector has definite `(C_a, C_b, C_c)`; then read `<H>` and `<C_x>`. | `solve` (l. 191-217) | multiplicity = degeneracy / dimension of the irrep is an integer for all 110 multiplets |

## Points that are easy to get wrong

- **Bit order.** Qubit 1 is the least significant bit of the state number. In a Kronecker product
  it is the last factor: `Z_1 = kron(I, Z)`.
- **`Y = i X Z`.** A string with `x` and `z` both set on a qubit is `X Z = -i Y` there, so printed
  coefficients carry factors of `i` (`pauli_label` in `01_majorana_basics.jl`).
- **Which block is "even".** Reordering the Majoranas by an odd permutation exchanges the two parity
  blocks. The KT ordering of step K1 is odd for some ranks, e.g. (2,2,3). Compare both blocks
  together, or use the same ordering on both sides. For an odd number of Majoranas (KT, N = 3) the
  two blocks have the same spectrum, and one of them is the irreducible representation.
- **Odd number of Majoranas.** A spectator Majorana completes the last qubit. The entropy of the
  8192 states is `log(8192)`; the tables add `(1/2) log 2` so that `S -> (N_maj / 2) log 2` at high
  temperature (`make_data.jl`, `kt_tables`).
- **Degenerate levels.** Levels closer than `1e-10` are one level (`unique_levels`). In the stored
  spectra the largest numerical splitting inside a level is 7e-14 and the smallest true gap is 6e-9.
- **`-0.0`.** Julia dictionaries and `unique` treat `-0.0` and `0.0` as different; rounded energies
  and Casimirs are passed through `rounded` (`ktlib.jl`, l. 48) before they are used as keys.
- **Degenerate eigenvectors by Lanczos.** One run finds one vector of a degenerate level. To collect
  all of them (`singlets_442` in `02_kt/julia/04_unequal_ranks.jl`), the found vectors are projected
  out and each new run starts from a new random vector.
- **Random numbers.** `NumpyRandom.jl` reproduces numpy's stream, so `seed_of(N, s)` gives the
  Python couplings. Only the rare tail values (beyond 3.65 standard deviations) pass through
  `log1p` and may differ in the last bit.

## Not converted

- `05_sd_thermo.py`, `07_large_q.py` (01_syk) and `05_bilinear_spectrum.py` (02_kt): they solve
  Schwinger-Dyson or kernel equations, not exact diagonalisation.
- The figures. The Julia scripts write the numbers; the Python figure code can stay as it is.
- The cache format: `.jls` (Julia serialisation) instead of `.npz`. `08_ed_vs_sd.jl` reads the
  large-N values from `01_syk/code/data/syk_large_N_thermo.csv` instead of `syk_sd_thermo.json`.
