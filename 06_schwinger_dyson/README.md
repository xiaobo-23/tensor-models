# Part 6 — Schwinger–Dyson equations: theory, numerics and applications (tag `sd`)

Parts 1–5 all use the large-N Schwinger–Dyson (SD) equation Σ = J²G³. This part explains it in three
sections:

- **A. Theory.** What the SD equations are:
  - an exact hierarchy that large N closes;
  - melons as trees;
  - the Φ-derivable (Luttinger–Ward) functional and why log Z is variational;
  - exact limits every solver must reproduce;
  - the conformal limit;
  - the ladder kernel as the Jacobian of the SD map;
  - real frequency;
  - where the solution stops describing the model.
- **B. Numerics.** How to solve them reliably:
  - discretisation;
  - why plain iteration fails at βJ = 9.198;
  - damping as a spectral step size;
  - Anderson and Newton–Krylov acceleration;
  - initial guesses;
  - an error budget;
  - low-temperature entropy and fits up to βJ = 10⁴;
  - real frequency versus Padé continuation;
  - a recipe.
- **C. Models.** How to apply them to SYK, KT and GW:
  - a four-step recipe and the coupling dictionary;
  - an exact second-moment check;
  - the SYK_q family (q = 2, 4, 6, 8);
  - KT units versus exact diagonalisation (ED);
  - GW colour channels, including a prediction of Part 3's colour-asymmetry decay rate;
  - unequal GW ranks: IR dimensions and thermodynamics;
  - pitfalls.

The three sections were written in parallel by three agents that reviewed each other's work. The
`coordination/` folder records how: the brief, the message board, the API contract and the shared notation.

Conventions follow `common/README.md`, with these additions:

- **J = 1, per Majorana.** Energies, entropies and log Z are per Majorana (N = N_maj) unless written as totals.
  S₀ = lim_{T→0} S/N is intensive.
- **Several field classes.** A model with field classes a has:
  - weights w_a (fractions of the Majoranas, Σ w_a = 1);
  - multiplicities m_a in the vertex (q = Σ m_a);
  - couplings J_a² = J² m_a/(q w_a).

  Then Σ_a = J_a² G_a^{m_a−1} Π_{b≠a} G_b^{m_b} and E/N = −(J²/q) ∫₀^β dτ Π_a G_a^{m_a}.
- **The tensor models.**
  - KT: J² = g²V with V = N₁N₂N₃.
  - GW: w_A = N_A/N_maj, J² = 4g²P/N_maj and J_A² = g²P/N_A.
- **Stopping rule.** Solvers stop on the RMS Matsubara residual ‖F(G) − G‖₂/√(classes · M).
- **Equation numbers.** Maldacena–Stanford (MS) numbers refer to the arXiv:1604.07818v1 PDF; the arXiv HTML
  rendering is offset. Gross–Rosenhaus (GR) numbers refer to arXiv:1610.01569v2.

## Contents

```
06_schwinger_dyson/
├── README.md
├── code/
│   ├── sdlib.py                  shared solver: weighted multi-class SD, 5 methods (fixed/adaptive mixing, Anderson,
│   │                             Newton–Krylov), grid Jacobian, thermodynamics with improved tails, real frequency + Padé
│   ├── sdtheory.py               analytic results: 0-d toy, conformal G_c and k_c(h), ladder kernel blocks,
│   │                             matched Luttinger–Ward functional, f0 generator, conformal spectral function
│   ├── sdmodels.py               model dictionary: syk_input, kt_input, gw_input, flavoured_input -> SDInput
│   ├── 01_zero_dim_toy.py        A: 0-d melonic toy G = 1 + uG⁴; iteration below/at/above u_c
│   ├── 02_closure_vector.py      A: exact SD identity of a 0-d O(N) integral and its large-N closure
│   ├── 03_phi_derivable.py       A: E from the formula equals −∂ log Z/∂β on the grid
│   ├── 04_variational.py         A: stationarity: log Z error O(δG²), energy error O(δG)
│   ├── 05_benchmarks.py          A: q = 2 exact, high-T series, large q
│   ├── 06_conformal_alphaG.py    A: leading non-conformal correction α_G at q = 4
│   ├── 07_kernel_ladder.py       A: Jacobian of the SD map = ladder kernel; Neumann series vs (1 − K)⁻¹
│   ├── 08_kc_spectrum.py         A: conformal k_c(h): operator dimensions and the iteration band
│   ├── 09_real_frequency.py      A: real-frequency spectral functions vs exact (q = 2) and conformal (q = 4) forms
│   ├── 10_stability.py           B: Jacobian edges, plain-iteration threshold, optimal mixing
│   ├── 11_accelerators.py        B: fixed/adaptive/Anderson/Newton; physical-root checks; starts
│   ├── 12_error_budget.py        B: grid, tail-cut and stopping errors; default vs improved thermodynamics
│   ├── 13_low_temperature.py     B: continuation to βJ = 10⁴; E₀, S₀, c fits with mesh/window envelopes
│   ├── 14_real_frequency.py      B: direct real-frequency SD vs multipoint Padé from noisy Matsubara data
│   ├── 15_slide_numbers.py       B: writes slides/sd_num_numbers.tex from the cached results
│   ├── 20_coupling_dictionary.py C: melon loops; exact KT and GW second moments
│   ├── 21_syk_family.py          C: E₀ and S₀ fits for q = 2, 4, 6, 8
│   ├── 22_kt_units.py            C: g <-> J; small-rank KT ED ground energies
│   ├── 23_gw_channels.py         C: Part 3's coloured flow and its predicted colour-asymmetry rate
│   ├── 24_gw_unequal.py          C: unequal GW ranks: IR dimensions, thermodynamics
│   ├── test_sd_theory.py, test_sd_numerics.py, test_sd_models.py    pytest checks of the slide numbers
│   ├── run_all.sh                all scripts, then the tests, then the deck
│   └── slurm/sd_low_temperature.sbatch    optional Perlmutter job for script 13
├── data/                         th_*.json (A), num_*.json/.npz (B), mod_*.json/.npz (C); num_references.json
│                                 records the sources opened to verify B's references
├── slides/
│   ├── sd_tutorial.tex           wrapper (title page + \input{sd_frames} + references)
│   ├── sd_frames.tex             \inputs the three sections; \input-able from 00_combined
│   ├── sd_theory.tex, sd_numerics.tex, sd_models.tex    the frames of sections A, B, C
│   ├── sd_num_numbers.tex        generated macros (script 15); do not edit by hand
│   ├── sd.bib                    14 entries, checked online against Crossref and arXiv
│   ├── figures/sd_{th,num,mod}_*.pdf    21 figures
│   └── sd_tutorial.pdf           built deck
└── coordination/                 how the part was written: BRIEF.md, BOARD.md (message log), INTERFACE.md
                                  (API contract of sdlib/sdtheory/sdmodels), NOTATION.md, section outlines
```

Deck outline (35 frames in 3 sections):

1. **A. What the Schwinger–Dyson equations are** (12 frames): roadmap; exact hierarchy and large-N closure;
   melons are trees; Φ-derivable functional; stationarity; three exact limits; conformal limit; the Jacobian
   is the ladder kernel; conformal kernel and the iteration band; real frequency; where SD stops describing
   the model; summary.
2. **B. Solving the Schwinger–Dyson equations** (11 frames): discretisation; plain iteration fails at a
   measurable temperature; the grid Jacobian explains it; damping; acceleration; initial guesses; error
   budget; low-T entropy and UV tails; reaching low T; real frequency; a recipe.
3. **C. Applying Schwinger–Dyson to SYK, KT and GW** (12 frames): four-step recipe; dictionary; second-moment
   check; SYK_q family; KT units; GW colour channels; reproducing Part 3; unequal GW ranks; IR dimensions;
   thermodynamics; pitfalls; summary of Part 6.

## How to run

```bash
bash /home/boxiao/research/tensor_models/tutorial/06_schwinger_dyson/code/run_all.sh
```

`run_all.sh` uses `R/.venv/bin/python` and 2 BLAS threads. It runs scripts 10–15, 01–09 and 20–24, then
`pytest test_sd_*.py`, and builds the deck with `common/beamer/build_deck.sh`. Settings:

- `PYTHON=...` chooses the interpreter;
- `THREADS=n` sets the number of threads;
- `SKIP_DECK=1` skips the deck.

To run a single step, run it from `code/`, for example:

```bash
cd code && ../../.venv/bin/python 13_low_temperature.py --refresh
```

Scripts 10–14, 21, 22 and 24 reuse their caches in `data/` unless given `--refresh`. Script 15 regenerates the
slide macros from the caches. `08_kc_spectrum.py` also plots the Jacobian edges measured by `10_stability.py`, so
it needs `data/num_stability.json`. That is why `run_all.sh` runs section B (10–15) before A (01–09) and C (20–24).

Runtimes were measured on the shared workstation with 2 threads per process. "First run" is a copy with an empty
`data/`; "re-run" reuses the caches. Times are wall clock including imports and plotting, and memory is the
peak resident set, both from `/usr/bin/time`. Delete `data/` (or pass `--refresh`) to recompute from scratch.

| step | first run | re-run (cached) | peak memory | notes |
|---|---|---|---|---|
| 10_stability.py | 29 s | 1.4 s | 0.54 GiB | Jacobian spectra up to βJ = 10⁴ |
| 11_accelerators.py | 32 s | 1.2 s | 0.75 GiB | 4 methods × 4 temperatures; 3 starts |
| 12_error_budget.py | 2.7 s | 1.0 s | 0.28 GiB | |
| 13_low_temperature.py | 53 s | 0.8 s | 1.94 GiB | three meshes to βJ = 10⁴, up to M = 2·10⁶ |
| 14_real_frequency.py | 1.7 s | 1.0 s | 0.15 GiB | |
| 15_slide_numbers.py | < 0.1 s | < 0.1 s | small | writes `slides/sd_num_numbers.tex` |
| 01–03, 07, 08 | ≈ 1 s each | same | ≤ 0.16 GiB | A's scripts always recompute |
| 04_variational.py | 9.3 s | same | 0.51 GiB | |
| 05_benchmarks.py | 2.7 s | same | 0.63 GiB | |
| 06_conformal_alphaG.py | 2.6 s | same | 0.35 GiB | |
| 09_real_frequency.py | 23 s | same | 1.01 GiB | real-axis SD, q = 4 up to βJ = 800 |
| 20, 22, 23 | ≈ 1 s each | ≈ 1 s each | ≤ 0.14 GiB | 20 and 23 always recompute |
| 21_syk_family.py | 29 s | 0.8 s | 0.48 GiB | q = 2, 4, 6, 8 on three meshes |
| 24_gw_unequal.py | 14.5 s | 1.7 s | 0.78 GiB | |
| pytest | 1.5 s | 1.5 s | small | 64 tests |
| deck build | ≈ 10 s | ≈ 10 s | small | 41 pages |
| **run_all.sh** | **≈ 3.7 min** | **66 s** | 1.94 GiB | measured end to end, exit 0 |

The first-run data reproduce the repository's caches bit for bit. Timings vary by a factor of 2–3 with machine
load.

### Perlmutter

`code/slurm/sd_low_temperature.sbatch` runs script 13 (`--refresh`) on one CPU node. It follows the conventions
of Part 5's templates:

- `-C cpu -q regular -t 48:00:00`;
- `module load python` and `$HOME/venvs/tm`, with the one-time setup in its header;
- `-o %x-%j.out`;
- an optional `-A` project line.

One scan needs about 2 GiB and a minute on two workstation threads, so the 48 h walltime is generous. Batch
independent production scans, with distinct output locations, to fill a node. The template was checked with
`bash -n` but has not been submitted.

## Python modules

`coordination/INTERFACE.md` is the full API contract. The essentials:

```python
import sdlib, sdmodels                                   # run from code/
inp = sdmodels.gw_input((5, 5, 5, 6, 6, 6))             # or syk_input(q=4), kt_input((3, 3, 3)), flavoured_input(...)
sol = sdlib.solve(20.0, M=4096, **inp.solve_kwargs())   # beta J = 20; 665 Majoranas, weights (25, 36, 36, 36)/133
sol.converged, sol.energy(), sol.entropy(improved=True) # True, -0.0395594, 0.253938 (per Majorana)
sol.diagnostics()["physical_per_class"]                 # [True, True, True, True]
```

- `converged=True` certifies only the nonlinear residual. Use `diagnostics()["physical_per_class"]` for the
  necessary sign and bound checks on G(τ) and G(iω).
- `log_z(improved=True)` leaves the solution unchanged. It treats the self-energy endpoint jump exactly and adds
  the omitted ω⁻² and ω⁻⁴ tails of the thermodynamic sums. This reduces the cutoff bias, but grid refinement is
  still needed.

## Verified numbers

Every number on the slides comes from the code and is asserted in the part's tests, or from a paper that was
opened. J = 1. Unless stated otherwise, q = 4 and quantities are per Majorana.

### A. Theory

E, S and log Z are extensive; the slides quote E/N and log Z/N. β𝒥 = βJ/√2 for q = 4 (MS (2.16)).

| quantity | value | source |
|---|---|---|
| 0-d melonic toy G = 1 + uG⁴ | u_c = 27/256, G_c = 4/3; tree counts 1, 1, 4, 22, 140, 969 (Fuss–Catalan) | 01 → `th_toy.json`; Bonzom et al. (4.25) |
| toy iteration G → 1/(1 − uG³), rate at u/u_c = 0.5, 0.9 | measured 0.2064, 0.5727; predicted 3(G − 1) = 0.2065, 0.5729 | 01 |
| toy at and above u_c | k\|G_k − G_c\| = 0.657 at k = 200 (theory 2/3); at 1.01 u_c it escapes after 37 steps (estimate 38.5) | 01 |
| 0-d O(N) closure, g = 1 | G_∞ = (√5 − 1)/2 = 0.6180; exact Ward identity to 2·10⁻¹⁴; N(G_N − G_∞) = −0.247 at N = 1024 | 02 → `th_closure.json` |
| Φ-derivability: E/N at βJ = 1, 10, 50 | −0.0144773, −0.0390228, −0.0405539. Formula + ∂_β(log Z/N) = −4·10⁻¹¹, −1·10⁻¹¹, −1·10⁻¹² (matched functional); 3·10⁻¹⁰, 6·10⁻⁸, 1.5·10⁻⁶ (`sdlib`, M = 4096) | 03 → `th_phi.json`; MS (2.25)–(2.27) |
| stationarity at βJ = 10: log Z error c₂ε² for G → G + εδG | c₂ = −6.8600 (Hessian) vs −6.8608 (measured; the gap is the ε³ term); top Hessian eigenvalue −0.011 (M = 1024); \|ΔE/N\| = 0.195ε | 04 → `th_variational.json` |
| q = 2 grid convergence | error slopes 1.986 (G) and 1.998 (E) vs dτ, at βJ = 10 and 50 | 05 → `th_benchmarks.json`; MS (2.21) |
| high-T series | remainder slopes 4.89 (series to β³) and 2.91 (to β) | 05 |
| large q at β𝒥 = 5 | q²(log Z/N − ½ log 2) → 3.2464; q × gap = −0.352 (q = 4) → −0.344 (q = 32) | 05; MS (2.30) |
| conformal prefactor | b = (4π)^(−1/4) = 0.5311 | `sdtheory`; MS (2.9)–(2.10) |
| first correction α_G to G_c | 0.2034 (β𝒥 = 17.7) → 0.1877 (566); extrapolated 0.18723 (MS: 0.1872); dτ-halving shift 7·10⁻⁸ | 06 → `th_alphaG.json`; MS (3.121)–(3.122), App. G |
| Jacobian = ladder kernel, βJ = 20, M = 1024 | finite-difference agreement 3.5·10⁻⁸; max\|Im k\| = 7·10⁻¹⁸; k_min = −1.3725; δG/δJ² identity to 1.1·10⁻⁹ | 07 → `th_kernel.json`; MS (3.44)–(3.45) |
| k_c(h) = 1 roots, q = 4 | h = 2, 3.7735, 5.6795, 7.6320 | 08 → `th_kc.json`; MS (3.73), (3.75) |
| band edge k_c(½), q = 4, 6, 8, ∞ | −2.356 (= −3π/4), −3.296, −3.975, −8. Degenerate for q = 2 (k_c ≡ −1) | 08 |
| damping x, q = 4, 6, 8 | stable for x < 2/(1 − k_c(½)) = 0.596, 0.466, 0.402; optimal 2/(2 − k_c(½)) = 0.459, 0.378, 0.335 | 08; agrees with `num_stability.json` |
| k_min heuristic (ours) | k_min ≈ −(3π/4)[1 − (π²/12)(π/L)²], L = log(βJ/a); a = 0.26 fitted at βJ = 10⁴; error 0.007 at βJ = 50, 3·10⁻⁴ at 3000 | 08 |
| real frequency | q = 2: max error 2.1·10⁻⁶ vs exact (βJ = 20, η = 0.02). q = 4: β𝒥[ρ(0)/ρ_c(0) − 1] = 0.3796, 0.3758, 0.3749 at βJ = 50, 200, 800; extrapolated 0.3746 vs (q − 2)α_G = 0.3744 | 09 → `th_spectral.json` |
| finite-N crossover | βJ ≈ 0.4N, an order-of-magnitude estimate from S/N = S₀ + cT/J | slide estimate; MS Sec. 4, Kitaev–Suh |

### B. Numerics

The residual is ‖F(G) − G‖₂/√(classes · M) in Matsubara space.

| quantity | value | source |
|---|---|---|
| plain-iteration instability, q = 4 | βJ* = 9.19845954 (dτ ≤ 0.005); 9.19845595 (dτ ≤ 0.0025). Found by solving k_min + 1 = 0, not by an iteration cutoff | 10 → `num_stability.json` |
| lowest Jacobian eigenvalue k_min, q = 4, at βJ = 10, 100, 1000, 10⁴ | −1.0451927, −1.8184533, −2.0758950, −2.1844147 (band edge −3π/4 = −2.356) | 10, dτ ≤ 0.02 |
| k_min, q = 2, βJ = 10⁴ | −0.9996859, equal to the discrete J²G(iπ/β)² | 10 |
| optimal mixing, q = 4, conformal limit | stable for x < 0.5959130; optimum x = 0.4591163 with contraction 0.5408837 | 10; `sdtheory`; MS (3.75), App. G |
| optimal mixing at βJ = 100, M = 1024 | x = 0.52377337; rate predicted 0.47621294, measured 0.47621297; stable for x < 0.70961764 | 10 |
| iterations from a free start, βJ = 10, 100, 1000, 10⁴ (RMS tol 10⁻¹⁰) | linear mixing x = 0.5: 18, 25, 36, 43. Anderson: 13, 16, 25, 55 | 11 → `num_accelerators.json` |
| Newton–Krylov from a free start | outer/map calls 5/39, 7/56, 37/271, 30/196. At βJ = 1000 the root is **unphysical** | 11 |
| the unphysical root (βJ = 1000) | residual 4.84·10⁻¹²; min G(τ) = −0.0559; min ω Im G = −0.0699 | 11 |
| Newton–Krylov from the conformal start | 3, 4, 4, 4 outer; 23, 58, 61, 62 map calls; all physical | 11 |
| starts at βJ = 10⁴ (Anderson) | free 55, conformal 16, continuation 33 iterations (+ bridge solves at βJ = 20…5000) | 11 |
| grid error at dτ = 0.02, βJ = 100 | \|δE\| = 1.01·10⁻⁶, \|δS\| = 2.03·10⁻⁴, \|δG(β/2)\| = 2.0·10⁻⁹ | 12 → `num_errors.json` |
| same, βJ = 1000 | \|δE\| = 1.01·10⁻⁶, \|δS\| = 2.03·10⁻³, \|δG(β/2)\| = 1.2·10⁻¹⁰. A tiny residual is not an entropy error bar | 12 |
| stopping error in S at tol 10⁻¹⁰ | ≤ 2.5·10⁻⁹ | 12 |
| S at βJ = 1000, dτ = 0.02, 0.01, 0.005 | default tails 0.2375142, 0.2336689, 0.2329926; improved tails 0.2348511, 0.2333286, 0.2329464 | 12 |
| mesh-extrapolated S at βJ = 100 / 1000 | 0.2363219 / 0.2328190 | 12 |
| E₀/N fit (βJ = 100–1000) | −0.04063027 ± 1.8·10⁻⁹ (mesh/window envelope) | 13 → `num_low_temperature.json` |
| S₀ fit / exact | 0.2324237 ± 4.6·10⁻⁶ / 0.232424 | 13; exact integral: `tmcore.sd.zero_T_entropy`, MS (2.33) |
| specific-heat coefficient c (E = E₀ + cT²/2, S = S₀ + cT) | from E: 0.39594 ± 0.00023; from S: 0.39601 ± 0.0023 | 13 |
| low-T reach | βJ = 10⁴ with up to M = 2·10⁶ points; 1.95 GiB peak; 50 s for the scan | 13 |
| direct real-frequency SD, βJ = 20 | ∫ρ = 0.99999985; Euclidean mismatch 7.5·10⁻⁸; 26 iterations (N = 65 536, dt = 0.1) | 14 → `num_real_frequency.json` |
| 64-point Padé, integrated spectral error | 2.7·10⁻⁵ on clean data, 6.8·10⁻³ with relative Matsubara noise 10⁻⁸ (η = 0.015) | 14 |

### C. Models

| quantity | value | source |
|---|---|---|
| KT centred second moment per Majorana, N = 2 | 0.0078125 = (J²/64)(1/2) | 20 → `mod_dictionary.json` |
| KT, N = 3: exact / SD second moment | 20/27; in general (J²/64)[1 − (N₁+N₂+N₃−2)/V] | 20; exact counting |
| GW second moment per Majorana, any ranks | J²/64 = 0.015625 | 20 |
| SYK_q E₀/N, q = 2, 4, 6, 8 | −0.212206591 (= −2/(3π)), −0.040630270, −0.011363029, −0.003741730 | 21 → `mod_syk_family.json` |
| fitted S₀, q = 2, 4, 6, 8 | −1.6·10⁻⁷, 0.23242387, 0.29079100, 0.31362099 (all within 2·10⁻⁶ of the exact integral) | 21 |
| KT ED E₀ (total, J = 1), ranks (2,2,2), (3,3,3), (2,3,4) | −0.707106781, −1.540352293, −1.939179380 (centred Hamiltonians) | 22 → `mod_kt_units.json` |
| KT N = 3, E₀/(N_maj J_mom) | −0.06628621, with J_mom/J = √(20/27) | 22 |
| GW βJ = 20, M = 4096: single-class k_min | −1.3725174 | 23 → `mod_gw_channels.json` |
| GW colour-asymmetry rate at mixing x = 0.3 | predicted 0.8372517, measured 0.8372534 | 23 |
| GW asymmetry after 160 iterations (Part 3's flow) | 1.30·10⁻¹³ | 23 |
| GW βJ = 20 energy per Majorana | −0.0401841620 | 23 |
| unequal ranks ∝ (5,5,5,6,6,6), L → ∞: colour weights | (25, 36, 36, 36)/133 | 24 → `mod_gw_unequal.json` |
| IR dimensions, predicted (colour 0; colours 1–3) | 0.4111839; 0.1962720 | 24; GR (2.20), (2.22) |
| IR dimensions, measured at βJ = 2000 | 0.4107381; 0.1960686 (log-slope of G against the chord (β/π) sin(πτ/β), over 0.12 ≤ τ/β ≤ 0.35; grid shift < 5·10⁻⁹) | 24 |
| unequal ratio r = 1.2, βJ = 20: E/N, S/N | −0.0395594547, 0.2539353675 | 24 |

## References

All entries were checked online with `00_combined/check_bib_online.py` (0 errors, 0 warnings). Formula and
equation citations use the papers' PDFs.

| key | reference | identifier |
|---|---|---|
| MaldacenaStanford2016 | J. Maldacena, D. Stanford, *Remarks on the Sachdev-Ye-Kitaev model*, PRD 94 (2016) 106002 | arXiv:1604.07818 |
| KitaevSuh2017 | A. Kitaev, S. J. Suh, *The soft mode in the Sachdev-Ye-Kitaev model and its gravity dual*, JHEP 05 (2018) 183 | arXiv:1711.08467 |
| GrossRosenhaus2016 | D. J. Gross, V. Rosenhaus, *A Generalization of Sachdev-Ye-Kitaev*, JHEP 02 (2017) 093 | arXiv:1610.01569 |
| KlebanovTarnopolsky2016 | I. R. Klebanov, G. Tarnopolsky, *Uncolored Random Tensors, Melon Diagrams, and the Sachdev-Ye-Kitaev Models*, PRD 95 (2017) 046004 | arXiv:1611.08915 |
| Witten2016 | E. Witten, *An SYK-Like Model Without Disorder*, J. Phys. A 52 (2019) 474002 | arXiv:1610.09758 |
| BonzomEtAl2011 | V. Bonzom, R. Gurau, A. Riello, V. Rivasseau, *Critical behavior of colored tensor models in the large N limit*, Nucl. Phys. B 853 (2011) 174 | arXiv:1105.3122 |
| LuttingerWard1960 | J. M. Luttinger, J. C. Ward, *Ground-State Energy of a Many-Fermion System. II*, Phys. Rev. 118 (1960) 1417 | doi:10.1103/PhysRev.118.1417 |
| BaymKadanoff1961 | G. Baym, L. P. Kadanoff, *Conservation Laws and Correlation Functions*, Phys. Rev. 124 (1961) 287 | doi:10.1103/PhysRev.124.287 |
| Baym1962 | G. Baym, *Self-Consistent Approximations in Many-Body Systems*, Phys. Rev. 127 (1962) 1391 | doi:10.1103/PhysRev.127.1391 |
| CornwallJackiwTomboulis1974 | J. M. Cornwall, R. Jackiw, E. Tomboulis, *Effective action for composite operators*, PRD 10 (1974) 2428 | doi:10.1103/PhysRevD.10.2428 |
| WalkerNi2011 | H. F. Walker, P. Ni, *Anderson Acceleration for Fixed-Point Iterations*, SIAM J. Numer. Anal. 49 (2011) 1715 | doi:10.1137/10078356X |
| KnollKeyes2004 | D. A. Knoll, D. E. Keyes, *Jacobian-free Newton–Krylov methods: a survey of approaches and applications*, J. Comput. Phys. 193 (2004) 357 | doi:10.1016/j.jcp.2003.08.010 |
| VidbergSerene1977 | H. J. Vidberg, J. W. Serene, *Solving the Eliashberg equations by means of N-point Padé approximants*, J. Low Temp. Phys. 29 (1977) 179 | doi:10.1007/BF00655090 |
| KayeEtAl2021 | J. Kaye, K. Chen, O. Parcollet, *Discrete Lehmann representation of imaginary time Green's functions*, PRB 105 (2022) 235115 | arXiv:2107.13094 |

GR write κ_a = w_a, q_a = m_a and J_GR² = J² Π_a m_a/q. For four one-colour classes this gives J_GR = J/2;
convert before comparing their formulas with `sdlib`.

## Caveats and open issues

- **Convergence is not correctness.** `converged=True` certifies only the residual. A cold-start Newton–Krylov
  solve at βJ = 1000 reached residual 4.8·10⁻¹² on an **unphysical** root (min G(τ) = −0.056). Check
  0 < G(τ) ≤ 1/2, the sign of Im G(iω_n) and ρ ≥ 0 for every solution. A conformal start fixed this case, but
  no start is a universal guarantee. These checks are necessary, not sufficient.
- **A small residual is not an entropy error bar.** At βJ = 1000 and dτ = 0.02, the grid error in S is
  2·10⁻³, while the stopping error is below 3·10⁻⁹. Measured against the mesh-extrapolated S = 0.232819,
  `improved=True` cuts the error there from 4.7·10⁻³ (default tails) to 2.0·10⁻³; it does not replace mesh
  refinement. The quoted ± values are mesh and fit-window envelopes, not statistical confidence intervals. The
  specific-heat coefficient c is fitted at βJ = 100–1000; βJ = 10⁴ only demonstrates reach.
- **Where SD describes the model.** Melonic SD thermodynamics holds for βJ ≪ N. For q = 4 the specific heat
  gives an order-of-magnitude crossover at βJ ≈ 0.4 N, beyond which the Schwarzian mode matters (Part 1).
  - Finite-N corrections are O(1/N) for SYK.
  - In tensor models they come in other powers of the rank. KT's exact second moment differs from the SD
    value by a factor 1 − 3/n² + 2/n³ for equal ranks n, i.e. ∝ N_maj^{−2/3}. GW's fourth cumulant has a
    9/(4N) term ∝ N_maj^{−1/3} (Part 3).
- **Ranks are ratios.** The tensor SD equations need all ranks → ∞ at fixed ratios. "(5,5,5,6,6,6)" specifies
  ratios; it is not a 665-Majorana ED calculation. Matching a finite-N second moment does not repair finite-N
  gaps, degeneracies or non-melonic corrections.
- **Several classes change the spectrum.** The equal-colour GW Jacobian has a singlet channel K and three
  traceless copies of −K/3. These have positive eigenvalues, so statements that rely on a nonpositive
  spectrum hold only for a single class or the symmetric channel. Examples are the band [k_c(½), 0) and
  "local maximum of the functional".
- **IR solutions can be absent.** For ranks ∝ (1,1,1,2,2,2), w₀ = 1/13 < 1/10. The reduced (1,3) model then has
  no fully interacting conformal solution (GR footnote 4), although the finite-temperature equations still
  solve. Conversely, a failed numerical IR fit is not a proof of nonexistence. The formal equal-flavour h = 1
  root has a vanishing OPE coefficient (GR (3.46)) and is not a physical soft bilinear.
- **Derived here, not checked against the literature.** Two results were derived in this part:
  - ρ(0)/ρ_c(0) = 1 + (q−2)α_G/(β𝒥) + O((β𝒥)⁻²), checked numerically (0.3746 vs 2α_G = 0.3744);
  - the window estimate k_min ≈ −(3π/4)[1 − (π²/12)(π/L)²] with L = log(βJ/a), a heuristic with one fitted
    parameter a.
- **Real frequency.** Padé is a plain double-precision continued fraction, not a regularised continuation
  package. Its integrated error grows from 2.7·10⁻⁵ to 6.8·10⁻³ at relative Matsubara noise 10⁻⁸. The direct
  real-frequency solution has a tiny negative UV floor (−1.2·10⁻⁹), a discretisation artefact. The discrete
  Lehmann representation (DLR) is cited, not implemented, and the optional Kadanoff–Baym quench was left out.
- **Two stopping rules.** `sdlib` and `tmcore.sd.solve_sd` stop on the RMS Matsubara residual. Part 3's flow,
  reproduced by script 23, stops on max_τ |F(G) − G| < 10⁻¹³, which it first reaches at iteration 160.
- **Known limitation in `common/`.** `tmcore.sd.conformal_G(τ, β, q=2)` returns 0 instead of its finite limit
  1/(Jβ sin(πτ/β)), because (½ − Δ) tan(πΔ) is evaluated as 0·tan(π/2). Parts 1 and 5 call it only with q = 4.
  Part 6 uses its own q = 2 initialiser and leaves `common/` unchanged.
- **Perlmutter.** The Slurm template was syntax-checked but not submitted. Its resource estimate comes from
  workstation runs.
