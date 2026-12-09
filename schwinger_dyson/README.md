# Schwinger–Dyson equations for the SYK, Gurau–Witten and Klebanov–Tarnopolsky models

Tutorial slides and the code behind every number and figure on them.

```
slides/sd_tutorial.pdf     11 frames; frame 1 is a one-slide summary that stands alone
slides/sd_tutorial.tex     Beamer source (aspectratio=169, 10pt); reads ../figures
code/syk_sd.py             imaginary-time solver, thermodynamics, conformal formulas,
                           four-colour (Gurau–Witten) solver, stability kernel
code/syk_sd_real.py        real-frequency solver: spectral function rho(w)
code/finite_n.py           exact diagonalisation of SYK, KT and GW at small size
code/run_finite_n.py       produces data/finite_n.npz (15 minutes)
code/make_figures.py       produces figures/*.pdf and *.png (10 seconds)
code/tests.py              20 checks (35 seconds)
data/finite_n.npz          exact-diagonalisation data used by the finite-size figure
figures/                   the figures, as included in the slides
julia/                     Julia port of the three code modules, with its own tests and README
```

Requirements: Python 3.9 or later with NumPy, SciPy and Matplotlib. Nothing else.

The Julia port in `julia/` needs FFTW.jl and SpecialFunctions.jl. It was written without access to
a Julia installation and has not been executed yet: run `julia julia/runtests.jl` first. Details
are in `julia/README.md`.

## Quick start

```python
import syk_sd as sd

sol = sd.solve(beta=50.0, J=1.0, q=4, M=2**14)      # G(tau), G(i w_n), Sigma, in 0.05 s
print(sd.thermodynamics(sol))                         # E, S, F, log Z per Majorana
print(sd.richardson(beta=50.0, M=2**14))             # the same, extrapolated to dtau -> 0

grid, G_c, iterations, residual = sd.solve_colored(beta=50.0)   # Gurau–Witten, four colours

import syk_sd_real as sdr
r = sdr.solve_real(beta=50.0)                         # r.w, r.rho: spectral function
```

```
cd code
python tests.py            # all checks
python make_figures.py     # all figures
cd ../slides && pdflatex sd_tutorial.tex
```

## The equations

Conventions are those of Maldacena and Stanford: Majoranas with `{chi_i, chi_j} = delta_ij`,
`G(tau) = (1/N) sum_i <T chi_i(tau) chi_i(0)>`, so `G(0+) = 1/2` and `G(tau) = G(beta - tau)`.
This `G` is minus the usual condensed-matter Green's function.

```
Dyson equation (exact)          1 / G(i w_n) = -i w_n - Sigma(i w_n)
melonic closure (N -> infinity) Sigma(tau)   = J^2 G(tau)^(q-1)          q = 4 here
```

The same pair describes the three models at leading order:

| model | Majoranas | Hamiltonian | coupling held fixed |
|---|---|---|---|
| SYK | `N` | `sum_{i<j<k<l} J_ijkl chi_i chi_j chi_k chi_l`, `<J_ijkl^2> = 3! J^2 / N^3` | `J` |
| Gurau–Witten | `4 n^3` | `g sum psi_0 psi_1 psi_2 psi_3`, four colours of rank-3 tensors | `J = g n^(3/2)` |
| Klebanov–Tarnopolsky | `N^3` | `(g/4) psi^{a1b1c1} psi^{a1b2c2} psi^{a2b1c2} psi^{a2b2c1}` | `J = g N^(3/2)` |

Gurau–Witten has one propagator per colour, `Sigma_c = J^2 prod_{c' != c} G_c'`, and its solution is
`G_c = G`. With these normalisations `Tr H^2 / (dim * N_M) -> J^2 / 64` in all three models, so `J`
means the same thing everywhere (`tests.py::test_second_moments`).

## How the solver works

* Midpoint grid `tau_j = (j + 1/2) dtau` and the `M` fermionic frequencies `n = -M/2 .. M/2 - 1`,
  with an exactly invertible FFT pair.
* The Dyson equation uses the lattice frequency `(2/dtau) sin(w_n dtau / 2)`. The free propagator
  `G_0(tau) = 1/2` is then represented exactly, and the discretisation error is `O(dtau^2)`.
* Damped iteration `G <- (1 - x) G + x / (-i w - Sigma[G])` with `x = 1/2`. The linearised map is the
  ladder kernel; its eigenvalues are negative and the lowest one passes -1 at `beta J = 9.2`, so
  `x = 1` fails at low temperature while `x = 1/2` converges at any temperature in 30 to 50
  iterations (`sd.iteration_kernel`).
* Every iterate is projected onto `G(tau) = G(beta - tau)`, i.e. `G(i w_n)` purely imaginary.

One trap is worth knowing. If that symmetry is not imposed, the four-colour equations have a second
solution for `beta J` above about 21, in which two pairs of colours carry opposite `tau`-odd parts.
It is not a Majorana propagator, and unconstrained iteration runs into it
(`tests.py::test_unconstrained_colour_equations_have_a_spurious_solution`).

## Numbers reproduced

| quantity | value | where |
|---|---|---|
| ground-state energy `E_0 / N` | `-0.04063 J` | `test_low_temperature_constants` |
| zero-temperature entropy `S_0 / N` | `0.23242` (exact formula: `0.232424`) | same |
| specific heat `C / N = gamma T` | `gamma = 0.396 / J` | same |
| conformal prefactor `b` | `(4 pi)^(-1/4) = 0.5311` | `test_conformal_limit` |
| `G(beta/2) / G_c(beta/2)` | `0.9946` at `beta J = 100`, `0.9987` at `400` | `fig_gtau` |
| operator dimensions `h` | `2, 3.7735, 5.6795, 7.632, 9.604` | `test_ladder_kernel` |
| `rho(w)` at `T = 0` | `0.2996 / sqrt(J w)` | `fig_spectral` |
| `rho(0) sqrt(J T)` | `0.5002` (conformal), `0.5015` at `beta J = 200` | `test_spectral_function_scaling` |
| `G(tau)` from `rho(w)` versus Matsubara | agree to `1e-6` | `test_real_frequency_solution` |

## Finite size

`finite_n.py` builds the three Hamiltonians with Jordan–Wigner strings ordered so that symmetry
generators are diagonal, and diagonalises sector by sector:

| system | Majoranas | Hilbert space | sectors | `E_0 / N_M` | gap |
|---|---|---|---|---|---|
| SYK, `N = 24` (16 samples) | 24 | `2^12` | 2 | `-0.0478(1) J` | |
| KT, `N = 3` | 27 | `2^13` | 40 | `-0.0571 J` | `0.136 J` |
| GW, `n = 2` | 32 | `2^16` | 1160 | `-0.0827 J` | `0.196 J` |

At high temperature all three approach the large-N curve. `Tr H^2` is 0.769, 0.741 and 1 times its
large-N value. At low temperature the SYK corrections grow like `beta J / N`, and `N = 3`, `n = 2` are
far from the large-N limit; this is the point of the last results slide, and it should be read as a
check of normalisations and trends rather than as a test of the leading-order equation at low
temperature.

Not included: 1/N corrections, four-point functions, and out-of-time-order correlators.

## References

* J. Maldacena and D. Stanford, Phys. Rev. D 94, 106002 (2016), arXiv:1604.07818
* Y. Gu, X.-L. Qi and D. Stanford, JHEP 05 (2017) 125, arXiv:1609.07832
* E. Witten, "An SYK-like model without disorder", arXiv:1610.09758
* R. Gurau, Nucl. Phys. B 916, 386 (2017), arXiv:1611.04032
* I. Klebanov and G. Tarnopolsky, Phys. Rev. D 95, 046004 (2017), arXiv:1611.08915
* S. Carrozza and A. Tanasa, Lett. Math. Phys. 106, 1531 (2016), arXiv:1512.06718
* I. Klebanov, F. Popov and G. Tarnopolsky, TASI lectures, arXiv:1808.09434
* V. Bonzom, L. Lionni and A. Tanasa, J. Math. Phys. 58, 052301 (2017), arXiv:1702.06944
* V. Bonzom, V. Nador and A. Tanasa, J. Math. Phys. 60, 072302 (2019), arXiv:1903.01723
* I. Klebanov, A. Milekhin, F. Popov and G. Tarnopolsky, Phys. Rev. D 97, 106023 (2018), arXiv:1802.10263
