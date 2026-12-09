# Data for your own analysis: $E(T)$, $S(T)$ and $G(\tau)$ of SYK and KT

Thermodynamics from **exact diagonalisation (ED)** of the SYK model (Part 1) and the Klebanov–Tarnopolsky (KT)
tensor model (Part 2), as plain CSV tables, together with the eigenvalues they are computed from. The large-$N$ SYK
curve (Schwinger–Dyson, Part 1) is included as a reference. The thermodynamics files are regenerated in about 10 s
from the cached spectra (nothing is diagonalised):

```bash
cd 01_syk/code/data && ../../../.venv/bin/python make_data.py
```

The Green-function files need eigenvectors and are written by `make_green.py` (about 2 h for all 11 SYK sizes, see
[Green function](#green-function-gtau-ed-vs-the-schwingerdyson-solution) below).

| file | content | rows |
|---|---|---|
| `syk_ed_thermo.csv` | SYK, $N=8,10,\dots,28$, averaged over disorder samples, with error bars | 11 sizes × 186 temperatures |
| `kt_ed_thermo.csv` | KT, $N=2$ (8 Majoranas) and $N=3$ (27 Majoranas); no disorder, hence no error bars | 2 × 186 |
| `syk_large_N_thermo.csv` | SYK at $N=\infty$ (Schwinger–Dyson), reference curve | 58 temperatures, $T=0.001\dots20$ |
| `spectra.npz` | all eigenvalues behind the two ED tables | 35 arrays |
| [make_data.py](make_data.py) | writes the four files from `01_syk/data` and `02_kt/data` | |
| `syk_ed_green.csv` | SYK Green function $G(\tau)$, $N=8,10,\dots,28$, disorder averaged, with error bars | 11 sizes × 686 |
| `kt_ed_green.csv` | KT $N=3$ Green function | 686 |
| `syk_large_N_green.csv` | Schwinger–Dyson $G(\tau)$ at $N=\infty$ (SYK = KT) | 651 ($T\ge0.001$) |
| [make_green.py](make_green.py) | writes the three Green-function files (ED with eigenvectors, SD solver) | |

## Conventions (read this first)

* **Units.** $J=1$, $k_B=1$, $\beta=1/T$; energies and temperatures in units of $J$.
* **Per Majorana.** `E_per_maj` $=\langle H\rangle/N_{\rm maj}$ and `S_per_maj` $=S/N_{\rm maj}$, where
  $N_{\rm maj}=N$ for SYK and $N_{\rm maj}=N^3$ for KT ($N=3$: 27). The columns are not called `E/N` because for
  KT, $N$ is the range of a tensor index, not the number of Majoranas.
* **Canonical ensemble.** For a spectrum $\{E_n\}$: $Z=\sum_n e^{-E_n/T}$,
  $\langle H\rangle=\sum_n E_n e^{-E_n/T}/Z$, $S=\ln Z+\langle H\rangle/T$. All Hamiltonians are traceless, so
  as $T\to\infty$: $E\to0$ and $S/N_{\rm maj}\to\tfrac12\ln2=0.34657$.
* **Two energy scales.**
  * Columns **without suffix: natural units**, $J=1$ exactly as defined: SYK $\overline{J_{ijkl}^2}=3!\,J^2/N^3$; KT $g=J/N^{3/2}$.
  * Columns with **suffix `_mm`: moment matched.** $H\to\lambda H$ with
    $\lambda=\sqrt{N_{\rm maj}/(64\,{\rm Tr}H^2/\dim)}$, so that ${\rm Tr}H^2/(\dim\cdot N_{\rm maj})=1/64$, the $N=\infty$ SYK
    value; $T$ is then the temperature of $\lambda H$.
  * *Why both:* in natural units the finite-$N$ SYK bandwidth is too small, the disorder average of
    ${\rm Tr}H^2/(\dim\cdot N)$ being $(N-1)(N-2)(N-3)/(64N^3)$ = 0.0064 at $N=8$ and 0.0125 at $N=28$, instead of $1/64=0.0156$.
    Moment matching puts every model on the same energy scale (identical high-$T$ behaviour), so the remaining
    differences come from the *shape* of the spectrum.
  * $\lambda$ values: SYK, one per disorder sample ($N=8$: 1.28–2.14; $N=28$: 1.1186 and 1.1259); KT $N=3$:
    $\sqrt{27/20}=1.16190$; KT $N=2$: $\sqrt2$. At $N=\infty$, $\lambda=1$, so the large-$N$ file has a single set of columns.
* **Disorder average (SYK).** $E(T)$ and $S(T)$ are computed for each sample from its full spectrum and then averaged
  over samples (the *quenched* average, equivalent to averaging $\ln Z$). `*_err` is the standard error of that mean,
  (sample s.d.)/$\sqrt{\texttt{samples}}$. Samples per size: 400 ($N=8,10,12$), 300 (14), 200 (16, 18, 20),
  100 (22), 40 (24), 12 (26), 2 (28). With only 2 samples, the $N=28$ error bars are themselves uncertain by ~70 %.
* **KT $N=3$ entropy.** 27 Majoranas is an odd number: the smallest representation has $2^{13}=8192$ states, while the
  formal dimension is $2^{27/2}$. `S_per_maj` includes $\tfrac12\ln2/27=0.012836$ for the unpaired Majorana, so that
  $S\to\tfrac12\ln2$ at high $T$ like every other curve. Subtract 0.012836 for the entropy of the 8192 states alone.
* **Temperature grid.** 186 values from $10^{-4}$ to 20, log-spaced (35 per decade). The grid points nearest to
  0.001, 0.002, 0.005, 0.01, …, 1, 2, 5, 10 were moved onto these values exactly, so rows at $\beta J=100, 50, 20, 10,\dots$ exist
  (select them with `T == 0.1` etc.). Successive $T$ differ by factors 1.034–1.104; `np.gradient(y, T)` handles the
  non-uniform spacing. `beta` is $1/T$, given for convenience.
* **Precision.** 12 significant digits. The ED values are exact to this precision; the real uncertainties are the
  SYK disorder errors (`*_err`) and, for the large-$N$ curve, the time step $d\tau=0.004$ of the SD solution. Measured
  against Part 1's $d\tau\to0$ extrapolation, $E$ is accurate to $4\times10^{-8}$, while $S$ is too high by
  $1.1\times10^{-5}$ at $T=0.01$ and $1.1\times10^{-4}$ at $T=0.001$.

## Columns

`syk_ed_thermo.csv`: one block of 186 rows (increasing $T$) per $N$.

| column | meaning |
|---|---|
| `N`, `n_maj` | number of Majoranas (identical for SYK) |
| `samples` | number of disorder samples averaged |
| `T`, `beta` | temperature and $1/T$ |
| `E_per_maj`, `E_per_maj_err` | $\langle H\rangle/N$ and its standard error, natural units |
| `S_per_maj`, `S_per_maj_err` | $S/N$ and its standard error, natural units |
| `E_per_maj_mm`, `E_per_maj_mm_err`, `S_per_maj_mm`, `S_per_maj_mm_err` | the same, moment matched |

`kt_ed_thermo.csv`: `N` (tensor index range, 2 or 3), `n_maj` ($N^3$: 8 or 27), `T`, `beta`, `E_per_maj`, `S_per_maj`,
`E_per_maj_mm`, `S_per_maj_mm`.

`syk_large_N_thermo.csv`: `T`, `beta`, `E_per_maj`, `S_per_maj`.

`spectra.npz` (natural units, sorted, traceless):

| key | shape | content |
|---|---|---|
| `syk_N{N}` | (samples, $2^{N/2}$) | eigenvalues of each disorder sample, both parity blocks |
| `syk_N{N}_trH2_over_dim` | (samples,) | ${\rm Tr}H^2/\dim$ of each sample (the mean of its squared eigenvalues) |
| `syk_N{N}_seeds` | (samples,) | random seed of each sample, $10000N+s$ (Part 1) |
| `kt_N2` | (16,) | KT $N=2$: levels $-1/\sqrt2$, 0 (×14), $+1/\sqrt2$ |
| `kt_N3` | (8192,) | KT $N=3$ |

## Loading

With numpy (installed in the tutorial venv):

```python
import numpy as np
syk = np.genfromtxt("syk_ed_thermo.csv", delimiter=",", names=True)
kt = np.genfromtxt("kt_ed_thermo.csv", delimiter=",", names=True)
big = np.genfromtxt("syk_large_N_thermo.csv", delimiter=",", names=True)

n24 = syk[syk["N"] == 24]                  # one size: 186 rows
kt3 = kt[kt["N"] == 3]
print(n24[n24["T"] == 0.1]["S_per_maj"])   # [0.2367793]
```

With pandas (not installed in the venv): `df = pd.read_csv("syk_ed_thermo.csv")`, then `df[df.N == 24]`.

A first plot:

```python
import matplotlib.pyplot as plt
for N in (16, 20, 24, 28):
    r = syk[syk["N"] == N]
    plt.semilogx(r["T"], r["S_per_maj_mm"], label=f"SYK N={N}")
plt.semilogx(kt3["T"], kt3["S_per_maj_mm"], "k", label="KT N=3")
plt.semilogx(big["T"], big["S_per_maj"], "k--", label="SYK N=inf")
plt.xlabel("T / J"); plt.ylabel("S / N_maj"); plt.legend(); plt.show()
```

From the eigenvalues, e.g. for another temperature or for other quantities:

```python
sp = np.load("spectra.npz")
E, n_maj, T = sp["kt_N3"], 27, 0.1
w = np.exp(-(E - E.min()) / T)                          # shift by E0 to avoid overflow at low T
Z = w.sum()
E_mean = (w * E).sum() / Z
S = np.log(Z) + (E_mean - E.min()) / T + 0.5 * np.log(2)   # last term only for KT N=3 (unpaired Majorana)
print(E_mean / n_maj, S / n_maj)                        # -0.0512205  0.2080216, the T = 0.1 row of kt_ed_thermo.csv
```

For SYK, do this for every row of `sp["syk_N24"]` (one row per sample) and average the results.

## Quick checks

At $T=0.1$ ($\beta J=10$); SYK errors in the last digits in parentheses:

| | `E_per_maj` | `S_per_maj` | `E_per_maj_mm` | `S_per_maj_mm` |
|---|---|---|---|---|
| SYK $N=24$ (40 samples) | −0.04134(7) | 0.2368(2) | −0.04800(5) | 0.2280(2) |
| SYK $N=28$ (2 samples) | −0.04083(14) | 0.2412(1) | −0.04659(2) | 0.2340(1) |
| KT $N=3$ | −0.05122 | 0.2080 | −0.06041 | 0.1997 |
| SYK $N=\infty$ | −0.03902 | 0.2664 | same | same |

The CSV values agree to $10^{-12}$ with Part 1 (`01_syk/code/syklib.py`, `averaged_thermodynamics`) and with
Part 4 (`04_connections/data/syk_vs_kt_ed.json`).

## Green function $G(\tau)$: ED vs the Schwinger–Dyson solution

$G(\tau)=\frac1{N_{\rm maj}}\sum_i\langle\chi_i(\tau)\chi_i(0)\rangle_\beta$ with $\chi_i(\tau)=e^{\tau H}\chi_ie^{-\tau H}$ and
$0\le\tau\le\beta$, so $G(0)=G(\beta)=\tfrac12$ and $G(\beta-\tau)=G(\tau)$. At large $N$, SYK and KT obey the same SD
equations, $G(i\omega_n)^{-1}=-i\omega_n-\Sigma(i\omega_n)$ with $\Sigma(\tau)=J^2G(\tau)^3$, so `syk_large_N_green.csv` is
the $N=\infty$ limit of both models. At low $T$ it approaches the conformal form
$G_c=b\,[\pi/(\beta J\sin(\pi\tau/\beta))]^{1/2}$ with $b=(4\pi)^{-1/4}=0.5311$, so $G(\beta/2)\to b\sqrt{\pi T/J}$.

```bash
cd 01_syk/code/data && ../../../.venv/bin/python make_green.py      # about 2 h with 12 threads, 7 GB
../../../.venv/bin/python make_green.py --add --sizes 10 18          # add or redo SYK sizes only (SD, KT untouched)
```

* **How.** ED with eigenvectors and a Lehmann sum over the two parity blocks. Run times: SD 14 s, KT 65 s, SYK
  $N\le18$ under 30 s each, $N=20$ 5 min, $N=22$ 4 min, $N=24$ 17 min, $N=26$ 50 min, $N=28$ about 50 min.
  * SYK: average over all $N$ Majoranas and over the disorder samples of `syk_ed_thermo.csv` (400 for $N=8$–12, then
    300, 200, 200, 200, 100, 40, 12, 2 for $N=14,\dots,28$). `*_err` is the standard error over samples.
  * KT $N=3$: one 8192-dim block; the spectator Majorana maps it onto the other block. Only $\psi^{000}$ is used: all 27
    components have the same $G$ ($O(3)^3$ symmetry; $\psi^{000}$, $\psi^{111}$, $\psi^{222}$ checked).
  * SD: `tmcore.sd.solve_sd` with $d\tau=0.004$ at the 151 grid temperatures with $T\ge0.001$. Below that, use $G_c$: at
    $\beta J=1000$ the two differ by 0.07 %.
* **Rows.** Every grid temperature at $\tau/\beta=0.5$, plus the full profile $\tau/\beta=0,0.01,\dots,1$ at $\beta J=1,5,10,20,100$.
  `df[df.tau_over_beta == 0.5]` gives $G(\beta/2)$ vs $T$; `df[np.isclose(df.beta, 10)]` gives one profile.
* **Columns.** `syk_ed_green.csv`: `N`, `n_maj`, `samples`, `T`, `beta`, `tau_over_beta`, `G`, `G_err`, `G_mm`, `G_mm_err`.
  `kt_ed_green.csv`: `N`, `n_maj`, `T`, `beta`, `tau_over_beta`, `G`, `G_mm`. `syk_large_N_green.csv`: `T`, `beta`,
  `tau_over_beta`, `G`. The units are those of the thermodynamics tables: compare with SD in the `_mm` columns.
* **Checks** (done by the script). It stops if a spectrum differs from `spectra.npz` or `02_kt/data/kt_n3_dense_eigs.npy`
  by more than $10^{-9}$ (observed: $3\times10^{-14}$ for SYK $N=24$ and KT). $G(0)=\tfrac12$ exactly. The identity
  $G'(0^+)=4\langle H\rangle/N_{\rm maj}$, exact for any 4-body Majorana Hamiltonian, holds to $10^{-13}$. SD reproduces
  Part 1: $G(\beta/2)=0.2792$, 0.09363, 0.02975 at $\beta J=10$, 100, 1000.
* **Errors.** Relative standard errors of SYK $G(\beta/2)$: 0.1 % at $T=0.1$, 1–3 % at $T=0.01$, 5–9 % at $T=0.003$
  ($N=28$: only 2 samples).

$G(\beta/2)$, moment matched:

| | $\beta J=10$ | $\beta J=100$ | $T=10^{-4}$ |
|---|---|---|---|
| SD ($N=\infty$) / conformal | 0.2792 / 0.2977 | 0.0936 / 0.0941 | $b\sqrt{\pi T}=0.0094$ |
| SYK $N=16$, 20, 24, 28 | 0.2202, 0.2320, 0.2391, 0.2450 | 0.0194, 0.0331, 0.0281, 0.0351 | $\le 6\times10^{-4}$ |
| KT $N=3$ | 0.2118 | 0.0664 | 0.0664 |

* SD is within 1 % of the conformal form for $T\le0.017$ (5 % for $T\le0.078$): the conformal regime $G\propto T^{1/2}$,
  $\Delta=\tfrac14$.
* At $\beta J=10$, SYK approaches SD as $N$ grows; KT $N=3$ (27 Majoranas) lies below even SYK $N=16$.
* At low $T$, SYK $G(\beta/2)$ goes to 0 for $N=16,20,24,28$ but not for every $N$: see the next subsection.
* KT $N=3$ freezes at $0.066396=\sum_{g,g'}|\langle g|\psi|g'\rangle|^2/8$ over the 8-fold ground level (exact): 13 % of
  the weight of $\psi$ out of the ground states stays inside it. It is within 1 % of this plateau for $T\le0.016$.

### Low temperature and $N \bmod 8$

As $T\to0$, $G(\beta/2)$ tends to half the spectral weight at exactly zero energy. Every $\chi_i$ flips the fermion parity,
so this weight needs a ground state $g'$ that is degenerate with $g$, lies in the *other* parity block, and is connected
to $g$ by $\chi_i$. SYK has an antiunitary particle–hole symmetry $P=UK$ ($K$ = complex conjugation,
$U=\prod_k\sqrt2\,\chi_{2k}$, $P\chi_iP^{-1}=\eta\chi_i$). $N \bmod 8$ decides whether $P$ flips the parity and the sign of $P^2$
(You, Ludwig & Xu 2016, arXiv:1602.06964):

| $N \bmod 8$ | sizes | $P$ flips parity | $P^2$ | ground level | $G(\beta/2)$ at $T=10^{-4}$ |
|---|---|---|---|---|---|
| 0 | 8, 16, 24 | no | +1 | unique | $\le2\times10^{-4}$, $\to0$ |
| 2 | 10, 18, 26 | yes | +1 | pair $g$, $Pg$ in opposite blocks | **0.0797, 0.0261, 0.0085** |
| 4 | 12, 20, 28 | no | −1 | Kramers pair inside one block | $\le8\times10^{-4}$, $\to0$ |
| 6 | 14, 22 | yes | −1 | pair $g$, $Pg$ in opposite blocks | $4\times10^{-15}$, $3\times10^{-11}$ |

* $N\equiv2,6$: since $P$ is antiunitary, $\langle g|\chi_i|Pg\rangle=\eta P^2\,\langle g|\chi_i|Pg\rangle$, and $\eta=+1$ in both classes.
  * $N\equiv2$ ($P^2=+1$): allowed. The plateau equals $\frac1N\sum_i|\langle g|\chi_i|Pg\rangle|^2$; computed directly
    from the ground states, 0.0795 (40 samples) at $N=10$ and 0.0259 at $N=18$.
  * $N\equiv6$ ($P^2=-1$): forbidden (computed: $10^{-33}$). $G\to0$ although the ground level is doubly degenerate.
* $N\equiv0,4$: $P$ keeps the parity, so the ground state has no partner in the other block and $G\to0$. The small
  residuals at $T=10^{-4}$ come from rare samples whose two blocks have nearly degenerate ground states (13 of 200
  samples at $N=20$ have a gap below $10^{-3}J$).
* The $N\equiv2$ plateau shrinks by about a factor 3 per 8 extra Majoranas (0.0797, 0.0261, 0.0085), consistent with
  no plateau at $N=\infty$ (SD).
* The entropy and $G(\beta/2)$ answer different questions. $S(T\to0)/N=\ln2/N$ counts the doublet for $N\equiv2,4,6$;
  $G(\beta/2)$ asks whether one Majorana connects the two states, which happens only for $N\equiv2$.
* $P$, $P^2$ and $\eta$ were checked numerically for $N=8$–22 (`tmcore` Jordan–Wigner matrices); $P^2=(-1)^{n(n-1)/2}$
  with $n=N/2$ gives the period 8.

## Things to try (with the answers you should find)

1. **High temperature.** For $T\gg J$, $\ S/N_{\rm maj}\approx\tfrac12\ln2-m_2/(2T^2)$ and $E/N_{\rm maj}\approx-m_2/T$, with
   $m_2={\rm Tr}H^2/(\dim\cdot N_{\rm maj})$: $1/64=0.015625$ in the `_mm` columns, $5/432=0.011574$ for KT $N=3$ in natural units.
   At $T=20$ the data agree with these two terms to $4\times10^{-9}$ ($S$) and $1\times10^{-7}$ ($E$). Plot $\tfrac12\ln2-S$ against $1/T^2$: the slope at small $1/T^2$ is $m_2/2$.
2. **First law and heat capacity.** At fixed volume $dE=T\,dS$: `np.gradient(E, T)` and `T * np.gradient(S, T)`
   both give $C/N_{\rm maj}$, and on this grid they agree to 0.2 % of the maximum of $C$ (SYK $N=24$).
   Peaks of $C/N_{\rm maj}$ (moment matched): KT $N=3$ has a sharp peak, 0.106 at $T\approx0.05$, a Schottky-like
   anomaly set by its gap (0.158 J in these units). SYK at $N=\infty$ has a broad maximum, 0.041 near $T\approx0.25$.
   Finite-$N$ SYK lies in between: 0.088 ($N=16$, $T\approx0.06$), 0.068 ($N=24$, $T\approx0.09$), 0.063 ($N=28$, $T\approx0.12$).
3. **Ground-state entropy and $N \bmod 8$.** At $T=10^{-4}$, SYK `S_per_maj` $\to\ln 2/N$ when $N\bmod 8\neq0$ (every
   level doubly degenerate) and $\to0$ when $N\bmod8=0$. Examples: $N=28$ gives $0.02476=\ln2/28$; $N=24$ gives 0.0007(7).
   * *Residual entropy for $N\bmod 8=0,4$:* the two parity blocks are independent, and in a few samples their lowest
     levels lie very close. At $N=20$, 13 of 200 samples have a gap below $10^{-3}$ J (the smallest is $4\times10^{-7}$ J), so the
     data give 0.0354(3) instead of $\ln2/20=0.0347$.
   * *For $N\bmod8=2,6$* the blocks are isospectral, and $\ln2/N$ is reproduced exactly.
   * *KT $N=3$* sits at $\ln(8\sqrt2)/27=0.08985$ (8-fold ground level plus the unpaired Majorana) to within $10^{-5}$ for
     $T\le0.01$, because its gap is large: $0.136$ J in natural units.
4. **Approach to large $N$, and the order of limits.**
   * At $T=0.1$ the SYK entropy increases toward the $N=\infty$ value as $N$ grows (natural units): 0.2324, 0.2368, 0.2412
     for $N=20$, 24, 28, vs 0.2664.
   * At $T=0.01$ it does not: $N=24$ gives 0.0835 vs 0.2363 at $N=\infty$. Any finite $N$ ends at $\ln g_0/N$ as $T\to0$,
     while $N=\infty$ keeps $S_0=0.2324$. The limits $T\to0$ and $N\to\infty$ do not commute.
5. **Ground-state energy vs $1/N$.** The $T=10^{-4}$ rows equal the disorder-averaged ground-state energy to
   $3\times10^{-8}$. The $N\bmod8$ classes lie on different curves, so fit within one class.
   * A fit $e_\infty+a/N+b/N^2$ to the GUE sizes $N=14,18,22,26$ (natural units, weighted by `E_per_maj_err`) gives
     $e_\infty=-0.0397(10)$, $a=-0.28$, vs $-0.04063$ at $N=\infty$.
   * Adding $N=10$ spoils the fit ($\chi^2=23$ for 2 degrees of freedom), so $N=10$ is too small.
   * Part 1 (with Lanczos data at $N=30$) finds $-0.0396(6)$.
6. **Low temperature at $N=\infty$.**
   * Fit $E=E_0+\tfrac c2T^2+c_3T^3$ to `syk_large_N_thermo.csv` for $T\le0.02$: $E_0=-0.040630$, $c=0.3958$. Part 1's
     careful value is $c=0.3960(2)$; the semi-analytic Schwarzian value is $0.39592$.
   * The same $c$ gives $S\approx S_0+cT$ with $S_0=0.2324$. A fit of $S$ returns $S_0=0.2325$ but only $c\approx0.38$–$0.39$,
     because the $d\tau$ error of $S$ grows at low $T$ (see Precision).
7. **Self-averaging.** `err * sqrt(samples)` is the sample-to-sample standard deviation. For `S_per_maj` at $T=0.1$ it
   falls from 0.027 ($N=8$) to 0.0091 (12), 0.0037 (16), 0.0019 (20) and 0.0012 (24): a single large sample becomes
   representative of the average.
8. **SYK vs KT.** In `_mm` units both have $m_2=1/64$ and coincide at high $T$, then separate at low $T$.
   * At $T=0.1$: $S/N_{\rm maj}=0.2340$ (SYK $N=28$), 0.1997 (KT $N=3$), 0.2664 (SYK $N=\infty$).
   * Below $T\approx0.01$, KT is frozen on its plateau, while finite-$N$ SYK keeps losing entropy down to its tiny many-body level spacing.
