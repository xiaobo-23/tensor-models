# Julia port

A line-by-line port of the Python code in `../code`.

```
SchwingerDyson.jl   module SchwingerDyson: imaginary-time solver, thermodynamics, conformal formulas,
                    four-colour (Gurau-Witten) solver, stability kernel, real-frequency solver
FiniteN.jl          module FiniteN: SYK, KT and GW Hamiltonians, Jordan-Wigner Majoranas,
                    symmetry sectors, block diagonalisation, G(tau), E, S
runtests.jl         the 20 checks of tests.py, plus a comparison with numbers from the Python run
examples.jl         prints the same numbers as running the three Python modules
```

## Status: please run the tests first

This port was written in an environment without a Julia installation, so **it has not been
executed**. What was done instead:

* the index logic that differs between the languages (1-based labels, Jordan-Wigner slots, symmetry
  sectors) was replayed in Python and compared with `finite_n.py`: terms, slots and sectors agree;
* a structural lint checked block and bracket balance and looked for Python habits;
* `runtests.jl` contains reference numbers from the Python run, to 10 digits.

So the first thing to do is

```
julia -e 'using Pkg; Pkg.add(["FFTW", "SpecialFunctions"])'     # once
julia runtests.jl
```

If a test fails or a line does not parse, the message will point at it.

## Quick start

```julia
include("SchwingerDyson.jl"); using .SchwingerDyson

sol = solve(50.0; J=1.0, q=4, M=2^14)          # G(tau), G(i w_n), Sigma
th  = thermodynamics(sol)                       # (beta, T, logZ, F, E, S) per Majorana
r   = richardson(50.0; M=2^14)                  # the same, extrapolated to dtau -> 0

grid, G, iterations, residual = solve_colored(50.0)    # Gurau-Witten, G[j, c]
real_axis = solve_real(50.0)                    # real_axis.w, real_axis.rho

include("FiniteN.jl"); using .FiniteN

terms, coeffs = kt_terms(2)                     # the 8 terms of the N = 2 KT Hamiltonian
H, chi, labels = hamiltonian(kt_model(3))       # sparse H, Majorana operators, sector labels
blocks = diagonalize(H, labels)
G = two_point(blocks, chi[1], [10.0], [0.0, 0.25, 0.5])
```

## Where the core of the Schwinger-Dyson solve is

`solve` in `SchwingerDyson.jl`. The loop is

```julia
Sigma_w = to_freq(grid, J^2 .* G_tau .^ (q - 1))      # closure, local in tau
G_new = 1.0 ./ (-im .* grid.w_lat .- Sigma_w)         # Dyson equation, local in w_n
G_new = im .* imag.(G_new)                            # Majorana symmetry
res = norm(G_new .- G_w) / norm(G_w)                  # stop when this is below tol
G_w = (1 - x) .* G_w .+ x .* G_new                    # damping, x = 1/2
G_tau = real.(to_time(grid, G_w))
```

with `to_freq` and `to_time` the two FFT transforms defined just above it. SYK and
Klebanov-Tarnopolsky use this same function: at leading order the model enters only through `J`
(for KT with tensor size `N` and coupling `g`, `J = g * N^1.5`). Gurau-Witten uses `solve_colored`,
which is the same loop with one propagator per colour.

## Python to Julia

| Python | Julia | note |
|---|---|---|
| `sd.solve(beta, J=1, q=4, M=4096)` | `solve(beta; J=1, q=4, M=4096)` | keyword arguments after `;` |
| `sd.thermodynamics(sol)["E"]` | `thermodynamics(sol).E` | named tuple |
| `grid.to_freq(f)` | `to_freq(grid, f)` | |
| `sd.solve_colored(beta)` returns `G[c, j]` | `solve_colored(beta)` returns `G[j, c]` | colours are columns |
| `sd.iteration_kernel(sol, -1)` | `iteration_kernel(sol; parity=-1)` | |
| `sdr.solve_real(beta)` | `solve_real(beta)` | same module in Julia |
| `fn.kt_model(N)["terms"]`, labels from 0 | `kt_model(N).terms`, labels from 1 | |
| the loop inside `fn.kt_model` | `kt_terms(N; g=1.0)` | returns `(terms, coeffs)` |
| `fn.thermodynamics(blocks, n, T)` | `ed_thermodynamics(blocks, n, T)` | renamed to avoid a clash |
| `blocks[k] = (idx, E, V)` | `blocks[k].idx`, `.E`, `.V` | `Block` struct |
| `np.random.default_rng(seed)` | `MersenneTwister(seed)` | SYK samples differ between the languages |

Not ported: `make_figures.py` and `run_finite_n.py` (the figures and the data file already exist).
