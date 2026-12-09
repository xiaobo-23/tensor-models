# Section B — solving Schwinger–Dyson reliably

## Frames (eleven; optional quench omitted unless the core finishes early)
1. `sd:num:grid`: the physical midpoint/FFT problem; free subtraction; a minimal executable iteration.
2. `sd:num:plain`: residual histories and the measured plain-iteration instability threshold.
3. `sd:num:jacobian`: finite-temperature Jacobian spectrum, q=2 benchmark, comparison with A's conformal kernel.
4. `sd:num:mixing`: stability interval and optimal linear damping; predicted versus observed rates; MS halving.
5. `sd:num:accelerators`: Anderson, Newton–Krylov, adaptive and fixed mixing at beta=10–10^4; count FFT/map calls too.
6. `sd:num:starts`: continuation and conformal starts; separating local convergence from basin-of-attraction issues.
7. `sd:num:errors`: grid, Matsubara-tail and stopping-tolerance errors at beta=100 and 1000.
8. `sd:num:tails`: exact endpoint subtraction and fourth-order tails; explain why low-T entropy amplifies UV bias.
9. `sd:num:lowT` / `sd:num:scaling`: controlled extrapolation, systematic envelopes, uniform-grid memory/time.
10. `sd:num:real`: direct real-frequency SD against analytic continuation; sum rule, positivity and Euclidean reconstruction.
11. `sd:num:recipe`: a reproducibility checklist and hand-off to model-specific classes/weights.

## Scripts / figures / data
- `sdlib.py`: attributed extension of tmcore.sd; version 1 first, additive thereafter.
- `10_stability.py`: q=2/4 spectra, instability threshold and linear-rate tests; `num_stability.*`, `sd_num_plain.pdf`, `sd_num_jacobian.pdf`, `sd_num_mixing.pdf`.
- `11_accelerators.py`: methods, starts, residual/map-call/timing diagnostics; `num_accelerators.*`, `sd_num_accelerators.pdf`, `sd_num_starts.pdf`.
- `12_error_budget.py`: grid/tail/tolerance budget; `num_errors.*`, `sd_num_errors.pdf`.
- `13_low_temperature.py`: extrapolation and resource accounting; `num_low_temperature.*`, `sd_num_low_temperature.pdf`.
- `14_real_frequency.py`: direct SD versus rational continuation; `num_real_frequency.*`, `sd_num_real_frequency.pdf`.
- `15_slide_numbers.py`: generate `sd_num_numbers.tex` directly from the tested caches.
- `test_sd_numerics.py`: API/derivative/weight invariants, tmcore agreement, q=2 exact benchmark and cached slide-number checks.
- Optional `code/slurm/sd_low_temperature.sbatch`: CPU, regular, 48 h; no claim that it was submitted.

## Needs
- Theory: agree A8/B3 split (A derives bilocal-to-translation-invariant kernel; B measures discretised spectrum and iteration rates); provide `sdtheory.k_c` and verified MS finite-T kernel reference.
- Models: verify rank-to-weight dictionary; test weighted unequal-rank solve and request any API additions early.
- Both: report numerical caveats/questions immediately; do not quote tentative numbers before cache/tests exist.

## Offers
- `solve`, `scan`, `sd_map`, `jacobian`, `jacobian_spectrum`, per-class thermodynamics and diagnostics by M2.
- Equal-GW symmetric/traceless channel shortcuts and beta=20 colour-relaxation prediction.
- Every quoted numerical claim is measured; assumptions (physical reflection-even sector, local versus global stability, finite grid) explicit.
- Cross-review A/C at M4; numerical figures contain no title, Hamiltonian or reference.

## Decisions
- Solver residual is RMS in Matsubara space (tmcore-compatible), not a maximum tau-space increment.
- Full colour Jacobian may have positive eigenvalues; negative-semidefiniteness applies to the single/symmetric channel.
- No temporary paths: scratch/render artifacts remain inside my owned part paths and are removed after inspection.
