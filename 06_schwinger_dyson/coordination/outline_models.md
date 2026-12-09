# Section C — Applying SD to SYK, KT and GW

## Frames (12, one message each)
1. **A four-step model-to-SD recipe** (`sd:mod:recipe`): identify classes, count melon sums, fix couplings, derive weighted thermodynamics; check moments before solving.
2. **The coupling dictionary** (`sd:mod:dictionary`): SYK_q / KT / equal- and unequal-rank GW; weights are degrees of freedom, not interaction multiplicities.
3. **An exact finite-size normalization check** (`sd:mod:moments`): KT's traceless second moment has a calculable finite-rank correction; GW's second moment is exact at every rank.
4. **One solver, four SYK_q models** (`sd:mod:sykq`): q=2,4,6,8, dimensions, fitted E0/S0, exact S0(q); fix J rather than curly-J.
5. **KT: same SD equation does not mean same small-N spectrum** (`sd:mod:kt`): g↔J and unequal-rank units; reproduce Part 2 E0 and explain moment matching versus finite-size physics.
6. **GW: why colour asymmetry decays** (`sd:mod:channels`): symmetric K versus three traceless −K/3 channels; numerical convergence is not a real-time relaxation rate.
7. **Reproduce Part 3 quantitatively** (`sd:mod:flow`): beta J=20, M=4096, x=.3, prescribed kappa starts; measured late-iteration contraction versus k_min prediction.
8. **Unequal GW ranks are flavoured SYK** (`sd:mod:unequal`): a worked rank-ratio example, weighted action, and four unequal G_A.
9. **Predict and measure the four IR dimensions** (`sd:mod:dimensions`): Gross–Rosenhaus equations plus finite-temperature chord-distance log-slopes; explicitly state large-rank and low-T limits.
10. **Change ranks, change thermodynamics** (`sd:mod:thermo`): E,S versus rank asymmetry at fixed effective J; high-T slopes agree but low-T physics changes.
11. **Pitfalls and model-validation checklist** (`sd:mod:pitfalls`): weights/tails, finite-size versus saddle, units, symmetry-breaking starts; h=1 claim only if verified (otherwise omitted).
12. **Part 6 summary** (`sd:mod:summary`): theory → reliable numerics → transferable model mapping, with inputs from A/B at M3.

## Scripts and outputs
- `sdmodels.py`: model-to-SD mappings, exact moment formulas, rank-based unit conversions, flavoured IR dimensions, slope extraction.
- `20_coupling_dictionary.py` → `mod_dictionary.json`, `sd_mod_moments.pdf`: explicit melon-loop enumeration and exact Hamiltonian moments at small ranks.
- `21_syk_family.py` → `mod_syk_family.{json,npz}`, `sd_mod_syk_family.pdf`: q=2,4,6,8 low-T fits with a grid check.
- `22_kt_units.py` → `mod_kt_units.json`: KT N=2,3 and unequal ranks; finite-N moment and E0 checks.
- `23_gw_channels.py` → `mod_gw_channels.{json,npz}`, `sd_mod_gw_channels.pdf`: exact Part-3 flow and Jacobian channel prediction.
- `24_gw_unequal.py` → `mod_gw_unequal.{json,npz}`, `sd_mod_gw_unequal.pdf`, `sd_mod_gw_dimensions.pdf`, `sd_mod_gw_thermo.pdf`: rank-ratio sweep, IR dimensions, thermodynamics.
- `test_sd_models.py`: small direct tests + cached production-result checks, under 30 seconds.
- `sd_models.bib`: verified existing canonical entries (MS, KT, Witten, Gross–Rosenhaus); no unverified operator claim.

## Numbers to establish
- KT: exact centered moment `g² V(V−N1−N2−N3+2)/64`; natural SD J²=`g²V`.
- GW: color sizes N_A, fractions w_A, product P; `J²=4g²P/Nmaj`, `J_A²=g²P/N_A`, exact moment per Majorana `J²/64`.
- SYK_q E0/S0 values and fit/grid uncertainty; q=2 exact E0 cross-check.
- KT N=3 E0=-1.540352 (recomputed); natural versus moment-matched energy.
- GW equal ranks: measured k_min, traceless contraction, the Part-3 160-iteration endpoint (test rather than assume).
- GW ranks proportional to (1,1,1,2,2,2): w=(1,4,4,4)/13; IR dimensions and numerical slopes (may use milder asymmetry if this has no interior conformal solution).

## NEEDS
- Numerics: `weights`, `jacobian(sol)` and actual `sd_map` signature; beta J=20, M=4096 k_min; pre-v1 readiness notice.
- Theory: final G/J/energy notation, Gross–Rosenhaus convention cross-check; 2–3 key summary messages by M3.
- Both: send exported labels and concrete summary priorities; will review A/B at M4.

## OFFERS
- By M2: index-loop + exact-moment verification, including the centered-versus-raw KT trace distinction, and first unequal-rank solution.
- By M3: quantitative colour-channel contraction and an audited unequal-rank example, transferable to B/A respectively.
- A/B overlap avoided: C uses rather than rederives ladder linearisation, numerical mixing stability, general saddle action, and SYK thermodynamics basics.
