# Part 6 fleet brief — Schwinger–Dyson equations: theory and numerics (read fully before starting)

Launch: 2026-12-07 ~23:10 PST. Coordinator: the main Copilot session. Target: drafts compiled by launch +2 h,
cross-review and final reports by launch +3 h. Work autonomously (decide, document, move on); do not ask the
user questions — ask your sibling agents or the coordinator instead (see §2).

## 0. Mission
Add **Part 6, folder `06_schwinger_dyson/`, tag `sd`** to the SYK / tensor-model tutorial at
R=/home/boxiao/research/tensor_models/tutorial for Bo Xiao (physicist, quantum simulation / algorithms background;
writes LaTeX Beamer; runs large jobs on NERSC Perlmutter). The user asked for "a section on the Schwinger–Dyson
equation and numerics", written by three agents in parallel **that talk to each other**:

| section | role | what it answers |
|---|---|---|
| A | **theory** | What the SD equations are, where they come from, why they close at large N, their structure (variational / conserving, conformal limit, linearisation = ladder kernel) and their limits. |
| B | **numerics** | How to solve them reliably and fast: discretisation, iteration schemes and *why* they converge or diverge, cost and error budget, very low T, real frequency / real time. |
| C | **models** | How to apply the method to SYK, KT and GW: a recipe, the coupling dictionary, colour-resolved and unequal-rank cases, cross-checks against ED / other parts. |

Part 6 must read as one coherent deck (~30–36 frames, ~10–12 per section, order A → B → C): shared notation,
explicit cross-references between sections, consistent numbers, and **no duplication of Parts 1–5** (point to
them: "see Part 1"). Theory writes the Part-6 roadmap as its first frame; models writes the Part-6 summary as
its last frame.

Read also (in this order): R/common/AGENT_BRIEF.md (previous fleet's brief: conventions, rigour rules, canonical
bib keys, slide style — all still apply unless overridden here), R/common/README.md (tmcore API, reference numbers,
gotchas), R/common/beamer/preamble.tex (macros, boxes, colours), R/common/tmcore/sd.py (existing SD solver — reuse,
don't rewrite blindly), R/05_numerics/README.md and R/05_numerics/slides/num_frames.tex (L400–500: existing SD
numerics), and the SD frames listed in §4.

## 1. Team, ownership and files (P = R/06_schwinger_dyson)
| | theory (A) | numerics (B) | models (C) |
|---|---|---|---|
| scripts in P/code | `01_*.py … 09_*.py` | `10_*.py … 19_*.py` | `20_*.py … 29_*.py` |
| module in P/code | `sdtheory.py` (analytic: k_c(h), exact q=2, large q, 0-d toy, …) | `sdlib.py` (**shared solver API**, see INTERFACE.md) | `sdmodels.py` (model → SD mapping: ranks → weights, couplings, energy units) |
| tests in P/code | `test_sd_theory.py` | `test_sd_numerics.py` | `test_sd_models.py` |
| frames P/slides | `sd_theory.tex` | `sd_numerics.tex` | `sd_models.tex` |
| bib P/slides | `sd_theory.bib` | `sd_numerics.bib` | `sd_models.bib` |
| figures P/slides/figures | `sd_th_*.pdf` | `sd_num_*.pdf` | `sd_mod_*.pdf` |
| data P/data | `th_*` | `num_*` | `mod_*` |
| labels / macros / snippets | `sd:th:*` / `\sdth…` / `sd_th_*.tex` | `sd:num:*` / `\sdnum…` / `sd_num_*.tex` | `sd:mod:*` / `\sdmod…` / `sd_mod_*.tex` |
| coordination files | `NOTATION.md` (owner), `outline_theory.md`, `readme_theory.md` | `INTERFACE.md` (owner), `outline_numerics.md`, `readme_numerics.md` | `outline_models.md`, `readme_models.md` |

Coordinator owns: `slides/sd_tutorial.tex`, `slides/sd_frames.tex`, `slides/sd_dev_*.tex`, `code/run_all.sh`,
`coordination/{BRIEF.md,build_dev.sh}`, the final merged `slides/sd.bib`, `P/README.md`, and everything outside P.

Rules
- Write only files you own (plus scratch in /tmp/sd_<role>_*). Other agents' modules are read-only imports
  (`from sdlib import solve`, `from sdtheory import k_c`) — need a change? message the owner.
- Never modify R/common, other parts, or the coordinator's files. Suspected bug in R/common → work around it
  locally and report it (BOARD + final report).
- Scripts run with cwd = P/code (run_all.sh runs `[0-9][0-9]_*.py` in numerical order, then
  `pytest test_sd_*.py`, then builds the deck). Each script must run on its own (it may read cached data written by
  an earlier script *of your own*), write data to `../data/<prefix>_*` and figures to `../slides/figures/sd_<pre>_*.pdf`.
- `tmcore` (R/common) is importable everywhere; until sdlib v1 is announced, prototype with `tmcore.sd.solve_sd`.

## 2. Communication protocol (mandatory — the user explicitly wants the agents to talk to each other)
- **Direct messages**: use the `write_agent` tool to message sibling agents (find their IDs with
  `list_agents` (scope "siblings"), or use the roster the coordinator sends right after launch). Messages from
  siblings arrive as new turns in your conversation. The coordinator is reachable the same way via the roster
  (or just post on the BOARD addressed TO coordinator — it is monitored).
- **BOARD** = `P/coordination/BOARD.md`, an append-only log. Post every substantive message there too (decisions,
  API/notation changes, exported labels, numbers others will quote). Append **with bash only** (never the edit tool —
  there are concurrent writers):
  ```bash
  cat >> /home/boxiao/research/tensor_models/tutorial/06_schwinger_dyson/coordination/BOARD.md <<'MSG'
  ### 2026-12-07 23:40 FROM numerics TO all: sdlib v1 ready
  (<= 15 lines; point to files/lines/figures; state what you need, from whom, by when)
  MSG
  ```
  (time stamp from `date '+%F %H:%M'`). Read new entries with `tail -n 80 BOARD.md` at least every 10–15 min of
  work and at every milestone. Answer questions addressed to you at your next work step.
- **Never end your turn to wait for a reply.** Keep working on independent items; replies arrive as messages.
  End your turn only when your deliverables and final report (§11) are complete.
- Contract owners: `NOTATION.md` (theory), `INTERFACE.md` (numerics). Others request changes by message;
  owners update the file and announce "NOTATION vN" / "INTERFACE vN" on the BOARD. Additive changes only after v1.
- Physics disagreements: post evidence (equation + paper/eq. number, or script + number). If unresolved after
  one exchange, tag the coordinator.
- Default split when topics overlap: **theory explains why, numerics measures how, models applies to a model.**
  E.g. the ladder kernel: theory derives K and its conformal spectrum k_c(h); numerics computes the Jacobian
  spectrum on the grid and turns it into mixing/convergence rules; models uses the colour decomposition for GW.

Milestones (relative to launch)
- **M1 (+20 min)** plan: write `coordination/outline_<role>.md` (frame list with one-line message each, scripts,
  figures, numbers you will quote; NEEDS: what you need from whom; OFFERS: what you deliver to whom) and post a BOARD
  notice. Then read the other two outlines and reply (overlaps, gaps, wishes). Resolve duplicates by +35 min.
- **M2 (+60 min)** contracts: numerics → sdlib v1 + INTERFACE v1 (tested); theory → NOTATION v1 + sdtheory v1;
  models → rank/coupling mapping verified (moments) + first GW unequal-rank solution. Announce on the BOARD.
- **M3 (+120 min)** drafts: all your frames compile in your dev deck, figures final, tests pass. Post the
  labels you export and the key numbers others quote.
- **M4 (+150 min)** cross-review: read the other two sections (their dev PDFs in `slides/build_<role>/` and
  their .tex). Send each owner ≤ 10 concrete comments (notation/number consistency, duplication, errors, missing
  cross-references, clarity for a newcomer). Owners fix and acknowledge on the BOARD.
- **M5 (+180 min)** final: readme fragment, clean-up, final report (your final response).

## 3. Conventions (as Parts 1–5; R/common/README.md is authoritative)
- Majoranas {χ_i, χ_j} = δ_ij (χ² = 1/2); units J = 1; energies, entropies, log Z per Majorana.
- MS conventions: G(τ) = ⟨T χ(τ) χ(0)⟩, G(0⁺) = 1/2, G0(τ) = sgn(τ)/2, G(iω_n)⁻¹ = −iω_n − Σ(iω_n),
  ω_n = (2n+1)π/β, Σ(τ) = J² G(τ)^{q−1} (SYK_q), Δ = 1/q, ⟨J_{ijkl}²⟩ = 3! J²/N³.
  E/N = −(J²/q)∫_0^β G^q dτ; high T: −βJ²/(q 2^q) (= −βJ²/64 for q = 4). Curly 𝒥² = q J²/2^{q−1} (MS).
- KT: J² = g²N³ (unequal ranks N1,N2,N3: J² = g² N1 N2 N3 — verify the regime of validity: all N_i → ∞).
  GW (equal ranks): 4N³ Majoranas, J² = g²N³, colour-resolved Σ_A = J² Π_{B≠A} G_B.
- **New in Part 6 — classes and weights.** A melonic model = colour classes a with multiplicities m_a (Σ m_a = q;
  tmcore's `mult`) and Majorana fractions w_a (Σ w_a = 1; default w_a = m_a/q). Per-class couplings
  J_a² = J² m_a/(q w_a), so that w_a J_a²/m_a is class-independent (needed for the equations to follow from one
  G–Σ action). Then Σ_a(τ) = J_a² G_a^{m_a−1} Π_{b≠a} G_b^{m_b} and E/N = −(J²/q)∫_0^β Π_a G_a^{m_a} dτ
  (independent of w except through G). GW with edge ranks n_e (6 edges of the tetrahedron, colours = vertices):
  N_A = Π_{e∋A} n_e, N_maj = Σ_A N_A, w_A = N_A/N_maj, P = Π_e n_e, J² ≡ 4 g² P / N_maj (→ g²N³ for equal ranks),
  J_A² = g² P / N_A = J²/(4 w_A) (= flavoured SYK of Gross–Rosenhaus). Example ranks (n01,n02,n03,n12,n13,n23) =
  (1,1,1,2,2,2) → w = (1,4,4,4)/13. *(Coordinator's derivation — models verifies by index counting and by
  Tr H² moments at small ranks before use; theory adopts it into NOTATION.md.)*
- Reference numbers (q=4, J=1): E0/N = −0.04063, S0 = 0.232424 (= ∫_{1/4}^{1/2} π(1/2−x)tan(πx)dx),
  S(βJ=100) = 0.23634, c ≈ 0.396, b = (4π)^{−1/4} = 0.5311, α_G ≈ 0.1872 (as quoted in Part 1 — re-check in MS
  App. before reusing), KT N=3 E0 = −1.540352, GW N=2 E0 = −√7.
- Symbols reserved for Part 6 (theory finalises in NOTATION.md): mixing parameter **x** (G_new = (1−x)G + x F[G]);
  class weights **w_a**; kernel **K**, its eigenvalues **k**, conformal **k_c(h)**; iteration-map eigenvalues
  **λ = 1 − x(1 − k)**; grid size **M**, step **dτ = β/M**; residual **‖F[G] − G‖**.

## 4. Already covered in Parts 1–5 (do not repeat — summarise in one line and point)
- Part 1 `01_syk/slides/syk_frames.tex` ~L252–500, ~L633: G–Σ action, melon power counting, the SD equations and
  how we solve them (E/S table), large-N G(τ), conformal limit Δ=1/4, no quasiparticles, Schwarzian, low-T
  thermodynamics E0/S0/c, measuring c, large q vs SD, ED vs SD.
- Part 2 `02_kt/slides/kt_frames.tex` ~L285–380: why melons dominate (KT), same SD as SYK, bilinear kernel spectrum
  k_c(h) = 1 → h = 2, 3.7735, ….
- Part 3 `03_gurau_witten/slides/gw_frames.tex` ~L280–345: power counting, coloured SD equations, colour asymmetry
  flows back to SYK (βJ = 20, linear mixing 0.3, 160 iterations, 1.3e−13).
- Part 4 `04_connections/slides/conn_frames.tex` ~L119–240: melons from disorder vs index loops, same SD solved to
  1e−13, flavoured-SYK bridge.
- Part 5 `05_numerics/slides/num_frames.tex` ~L402–490: SD recipe, log Z tail trap, dτ² convergence and iteration
  counts (linear 19–32, Anderson 5–20), T → 0 extrapolation, real-time SD ρ(ω).
Part 6 goes **deeper** (why/when methods work, quantitative stability theory, error budgets, general recipe,
unequal ranks, colour channels), not wider.

## 5. Content plan (starting point — refine in your outline at M1)
**A. theory — "What the Schwinger–Dyson equations are"** (~11 frames)
1. Part 6 roadmap: where SD equations appeared in Parts 1–5, what Part 6 adds, how A/B/C fit together.
2. Exact SD equations from the path integral (∫ dχ ∂/∂χ(…) = 0) → Dyson equation G = G0 + G0 Σ G; an infinite
   hierarchy in general; closure needs a large parameter (N) — a 0-d integral is the cleanest illustration.
3. Melonic closure: Σ = J² G^{q−1}; iterating the SD equation generates exactly the melonic diagrams. 0-d toy
   G = 1 + λ G⁴ counts quaternary trees (Fuss–Catalan 1, 1, 4, 22, 140, …), radius λ_c = 27/256 with a square-root
   singularity (BonzomEtAl2011) — show the series and what fixed-point iteration does below/above λ_c.
4. G–Σ action and saddle point (Part 1 pointer, 1 line) → Luttinger–Ward / 2PI functional Φ[G] = (J²/q)∫∫G^q,
   Σ = δΦ/δG: "Φ-derivable" ⇒ thermodynamic consistency (E = −∂_β log Z equals the ⟨H⟩ formula) and conservation
   laws in real time. Verify numerically (finite-difference E vs formula).
5. Variational property: log Z is stationary at the saddle ⇒ an error δG gives O(δG²) in log Z, O(δG) in G
   (quantify on the grid). Practical consequence for numerics.
6. Exactly solvable benchmarks: q = 2 (per-frequency quadratic, semicircle), large q (Liouville solution;
   Part 1 pointer) — the tests every SD code should pass.
7. Conformal limit and emergent reparametrisation (Part 1 pointer, 1 frame max): why the UV term −iω must be kept
   and why the IR equations alone do not fix the solution.
8. Linearisation: δG = K δG with K = −J²(q−1) G13 G24 G34^{q−2} — the same kernel (i) is the Jacobian of the
   iteration map, (ii) sums the ladders of the four-point function F = (1−K)⁻¹F0, (iii) its eigenvalues give operator
   dimensions (Part 2 pointer). Translation-invariant spectrum: k_c(1/2+is) ∈ [−3π/4, 0) for q = 4, k_c ≡ −1 for
   q = 2 → hand-off to B.
9. Real time: Keldysh contour, retarded SD equations, spectral function; Kadanoff–Baym for non-equilibrium
   (conserving because Φ-derivable) → hand-off to B.
10. Validity window and what SD misses: 1/N corrections, Schwarzian regime βJ ≳ N, finite-N spectra (Parts 1–3).
11. Takeaways of A.

**B. numerics — "Solving the Schwinger–Dyson equations"** (~11 frames)
1. The discrete problem: midpoint τ grid + FFT to fermionic Matsubara, free-part subtraction, cost O(M log M) per
   iteration, M = βJ/dτ; a complete minimal solver (~20–25 lines) on one slide (verbatim/listings small font).
2. Plain iteration fails beyond βJ_*: residual histories at several βJ (measured βJ_*).
3. Why: numerically computed Jacobian spectrum vs βJ (dense for M ≤ 4096, else ARPACK) — real, ≤ 0, lower edge
   → −3π/4 (q = 4); q = 2 per-frequency check; compare with theory's k_c (frame A8).
4. Linear mixing: stability x < 2/(1 − k_min), optimal x, predicted vs measured convergence rates; MS's
   halving heuristic explained.
5. Accelerators: Anderson/DIIS, Newton–Krylov (residual Jacobian 1 − K is well conditioned: κ ≤ 1 − k_min ≈ 3.4)
   — iterations and wall time vs βJ = 10 … 10⁴; continuation in β and conformal initial guesses.
6. Error budget at βJ = 100 and 1000: dτ (O(dτ²)), tail cut, tolerance, M → errors on E, S, G(β/2)
   (Part 5 pointer for basics; here quantitative budget + what to report).
7. Reaching low T: βJ up to ~10⁴ on a uniform grid (memory/time), extrapolation of E0, S0, c with error bars
   (vs reference numbers); when non-uniform/DLR grids become necessary (mention, cite, do not implement).
8. Real frequency: Padé from Matsubara data vs direct real-frequency SD (Part 5 has ρ(ω); here: failure modes and
   cross-check).
9. (optional, if time) Kadanoff–Baym two-time quench (adapt tfdcool/kb.py with attribution): energy conservation and
   thermalisation to T_f from equilibrium SD.
10. Practical recipe / checklist box; takeaways of B.

**C. models — "Applying Schwinger–Dyson to SYK, KT and GW"** (~11 frames)
1. Recipe in four steps: classes & propagators → melonic self-energy with index-loop / disorder factors → effective
   couplings J_a² → energy/thermodynamics; plus the checks (Tr H² moment, high-T series, small-N ED).
2. Dictionary table: SYK_q, KT (equal / unequal ranks), GW (equal / unequal ranks), flavoured SYK: Σ, J², E.
3. SYK_q family from one solver (q = 2, 4, 6, 8): Δ = 1/q, E0, S0 vs the exact S0(q) formula; large q (pointer).
4. KT: same equation; unit translation (g vs J); unequal ranks; what SD captures vs finite-N KT ED (Part 2).
5. GW colour-resolved: symmetric solution = SYK; colour-asymmetric starts flow back at the rate set by the
   traceless channel (−K/3, use B's Jacobian numbers) — reproduce Part 3's 160 iterations quantitatively.
6. GW unequal ranks → flavoured SYK: G_A(τ), IR exponents Δ_A (Σ Δ_A = 1, w_A(1/2 − Δ_A)tan(πΔ_A) common —
   Gross–Rosenhaus) vs numerical log-slopes; thermodynamics vs rank asymmetry.
7. Pitfalls when applying SD to a new model (weights in log Z, per-class tail corrections, symmetric initial guesses
   hide instabilities, slow channels → use Anderson).
8. Part 6 summary (closing frame for the whole part).

## 6. Coordinator's back-of-envelope claims — TEST before using (prove/derive, compute, cite; report if wrong)
1. Jacobian of the plain SD map G ↦ (G0⁻¹ − Σ[G])⁻¹ at the solution equals the MS ladder kernel K restricted to
   translation-invariant, antisymmetric δG(τ). In ω/τ form: J = F⁻¹ diag(G(iω_n)²) F diag((q−1)J² G(τ)^{q−2}).
   For even q and particle–hole symmetric G (G(iω) imaginary, G(τ)^{q−2} ≥ 0) it is similar to a Hermitian
   negative-semidefinite operator ⇒ spectrum real, in [k_min, 0].
2. q = 2: eigenvalues are k(ω_n) = J² G(iω_n)² = −(√(ω_n²+4J²) − |ω_n|)²/(4J²) ∈ (−1, 0) → plain iteration
   converges with rate ≈ 1 − π/(βJ) (slow), x = 1/2 converges fast.
3. q = 4: conformal spectrum on the principal series k_c(1/2 + is) = −(3/2) tanh(πs/2)/s ∈ [−3π/4, 0)
   (from k_c(h) = −(3/2) tan(π(h−1/2)/2)/(h − 1/2), MS). k_min(βJ) → −3π/4 ≈ −2.356 slowly (~1/log²(βJ)?) ⇒
   plain iteration diverges once k_min < −1; linear mixing stable iff x < 2/(1 − k_min) → 0.596; optimal
   x* = 2/(2 − k_min − k_max) with rate (k_max − k_min)/(2 − k_min − k_max) → ≈ 0.54 per iteration.
   The residual map 1 − K has condition number ≤ 1 − k_min ≈ 3.36 ⇒ Newton–Krylov/Anderson converge in O(10)
   iterations nearly independent of βJ.
4. GW colour channels at the symmetric point: δΣ_A = J²G² Σ_{B≠A} δG_B ⇒ colour matrix (1 − δ_AB) with eigenvalues
   3 (symmetric: Jacobian = K) and −1 (traceless, 3-fold: Jacobian = −K/3, eigenvalues in [0, −k_min/3] ≤ π/4).
   Colour asymmetry decays per iteration by 1 − x(1 + k/3) — slowest at k = k_min; test vs Part 3's
   βJ = 20, x = 0.3 → 160 iterations to 1.3e−13.
5. Traceless-channel bilinears: k_c(h) = −3 ⇒ h = 1 is an exact solution for q = 4 (and another near h ≈ 3.4?).
   Interpretation of h = 1 (O_A ~ ψ_A ∂ψ_A is ∝ H for every A?) — check Gross–Rosenhaus 1610.01569 and/or
   Choudhury et al. 1707.09352 / Bulycheva et al. 1707.09347 before saying anything; drop if not verified.
6. Flavoured IR: Σ_A Δ_A = 1 and w_A(1/2 − Δ_A)tan(πΔ_A) equal for all A (from J_A² Π_B b_B = (1/2−Δ_A)tan(πΔ_A)/π).
7. Φ-derivability: E from −∂_β log Z equals −(J²/q)∫G^q to discretisation accuracy; log Z error is O(δG²).
8. α_G extraction from G/G_c − 1 at intermediate τ needs MS's finite-T f_0(θ) profile (find the exact equation in MS
   before using; Part 1 quotes α_G = 0.1872).

## 7. Deliverables (each role)
Numbered scripts; module; data; figures; test file (< 30 s; asserts every computed number quoted on your
slides — recompute small cases, read data/ for big ones); frames file (one `\section{…}` + ~10–12 frames);
bib fragment; `coordination/readme_<role>.md` (rows for the Part README: script | purpose | runtime | outputs;
"Verified numbers" rows: quantity | value | source (script/data file and/or paper + eq.); references with arXiv IDs;
caveats); final report (§11).
Dev build: `bash P/coordination/build_dev.sh <role>` → `slides/build_<role>/sd_dev_<role>.pdf`. Required: latexmk
exit 0, no undefined refs/cites, no overfull > 5pt (except the known \maketitle \vbox quirk), empty hygiene
section, every page visually checked (`bash R/common/beamer/render_pages.sh <pdf> /tmp/sd_<role>_render [first]
[last]`, view PNGs, fix, then delete the render dir). Cross-section `\ref`s only resolve in the full deck:
`bash P/coordination/build_dev.sh main` (serialised; anyone may run it).

## 8. Frames rules (must also compile inside R/00_combined)
- One `\section{…}` at the top of your file (placeholder title given; improve if you like and announce), then frames
  only — no preamble, no `\begin{document}`.
- Labels `sd:th:*` / `sd:num:*` / `sd:mod:*`; cross-section `\ref`/`\hyperlink` welcome (announce exported labels).
- New macros only via `\providecommand` with prefix `\sdth…` / `\sdnum…` / `\sdmod…`; `\input` snippets named
  `sd_th_*.tex` / `sd_num_*.tex` / `sd_mod_*.tex` in P/slides.
- Figures by bare file name (`\includegraphics[width=…]{sd_num_jacobian}`); put `\codepath{06_schwinger_dyson/code/<script>.py}`
  under every computed figure.
- Use the preamble boxes `\keyeq{}` `\takeaway{}` `\numbers{}` `\caveat{}` and model macros `\syk` `\kt` `\gw`;
  colours cSYK cKT cGW cCONN cNUM cGREY cSKY good bad warn.
- Style — the user wants tutorials **"quantitative but easy to understand and follow"**: intuition before formalism,
  short derivation steps, concrete numbers (J = 1), small worked examples, one message per frame, no overlays.
- Figures: `from tmcore import style; style.use()`, `style.COLORS` (syk, kt, gw, conn, num, theory, grey),
  `style.FULL/HALF/WIDE`, vector PDF, legible at slide size. **No titles/suptitles, Hamiltonians or references inside
  figure files** (the user writes those in LaTeX).

## 9. Environment & resources
- Python `R/.venv/bin/python` (numpy, scipy, matplotlib, pytest; tmcore). No pip installs.
- Always `export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2`. Machine: 12 cores / 46 GB shared by
  three agents + coordinator → ≤ 2 concurrent heavy processes per agent, ≤ 8 GB per process, each script ≤ 10 min
  wall (cache results in data/ as JSON/NPZ so figures re-plot fast), tests ≤ 30 s per file.
- Dense eigendecomposition only up to dimension 4096 here (Jacobian); beyond, ARPACK/eigsh on the symmetrised
  LinearOperator. Never kill processes by name (`kill <PID>` of your own processes only).
- If a showcase calculation needs more (e.g. βJ ≥ 10⁵), keep the default run small and add an optional Perlmutter
  template `code/perlmutter/<name>.sbatch` (`#SBATCH -C cpu -q regular -t 48:00:00`, the user's default).
- Prior tested code to adapt with attribution (read-only): /home/boxiao/research/state_preparation/tfd_cooling/tfdcool/
  (kb.py two-time Kadanoff–Baym with Heun steps, sd_real.py real-frequency SD, sd_imag.py, mixing.py Anderson,
  exact_q2.py, thermo.py); R/05_numerics/code/ (real-time SD). Local PDFs: /home/boxiao/research/references/.

## 10. Rigour and bibliography (critical — earlier web summaries in this project hallucinated papers and numbers)
- Every number on a slide comes from your code (asserted in your test or recorded in data/) or from a paper you
  actually opened (cite with equation/figure number).
- Verify every bib entry at https://arxiv.org/abs/<id> (title, authors, year, journal-ref, DOI) or doi.org /
  Crossref for pre-arXiv works. Unverifiable → don't cite. Fields: author, title, journal, volume, pages, year,
  eprint, archivePrefix = {arXiv}, doi.
- Keys: canonical keys of R/common/AGENT_BRIEF.md first; otherwise FirstauthorSecondauthorYYYY / FirstauthorYYYY /
  FirstauthorEtAlYYYY (YYYY = arXiv or publication year for pre-arXiv). Likely new keys (IDs from memory — VERIFY):
  BenedettiGurau2018 (1802.05500?), EberleinEtAl2017 (1706.07803?), KayeChenParcollet2021 (DLR, 2107.13094?),
  VidbergSerene1977 (Padé, J. Low Temp. Phys.), Anderson1965 (J. ACM), WalkerNi2011 (SIAM J. Numer. Anal.),
  KnollKeyes2004 (JCP), LuttingerWard1960 (Phys. Rev.), CornwallJackiwTomboulis1974 (Phys. Rev. D), BaymKadanoff1961
  / Baym1962 (Φ-derivable), AokiEtAl2014 (1310.5329), StefanucciVanLeeuwen2013 (book), GrossRosenhaus2016
  (1610.01569), ChoudhuryEtAl2017 (1707.09352), BulychevaEtAl2017 (1707.09347).
- One paper = one key across the three fragments: before adding an entry, grep the other two .bib fragments and
  R/0*/slides/*.bib; if it exists, copy the identical entry. The coordinator merges into sd.bib (identical duplicates
  are fine, conflicting ones are errors).
- Literature vs our numerics disagree? Find the convention difference (J vs 𝒥, χ² = 1/2 vs 1, per Majorana vs total,
  traceless vs not) and state the resolution.

## 11. Final report (your final response to the coordinator)
Files created; key numbers (value | source); pytest summary; dev-deck build status (pages, warnings); summary of the
cross-agent exchanges (what you asked/answered/changed); open issues; suspected bugs in R/common.
