# Outline — theory section A (owner: theory).  v1 2026-12-07 23:20
Section title: "What the Schwinger–Dyson equations are".  12 frames, labels sd:th:*.  Module sdtheory.py.

## Frames (one message each)
| # | label | message | figure / numbers |
|---|---|---|---|
| A1 | sd:th:roadmap | Where SD appeared in Parts 1–5 (one line each) and what Part 6 adds; A (why) → B (how) → C (apply); notation box (classes/weights, K, k, x, λ). | table |
| A2 | sd:th:exact | Exact SD equations from ∫dφ ∂_φ(…)=0 are an infinite hierarchy (2-pt ↔ 4-pt …); large N closes it by factorisation. 0-d O(N) integral, exact at any N (1-d quadrature): closed eq. error ∝ 1/N. SYK version: exact EOM ⇒ G0⁻¹G = 1 + ⟨χχχχ⟩ term → Σ∗G. | sd_th_closure (small) ; G_N − G_∞ ≈ a/N |
| A3 | sd:th:toy | Melons = trees: 0-d melonic SD G = 1 + uG⁴ (Bonzom et al. 1105.3122 eqs 4.25–4.26, 5.43–5.44): Fuss–Catalan 1,1,4,22,140,969; iteration k reproduces exactly the first k+1 coefficients (one generation of melons per step); u_c = 27/256, G_c = 4/3, √ singularity; slope of the map = 0-d kernel k = 3(G−1) → 1 at u_c (critical slowing: error ~1/k), above u_c escape after ~π/√(…) steps. | sd_th_toy |
| A4 | sd:th:phi | G–Σ action (Part 1 pointer, 1 line) ⇒ Luttinger–Ward Φ[G], Σ = δΦ/δG: Φ-derivable ⇒ thermodynamic consistency. 3-line proof: τ = βu leaves β only in β²J² ⇒ −∂_β log Z = −(J²/q)∫G^q exactly (stationarity kills implicit terms). Grid check: finite-difference E vs formula. Conservation in real time (Baym 1962) → B. | numbers (βJ = 1, 10, 50) |
| A5 | sd:th:variational | Matched discrete functional L[G] (form Σ=Σ[G]) is exactly stationary at the grid solution: ∇L = (β dτ/2) D (F[G] − G), D = (q−1)J²G^{q−2}; Hessian = (β dτ/2) D(K − 1) ≤ 0 ⇒ log Z error O(δG²) (and a local MAXIMUM along physical directions), E error O(δG). Plain SD step = preconditioned gradient ascent. | sd_th_variational (slopes 2 and 1; predicted ε² coefficient) |
| A6 | sd:th:benchmarks | Tests every SD code should pass: q = 2 exact (per-frequency quadratic, semicircle; E, log Z); high-T series E/N = −βJ²/(q2^q) + β³J⁴/(3·4^q) + O(β⁵) (from Tr H⁴ melon counting, Part 4); large q (Part 1 pointer). | sd_th_benchmarks: solver error ∝ dτ² vs exact |
| A7 | sd:th:conformal | Conformal limit (Part 1 pointer): IR equations are reparametrisation invariant ⇒ do not fix G; leading correction δG/G_c = −(α_G/β𝒥) f_0(θ), f_0 = 2 + (π−|θ|)/tan(|θ|/2) (MS 3.121–3.122, App. G G.236) has k_c = 1 and its coefficient is fixed only by the UV term −iω. Measured α_G from our SD solution vs MS 0.1872 (note 𝒥 = J/√2 at q=4). | sd_th_alphaG (collapse of βJ(G/G_c−1)) |
| A8 | sd:th:kernel | Linearisation: δF = G δΣ G = K δG with K = −J²(q−1)G13 G24 G34^{q−2} (MS 3.44): (i) Jacobian of the SD map (→ B3), (ii) ladder sum F = (1−K)⁻¹F0 (MS 3.45), (iii) k = 1 ⇒ operator dimensions (Part 2). TI sector: J = F⁻¹ diag(G(iω)²) F diag(D) ~ Hermitian ≤ 0 (MS 3.46 symmetrisation). | numbers: finite-difference check on grid |
| A9 | sd:th:kc | Conformal spectrum: k_c(h) (MS 3.73; 3.75–3.77). TI sector is dilatation invariant ⇒ Mellin ⇒ principal series h = ½ + is only ⇒ band [k_c(½), 0): q=2 {−1}, q=4 [−3π/4, 0), q=6 […], q=∞ [−8, 0). Consequences: plain iteration fails for q ≥ 4 at low T, marginal for q = 2; mixing bound x < 2/(1−k_c(½)) per q → handed to B4/B5 (measured k_min(βJ) from numerics). | sd_th_kc |
| A10 | sd:th:realtime | Real time: Keldysh contour, retarded SD (G^R, Σ^R, ρ), q=2 semicircle as benchmark; Kadanoff–Baym equations conserve energy because Φ-derivable → B8/B9. | formulas, q=2 ρ |
| A11 | sd:th:validity | What SD misses: 1/N (SYK 1/N; tensors: Parts 2–3), Schwarzian regime βJ ≳ N (strongly coupled soft mode), finite-N spectra; numbers from Parts 1/5 (ED vs SD); unequal-rank caveat (no conformal solution for small w, Gross–Rosenhaus fn. 4 — from models). | table |
| A12 | sd:th:takeaways | Takeaways of A + forward pointers to B and C. | — |

## Scripts (P/code), data th_*, figures sd_th_*
01_zero_dim_toy.py (A3) · 02_closure_vector.py (A2) · 03_phi_derivable.py (A4) · 04_variational.py (A5) ·
05_benchmarks.py (A6) · 06_conformal_alphaG.py (A7) · 07_kernel_check.py (A8) · 08_kc_spectrum.py (A9) · (09 spare).
Test: test_sd_theory.py (< 30 s).

## sdtheory.py API (v1 by ~00:10)
k_c(h, q) [MS 3.73, complex h ok], k_c_principal(s, q), k_c_edge(q)=k_c(½,q), x_max_conformal(q), h_bilinear_roots(q, n);
q=2 exact: q2_G_iw, q2_rho, q2_G_tau, q2_energy, q2_log_z, q2_kernel_eigs (= J²G(iω)²);
large q: calJ(J,q), large_q_v, large_q_g, large_q_log_z; high_T_energy(beta,J,q);
conformal: b_conf(q), G_conf, f0(theta), ALPHA_G_MS {2:0, 4:.1872, 6:.1737, 8:.1522, 10:.1336}, alpha_G_pade(q) (MS G.237);
0-d toy: toy_coeffs(n), toy_solution(u), toy_iterate(u, n), U_C = 27/256;
discrete action: action_LW(G, beta, J, q) (matched to tmcore/sdlib discrete Dyson map), action_gradient, kernel_dense(sol).

## NEEDS
- numerics: k_min(βJ) table (received 23:15, thanks) + plain-iteration threshold βJ_*, for A9 cross-reference; label of B3 frame.
- models: GR (1610.01569) caveats for A11 (received); h = 1 verdict (received: drop as physical mode).
## OFFERS
- numerics: analytic k_c band + Hermitian-similarity proof (A8/A9) to quote in B3/B4; q=2 exact k(ω_n); discrete-action gradient identity (plain step = preconditioned gradient ascent) for B4.
- models: k_c for general q (SYK_q family, x bounds per q), colour-channel kernel statement; NOTATION v1.
## Boundaries agreed/proposed
A8/A9 ↔ B3: A = analytic kernel, TI conformal band (scoped to TI, PH-even physical sector; the h = 2, k = 1 reparametrisation modes live at non-zero total frequency and are absent from the Jacobian of the TI map), why it matters; B = grid Jacobian, thresholds, mixing/convergence rules.
GW colours ↔ C: A states the general multi-class linearisation in one line; C owns colour matrix, −K/3 channel, Part 3 reproduction.
