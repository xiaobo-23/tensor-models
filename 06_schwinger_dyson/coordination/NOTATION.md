# Part 6 notation (owner: theory) — v1.3, 2026-12-08 00:06 (v1.2 23:37, v1.1 23:33, v1 23:22; v0 seeded by the coordinator)
v1.3: L/Φ rows aligned with slide sd:th:phi; GR version stated; API list completed (rho_conf, q2_GR, f0_generator).
All sections use these symbols. Conventions as Parts 1–5 (R/common/README.md, Maldacena–Stanford).
Equation numbers of MS = arXiv:1604.07818 refer to the arXiv **PDF** (only version v1); GR = Gross–Rosenhaus arXiv:1610.01569v2. The arXiv "HTML (experimental)"
rendering is offset (HTML = PDF+1 from (2.35); +4 in App. G). Do not mix.

| symbol | meaning |
|---|---|
| χ_i, {χ_i,χ_j} = δ_ij | Majoranas; N (SYK) or N_maj (tensor models) of them |
| J, 𝒥 | coupling (units J = 1); MS curly 𝒥² = q J² / 2^{q−1} (MS 2.16); q = 4: 𝒥 = J/√2 |
| G(τ) = ⟨T χ(τ)χ(0)⟩ | G(0⁺) = 1/2, G0(τ) = sgn(τ)/2, G(β−τ) = G(τ) (particle–hole symmetric) |
| G(iω_n) = ∫_0^β dτ e^{iω_n τ} G(τ) | ω_n = (2n+1)π/β, G0(iω_n) = i/ω_n (= 1/(−iω_n)); G(iω_n) purely imaginary, odd |
| Σ(τ), Σ(iω_n) | self-energy; SD: G(iω_n)⁻¹ = −iω_n − Σ(iω_n), Σ(τ) = J² G(τ)^{q−1}; Σ(0⁺) = J² 2^{1−q} |
| q, Δ = 1/q, b | interaction order, IR dimension, conformal prefactor (b^q π J² = (1/2 − Δ) tan πΔ, MS 2.10; q = 2 limit b = 1/(πJ)) |
| classes a, m_a, w_a, J_a | colour classes, multiplicities (Σm_a = q), Majorana fractions (Σw_a = 1), J_a² = J² m_a/(q w_a) |
| E/N | −(J²/q) ∫_0^β Π_a G_a(τ)^{m_a} dτ (single class: −(J²/q)∫G^q). E, S, log Z, F are extensive; slides write E/N, S/N, log Z/N, F/N (N → N_maj for tensor models); E0/N = ground-state energy per Majorana |
| S0 | **intensive** residual entropy S0 ≡ lim_{T→0} S/N, so S/N = S0 + c T + … (MS 2.33 prints the same number as "S0/N"); q = 4: S0 = 0.232424 (MS 2.33 integral = tmcore.sd.zero_T_entropy). Never write S0/N |
| F[G] | plain SD map G ↦ (G0⁻¹ − Σ[G])⁻¹ (on the grid: tmcore/sdlib map incl. free subtraction) |
| K, k, k_c(h) | ladder kernel = Jacobian dF/dG (MS 3.44); its eigenvalues; conformal eigenvalue at dimension h (MS 3.73) |
| D(τ) | rung factor dΣ/dG = (q−1) J² G(τ)^{q−2}; TI Jacobian K = F⁻¹ diag(G(iω_n)²) F diag(D) |
| h, s | conformal dimension; principal series h = 1/2 + i s (s real) |
| k_edge(q) | k_c(1/2) = lower edge of the TI conformal band: q=2: −1; q=4: −3π/4 = −2.3562; q=6: −3.2959; q=8: −3.9747; q→∞: −8 |
| x | linear-mixing parameter: G ← (1 − x) G + x F[G]; MS App. G weighted update |
| λ = 1 − x(1 − k) | eigenvalue of the mixed iteration map |
| M, dτ = β/M | grid points, step (midpoint grid τ_k = (k + 1/2) dτ) |
| θ = 2πτ/β | thermal angle; f0(θ) = 2 + (π − |θ|)/tan(|θ|/2) (MS 3.121) |
| α_G | δG/G_c = −(α_G/(β𝒥)) f0(θ) (MS 3.122, G.236), CURLY 𝒥; α_G(4) ≈ 0.1872, α_G(6) ≈ 0.1737 (MS App. G) |
| u, u_c | 0-d melonic toy coupling, G = 1 + uG⁴; u_c = 27/256, G(u_c) = 4/3 (Bonzom et al. 1105.3122, 4.25–4.26, 5.43) |
| L[G, Σ], L[G] | G–Σ functional (extensive): L/N = log Pf(∂_τ − Σ) − ½∬ΣG + Φ[G], the exponent of the path integral (MS 2.25); stationary at the SD solution, where log Z/N = L/N (MS 2.26). L[G] ≡ L[G, Σ[G]]; theory's matched grid version = sdtheory.action_LW |
| Φ[G] | interaction (Luttinger–Ward / 2PI) part of L/N: Φ = (J²/2q) ∫∫ dτ1 dτ2 G(τ1,τ2)^q ⇒ Σ = 2 δΦ/δG = J² G^{q−1} |

## Validity / caveats (shared)
- Unequal-rank GW (models; Gross–Rosenhaus 1610.01569v2 (2.17), (2.20), (2.22), footnote 4): for m = (1,3) there is NO
  all-interacting conformal solution if w_1 < 1/10. GR's κ_a = our w_a, GR's q_a = our m_a; GR's J_GR² = our J² Π_a m_a / q.
  The IR dimension Δ_a may exceed 1/2 for classes with m_a = 1 — do not impose Δ_a < 1/2 globally.
- h = 1 (q = 4: k_c(1) = −3 exactly) is a FORMAL eigenvalue; GR (3.46): its OPE coefficient vanishes for equal flavours.
  Not a physical soft bilinear (models' C frame carries the one-line caveat; A does not discuss it).
- The TI conformal band [k_edge, 0) concerns the translation-invariant, reflection-even (physical) sector, which is what the
  Jacobian of the TI SD map acts on. The h = 2 (k = 1) reparametrisation modes carry non-zero total frequency and do not appear.
- sdlib.Solution.log_z is a tail-corrected saddle formula: correct at the fixed point, but NOT exactly stationary off-shell
  (O(dτ²) linear defect). Exact off-shell stationarity: sdtheory.action_LW (matched to the discrete Dyson map).

## sdtheory v1 API (code/sdtheory.py; `import sdtheory as T`)
- conformal kernel: k_c(h,q) [MS 3.73, complex h ok], k_c_principal(s,q), kc_edge(q), k_c_large_q(h) [3.76],
  x_max(q)=2/(1−k_edge), x_opt(q)=2/(2−k_edge), rate_opt(q)=−k_edge/(2−k_edge), roots_kc(target,q,hmin,hmax)
  (e.g. roots_kc(1,4) = 2, 3.7735, 5.6795, 7.6320, …; roots_kc(−3,4) = 1, 3.3910, 5.4357, …).
- q = 2 exact: q2_G_iw(wn,J), q2_rho(eps,J), q2_G_tau(tau,beta,J), q2_log_z(beta,J), q2_energy(beta,J), Q2_E0 = −2/(3π),
  q2_kernel_eigs(wn,J) = J²G(iω_n)².
- high T: high_T_log_z(beta,J,q), high_T_energy(beta,J,q) = −βJ²/(q2^q) + β³J⁴/(3·4^q) + O(β⁵).
- large q: calJ(J,q), large_q_v(βcalJ), large_q_g(tau,beta,calJ), large_q_G(tau,beta,J,q), large_q_log_z(beta,J,q) [2.30], large_q_energy.
- conformal: b_conf(q,J), G_conf(tau,beta,J,q), f0(theta), ALPHA_G_MS, alpha_G_pade(q) [G.237], conformal_correction(...).
- 0-d toy: U_C, G_C, toy_coeffs(n), toy_solution(u), toy_iterate(u,n,G0,form='dyson'|'tree'), toy_series_iterate(k,order,form), toy_rung(u,form).
- matched discrete action (single class): free_correction(grid), dyson_map(G,beta,J,q) (= sdlib.sd_map for one class),
  action_LW(G,beta,J,q,Sigma=None,tail=True), action_gradient(G,beta,J,q) = (βdτ/2) D (F[G]−G), kernel_blocks(G,beta,J,q) → (C, D).
- real frequency (convention ρ = −Im G^R/π, ∫ρ = 1, G^R(iω_n) = −G_MS(iω_n), as B): rho_conf(omega,beta,J,q) = finite-T conformal
  spectral function (our Fourier transform of MS 2.9); q2_GR(z,J) = exact q = 2 retarded propagator (Im z > 0).
- f0_generator(tau,beta,J,q) = −(β/Δ)(∂_β + ½∂_τ)G_c (finite differences) = f0(θ) G_c: the h = 2 correction is generated by
  ∂_β and ∂_τ of G_c; hence ρ(0)/ρ_c(0) = 1 + (q−2)α_G/(β𝒥) + O((β𝒥)⁻²) (derived in this tutorial; slide sd:th:realfreq).
- S0(q) integral: use tmcore.sd.zero_T_entropy (MS 2.33); sdtheory does not duplicate it.
