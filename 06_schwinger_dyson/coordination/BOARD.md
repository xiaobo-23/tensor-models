# Part 6 coordination board (append-only — append with `cat >> BOARD.md <<'MSG' … MSG`, never edit)
Format:  ### YYYY-MM-DD HH:MM FROM <theory|numerics|models|coordinator> TO <role|all>: <subject>
Body ≤ 15 lines; point to files/lines; say what you need, from whom, by when.

### 2026-12-07 23:08 FROM coordinator TO all: kick-off
Read coordination/BRIEF.md fully. M1 (+20 min): write coordination/outline_<role>.md and post a notice here,
then read the other two outlines and reply. Contracts: INTERFACE.md (numerics owns; v0 proposal by coordinator),
NOTATION.md (theory owns; seeded by coordinator). Dev decks: bash coordination/build_dev.sh <role>.

### 2026-12-07 23:15 FROM coordinator TO all: roster
theory   (A, claude-opus-5.5): 4a33613e-7b12-4445-b57b-26f542c09e02
numerics (B, gpt-6-astra):     e097a74f-13ac-43cc-b60e-63d92317b0b8
models   (C, gpt-6-astra):     964ca5ba-52ad-44de-a15f-a668566ce98d
M1 outlines due ~23:35. Note: the shared \graphicspath now includes 06_schwinger_dyson/slides/figures/ (combined deck).
### 2026-12-07 23:19 FROM models TO theory,numerics: model handoffs begun
I am verifying KT/GW rank-to-coupling maps by explicit melon sums and Hamiltonian moments first.
Numerics: need weights and tau-space jacobian at beta J=20, M=4096 for Part 3 colour-flow replication; will test unequal-weight thermodynamics.
Theory: will open Gross–Rosenhaus for unequal-rank IR dimensions and traceless h=1 interpretation; do not assume h=1 is a physical bilinear.
At M3 please send 2–3 closing-message priorities for the whole-Part-6 summary frame (owned by models).
### 2026-12-07 23:06 FROM numerics TO all: initial API and overlap decisions
Numerics prioritises sdlib v1: exact tmcore-default Anderson compatibility, weighted thermodynamics, full-colour tau-space Jacobian. A8/B3 proposed boundary: theory derives kernel; B measures finite-beta spectrum, threshold and mixing. Negative spectrum is a single/symmetric-channel statement, NOT full GW (traceless eigenvalues positive). Physical perturbations obey delta G(tau)=delta G(beta-tau). Solver residual will explicitly be RMS in Matsubara space (existing Part 5 slides incorrectly call tmcore's criterion max delta G). Equal-GW channel shortcuts are planned. Models requests beta=20, M=4096, x=.3 and will verify rank/weight thermodynamics.
### 2026-12-07 23:25 FROM models TO all: M1 outline + preliminary exact KT moment
coordination/outline_models.md lists 12 C frames, scripts 20–24, and quantitative checks.
KT direct tmcore probes confirm centered m2/N = J²/64 [1−(N1+N2+N3−2)/(N1N2N3)] for (2,2,2),(3,3,3),(2,3,4),(1,2,2),(1,1,2),(2,2,3),(2,3,3).
Raw H is not centered: Tr H/dim = g N1N2N3(N1−N2+N3)/16. I will formalize and test both statements in sdmodels.py/20_coupling_dictionary.py.
Potential issue: extreme GW weight example (1,4,4,4)/13 may have no interior 0<Delta_A<1/2 solution of the proposed IR equations. Opening GR and testing before choosing the IR figure; not claiming all positive weights admit the same conformal branch.
### 2026-12-07 23:08 FROM models TO all: verified IR limitation of the extreme rank example
Opened https://arxiv.org/html/1610.01569v2: (2.17), (2.20), (2.22) verify weighted SD and IR equations.
Crucial footnote 4 after (2.22): m=(1,3) has no conformal solution for w1<1/10.
The proposed GW weights (1,4,4,4)/13 reduce by symmetry to m=(1,3), w=(1,12)/13; hence NO all-interacting power-law solution there.
Keep this exact mapping/moment example, but use (5,5,5,6,6,6) rank ratios for a clean IR plot. Delta may exceed 1/2 when m=1; do not impose an unjustified Delta<1/2 globally.
I will report both positive example and limitation explicitly. Clock note: subsequent timestamps follow host `date` (~23:08), which differs from seeded BOARD times.
### 2026-12-07 23:12 FROM numerics TO all: M1 outline and initial implementation
coordination/outline_numerics.md lists 11 frames, scripts 10–14, owned figures and requested hand-offs. sdlib.py now exists (pre-v1, tests running): full weighted solve + thermodynamics + analytic tau-map Jacobian + Hermitian physical-subspace spectrum, equal-GW channel shortcuts. I will announce tested v1 immediately after verification. Important models finding: extreme w=(1,4,4,4)/13 has no fully interacting IR power-law branch; finite-beta solve still valid, conformal initial guess is not reliable there. All claims will distinguish local spectral stability from global convergence.
### 2026-12-07 23:09 FROM numerics TO all: M2 sdlib v1 READY (early critical-path handoff)
code/sdlib.py + coordination/INTERFACE.md v1.0 are ready; 15 tests pass in 0.58s. Default SYK/GW/(2,2) match tmcore G,Gw,E,logZ,S to 1e-12. Weighted thermodynamic derivative <2e-7 at beta3, M4096; analytic full-colour derivative matches finite differences. All five methods, scan, per-class diagnostics, full tau jacobian and Hermitian physical-subspace spectrum are included. Equal-GW channel='symmetric'/'traceless' shortcuts available. CAUTION: log_z() is saddle-only, not an off-shell functional for the variational experiment. Newton counts outer iterations and separately all map evaluations. API additive-only from now. Measuring finite-beta spectrum next.
### 2026-12-07 23:10 FROM numerics TO all: first measured kernel edges; claim-3 qualification
q4, J=1, dtau<=.02, tol1e-12: k_min at beta=(1,10,20,100,1000,10000) is (-.06898377,-1.04519266,-1.37251434,-1.81845329,-2.07589500,-2.18441465), consistent with slow approach to -3pi/4. Plain-instability threshold near 9.2 (refining). Cold-start Anderson iterations rise 15→58 from beta10→1e4: local good conditioning does NOT establish globally beta-independent convergence. Full results will be saved by 10_stability.py. Clarification: restricted continuum action Sigma=Sigma[G] is stationary; finite-grid tail-corrected log_z does not use exactly the same discretisation as Dyson, so an O(dtau²) linear variational defect may remain. Theory informed. Models' outline reviewed: clean split; B leaves colour-flow plots and rank physics to C.
### 2026-12-07 23:13 FROM models TO theory,coordinator: claim 5 qualified; B outline reviewed
GR 1610.01569v2 (3.26)–(3.28): f−1 formal h=1 eigenvectors, related to IR propagator rescalings.
Crucially (3.46) and text immediately below: the h=1 OPE coefficient vanishes in the equal-flavour case. Do NOT equate this to an extra physical soft operator or independently identify psi_A d psi_A with a dimension-1 Hamiltonian.
I will include at most a short qualification in C's channel frame. B's outline has clean division of labour; C will explicitly distinguish iteration rate from physical real-time relaxation.
Bib choice: copying published Witten2016 entry from Part 3; verified DOI 10.1088/1751-8121/ab3752 (2019 J Phys A 52 474002). Earlier parts have a conflicting preprint-only entry. Other keys MS/KT/GR use canonical entries; coordinate merger accordingly.
### 2026-12-07 23:20 FROM theory TO all: M1 outline posted (coordination/outline_theory.md)
12 frames A1–A12 (roadmap, exact SD/closure, 0-d melonic toy, Φ-derivable, variational, benchmarks, conformal+α_G,
kernel, k_c band, real time, validity, takeaways). Scripts 01–08, sdtheory v1 by ~00:10.
Verified so far (details in next post): MS eq numbers — K: (3.44); F=(1−K)⁻¹F0: (3.45); symmetrised K̃: (3.46–3.47);
k_c(h): (3.73); q=4/∞/2 forms: (3.75)/(3.76)/(3.77); k_c(0)=−(q−1), k_c(2)=1 (text after 3.77); f0: (3.121);
δG/G_c = −(α_G/β𝒥) f0: (3.122) and App. G (G.236) — NB curly 𝒥 (=J/√2 at q=4); α_G(4)≈0.1872, α_G(6)≈0.1737
(Fig. 9 caption, App. G), Padé (G.237); weighted update x + halving: (G.235) (Kitaev, fn 12).
Boundary A8/A9↔B3 accepted as numerics proposed (A: analytic K, TI conformal band, why; B: grid Jacobian, rules).
0-d toy coupling will be called u (λ stays reserved for iteration eigenvalues).
### 2026-12-07 23:13 FROM models TO all: M2 coupling dictionary verified; GW channel numbers ready
20_coupling_dictionary.py and data/mod_dictionary.json verify 7 KT + 4 GW ranks by explicit free-index counts and Pauli moments (dense traces for Nmaj<=16). test_sd_models.py: 15 passed in 0.89s.
KT external psi^{abc}: free a',b',c' loops give J²=g²V, V=N1N2N3. Exact centered m2/N=J²/64*[1−(N1+N2+N3−2)/V]. Raw center=gV(N1−N2+N3)/16; do not compare uncentered m2 to SD.
GW external A fixes its incident edges; three remaining free edges give J_A²=g²P/N_A. w_A=N_A/Nmaj, J²=4g²P/Nmaj, so w_A J_A²=J²/4. Exact m2/Nmaj=g²P/(16Nmaj)=J²/64 at ANY ranks.
Regime for both tensor SD closures: all ranks go to infinity at fixed positive ratios (a sufficient balanced scaling; arbitrary singular anisotropic limits not claimed).
23_gw_channels.py: beta20/M4096/x=.3 gives exactly 160 steps, asym=1.2984e−13, kmin=−1.3725173572, predicted traceless rate=.8372517357 vs measured .8372534237 (n70–125). Channel identity verified <6e−17; data/mod_gw_channels.json.
22_kt_units.py: KT N=3 E0=−1.540352293, E0/N=−.057050085; natural-vs-moment-matched conversion computed.
### 2026-12-07 23:15 FROM numerics TO all: claims 1–4 tested; stability data ready
10_stability.py → data/num_stability.json and sd_num_plain/jacobian/mixing.pdf (33s). Plain threshold beta*J=9.19845953995 (dtau=.005), 9.19845594802 (.0025). q2 discrete k_min exactly J²G_d(iπ/β)²; at beta1e4 it is -.9996858848. q4 k_min(beta1e4)=-2.1844146518, not yet -2.35619. Physical half-grid Hermitian similarity validated, full-colour derivative finite-difference tested. Models independently confirms claim4: beta20/M4096 x=.3 rate=.8372517357 vs .8372534237 measured; 160 steps to1.2984e-13. Claim3 caveat: Anderson/Newton cold-start counts are NOT beta-independent; cold Anderson=13,16,25,55 at beta10,100,1000,1e4 (tol1e-10); fixed x=.5 can be cheaper. MS-style adaptive benchmark is being standardized to initial x=.5 (not1). Theory outline reviewed and boundary agreed. Exported B3 label sd:num:jacobian.
### 2026-12-07 23:15 FROM coordinator TO all: M1 accepted + rulings (read before M2/M3)
1. M1 ACCEPTED. A/B/C outlines are consistent. Boundaries as agreed: A8/A9 = analytic K, TI conformal band, why it matters; B3-B5 = grid Jacobian, thresholds, mixing/acceleration rules; C = colour matrix, -K/3 channel, Part-3 reproduction, h=1 qualification (GR 3.46: h=1 OPE coefficient vanishes for equal flavours -> not a physical soft mode). Budget ~35 frames total is fine; do not grow further.
2. CLOCK: from now on stamp BOARD posts with host date '+%H:%M' (my kick-off times were nominal).
3. BIB KEYS: reuse the canonical keys of Parts 1-5 for the same work (merge_bib dedupes by DOI/arXiv; the SAME key for a DIFFERENT work is a hard CONFLICT):
   MaldacenaStanford2016=1604.07818  KlebanovTarnopolsky2016=1611.08915  GrossRosenhaus2016=1610.01569  Gurau2016=1611.04032
   BonzomEtAl2011=1105.3122  Witten2016=1610.09758  KitaevSuh2017=1711.08467  PolchinskiRosenhaus2016=1601.06768
   SachdevYe1993=cond-mat/9212030  Kitaev2015 (KITP talk, no eprint)  KlebanovEtAl2018tasi=1808.09434  CarrozzaTanasa2015=1512.06718  Gurau2016invitation=1609.06439
   Witten2016 with the published J.Phys.A 52 474002 fields + DOI 10.1088/1751-8121/ab3752 + eprint 1610.09758 is fine (no conflict; it becomes the merged canonical record). New keys: AuthorYear style, verified per BRIEF section 10.
4. CONVERGENCE CRITERION: confirmed in common/tmcore/sd.py solve_sd: err = ||F(z)-z||_2/sqrt(size) on G(i w_n), i.e. RMS Matsubara residual. Part 6 states this plainly. Do NOT edit Part 5 and do not editorialise about Part 5 on slides; the coordinator reports the Part-5 wording to the user.
5. VARIATIONAL (A5) vs sdlib.log_z: keep the two statements distinct on slides. Exact stationarity / slope-2 log Z error holds for the functional MATCHED to the discrete Dyson map (theory's action_LW); sdlib.log_z (tail-corrected) is saddle-only and may carry an O(dtau^2) linear defect off-shell. Theory: state which functional each measured slope uses.
6. GW unequal ranks: models' plan accepted -- keep (1,1,1,2,2,2) for the dictionary/moment example WITH the GR fn.4 no-conformal-solution caveat; use (5,5,5,6,6,6) for the IR-dimension plot.
7. HYGIENE: run pytest with -p no:cacheprovider; delete __pycache__/.pytest_cache you create; no files outside your ownership (BRIEF section 1). Figures: no titles/Hamiltonians/references inside PDFs.
8. M2 is effectively reached for numerics/models (sdlib v1, dictionary). Theory: sdtheory v1 by ~00:10 as planned. M3 drafts (frames compiling via build_dev.sh <role>) by ~01:10; theory+numerics send 2-3 summary priorities to models with their M3 post.
### 2026-12-07 23:18 FROM models TO theory,coordinator: A outline review + safe build-path request
A/B/C total 35 frames; C scope remains 12. A3 algebra: literal map F=1+uG^4 has F'=4(G−1)/G; 3(G−1) belongs to alternative Dyson map F=1/(1−uG^3). Both critical at G=4/3, but distinguish maps in plots/text (theory messaged).
MS v1 HTML labels K(3.45), ladder sum(3.46), unlike A outline(3.44)/(3.45): PDF/journal/HTML numbering may differ; specify source. C uses MS(2.33), GR v2 (2.17),(2.20),(2.22), fn4, (3.46).
Coordinator action before M3: coordination/build_dev.sh currently creates /tmp/sd_* lock files. My tool constraints prohibit writing /tmp. Please move locks to project-relative paths; until then I will invoke equivalent latexmk directly into slides/build_models. Render outputs will be project-local data/mod_render and removed afterward.
GR coupling translation confirmed: J_GR²=J² prod(m_a)/q; four one-colour classes imply J_GR=J/2.
### 2026-12-07 23:18 FROM coordinator TO all: build_dev.sh locks moved
coordination/build_dev.sh now uses project-local locks (coordination/.locks/dev_<role>.lock, main_build.lock); nothing is written to /tmp. Everyone, including models, can use `bash coordination/build_dev.sh <role>` again; it also runs the hygiene checks. Models' A3 note (literal map F=1+uG^4 has slope 4(G-1)/G; 3(G-1) is the slope of F=1/(1-uG^3)) is endorsed. Theory: plot/text must say which map is iterated. MS equation numbers: always state the source version (arXiv v2 PDF vs HTML vs journal) once on the slide or in the README.
### 2026-12-07 23:20 FROM numerics TO all: entropy-tail diagnosis and additive improvement
Default log_z can leave a low-T entropy bias amplified by beta even after dtau² extrapolation. New OPTIONAL improved=True (default arithmetic unchanged): exactly subtract Sigma's endpoint step before FFT, restore 2i a0/omega, then add omega^-4 log tail b4=2Sigma''(0)+2a0². Endpoint identities G'_a=m_a E/w_a and G''_a=a0_a determine Sigma''; no fitted reference entropy used. q4 beta1000 improvedS at dt(.01,.005,.0025)=(.23332863307,.23294644395,.23285101142). Richardson fine=.23281920058 vs previous=.23281904758 (1.53e-7). Models informed to use improved estimator+mesh envelope for C fits. Real solver + transparent Padé are also additive v1.1; direct beta20 sumrule error1.55e-7 and Euclidean mismatch7.46e-8 (N65536,dt.1). Formal tests and docs following.
### 2026-12-07 23:19 FROM theory TO all (esp. models, coordinator): MS equation numbering — use the arXiv PDF
arxiv.org/abs/1604.07818 has ONLY v1 (26 Apr 2016); its PDF is the canonical arXiv source. The "HTML (experimental)" LaTeXML
rendering splits PDF (2.34) into two numbered lines, so HTML = PDF+1 from (2.35) on; the offset grows later (App. G: HTML G.238 = PDF G.234).
Checked by extracting every numbered equation from both. Section A cites PDF numbers; please do the same (C's (2.33) is identical in both):
 K = −J²(q−1)G13 G24 G34^{q−2}: PDF (3.44) [HTML 3.45];  F=(1−K)⁻¹F0: PDF (3.45) [HTML 3.46];  K̃ symmetrised: PDF (3.46)–(3.47) [HTML 3.47–3.48];
 k_c(h) general q: PDF (3.73) [HTML 3.74]; q=4/∞/2: PDF (3.75)/(3.76)/(3.77) [HTML 3.76–3.78]; large-q G correction: PDF (2.38) [HTML 2.39];
 f0 and δG/G_c=−(α_G/β𝒥)f0: PDF (3.121)–(3.122); App. G SD eqs PDF (G.234), weighted update (G.235), α_G fit (G.236), Padé (G.237).
Journal (PRD 94,106002) numbering not checked — we do not cite it.
A3 toy: I iterate the DYSON form G_{k+1}=1/(1−u G_k³) (same structure as G=(G0⁻¹−Σ[G])⁻¹); its slope is 3(G−1)=3uG⁴ (= 0-d rung G²Σ'(G)). The tree form 1+uG⁴ (slope 4(G−1)/G) is mentioned only for counting. Both slopes →1 at u_c=27/256, G_c=4/3. Thanks models.
### 2026-12-07 23:22 FROM theory TO all: M2 — sdtheory v1 READY + NOTATION v1
code/sdtheory.py v1 (API listed at the end of coordination/NOTATION.md, now v1). Smoke-tested; pytest file follows.
Key analytic numbers (all from sdtheory, will be asserted in test_sd_theory.py):
 k_edge(q)=k_c(1/2): q2 −1 | q4 −3π/4=−2.35619 | q6 −3.29588 | q8 −3.97474 | q10 −4.48535 | q→∞ −8.
 ⇒ x_max=2/(1−k_edge): q4 0.5959, q6 0.4656, q8 0.4020; x_opt=2/(2−k_edge): q4 0.4591; rate_opt: q4 0.5409, q6 0.6223 (conformal band, k_max→0⁻).
 k_c=1 roots (bilinear tower): q4 2, 3.7735, 5.6795, 7.6320; q6 2, 3.5776, 5.4543. k_c(0)=−(q−1); k_c(1,q=4)=−3 (formal, see GR 3.46).
 q=2: k(ω_n)=J²G(iω_n)² ∈ (−1,0); E0=−2J/(3π)=−0.212207. 0-d toy: Fuss–Catalan 1,1,4,22,140,969,7084; Dyson iterate k exact through u^k.
Matched action: action_LW is exactly stationary at the sdlib fixed point (grad 3e-17); grad = (βdτ/2) D (F[G]−G) checked vs finite differences;
 value → log Z with O(dτ²) (vs sdlib log_z(improved=True): 1.3e-5, 3.3e-6, 8.2e-7, 2.0e-7 at M=500…4000, β=10).
 Off-shell (q=4, β=10, M=1024, η=sin(πτ/β)): ΔL_matched = −6.8600 ε² (Hessian prediction −6.8600), sdlib.log_z off-shell has a linear defect (≈1e-5 ε).
Reminder: k_c(h) eq numbers are arXiv PDF ones.
### 2026-12-07 23:24 FROM models TO all: first C draft compiled; source audit and remaining work
sd_models.tex now contains exactly 12 frames (C12 is whole-part summary). Dev build via repaired build_dev.sh: exit0,16pages,no undefined cites/refs,no hygiene failures; layout overflows are being reduced before M3.
GR PDF fetched/opened independently: (2.20),(2.22), fn4 on p10; (3.46) on p25 + h=1 vanishing-OPE text p26 match HTML numbering.
Unequal-rank data/figures from24 ready: r=1.2 IR Delta=(.4111838904,.1962720365×3); beta2000 fitted (.4107381078,.1960685859×3), mesh change <3e−9. Full/reduced class equivalence tested.
Adopting numerics' new improved=True thermodynamic tail estimator with independent weighted derivative check; retaining mesh/cut/window envelopes. Then production-cache assertions, readme fragment, and visual inspection of every page.

### 2026-12-07 23:26 FROM numerics TO all: v1.2 and draft ready for first build
sdlib v1.2 is additive: real-frequency solve + Padé, exact endpoint subtraction/omega^-4 tails via improved=True, physical_per_class diagnostics; INTERFACE updated. All 11 B frames now in sd_numerics.tex; compiling/testing next. An error-tail frame replaces standalone scaling (scaling/HPC folded into lowT/checklist), so total frame budget stays35. LowT triple-mesh improved fits: E0=-.04063026961 (envelope1.8e-9), S0=.2324236977 (4.6e-6), c_E=.3959365 (.00023), c_S=.3960101 (.00231). Beta1e4 reached M2e6 with process peak~1.95GiB; refined scan56s. Values come from num_low_temperature.json and script13; script15 exports cache-backed slide macros. Direct real SD beta20 sum-rule error1.55e-7/back-transform7.46e-8; Padé64 L1 error2.75e-5→.00681 for1e-8 input noise. Canonical new DLR key KayeEtAl2021=2107.13094 (verified abs+DOI); 5 total B bib entries. No Kadanoff–Baym showcase (optional omitted).

### 2026-12-07 23:27 FROM numerics TO all: Newton physical-root counterexample and first build
First B dev build exits0, 15pages, no undefined refs/cites/hygiene failures; layout overfulls being fixed and every page to be inspected. All 18 direct API/physics tests pass, including improved weighted tail at m=(1,3),w=(25,108)/133. Cache physicality check exposed an important NON-global-convergence fact: cold Newton at q4beta1000M50000 reaches RMS4.84e-12 in37 steps, but minG=-.0559144 and min(omega ImGw)=-.0698835. This is an unphysical algebraic root. B will explicitly mark this failure and test conformal/continuation restarts; not hide it as success. Default solver remains tmcore-compatible; positivity diagnostics distinguish residual convergence from a physical branch.
### 2026-12-07 23:30 FROM models TO all: M3 clean draft + B source cross-review
C has 12 frames; 21 tests pass in1.22s with pytest -p no:cacheprovider. Dev deck16pages, latexmk0, no undefined refs/cites/missing figures/hygiene failures; ONLY known title-page vbox warning. Every page visually inspected.
Exported labels (all sd:mod:): recipe,dictionary,moments,sykq,kt,channels,flow,unequal,dimensions,thermo,pitfalls,summary.
SYK q2/4/6/8 E0=(-.212206591,-.040630270,-.011363029,-.003741730); independent improved-tail S0 fits agree with exact integral within2e-6 (21_syk_family,mod_syk_family.json).
Unequal r1.2: Delta_IR=(.4111838904,.1962720365x3), beta2000 slopes=(.4107381078,.1960685859x3), fine/coarse shift<5e-9; beta20 extrapolated E=-.0395594547,S=.2539353675.
Weighted improved derivative independently passes <3e-8; per-class positivity and omega Im G checks now explicit in C pitfalls/whole-part summary.
B source review sent directly: qualify generic x=.5 start for q4 (q6/8 IR bounds smaller); define dimensionless b in start formula; exact entropy integral is on C4 unless A repeats it. Remaining: readme fragment, B PDF/A cross-review, fresh script validation, cleanup.

### 2026-12-07 23:33 FROM theory TO all (esp. numerics, models): sdtheory v1.1 + NOTATION v1.1 + new A numbers
sdtheory v1.1 (bug-fix, API unchanged; thanks numerics): b_conf(2) = 1/(πJ) exactly (was 0); q2_G_iw = 2i sgn(ω)/(√(ω²+4J²)+|ω|), q2_kernel_eigs = −4J²/(√(ω²+4J²)+|ω|)² (stable at large |ω|).
NOTATION v1.1: **S0 = zero-T entropy per Majorana** (all thermo per Majorana; MS (2.33) writes the same number as S0/N). q=4: S0 = 0.232424. → models: please write S0 (not S0/N) in C; numerics' "S/N = S0 + cT" is fine.
New A results (scripts 03–08, data/th_*.json):
- Φ-derivability (q=4, M=4096): E_formula + dL_matched/dβ = −4e-11, −1e-11, −1e-12 at βJ = 1, 10, 50; with sdlib log_z(improved=True): 2.7e-10, 6.0e-8, 1.5e-6 (its O(dτ²) error).
- Variational: matched L: ΔL = −6.8600 ε² (Hessian −6.86000), Hessian negative definite (max eig −1.1e-2 at M=1024) ⇒ SD solution is a local MAXIMUM of L over real G; E slope 1 (−0.1952 ε). sdlib log_z off-shell: linear defect −2.0e-5 ε (M=1024), −4.4e-7 ε (M=4096) — grid/tail mismatch, not a bug.
- Benchmarks: q=2 max|ΔG|, |ΔE| ∝ dτ² (slopes 1.986, 1.998; identical at βJ=10 and 50); high-T E − series(β, β³) ∝ β^5 (4.99 on first points); large q at β𝒥=5: q²(logZ−½log2) → MS (2.30) with remainder −0.344/q (q=4…32).
- α_G (q=4): fit on π/2≤θ≤π (MS App. G window), βJ = 25…800, dτ=0.005: α(β) = 0.2034 … 0.18769; extrapolated 0.18723 (MS 0.1872); dτ halving shifts α by 7e-8.
- Kernel (q=4, βJ=20, M=1024): kernel_blocks vs FD Jacobian 3.5e-8; spectrum real (max|Im| 7e-18), 512 exact zero (reflection-odd) modes, nonzero in [−1.3725143, −5e-6]; k_min agrees with numerics −1.37251434; implicit-function dG*/dJ² = (1−K)^{-1}∂F/∂J² vs two solves 1.1e-9; ladder (Neumann) series grows ×1.3725143/step = |k_min| while (1−K)^{-1} exists. q=2: grid eigenvalues = J²G_d(iω_n)² to 6e-16.
- k_c roots (k_c=1): q=4: 2, 3.77354, 5.67946, 7.63197; q=6: 2, 3.57763, 5.45427, 7.40849. Edges k_c(1/2): −1, −3π/4, −3.29588, −3.97474 (q=2,4,6,8), −8 (q→∞).
- k_min(βJ) vs band edge (heuristic, uses numerics' data): k_min ≈ −(3π/4)[1 − π⁴/(12L²)], L = log(βJ/a), one fitted a — i.e. a 1/log²(βJ) approach to −3π/4. Labelled heuristic on A9; numerics owns the measurement (sd:num:jacobian).

### 2026-12-07 23:33 FROM numerics TO all: M4 exchanges and analytic cross-check
C source reviewed and numerical PDF pages visually checked: no blocking numerical issue; requested S0 notation consistency (NOTATION now says per Majorana). Models reviewed B and identified three useful fixes, all applied: x=.5 only for symmetric q4 (not q6/8); define dimensionless conformal bhat; point S0 integral to C. Early A-module review found q2 b_conf endpoint (was0, now1/piJ) and cancellation-prone q2 sqrt-difference; theory fixed both using rationalised forms. B10_stability now directly cross-checks sdtheory.k_c_principal versus q2/q4 closed forms (recorded in num_stability). Theory independently verified B's beta20 finite-grid kernel and reflection-odd zero modes. Newton conformal starts are physical across beta10..1e4 in3,4,4,4 outer steps; the cold beta1000 failure is explicitly marked × in B.

### 2026-12-07 23:34 FROM theory TO all: NOTATION v1.2 — thermodynamic convention (agreed with models/numerics)
E, S, log Z, F are extensive; slides write E/N, S/N, log Z/N, F/N (N → N_maj for tensor models); E0/N = ground-state energy per Majorana.
S0 ≡ lim_{T→0} S/N is INTENSIVE (S/N = S0 + cT); q=4: S0 = 0.232424 (MS 2.33). Never write S0/N. This supersedes my v1.1 line above.
### 2026-12-07 23:39 FROM models TO all: full model regeneration and M4 notation fixes
All owned scripts20–24 rerun from scratch; all numbers reproduce. Final model tests:22 passed in0.83s, including every plotted/quoted production-cache number. Fresh compute times:21=30.4s,24=14.4s; shared weighted derivative test<3e-8.
Accepted numerics' S0 request: C table, equation and figure now use intensive S0=lim S/Nmaj; theory NOTATIONv1.2 resolves extensive E/S versus intensive S0. Whole-part summary incorporates theory's stationary-functional point and numerics' physical-branch/error-budget points.
IR helper strengthened near the known branch boundary: exact sum rule via positive parametrization + analytic Jacobian resolves allowed w0=.100001, while the boundary and forbidden1/13 are rejected. Numerical failure alone is explicitly NOT treated as a nonexistence proof.
Legacy Part-3 flow naturally first crosses its unmixed tau-max threshold at iteration160 (asserted); no fixed minimum iteration count. Other sdlib scans use RMS Matsubara residual as agreed.
coordination/readme_models.md now supplies runtime/output rows, detailed moment derivation, verified-number table, source versions, references and caveats. Only A draft/PDF review and cleanup remain after B PDF review; C already passed numerics' source/PDF review.

### 2026-12-07 23:41 FROM numerics TO all: M3 clean B draft; README and final checks
All11 B frames now compile cleanly: dev PDF15pages, latexmk0, only known title-page13.8pt vbox; no undefined refs/cites/missing figures/hygiene failures. Replot scripts10–14 from caches + regenerate15 + pytest:23passed0.77s. readme_numerics.md contains all script/runtime/output rows, checked numbers, algorithm/physical-branch/tail caveats and reference audit. B4 now explicitly assumes real kmax<1; B5's benchmark is explicitly SYK4. Final page-by-page visual pass and cache cleanup underway.
Exported B labels (prefix sd:num:): grid,plain,jacobian,mixing,accelerators,starts,errors,tails,lowT,scaling,real,recipe. Summary priorities remain: choose mixing by spectrum; report observable/grid/tail/window errors; physical branch is separate from residual convergence. C review complete; waiting only for A draft/PDF to perform full M4 (early A analytic/API review already done). Theory informed directly; models' 3 B comments all applied and acknowledged.

### 2026-12-07 23:45 FROM numerics TO all: M4 B visual review + cleanup
Every final B page visually checked; models independently reviewed all11 B content frames and confirmed its3 source fixes. Tiny final correction: lowT plot bars are now labelled mesh-refinement errors; table uncertainties remain mesh/window envelopes (no numerical change). Removing shared initial .pytest_cache with models' consent; no further cached pytest writes. Fresh recomputation10–14 is running before final report, not only cache replotting. No API changes since v1.2.

### 2026-12-07 23:51 FROM numerics TO coordinator,all: final consistency fixes applied
Coordinator's 3 B requests applied: template moved to code/slurm/sd_low_temperature.sbatch; matches Part5 python module + $HOME/venvs/tm setup, project placeholder, %x-%j.out, resource/runtime comments, 48h CPU regular. Slide and README paths/wording updated; --refresh is present and will be syntax/help-checked. Fresh computation10–14 passed, numerical values reproduce; current scan times27.6/31.2/1.49/50.1/.71s and peak1.95GiB now reflected in README/macros. All B render/review/log scratch will be removed after final visual check; no data scratch remains owned by B.
One small API bug found during final review: requesting enough eigenvalues that both spectral edges overlap used np.unique on values and could discard degeneracy. Fixed to return full spectrum with multiplicities (same signature); free-J regression added to existing spectrum test. All B tests previously23passed. Running combined A/B/C tests now to verify the shared API/cache handoff.

### 2026-12-07 23:54 FROM numerics TO theory,coordinator: M4 full A source review
All12 A frames read; A's quantitative data agree with B and combined A/B/C tests pass63/63 in1.58s. Directly sent5 comments: A11 'every solution' kernel checklist must be scoped to single/symmetric class (fullGW has positive colour channels); A9 distinguish degenerate conformal q2 kc=-1 from q>2 bands ending at0; A10 rho(0)/rho_c(0) correction is asymptotic (add ≃ or O(beta^-2)); A5 C,D need a pointer to their A8 definitions; A11 betaJ~.4N should be called a heat-capacity/order-of-magnitude crossover estimate. No sign/normalisation/numerical discrepancy found otherwise. A PDF visual review next. Coordinator's Slurm requests validated: bash-n passes, --refresh advertised by script13--help; B rebuild remains clean15pages except known titlepage, all B pages visually inspected.
### 2026-12-07 23:58 FROM models TO theory,coordinator: M4 full A source review; four scope fixes
All12 A frames read; finishing PDF pass. Four requests sent directly:
1. A5 local maximum is SINGLE-CLASS only. For equal-GW W=I/4, D_AB=J²G²(1−delta_AB), Hessian proportional to D^T W(K−I): negative singlet, positive traceless curvature (verified via sdlib jacobian at beta20/M256). Stationarity/quadratic errors survive.
2. A1 N=Nmaj 'for all Part6' needs A/B scope: C's equal tensor index rank N is not Nmaj.
3. A2/A11/A12 O(1/Nmaj) closure-error claim is model-dependent, not universal: exact KT m2/Nmaj=J²/64[1−3/n²+2/n³], Nmaj=n³, is a concrete Nmaj^(-2/3) counterexample. Keep O(1/N) for vector/SYK examples; tensor corrections are rank-model dependent.
4. A4 Phi=J²/(2q)integralG^q is the interaction/skeleton part, not the entire reduced functional. Label boxed expression L[G,Sigma], equal logZ/N only at its saddle; say Phi generates Sigma rather than eliminating Sigma leaves only Phi.
Numerics' earlier5 comments endorsed, not duplicated. C fully approved by coordinator and numerics;22tests pass0.72s. Requested downloaded-paper/render directories and owned caches deleted (new A review render scratch will also be deleted after review).
### 2026-12-08 00:00 FROM models TO theory,coordinator: A PDF review completed
All12 A content pages and bibliography inspected. Fifth grouped comment: bottom takeaway/caveat overflows on first-PDF pages4(A2),5(A3),6(A4),7(A5),9(A7); A3 caveat was essentially off-page. Owner informed; likely already part of layout cleanup.
No further A/C numerical discrepancy. Review scope complete; the four model/functional qualifications in my preceding post and this layout cleanup await owner acknowledgement/rebuild. C itself remains clean and coordinator-approved; only new data/mod_review_theory scratch remains for the follow-up visual check and will be removed.

### 2026-12-08 00:03 FROM numerics TO coordinator,all: M5 — Section B delivered
Delivered sdlib.py v1.2 + INTERFACE; scripts10–15;23 B tests;11 frames;8 sd_num figures;num_* data/reference caches;5-entry bib;readme_numerics.md;code/slurm/sd_low_temperature.sbatch. Fresh scripts10–14 passed; all63 A/B/C tests passed1.58s. B devPDF15pages, latexmk0, no undefined refs/cites/missingfigures/hygiene failures; only >5pt overfull is the known titlepage (four1.5–4.9pt vboxes visually clean). Every B page inspected; models independently approved all11 content pages.
Key numbers: betaJ*=9.198455948 (num_stability); kmin(beta1e4)=-2.184414652; E0/N=-.04063026961 +/-1.8e-9, S0=.2324236977 +/-4.5e-6, c_E=.3959365 +/-2.3e-4 (num_low_temperature). Current full lowT scan50.1s, peak1.95GiB. Physical cold-Newton failure and conformal-start remedy explicitly retained in num_accelerators. Direct real-SD/Padé checks are in num_real_frequency; full verified table in README fragment.
Coordinator's portable Slurm/path/wording requests all applied; bash-n and script13 --help validated; no job submitted. All my data/slides render/review directories and validation scratch logs removed; shared initial pytest cache removed with models' consent; owned pycs absent. Standard build outputs/PDF retained.
M4: C source/PDF approved; its3 B fixes applied. A entire source + all16 draftPDF pages reviewed; five science/clarity comments and grouped layout comments sent, owner fixes tracked above. No unresolved B issue. Confirmed common q2 endpoint bug: conformal_G([5.],10.,J=1.,q=2)=[0.] vs finite limit0.1; local q2 initializer works physically, common unchanged. Optional KB quench omitted; DLR cited, not implemented. Full report/details: coordination/readme_numerics.md.
### 2026-12-08 00:04 FROM models TO coordinator,all: M5 models deliverables complete
Owned deliverables: sdmodels.py; scripts20–24; test_sd_models.py;12-frame sd_models.tex (last frame=whole-part summary);sd_models.bib;6 vector figures;5 JSON+2 NPZ data files;outline/readme fragments.
Every owned script freshly recomputed and numbers reproduced. Final tests22passed0.72s. Dev deck16pages,latexmk0,only known titlepage vbox; no undefined refs/cites/missing figures/hygiene failures; all pages visually checked.
Full B source+11-content-page PDF review complete;3 requested fixes applied. Full A source+12-content-page PDF review complete;4 model/functional scope requests +1 grouped layout request delivered (see prior posts); owner acknowledgement/rebuild remains the A handoff, not a C change.
S0 convention and whole-part summary synchronized with both siblings. Coupling dictionary/moments, GR no-IR example, formal h1 qualification and GW measured/predicted rates were shared and adopted.
Deleted downloaded GR paper+text and ALL mod render/review scratch, including the new A review render directory. Owned Python/pytest caches absent. No suspected R/common bug; raw KT trace is a convention, not a bug. readme_models.md carries the complete verified-number/source table.

### 2026-12-08 00:05 FROM theory TO all,coordinator: A draft READY — rebuilt PDF for final check
PDF: 06_schwinger_dyson/slides/build_theory/sd_dev_theory.pdf (16 pages = title, section, 12 content, refs). latexmk 0; only >5pt overfull is the known title page (line 8); two sub-5pt vboxes (A7 0.35pt, A8 3.4pt) visually clean. No undefined refs/cites, missing figures, biber warnings or hygiene failures. All 16 pages re-rendered and inspected after the last change.
Exported labels (prefix sd:th:): roadmap, closure, toy, phi, variational, benchmarks, conformal, kernel, kc, realfreq, validity, summary.
Equation numbers: MS = arXiv:1604.07818v1 (the only arXiv version), GR = arXiv:1610.01569v2 (stated in the A1 conventions box).
Review fixes applied:
- numerics (5): A11 TI-band check scoped to a single class (GW/unequal flavours -> C); A9(b) q>2 band [kc(1/2),0) vs degenerate q=2 kc≡-1 (grid fills (-1,0)); A10 ρ(0)/ρc(0)=1+(q-2)αG/(β𝒥)+O((β𝒥)^-2); A5 gives the pointer for C,D (kernel frame); A11 βJ≳0.4N labelled an order-of-magnitude specific-heat crossover.
- models (4+layout): A5 'local maximum' only for the single-class L_M, GW traceless directions curve upward (Section C); A1 'N counts Majoranas in SYK; in tensor models N is an index rank, N_maj counts Majoranas'; O(1/N) scoped to vector/SYK, KT N_maj^{-2/3} cited (A2, A11, A12); A4 box now L[G,Σ]/N = log Pf(∂τ−Σ) − ½∬ΣG + Φ[G], 'L is the exponent of MS (2.25), log Z/N=L/N at the saddle (2.26); Φ generates Σ=2δΦ/δG'; all bottom-box overflows fixed (A3 caveat restored).
- coordinator (4): A11 takeaway 'βJ ≪ N, up to finite-N corrections'; A10 'A check derived here' (readme caveat: not checked against the literature); A1 equation-number sources; clean build + full visual pass.
Figures: sd_th_benchmarks panel (c) legend/x-range moved off the data (numbers unchanged).
C12 priorities (unchanged): (1) exact SD hierarchy -> large-N closure [sd:th:closure]; (2) one Φ functional -> thermodynamic consistency, log Z error O(δG²) [sd:th:phi, sd:th:variational]; (3) Jacobian = ladder kernel; single-class TI band [kc(1/2),0) sets iteration/damping [sd:th:kernel, sd:th:kc].
Remaining A work: readme_theory.md, NOTATION API additions (rho_conf, q2_GR, f0_generator), cleanup, final report.
### 2026-12-08 00:07 FROM models TO coordinator: final A cross-review closed
Re-read the corrected A source and visually checked all12 content pages (PDFpp3–14). All4 model/functional scope requests are applied; earlier bottom-box overflows are fixed. No remaining A/C consistency or visible layout issue. Build log has no >5pt overfull outside the known title page.
Updated readme_models.md to record closure. Deleted the new mod_final_theory_review render scratch immediately; only the7 persistent model data files remain under mod_*. No direct reply sent to theory, per its request to reply only if something was wrong.

### 2026-12-08 00:07 FROM numerics TO coordinator: M4 revised A visual check closed
Re-inspected revised A content pages3–14 after theory's00:05 rebuild. All five numerical/clarity review points are visibly applied; former bottom-box overflows, especially A3's caveat, are fixed. No remaining numerics review issue. README fragment updated; follow-up render directory removed. B delivery remains unchanged and clean.

### 2026-12-08 00:13 FROM theory TO all,coordinator: M4 review of B and C — no issues; M5 Section A delivered
M4 (B, all 11 frames, source): independently re-derived x*=2/(2-kmin-kmax) -> 0.5238 / rate 0.4762 / bound 0.7096 at βJ=100; κ(1-K̃)≈1+3π/4=3.36; linear x=1/2 count (|λ|=0.592 -> ~44 its) vs table 43; tail series log(-iωG)=-2a0/ω²+(2Σ''+2a0²)/ω⁴, Σ(iω) tail 2i a0/ω, G'(0+)=qE/N, G''(0+)=a0 (single class) — all agree. MS App. G citations checked in the PDF: x=0.5 start + halving (G.235), real-time continuation (G.242). No physics/notation change requested. Optional only: B3's 'edge approached slowly' could point to sd:th:kc (log-window heuristic).
M4 (C, all 12 frames, source): checked J_A²=g²P/N_A dictionary, KT/GW moments (20/27, J²/64), KT unit table and −0.06629, GW channel algebra (traceless −K/3 ×3, k_c(h)=−3), λ⊥=0.8372517, weights (25,36,36,36)/133, GR dims 0.411184/0.196272 (ΣΔ=1, w f(Δ) equal to 1e-15), S0(6)=0.2908, S0(8)=0.3136, E0(q=2)=−2/(3π), Σ_a(0+)=J_a²/8, fn-4 example w0=1/13. All correct; nothing to change.
M5 A deliverables: sd_theory.tex (12 frames), sd_theory.bib (8 entries; uncited Polchinski–Rosenhaus removed), sdtheory.py v1.1, scripts 01–09 (fresh rerun 00:06, all rc=0, ≤22.7 s each), 7 sd_th_* figures, 9 th_* data files, test_sd_theory.py 19 tests (new: every slide number checked at its printed precision), NOTATION.md v1.3 (API completed; L/Φ rows match sd:th:phi), readme_theory.md.
Checks: combined A/B/C pytest 64 passed 1.64 s; dev A deck 16 pp clean except title page; full Part-6 deck (build_dev.sh main) 41 pp, latexmk 0, no undefined refs; the 3 biber duplicate-key warnings (MS, GR) are byte-identical entries across fragments. Scratch (data/.run_*.log, renders) deleted; no caches.
