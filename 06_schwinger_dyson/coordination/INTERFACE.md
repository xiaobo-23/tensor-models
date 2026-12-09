# sdlib interface — v1.2, tested 2026-12-07 (owner: numerics)

Location: `06_schwinger_dyson/code/sdlib.py`. Import `from sdlib import solve, scan`.
Conventions: BRIEF §3, MS signs; all thermodynamics per Majorana. Additive changes only after this version.
Validation: `test_sd_numerics.py`, 23 tests, 0.82 s (v1.2; initial v1 had 15 tests). Default-weight G/Gw/E/logZ/S agree with
`tmcore.sd.solve_sd` to 1e-12 for SYK, colour-resolved GW and mult=(2,2).
The midpoint grid and Anderson class are reused from tmcore with attribution; local extensions implement weights,
other methods and derivatives.

```python
solve(beta, *, J=1.0, mult=(4,), weights=None, M=None, dtau=0.005,
      method="anderson",          # "plain" (x=1) | "linear" (fixed x=mix) | "adaptive" (MS: start mix, halve
                                  #  when the residual grows) | "anderson" | "newton" (scipy newton_krylov)
      mix=0.5, tol=1e-11, maxiter=5000, init=None, depth=8, init_kind="free",   # "free" | "conformal" | Solution
      record=True) -> Solution
#   mult: class multiplicities m_a (sum = q); weights: Majorana fractions w_a (sum 1, default m_a/q);
#   per-class couplings J_a^2 = J^2 m_a / (q w_a);  Sigma_a = J_a^2 G_a^{m_a-1} prod_{b!=a} G_b^{m_b}
#   init: a previous Solution (interpolated in tau/beta) or an array (ncls, M) of G(tau)

class Solution:
    beta, J, mult, weights, M, dtau, tau, wn, grid
    G      # (ncls, M) real G_a(tau_k)
    Gw     # (ncls, M) complex G_a(i w_n)
    converged: bool; n_iter: int; residual: float
    history: np.ndarray       # UNMIXED RMS Matsubara residual per iteration, not max|delta G(tau)|
    wall: float               # seconds
    info: dict                # method, n_map (includes inner Krylov calls), mix_history, residual_norm
    err                       # alias for residual (tmcore compatibility)
    couplings_squared         # J_a², array of length nclass
    def energy(self) -> float          # E/N per Majorana
    def log_z(self, cut=0.125, *, stable=False, improved=False) -> float
        # each class's Sigma_a(0+) = J_a² 2^{1-q}; cut = fraction of Nyquist, 0<cut<=1
        # stable=True sums omitted 1/omega² tail with trigamma, avoiding O(beta²) cancellation
        # improved=True: exact self-energy jump subtraction + omega^-4 log tail; implies stable=True
    def entropy(self, **kw) -> float    # kw forwarded to log_z
    def free_energy(self, **kw) -> float
    def G_half(self) -> np.ndarray     # G_a(beta/2)
    def sigma_tau(self) -> np.ndarray
    def sigma_second_derivative_zero(self) -> np.ndarray
    def diagnostics(self) -> dict     # residual_per_class, G_half, couplings_squared,
                                      # sigma_zero_plus, reflection_error, physical_per_class

scan(betas, **kw) -> list[Solution]         # SORTED increasing beta; init= allowed
sd_map(sol_or_G, *, beta=None, J=1., mult=(4,), weights=None, grid=None) -> G_out
    # Solution supplies all parameters; arrays require beta or grid; output always (nclass,M)
jacobian(sol, *, channel=None) -> scipy.sparse.linalg.LinearOperator
    # derivative of sd_map; real, flattened nclass*M tau-space components (class-major order)
    # channel='symmetric'/'traceless': M-dimensional shortcut at equal-weight symmetric GW
jacobian_spectrum(sol, k=None, which="both", *, channel=None, tol=1e-10) -> np.ndarray
    # physical reflection-even subspace, dimension nclass*M/2
    # k=None: full spectrum if physical dim<=4096, else k=6 extremal eigenvalues per edge
    # k=int: k eigenvalues PER requested edge; which='both', 'SA'/'min', 'LA'/'max'
    # overlapping edges return the full spectrum, preserving eigenvalue multiplicities
    # matrix-free Hermitian representative, also for unequal weights/indefinite colour channels
```

## Important qualifications
- `solve` is particle-hole symmetric: G(tau)=G(beta-tau), Matsubara G and Sigma imaginary. The full tau Jacobian
  annihilates the unphysical reflection-odd complement; `jacobian_spectrum` omits those zero modes.
- The single/symmetric channel has nonpositive eigenvalues. Full GW has positive traceless eigenvalues.
  Weighted full-colour spectra are real because W dSigma/dG is symmetric and the Dyson factor is negative.
- The shortcut `channel=` requires all multiplicities 1, equal weights and colour-symmetric G
  (or a single class for `channel="symmetric"`). Otherwise use the full operator.
- `solve(method="newton")` uses SciPy Newton–Krylov with Armijo line search. Its `n_iter` counts outer steps;
  compare `info["n_map"]` as well. A small condition number at the root is not a global basin guarantee.
- The continuum action with Sigma=Sigma[G] is stationary, but `log_z`'s tail-corrected discretisation does not
  have exactly the same finite-grid saddle as the uncorrected Dyson map. For variational experiments use
  theory's matched discrete functional, not an assumed exact stationarity of this thermodynamic estimator.
- For consistency with tmcore, the returned convergence residual is the last tested pre-update residual.
  `diagnostics()["residual_per_class"]` evaluates the actual returned field.
- Conformal initial guesses are clipped at G=1/2, but retain equal-class exponents; use continuation for
  unequal weights. Some weights, including (1,4,4,4)/13, lack the presumed fully interacting IR branch.
- For a large one-class grid request `jacobian_spectrum(sol,k=1,which="SA")`; resolving eigenvalues crowded
  near zero at the other edge can be needlessly expensive.

## v1.1 additive real-frequency API
```python
solve_real(beta, *, J=1., q=4, N=2**17, dt=.05, tol=1e-10,
           mix=.5, maxiter=3000, init=None, eta=0.) -> RealSolution
# RealSolution: beta,J,q,grid,GR,Gg,converged,n_iter,residual,history,wall;
# aliases omega,w,err; rho()=-Im GR/pi; euclidean(tau) returns the spectral integral.
# Standard retarded convention: GR(i wn) = -G_MS(i wn); integral rho = 1.
# init=RealSolution requires identical N,dt.
pade(z, values, evaluate_at) -> complex ndarray
# Multipoint Padé / Vidberg–Serene continued fraction; no positivity filter or regularisation.
```
The real solver is adapted from Part 5 `numlib.py` and B. Xiao's `tfdcool/sd_real.py` with attribution.

## v1.2 additive endpoint/tail improvement
Default solver and thermodynamic arithmetic remain unchanged.

`log_z(improved=True)` replaces the first Euler–Maclaurin jump correction by the exact subtraction
`Sigma_w = FFT(Sigma_tau-a0) + 2j*a0/wn`, with `a0_a=J_a²*2**(1-q)`.
The log-determinant tail is
`log(-i omega G) = -2*a0/omega² + (2*a2+2*a0²)/omega⁴ + O(omega^-6)`,
where `a2_a=Sigma_a''(0+)`.
Endpoint SD identities `G'_a(0+)=m_a*E/w_a` and `G''_a(0+)=a0_a` determine `a2` for every class.
Omitted sums are evaluated by polygamma; no fitted entropy or external reference constant is supplied.
This improves cutoff bias, not the underlying finite-dtau Dyson/energy error: still perform mesh extrapolation.

`diagnostics()["physical_per_class"]` checks the sign of Matsubara spectral amplitudes and `0<G(tau)<=1/2`.
These necessary positivity checks are not a full spectral-positivity proof. `converged=True` only certifies the
nonlinear residual, not the physical branch or discretisation accuracy.
