"""
syk_sd.py -- Schwinger-Dyson (SD) equations of the SYK model and of the melonic tensor models
(Gurau-Witten, Klebanov-Tarnopolsky) at leading order in 1/N.  Imaginary-time solver.

Conventions (Maldacena & Stanford, arXiv:1604.07818)
----------------------------------------------------
    {chi_i, chi_j} = delta_ij                      Majorana fermions, chi^2 = 1/2
    G(tau) = (1/N) sum_i <T chi_i(tau) chi_i(0)>   G(0+) = 1/2,  G(tau) = G(beta - tau) on (0, beta)
    G(i w_n) = int_0^beta dtau e^{i w_n tau} G(tau),    w_n = (2n+1) pi / beta

    Dyson equation (exact):        1 / G(i w_n) = -i w_n - Sigma(i w_n)
    melonic closure (N -> infty):  Sigma(tau)   = J^2 G(tau)^(q-1)

This G is MINUS the usual condensed-matter Green's function, G = -G_cm.  For even q the two
equations keep the same form in terms of G_cm:  1/G_cm = i w_n - Sigma_cm,  Sigma_cm = J^2 G_cm^(q-1).

The same pair of equations describes, with q = 4,
    SYK            H = sum_{i<j<k<l} J_ijkl chi_i chi_j chi_k chi_l ,  <J_ijkl^2> = 3! J^2 / N^3
    Gurau-Witten   H = g sum psi_0 psi_1 psi_2 psi_3   (4 colours of rank-3 tensors),  J = g n^(3/2)
    Klebanov-Tarnopolsky
                   H = (g/4) psi^{a1b1c1} psi^{a1b2c2} psi^{a2b1c2} psi^{a2b2c1},         J = g N^(3/2)
(the tensor index loops of a melon supply the factor that the disorder average supplies in SYK).

Discretisation
--------------
tau_j = (j + 1/2) dtau, j = 0..M-1 (midpoints), and the M fermionic frequencies n = -M/2..M/2-1.
The discrete transform pair below is exactly invertible.  The free propagator G_0(tau) = 1/2
transforms to i / w~_n with the lattice frequency  w~_n = (2/dtau) sin(w_n dtau / 2), so the Dyson
equation is used with w~_n: the discontinuity of G at tau = 0 is then treated exactly and the
remaining error is O(dtau^2).  The discrete equations are the stationarity conditions of the
discrete free-energy functional in `thermodynamics`, so E = -d(log Z)/d(beta) holds on the grid.

Iteration
---------
G <- (1 - x) G + x / (-i w~ - Sigma[G]).  Two things make it converge at every temperature:
  * damping.  The linearised map is the ladder kernel restricted to functions of one time,
    dG -> G(iw)^2 FT[(q-1) J^2 G(tau)^(q-2) dG(tau)].  All its eigenvalues are negative and the lowest
    one drifts towards k_c(1/2) = -3 pi/4 (q = 4) as beta J -> infinity (it is -1 at beta J = 9.2 and
    -2.06 at beta J = 800), so the undamped iteration (x = 1) fails for beta J >~ 9 while x = 1/2
    converges at any temperature (`iteration_kernel`);
  * the Majorana symmetry G(tau) = G(beta - tau), i.e. G(i w_n) purely imaginary, is imposed on every
    iterate.  In the tau-odd sector the lowest eigenvalue of the kernel keeps growing in magnitude
    (-2.9, -7.1, -12.2 at beta J = 20, 100, 400); rounding errors there are amplified unless x is
    reduced, and the four-colour equations have a spurious solution in that sector for beta J >~ 21
    (see `solve_colored`).
"""
from dataclasses import dataclass
import numpy as np
from scipy import integrate, optimize, special

__all__ = ["MatsubaraGrid", "Solution", "solve", "thermodynamics", "sweep", "richardson",
           "conformal_b", "conformal_G", "zero_temperature_entropy", "solve_colored",
           "iteration_kernel", "kernel_eigenvalue", "operator_dimensions"]


# ----------------------------------------------------------------------------- grid and transforms
class MatsubaraGrid:
    """Midpoint imaginary-time grid and fermionic Matsubara frequencies, with FFT transforms."""

    def __init__(self, beta, M):
        if M % 2:
            raise ValueError("M must be even")
        self.beta, self.M = float(beta), int(M)
        self.dtau = self.beta / M
        j = np.arange(M)
        self.tau = (j + 0.5) * self.dtau
        self.n = np.arange(-M // 2, M // 2)
        self.w = (2 * self.n + 1) * np.pi / self.beta                 # Matsubara frequencies
        self.w_lat = 2.0 / self.dtau * np.sin(0.5 * self.w * self.dtau)  # lattice frequencies
        self._pre = np.exp(-1j * np.pi * (M - 1) * (j + 0.5) / M)
        self._post = np.exp(1j * np.pi * j / M)

    def to_freq(self, f_tau):
        """F(i w_n) = dtau * sum_j exp(+i w_n tau_j) f(tau_j)."""
        return self.dtau * self.M * self._post * np.fft.ifft(f_tau * self._pre, axis=-1)

    def to_time(self, f_w):
        """f(tau_j) = (1/beta) * sum_n exp(-i w_n tau_j) F(i w_n)   (exact inverse of to_freq)."""
        return np.conj(self._pre) * np.fft.fft(f_w * np.conj(self._post), axis=-1) / self.beta


@dataclass
class Solution:
    beta: float
    J: float
    q: int
    grid: MatsubaraGrid
    G_tau: np.ndarray       # G(tau_j), real
    G_w: np.ndarray         # G(i w_n), purely imaginary and odd in w_n
    Sigma_tau: np.ndarray
    Sigma_w: np.ndarray
    iterations: int
    residual: float         # || 1/(-i w - Sigma[G]) - G || / || G ||


# ----------------------------------------------------------------------------- the solver
def solve(beta, J=1.0, q=4, M=4096, G_init=None, mix=0.5, tol=1e-12, max_iter=50000, history=None):
    """Solve  G = 1/(-i w - Sigma),  Sigma(tau) = J^2 G(tau)^(q-1)  by damped fixed-point iteration.

    The update is G <- (1-x) G + x / (-i w - Sigma[G]) with x = `mix`; x is halved whenever the
    residual grows (Maldacena & Stanford).  For q = 4 the halving never triggers with x = 1/2; it is
    a safeguard for larger q, where the stable range x < 2 / (1 - k_c(1/2)) is narrower.
    `G_init` is an optional starting G(tau_j) on the same grid, e.g. the solution at a neighbouring
    temperature.  If `history` is a list, the residual of every iteration is appended to it.
    """
    grid = MatsubaraGrid(beta, M)
    G_tau = np.full(M, 0.5) if G_init is None else np.array(G_init, dtype=float)
    G_w = grid.to_freq(G_tau)
    x, res_prev = mix, np.inf
    for it in range(1, max_iter + 1):
        Sigma_w = grid.to_freq(J**2 * G_tau**(q - 1))
        G_new = 1j * (1.0 / (-1j * grid.w_lat - Sigma_w)).imag         # Dyson equation; G(i w_n) is purely imaginary
        res = np.linalg.norm(G_new - G_w) / np.linalg.norm(G_w)
        if history is not None:
            history.append(res)
        if res < tol:
            G_w = G_new
            break
        if res > res_prev:
            x *= 0.5
        res_prev = res
        G_w = (1 - x) * G_w + x * G_new
        G_tau = grid.to_time(G_w).real
    else:
        raise RuntimeError(f"SD iteration did not converge: residual {res:.2e} after {max_iter} steps")
    G_tau = grid.to_time(G_w).real
    Sigma_tau = J**2 * G_tau**(q - 1)
    return Solution(float(beta), float(J), int(q), grid, G_tau, G_w, Sigma_tau,
                    grid.to_freq(Sigma_tau), it, float(res))


# ----------------------------------------------------------------------------- thermodynamics
def thermodynamics(sol):
    """Free energy, energy and entropy per Majorana fermion from the on-shell G-Sigma action.

        log Z / N = (1/2) log 2 + (1/2) sum_n log(1 + Sigma(i w_n) / (i w_n))
                    - (beta/2) int_0^beta dtau [ Sigma(tau) G(tau) - (J^2/q) G(tau)^q ]
        E / N     = -(J^2/q) int_0^beta dtau G(tau)^q
        S / N     = log Z / N + beta E / N
    """
    g, J, q, beta = sol.grid, sol.J, sol.q, sol.beta
    logdet = 0.5 * np.sum(np.log1p((sol.Sigma_w / (1j * g.w_lat)).real))
    bilocal = -0.5 * beta * g.dtau * np.sum(sol.Sigma_tau * sol.G_tau - (J**2 / q) * sol.G_tau**q)
    logZ = 0.5 * np.log(2.0) + logdet + bilocal
    E = -(J**2 / q) * g.dtau * np.sum(sol.G_tau**q)
    return {"beta": beta, "T": 1.0 / beta, "logZ": logZ, "F": -logZ / beta, "E": E, "S": logZ + beta * E}


def sweep(betas, J=1.0, q=4, M=4096, **kw):
    """Solve at a list of inverse temperatures (warm-started in the given order).

    Returns (list of Solution, dict of arrays with keys beta, T, logZ, F, E, S)."""
    sols, G_init = [], None
    for beta in betas:
        sol = solve(beta, J=J, q=q, M=M, G_init=G_init, **kw)
        sols.append(sol)
        G_init = sol.G_tau
    rows = [thermodynamics(s) for s in sols]
    return sols, {k: np.array([r[k] for r in rows]) for k in rows[0]}


def richardson(beta, J=1.0, q=4, M=4096, **kw):
    """Thermodynamics extrapolated to dtau -> 0 from grids M and 2M (the error is O(dtau^2))."""
    a = thermodynamics(solve(beta, J=J, q=q, M=M, **kw))
    b = thermodynamics(solve(beta, J=J, q=q, M=2 * M, **kw))
    out = {k: (4.0 * b[k] - a[k]) / 3.0 for k in ("logZ", "F", "E", "S")}
    out.update(beta=float(beta), T=1.0 / beta, dtau_error={k: abs(b[k] - a[k]) for k in ("logZ", "E", "S")})
    return out


# ----------------------------------------------------------------------------- conformal (infrared) solution
def conformal_b(q=4, J=1.0):
    """Prefactor of G_c(tau) = b sgn(tau)/|tau|^(2/q):  J^2 b^q pi = (1/2 - 1/q) tan(pi/q)."""
    return ((0.5 - 1.0 / q) * np.tan(np.pi / q) / (np.pi * J**2)) ** (1.0 / q)


def conformal_G(tau, beta, J=1.0, q=4):
    """Finite-temperature conformal propagator  b [pi / (beta sin(pi tau / beta))]^(2/q),  0 < tau < beta."""
    return conformal_b(q, J) * (np.pi / (beta * np.sin(np.pi * np.asarray(tau) / beta))) ** (2.0 / q)


def zero_temperature_entropy(q=4):
    """S_0/N = (1/2) log 2 - int_0^(1/q) dx pi (1/2 - x) tan(pi x)   (Kitaev);  0.2324 for q = 4."""
    val, _ = integrate.quad(lambda x: np.pi * (0.5 - x) * np.tan(np.pi * x), 0.0, 1.0 / q)
    return 0.5 * np.log(2.0) - val


# ----------------------------------------------------------------------------- coloured (Gurau-Witten) system
def solve_colored(beta, J=1.0, n_colors=4, M=4096, G_init=None, mix=0.5, tol=1e-12, max_iter=50000,
                  majorana=True, history=None):
    """SD equations of the Gurau-Witten model with D+1 = n_colors colours:

        1 / G_c(i w_n) = -i w_n - Sigma_c(i w_n),     Sigma_c(tau) = J^2 prod_{c' != c} G_c'(tau).

    G_init has shape (n_colors, M); by default the colours start from different trial functions, so
    that convergence to the colour-symmetric (SYK) solution is a result and not an input.
    If `history` is a list, (residual, max_tau spread of G_c over the colours) is appended every iteration.

    majorana=True imposes G_c(tau) = G_c(beta - tau) on every iterate.  This is an exact property of
    Majorana fermions, and it is needed.  Without it the colour-symmetric solution is an unstable
    fixed point for beta J >~ 21: colour-asymmetric, tau-odd perturbations are multiplied by
    1 + x (|k_odd|/3 - 1) > 1 per step (k_odd = iteration_kernel(sol, -1)[0]), and the equations have
    a second solution in which pairs of colours carry opposite tau-odd parts of order one.  That
    solution is not a Majorana propagator.  With majorana=False this routine stalls there (tests.py).

    Returns (grid, G_tau[c, j], iterations, residual).
    """
    grid = MatsubaraGrid(beta, M)
    if G_init is None:
        x_ = grid.tau / grid.beta
        G_init = np.array([0.5 * np.exp(-(1.0 + 2.0 * c) * x_ * (1 - x_)) for c in range(n_colors)])
    G_tau = np.array(G_init, dtype=float)
    G_w = grid.to_freq(G_tau)
    x, res_prev = mix, np.inf
    for it in range(1, max_iter + 1):
        Sig_tau = np.array([J**2 * np.prod(np.delete(G_tau, c, axis=0), axis=0) for c in range(n_colors)])
        G_new = 1.0 / (-1j * grid.w_lat - grid.to_freq(Sig_tau))
        if majorana:
            G_new = 1j * G_new.imag
        res = np.linalg.norm(G_new - G_w) / np.linalg.norm(G_w)
        if history is not None:
            history.append((res, np.ptp(G_tau, axis=0).max()))
        if res < tol:
            G_w = G_new
            break
        if res > res_prev:
            x *= 0.5
        res_prev = res
        G_w = (1 - x) * G_w + x * G_new
        G_tau = grid.to_time(G_w).real
    else:
        raise RuntimeError(f"coloured SD iteration did not converge: residual {res:.2e}")
    return grid, grid.to_time(G_w).real, it, float(res)


# ----------------------------------------------------------------------------- stability of the iteration
def iteration_kernel(sol, parity=+1):
    """Eigenvalues (ascending) of the linearised SD map at a solution,

        dG(tau)  ->  FT^-1[ G(i w)^2  FT[ (q-1) J^2 G(tau)^(q-2) dG(tau) ] ],

    for perturbations with dG(beta - tau) = parity * dG(tau).  parity = +1 is the physical sector.
    The damped iteration with mixing x multiplies a mode of eigenvalue k by 1 - x (1 - k).
    In the Gurau-Witten equations, colour-asymmetric perturbations (sum_c dG_c = 0) see -k/(q-1) instead.
    Dense linear algebra on M/2 x M/2 matrices: use M <= 4096.
    """
    g, M, q = sol.grid, sol.grid.M, sol.q
    R = g.to_time(sol.G_w[None, :]**2 * g.to_freq(np.eye(M))).real      # convolution with G(iw)^2 (symmetric, <= 0)
    D = np.sqrt((q - 1) * sol.J**2) * sol.G_tau**((q - 2) / 2)
    A = D[:, None] * (0.5 * (R + R.T)) * D[None, :]                    # similar to the kernel, and symmetric
    h = M // 2                                                          # basis (e_j + parity e_{M-1-j}) / sqrt 2
    A_p = A[:h, :h] + parity * A[:h, ::-1][:, :h]
    return np.linalg.eigvalsh(0.5 * (A_p + A_p.T))


# ----------------------------------------------------------------------------- linearised SD equation (ladder kernel)
def kernel_eigenvalue(h, q=4):
    """Eigenvalue k_c(h) of the conformal ladder kernel (Maldacena-Stanford Eq. 3.73).
    Operators psi d^(2n+1) psi have dimensions h with k_c(h) = 1; h = 2 is the Schwarzian mode."""
    G = special.gamma
    pref = -(q - 1) * G(1.5 - 1.0 / q) * G(1.0 - 1.0 / q) / (G(0.5 + 1.0 / q) * G(1.0 / q))
    return pref * G(1.0 / q + h / 2) * G(0.5 + 1.0 / q - h / 2) / (G(1.5 - 1.0 / q - h / 2) * G(1.0 - 1.0 / q + h / 2))


def operator_dimensions(q=4, count=5):
    """First `count` solutions h > 1 of k_c(h) = 1 (bracketed by a sign scan)."""
    hs = np.linspace(1.02, 2.0 * count + 4.0, 20001)
    f = np.array([kernel_eigenvalue(h, q) - 1.0 for h in hs])
    roots = []
    for a, b, fa, fb in zip(hs[:-1], hs[1:], f[:-1], f[1:]):
        if np.isfinite(fa) and np.isfinite(fb) and fa * fb < 0 and abs(fa) < 50 and abs(fb) < 50:
            roots.append(optimize.brentq(lambda h: kernel_eigenvalue(h, q) - 1.0, a, b))
        if len(roots) == count:
            break
    return np.array(roots)


if __name__ == "__main__":
    for bJ in (1, 10, 100):
        s = solve(beta=bJ, M=2**14)
        th = thermodynamics(s)
        print(f"beta J = {bJ:5.0f}: {s.iterations:4d} iterations, residual {s.residual:.1e},  "
              f"E/N = {th['E']:+.6f} J,  S/N = {th['S']:.6f},  F/N = {th['F']:+.6f} J")
    print(f"conformal b = {conformal_b():.6f},  S_0 = {zero_temperature_entropy():.6f},  "
          f"dimensions h = {np.round(operator_dimensions(), 4)}")
