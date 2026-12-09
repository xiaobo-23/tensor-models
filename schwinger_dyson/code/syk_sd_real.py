"""
syk_sd_real.py -- the same Schwinger-Dyson equations on the real-frequency axis: spectral function.

With rho(w) the single-fermion spectral function (even in w, integral 1) and nF the Fermi function,

    G>(t)       = <chi(t) chi(0)>      = int dw rho(w) [1 - nF(w)] e^{-i w t}
    Sigma>(t)   = J^2 [G>(t)]^(q-1)                      (the melon, continued from tau to i t)
    Sigma^R(w)  = -i int_0^infty dt e^{i w t} [Sigma>(t) + Sigma>(-t)]
    G^R(w)      = 1 / (w + i0 - Sigma^R(w)),             rho(w) = -(1/pi) Im G^R(w)

(G^R and Sigma^R are the usual condensed-matter retarded functions.)  The loop is iterated to a
fixed point with FFTs; no analytic continuation of numerical data is involved.
"""
from dataclasses import dataclass
import numpy as np
from scipy import special
from syk_sd import conformal_b

__all__ = ["RealSolution", "solve_real", "rho_conformal", "G_tau_from_rho"]

_trapezoid = getattr(np, "trapezoid", None) or np.trapz      # NumPy 2 / NumPy 1


@dataclass
class RealSolution:
    beta: float
    J: float
    q: int
    w: np.ndarray           # frequency grid
    rho: np.ndarray         # spectral function
    Sigma_R: np.ndarray     # retarded self-energy
    G_R: np.ndarray         # retarded Green's function
    t: np.ndarray           # time grid
    G_greater: np.ndarray   # <chi(t) chi(0)>
    iterations: int
    residual: float


def solve_real(beta, J=1.0, q=4, w_max=16.0, M=None, eta=0.0, mix=0.5, tol=1e-10, max_iter=5000, rho_init=None):
    """Real-frequency SD equations at inverse temperature beta.

    w_max : half-width of the frequency window (must exceed the support of Sigma, about 3x the band)
    M     : number of grid points (power of 2); default resolves both the temperature and J
    eta   : optional broadening of the retarded functions.  At finite temperature Sigma>(t) decays
            exponentially and Im Sigma^R < 0 everywhere, so the default eta = 0 is safe (and exact)
    """
    if M is None:
        dw_target = min(1.0 / (16.0 * beta), J / 256.0)
        M = 2 ** int(np.ceil(np.log2(2 * w_max / dw_target)))
    dw = 2.0 * w_max / M
    w = (np.arange(M) - M // 2) * dw
    dt = 2.0 * np.pi / (M * dw)
    t = (np.arange(M) - M // 2) * dt
    occ = special.expit(beta * w)                                    # 1 - nF(w)
    theta = (t > 0) + 0.5 * (t == 0)                                 # Heaviside step, trapezoid weight at t = 0
    damp = np.exp(-eta * np.abs(t))
    rho = np.exp(-0.5 * (w / J) ** 2) / (np.sqrt(2 * np.pi) * J) if rho_init is None else np.array(rho_init, float)

    def step(rho):
        g = dw * np.fft.fftshift(np.fft.fft(np.fft.ifftshift(rho * occ)))            # G>(t)
        s = J**2 * g ** (q - 1)                                                      # Sigma>(t)
        f = 2.0 * s.real                                                             # Sigma>(t) + Sigma>(-t)
        Sigma_R = -1j * dt * M * np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(theta * damp * f)))
        Sigma_R += (dt**2 / 12.0) * f[M // 2] * (w + 1j * eta)       # Euler-Maclaurin term for the step at t = 0
        G_R = 1.0 / (w + 1j * eta - Sigma_R)
        return -G_R.imag / np.pi, G_R, Sigma_R, g

    for it in range(1, max_iter + 1):
        rho_new, G_R, Sigma_R, g = step(rho)
        res = np.max(np.abs(rho_new - rho)) * J
        rho = (1 - mix) * rho + mix * rho_new
        if res < tol:
            break
    else:
        raise RuntimeError(f"real-frequency SD iteration did not converge: residual {res:.2e}")
    rho, G_R, Sigma_R, g = step(rho)
    return RealSolution(float(beta), float(J), int(q), w, rho, Sigma_R, G_R, t, g, it, float(res))


def rho_conformal(w, beta, J=1.0, q=4):
    """Spectral function of the conformal propagator b [pi/(beta sin(pi tau/beta))]^(2/q):

        rho_c(w) = b (2 pi/beta)^(2D-1) cosh(beta w/2) |Gamma(D + i beta w / 2 pi)|^2 / (pi Gamma(2D)),  D = 1/q.

    At T = 0 it reduces to b |w|^(2D-1) / Gamma(2D); for q = 4 that is 0.2996 / sqrt(J |w|)."""
    D = 1.0 / q
    x = beta * np.asarray(w, dtype=float)
    log_cosh = np.abs(x) / 2 + np.log1p(np.exp(-np.abs(x))) - np.log(2.0)
    log_gamma2 = 2.0 * special.loggamma(D + 1j * x / (2 * np.pi)).real
    return conformal_b(q, J) * (2 * np.pi / beta) ** (2 * D - 1) * np.exp(log_cosh + log_gamma2) / (np.pi * special.gamma(2 * D))


def G_tau_from_rho(w, rho, beta, tau):
    """Imaginary-time G(tau) = int dw rho(w) e^{-w tau} / (1 + e^{-beta w}),  0 <= tau <= beta."""
    tau = np.atleast_1d(tau)
    kernel = np.exp(-np.outer(tau, w) - np.logaddexp(0.0, -beta * w)[None, :])
    return _trapezoid(kernel * rho[None, :], w, axis=1)


if __name__ == "__main__":
    from syk_sd import solve
    for bJ in (5, 20, 50):
        r = solve_real(beta=bJ)
        m = solve(beta=bJ, M=2**14)
        tau = m.grid.tau[:: len(m.grid.tau) // 64]
        dev = np.max(np.abs(G_tau_from_rho(r.w, r.rho, bJ, tau) - m.G_tau[:: len(m.grid.tau) // 64]))
        print(f"beta J = {bJ:3d}: {r.iterations:4d} iterations, grid {len(r.w)}, sum rule {_trapezoid(r.rho, r.w):.6f}, "
              f"rho(0) sqrt(J T) = {r.rho[len(r.w)//2] / np.sqrt(bJ):.4f} (conformal {rho_conformal(0.0, bJ) / np.sqrt(bJ):.4f}), "
              f"max |G(tau) - Matsubara| = {dev:.1e}")
