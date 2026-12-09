r"""Reproducible melonic Schwinger--Dyson solvers (MS sign/normalisation).

Imaginary-time grid, free subtraction, Anderson iteration and saddle-point
thermodynamics are adapted from ``common/tmcore/sd.py`` (B. Xiao's tutorial).
Extensions here: physical class weights, iteration diagnostics and alternative
solvers, the full colour Jacobian and its Hermitian representative.

``mult[a]`` counts occurrences of class a at a vertex; ``weights[a]`` is its
fraction of Majoranas.  With q=sum(mult), J_a^2=J^2 mult[a]/(q weights[a]).
All energies and entropies are per Majorana.  The stopping residual is the
RMS *unmixed map residual in Matsubara space*, not a tau-space maximum.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from scipy.optimize import NoConvergence, newton_krylov
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.special import expit, polygamma

from tmcore.sd import Anderson, MatsubaraGrid, conformal_G, zero_T_entropy

VERSION = "1.2"


def _parameters(mult, weights):
    raw = np.atleast_1d(mult)
    if not len(raw) or np.any(raw != np.asarray(raw, int)):
        raise ValueError("mult must contain positive integers")
    mult = tuple(int(m) for m in raw)
    q = sum(mult)
    if min(mult) < 1 or q < 2 or q % 2:
        raise ValueError("mult must have positive entries and even sum q >= 2")
    weights = np.asarray(mult, float) / q if weights is None else np.asarray(weights, float)
    if weights.shape != (len(mult),) or not np.all(np.isfinite(weights)) or np.any(weights <= 0):
        raise ValueError("weights must be one positive finite fraction per class")
    if not np.isclose(weights.sum(), 1.0, rtol=0, atol=1e-12):
        raise ValueError("weights must sum to one")
    return mult, weights.copy()


def melonic_product(G, mult):
    out = G[0] ** mult[0]
    for a in range(1, len(mult)):
        out = out * G[a] ** mult[a]
    return out


def melonic_sigma(G, J2, mult, weights=None):
    """Weighted polynomial self-energy, valid even when a component of G is zero."""
    mult, weights = _parameters(mult, weights)
    couplings = J2 * np.asarray(mult) / (sum(mult) * weights)
    out = np.empty_like(G)
    for a, ma in enumerate(mult):
        p = G[a] ** (ma - 1) if ma > 1 else np.ones_like(G[a])
        for b, mb in enumerate(mult):
            if b != a:
                p = p * G[b] ** mb
        out[a] = couplings[a] * p
    return out


def _sigma_derivative(G, J2, mult, weights):
    nc, M = G.shape
    out = np.zeros((nc, nc, M))
    couplings = J2 * np.asarray(mult) / (sum(mult) * weights)
    for a in range(nc):
        for b in range(nc):
            coefficient = mult[b] - int(a == b)
            if not coefficient:
                continue
            p = np.full(M, couplings[a] * coefficient)
            for c, mc in enumerate(mult):
                p *= G[c] ** (mc - int(c == a) - int(c == b))
            out[a, b] = p
    return out


def _dyson(G, grid, J, mult, weights):
    Sw = 1j * grid.t2w(melonic_sigma(G, J * J, mult, weights)).imag
    return 1.0 / (-1j * grid.wn[None, :] - Sw)


def _to_tau(Gw, grid):
    return 0.5 + grid.w2t(Gw - (1j / grid.wn)[None, :]).real


@dataclass
class Solution:
    beta: float
    J: float
    mult: tuple
    weights: np.ndarray
    grid: MatsubaraGrid
    G: np.ndarray
    Gw: np.ndarray
    converged: bool
    n_iter: int
    residual: float
    history: np.ndarray
    wall: float
    info: dict = field(default_factory=dict)

    @property
    def q(self):
        return sum(self.mult)

    @property
    def M(self):
        return self.grid.M

    @property
    def dtau(self):
        return self.grid.d

    @property
    def tau(self):
        return self.grid.tau

    @property
    def wn(self):
        return self.grid.wn

    @property
    def err(self):
        """tmcore compatibility alias."""
        return self.residual

    @property
    def couplings_squared(self):
        return self.J**2 * np.asarray(self.mult) / (self.q * self.weights)

    def sigma_tau(self):
        return melonic_sigma(self.G, self.J**2, self.mult, self.weights)

    def energy(self):
        return float(-self.J**2 / self.q * self.dtau * np.sum(melonic_product(self.G, self.mult)))

    def sigma_second_derivative_zero(self):
        """Endpoint Sigma''(0+) from the SD moments G'_a=m_a E/w_a, G''_a=Sigma_a(0+)."""
        a0 = self.couplings_squared * 0.5 ** (self.q - 1)
        gp = np.asarray(self.mult) * self.energy() / self.weights
        out = np.empty(len(self.mult))
        for a in range(len(self.mult)):
            powers = np.asarray(self.mult, float).copy()
            powers[a] -= 1
            out[a] = a0[a] * (4*(powers @ gp)**2 + 2*powers @ a0 - 4*powers @ gp**2)
        return out

    def log_z(self, cut=0.125, *, stable=False, improved=False):
        """Per-Majorana saddle action with each class's own 1/omega^2 tail.

        ``cut`` is a fraction of the Nyquist frequency, in (0,1].
        ``stable=True`` sums the omitted tail via trigamma instead of cancelling
        O(beta^2) quantities. The default retains tmcore's arithmetic order.
        ``improved=True`` exactly subtracts the self-energy jump before its FFT
        and adds the 1/omega^4 log tail using endpoint SD moments. It implies
        stable summation and reduces the low-T cutoff bias substantially.
        Its tail-corrected discretisation is not exactly stationary at the
        uncorrected discrete Dyson fixed point. Use a matched discrete
        functional for an off-shell stationarity experiment.
        """
        if not 0 < cut <= 1:
            raise ValueError("cut must lie in (0, 1]")
        S, wn, d = self.sigma_tau(), self.wn, self.dtau
        a0 = self.couplings_squared * 0.5 ** (self.q - 1)
        if improved:
            Sw = 1j*self.grid.t2w(S-a0[:, None]).imag + 2j*a0[:, None]/wn[None, :]
            a2 = self.sigma_second_derivative_zero()
        else:
            Sw = 1j * self.grid.t2w(S).imag - d**2 / 12 * 1j * wn[None, :] * a0[:, None]
        keep = np.abs(wn) < cut * np.pi / d
        if not keep.any():
            raise ValueError("cut keeps no Matsubara frequencies")
        out = (0.5 * np.log(2.0) + self.J**2 / (2 * self.q) * self.beta * d
               * np.sum(melonic_product(self.G, self.mult)))
        for a in range(len(self.mult)):
            ratio = np.real(1 + Sw[a, keep] / (1j * wn[keep]))
            if np.any(ratio <= 0):
                return float("nan")
            s = -np.log1p((Sw[a, keep]/(1j*wn[keep])).real) if improved else -np.log(ratio)
            if stable or improved:
                npos = np.count_nonzero(keep & (wn > 0))
                tail = -a0[a] * self.beta**2 / np.pi**2 * polygamma(1, npos + 0.5)
                if improved:
                    b4 = 2*a2[a] + 2*a0[a]**2
                    tail += b4*self.beta**4/(48*np.pi**4)*polygamma(3, npos+0.5)
                msum = np.sum(s) + tail
            else:
                lead = -2 * a0[a] / wn[keep] ** 2
                msum = np.sum(s - lead) - a0[a] * self.beta**2 / 2
            out += self.weights[a] * (-0.5 * msum - 0.5 * self.beta * d * np.sum(S[a] * self.G[a]))
        return float(out)

    def entropy(self, **kw):
        return self.log_z(**kw) + self.beta * self.energy()

    def free_energy(self, **kw):
        return -self.log_z(**kw) / self.beta

    def G_half(self):
        return 0.5 * (self.G[:, self.M // 2 - 1] + self.G[:, self.M // 2])

    def diagnostics(self):
        """Per-class unmixed residual, G(beta/2), coupling and endpoint self-energy."""
        delta = _dyson(self.G, self.grid, self.J, self.mult, self.weights) - self.Gw
        return {
            "residual_per_class": np.sqrt(np.mean(np.abs(delta)**2, axis=1)),
            "G_half": self.G_half(),
            "couplings_squared": self.couplings_squared,
            "sigma_zero_plus": self.couplings_squared * 0.5 ** (self.q - 1),
            "reflection_error": np.max(np.abs(self.G - self.G[:, ::-1]), axis=1),
            "physical_per_class": (np.all(self.Gw.imag*self.wn[None, :] > 0, axis=1)
                                   & np.all((self.G > 0) & (self.G <= 0.5+1e-8), axis=1)),
        }


def solve(beta, *, J=1.0, mult=(4,), weights=None, M=None, dtau=0.005,
          method="anderson", mix=0.5, tol=1e-11, maxiter=5000, init=None,
          depth=8, init_kind="free", record=True):
    """Solve with plain, fixed linear, MS-adaptive, Anderson or Newton--Krylov.

    A previous Solution is interpolated in tau/beta; arrays have shape
    (nclass,M), or (M,) for a single class. A single-class Solution can seed
    all classes. ``init_kind='conformal'`` clips the IR ansatz at G=1/2;
    it is a starting guess, not a UV-complete solution. For unequal weights
    prefer continuation because the IR exponents differ between classes.

    Newton uses scipy.newton_krylov on the real imaginary-Matsubara
    amplitudes, with its Armijo line search. Its history records outer
    residuals; ``info['n_map']`` also counts inner finite-difference calls.
    """
    start = perf_counter()
    mult, weights = _parameters(mult, weights)
    if not np.isfinite(beta) or beta <= 0 or not np.isfinite(J) or J < 0:
        raise ValueError("beta must be positive finite and J nonnegative finite")
    if dtau <= 0 or tol <= 0 or maxiter < 1 or not 0 < mix <= 1 or depth < 0:
        raise ValueError("need dtau,tol,maxiter>0, 0<mix<=1, depth>=0")
    if method not in ("plain", "linear", "adaptive", "anderson", "newton"):
        raise ValueError("unknown iteration method")
    if M is None:
        M = int(max(1024, 2 * int(np.ceil(beta / dtau / 2))))
    if int(M) != M or M < 4 or M % 2:
        raise ValueError("M must be an even integer >= 4")
    grid, nc = MatsubaraGrid(beta, int(M)), len(mult)
    if isinstance(init_kind, Solution):
        if init is not None:
            raise ValueError("give a Solution via init or init_kind, not both")
        init, init_kind = init_kind, "free"
    if init is not None and hasattr(init, "G") and hasattr(init, "tau"):
        if init.G.shape[0] not in (1, nc):
            raise ValueError("initial Solution has incompatible number of classes")
        G = np.array([np.interp(grid.tau / beta, init.tau / init.beta,
                               init.G[a if init.G.shape[0] == nc else 0]) for a in range(nc)])
    elif init is not None:
        G = np.asarray(init, float)
        if G.ndim == 1 and nc == 1:
            G = G[None, :]
        if G.shape != (nc, M) or not np.all(np.isfinite(G)):
            raise ValueError("initial array must be finite with shape (nclass,M)")
        G = G.copy()
    elif init_kind == "free" or J == 0:
        G = np.full((nc, M), 0.5)
    elif init_kind == "conformal":
        if sum(mult) == 2:
            g = 1 / (np.pi * J) * np.pi / (beta * np.sin(np.pi * grid.tau / beta))
        else:
            g = conformal_G(grid.tau, beta, J=J, q=sum(mult))
        G = np.broadcast_to(np.minimum(0.5, g), (nc, M)).copy()
    else:
        raise ValueError("init_kind must be 'free', 'conformal', or a Solution")
    history, mixes = [], []
    n_map = 0

    def dyson(G_):
        nonlocal n_map
        n_map += 1
        return _dyson(G_, grid, J, mult, weights)

    z = dyson(G).ravel()
    converged, err, it = False, np.inf, 0
    if method == "newton":
        def residual(y):
            zz = (1j * y).reshape(nc, M)
            return (dyson(_to_tau(zz, grid)).ravel().imag - y)

        def callback(y, f):
            history.append(float(np.linalg.norm(f) / np.sqrt(f.size)))

        try:
            y = newton_krylov(residual, z.imag, f_tol=tol, maxiter=maxiter,
                              tol_norm=lambda v: np.linalg.norm(v) / np.sqrt(v.size),
                              callback=callback, inner_maxiter=30, line_search="armijo")
        except NoConvergence as exc:
            y = np.asarray(exc.args[0])
        z = 1j * y
        err = float(np.linalg.norm(residual(y)) / np.sqrt(y.size))
        converged, it = err < tol, len(history)
        if not history:
            history.append(err)
    else:
        acc = Anderson(depth=depth, mix=mix)
        x, previous = (1.0 if method == "plain" else mix), np.inf
        best_z, best_err = z.copy(), np.inf
        for it in range(1, maxiter + 1):
            fz = dyson(_to_tau(z.reshape(nc, M), grid)).ravel()
            err = float(np.linalg.norm(fz - z) / np.sqrt(z.size))
            if record:
                history.append(err)
                mixes.append(x if method != "anderson" else acc.mix)
            if err < tol:
                converged, z = True, fz
                break
            if np.isfinite(err) and err < best_err:
                best_err, best_z = err, z.copy()
            if not np.isfinite(err):
                z = best_z
                break
            if method == "anderson":
                z = acc.step(z, fz, err)
            else:
                if method == "adaptive" and err > previous:
                    x = max(x / 2, 1e-5)
                z = z + x * (fz - z)
            previous = err
        if not converged:
            if method == "anderson" and acc.best_z is not None:
                z, err = acc.best_z, acc.best_err
            else:
                z, err = best_z, best_err
    Gw = z.reshape(nc, M)
    G = _to_tau(Gw, grid)
    return Solution(float(beta), float(J), mult, weights, grid, G, Gw, converged, it, err,
                    np.asarray(history) if record else np.empty(0), perf_counter() - start,
                    {"method": method, "n_map": n_map, "mix_history": np.asarray(mixes),
                     "residual_norm": "RMS Matsubara unmixed map residual"})


def scan(betas, **kw):
    """Increasing-beta continuation; return solutions in sorted beta order."""
    out, previous = [], kw.pop("init", None)
    for beta in np.sort(np.asarray(betas, float)):
        previous = solve(beta, init=previous, **kw)
        out.append(previous)
    return out


def sd_map(sol_or_G, *, beta=None, J=1.0, mult=(4,), weights=None, grid=None):
    """One plain tau-space map, returning (nclass,M); includes PH projection.

    Either pass a Solution, or an array plus ``beta``/``grid`` and the
    interaction parameters. ``jacobian`` differentiates exactly this map.
    """
    if isinstance(sol_or_G, Solution):
        sol = sol_or_G
        G, grid, J, mult, weights = sol.G, sol.grid, sol.J, sol.mult, sol.weights
    else:
        G = np.atleast_2d(np.asarray(sol_or_G, float))
        mult, weights = _parameters(mult, weights)
        if G.shape[0] != len(mult):
            raise ValueError("G must have one row per class")
        if grid is None:
            if beta is None:
                raise ValueError("array input requires beta or grid")
            grid = MatsubaraGrid(beta, G.shape[-1])
        if G.shape[-1] != grid.M:
            raise ValueError("G and grid lengths differ")
    return _to_tau(_dyson(G, grid, J, mult, weights), grid)


def _channel_derivative(sol, channel):
    if channel is None:
        return _sigma_derivative(sol.G, sol.J**2, sol.mult, sol.weights), sol.weights
    if channel not in ("symmetric", "traceless"):
        raise ValueError("channel must be None, 'symmetric', or 'traceless'")
    if len(sol.mult) == 1 and channel == "symmetric":
        return _sigma_derivative(sol.G, sol.J**2, sol.mult, sol.weights), sol.weights
    if not (all(m == 1 for m in sol.mult)
            and np.allclose(sol.weights, 1 / len(sol.mult), rtol=0, atol=1e-14)
            and np.allclose(sol.G, sol.G[0], rtol=1e-9, atol=1e-12)):
        raise ValueError("channel shortcuts require the equal-weight colour-symmetric solution")
    factor = sol.q - 1 if channel == "symmetric" else -1
    return (factor * sol.J**2 * sol.G[0] ** (sol.q - 2))[None, None, :], np.ones(1)


def jacobian(sol, *, channel=None):
    """dF/dG as a real LinearOperator on all nclass*M tau components.

    The map retains physical reflection-even G(tau)=G(beta-tau). The
    reflection-odd complement is annihilated; do not identify those zero
    eigenvalues with additional physical modes. At symmetric GW one may
    request an M-dimensional symmetric or traceless channel separately.
    """
    D, _ = _channel_derivative(sol, channel)
    nc, M = D.shape[0], sol.M
    Gw = _dyson(sol.G, sol.grid, sol.J, sol.mult, sol.weights)[:nc]

    def matvec(v):
        v = np.asarray(v).reshape(nc, M)
        ds = np.einsum("abm,bm->am", D, v, optimize=True)
        dsw = 1j * sol.grid.t2w(ds).imag
        return sol.grid.w2t(Gw**2 * dsw).real.ravel()

    return LinearOperator((nc * M, nc * M), matvec=matvec, dtype=float)


def _hermitian_jacobian(sol, channel=None):
    """Hermitian representative on the physical half-grid.

    K=-L^2 D, L=F^-1 |G_w| F. Because W D is symmetric, K is similar
    to H=-L sqrt(W) D invsqrt(W) L. Unlike a sqrt(D) construction,
    this works also for indefinite colour channels and unequal weights.
    """
    D, weights = _channel_derivative(sol, channel)
    nc, M = D.shape[0], sol.M
    half = M // 2
    B = D * np.sqrt(weights[:, None, None] / weights[None, :, None])
    absGw = np.abs(_dyson(sol.G, sol.grid, sol.J, sol.mult, sol.weights)[:nc])

    def L(v):
        return sol.grid.w2t(absGw * sol.grid.t2w(v)).real

    def matvec(v):
        u = np.asarray(v).reshape(nc, half)
        full = np.concatenate((u, u[:, ::-1]), axis=1) / np.sqrt(2)
        out = -L(np.einsum("abm,bm->am", B, L(full), optimize=True))
        return ((out[:, :half] + out[:, half:][:, ::-1]) / np.sqrt(2)).ravel()

    return LinearOperator((nc * half, nc * half), matvec=matvec, rmatvec=matvec, dtype=float)


def jacobian_spectrum(sol, k=None, which="both", *, channel=None, tol=1e-10):
    """Real eigenvalues on the physical reflection-even subspace.

    With k=None, return the full dense spectrum if dimension<=4096;
    otherwise use k=6. With k supplied, return k eigenvalues at each
    requested edge: which='both', 'SA'/'min', or 'LA'/'max'. For large
    grids 'SA' is much cheaper than resolving near-zero eigenvalues.
    Full-colour spectra can be positive; only the single/symmetric
    channel is negative semidefinite. Overlapping edges return the
    full spectrum, retaining eigenvalue multiplicities.
    """
    op = _hermitian_jacobian(sol, channel=channel)
    n = op.shape[0]
    if which not in ("both", "SA", "LA", "min", "max"):
        raise ValueError("which must be 'both', 'SA'/'min', or 'LA'/'max'")
    if (k is None and n <= 4096) or (k is not None and 2 * k >= n):
        if n > 4096:
            raise ValueError("dense spectrum dimension exceeds 4096")
        dense = op.matmat(np.eye(n))
        eigenvalues = np.linalg.eigvalsh((dense + dense.T) / 2)
        if k is None:
            return eigenvalues
        if which in ("SA", "min"):
            return eigenvalues[:k]
        if which in ("LA", "max"):
            return eigenvalues[-k:]
        return eigenvalues
    k = 6 if k is None else int(k)
    if k < 1 or k >= n:
        raise ValueError("k must lie between 1 and physical dimension-1")
    v0 = np.random.default_rng(2026).normal(size=n)
    edges = ("SA", "LA") if which == "both" else (("SA",) if which in ("SA", "min") else ("LA",))
    return np.sort(np.concatenate([eigsh(op, k=k, which=edge, v0=v0, tol=tol,
                                         return_eigenvectors=False) for edge in edges]))


class RealTimeGrid:
    """Uniform real-time/frequency FFT pair; adapted from Part 5 numlib.py."""

    def __init__(self, N, dt):
        if int(N) != N or N < 16 or N % 2 or dt <= 0:
            raise ValueError("N must be even >=16 and dt positive")
        self.N, self.dt = int(N), float(dt)
        self.t = (np.arange(self.N)-self.N//2)*self.dt
        self.dw = 2*np.pi/(self.N*self.dt)
        self.w = (np.arange(self.N)-self.N//2)*self.dw

    def t2w(self, f):
        return self.dt*self.N*np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(f)))

    def w2t(self, F):
        return np.fft.fftshift(np.fft.fft(np.fft.ifftshift(F)))/(self.N*self.dt)


@dataclass
class RealSolution:
    beta: float
    J: float
    q: int
    grid: RealTimeGrid
    GR: np.ndarray
    Gg: np.ndarray
    converged: bool
    n_iter: int
    residual: float
    history: np.ndarray
    wall: float

    @property
    def w(self):
        return self.grid.w

    @property
    def omega(self):
        return self.grid.w

    @property
    def err(self):
        return self.residual

    def rho(self):
        """Standard retarded convention: rho=-Im GR/pi, integral rho=1."""
        return -self.GR.imag/np.pi

    def euclidean(self, tau):
        tau = np.atleast_1d(tau)
        result = np.empty(tau.size)
        for start in range(0, tau.size, 32):
            t = tau[start:start+32, None]
            ker = np.exp(-np.logaddexp(self.w[None, :]*t, self.w[None, :]*(t-self.beta)))
            result[start:start+32] = self.grid.dw*ker @ self.rho()
        return result


def solve_real(beta, *, J=1.0, q=4, N=2**17, dt=0.05, tol=1e-10,
               mix=0.5, maxiter=3000, init=None, eta=0.0):
    r"""Direct real-frequency SD for one SYK_q class.

    Adapted with attribution from ``05_numerics/code/numlib.py`` and
    B. Xiao's ``tfdcool/sd_real.py``. Uses standard retarded GR=1/(w+i eta-SR),
    rho=-Im GR/pi, G^>(w)=-2 pi i rho f(-w). Thus GR(i wn)=-G_MS(i wn).
    Sigma^>(t)=-(-1)^(q/2) J² G^>(t)^(q-1); one-sided retarded FFT includes
    trapezoid and the first Euler--Maclaurin endpoint correction.
    """
    if beta <= 0 or J <= 0 or q < 2 or q % 2 or int(q) != q or eta < 0:
        raise ValueError("need beta,J>0, even integer q>=2 and eta>=0")
    if tol <= 0 or maxiter < 1 or not 0 < mix <= 1:
        raise ValueError("need tol,maxiter>0 and 0<mix<=1")
    start = perf_counter()
    grid = RealTimeGrid(N, dt)
    w, t, i0 = grid.w, grid.t, grid.N//2
    theta = (t > 0).astype(float) + 0.5*(t == 0)
    occupation = expit(beta*w)
    if init is None:
        z = np.full(grid.N, -0.5j*J, complex)
    else:
        if init.grid.N != grid.N or init.grid.dt != grid.dt:
            raise ValueError("real-frequency continuation requires the same N and dt")
        z = w + 1j*eta - 1/init.GR

    def greater(SR):
        GR = 1/(w+1j*eta-SR)
        return GR, grid.w2t(2j*GR.imag*occupation)

    def self_energy(Gg):
        f = 2j*(-(-1)**(q//2)*J**2*Gg**(q-1)).imag
        f0 = f[i0]
        f1 = (-3*f[i0]+4*f[i0+1]-f[i0+2])/(2*dt)
        return grid.t2w(theta*f) + dt**2/12*(1j*w*f0+f1)

    acc, history = Anderson(depth=8, mix=mix), []
    converged, err, it = False, np.inf, 0
    for it in range(1, maxiter+1):
        fz = self_energy(greater(z)[1])
        err = float(np.sqrt(np.mean(abs(fz-z)**2)))
        history.append(err)
        if err < tol:
            converged, z = True, fz
            break
        z = acc.step(z, fz, err)
    if not converged:
        z, err = acc.best_z, acc.best_err
    GR, Gg = greater(z)
    return RealSolution(float(beta), float(J), int(q), grid, GR, Gg, converged, it, err,
                        np.asarray(history), perf_counter()-start)


def pade(z, values, evaluate_at):
    """Multipoint Padé continued fraction (Vidberg--Serene recursion).

    This deliberately transparent double-precision implementation is NOT a
    regularised continuation method. Vary sample count/noise and check
    positivity, sum rule and Euclidean reconstruction before trusting it.
    No clipping or renormalisation is applied to hide failure.
    """
    z, row = np.asarray(z, complex), np.asarray(values, complex).copy()
    if z.ndim != 1 or row.shape != z.shape or z.size < 2 or len(np.unique(z)) != z.size:
        raise ValueError("need at least two distinct nodes and matching values")
    coefficients = [row[0]]
    for j in range(1, z.size):
        denominator = (z[j:]-z[j-1])*row[1:]
        if np.any(abs(denominator) < 1e-280):
            break
        row = (coefficients[-1]-row[1:])/denominator
        if not np.all(np.isfinite(row)):
            raise ValueError("ill-conditioned Pade recursion")
        coefficients.append(row[0])
        if np.all(abs(row) < 1e-30):
            break
    zz = np.asarray(evaluate_at, complex)
    denominator = np.ones_like(zz)
    for j in range(len(coefficients)-1, 0, -1):
        denominator = 1+(zz-z[j-1])*coefficients[j]/denominator
    return coefficients[0]/denominator
