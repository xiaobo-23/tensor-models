r"""sdtheory -- analytic tools for Part 6, section A ("What the Schwinger--Dyson equations are").

Conventions (BRIEF section 3; Maldacena--Stanford = MS, arXiv:1604.07818v1, PDF equation numbers):
chi^2 = 1/2, G(0+) = 1/2, G(i w)^{-1} = -i w - Sigma(i w), w_n = (2n+1) pi / beta,
Sigma(tau) = J^2 G(tau)^{q-1}, E/N = -(J^2/q) int_0^beta G^q, calJ^2 = q J^2 / 2^{q-1}.
All thermodynamic quantities are per Majorana.

Contents
  conformal kernel  : k_c, k_c_principal, kc_edge, k_c_large_q, x_max, x_opt, rate_opt, roots_kc
  q = 2 (exact)     : q2_G_iw, q2_rho, q2_G_tau, q2_log_z, q2_energy, q2_kernel_eigs, Q2_E0
  high temperature  : high_T_energy, high_T_log_z           (cumulants of H, leading order in 1/N)
  large q           : calJ, large_q_v, large_q_g, large_q_G, large_q_log_z, large_q_energy
  conformal limit   : b_conf, G_conf, f0, ALPHA_G_MS, alpha_G_pade, conformal_correction
  0-d melonic toy   : U_C, G_C, toy_coeffs, toy_solution, toy_iterate, toy_series_iterate, toy_rung
  matched action    : free_correction, dyson_map, action_LW, action_gradient, kernel_blocks
"""
from __future__ import annotations

from math import comb

import numpy as np
from scipy.optimize import brentq
from scipy.special import gamma, loggamma, polygamma

from tmcore.sd import MatsubaraGrid

VERSION = "1.1"

# ----------------------------------------------------------------------------- conformal kernel


def _cq(q):
    q = float(q)
    return gamma(1.5 - 1 / q) * gamma(1 - 1 / q) / (gamma(0.5 + 1 / q) * gamma(1 / q))


def k_c(h, q):
    """Conformal ladder-kernel eigenvalue k_c(h) for SYK_q, MS (3.73); h may be complex.

    k_c(h) = k_c(1-h); k_c(2) = 1; k_c(0) = -(q-1); poles at h = 1 + 2/q + 2n.
    """
    q = float(q)
    h = np.asarray(h)
    val = -(q - 1) * _cq(q) * (gamma(1 / q + h / 2) * gamma(0.5 + 1 / q - h / 2)
                               / (gamma(1.5 - 1 / q - h / 2) * gamma(1 - 1 / q + h / 2)))
    if np.isrealobj(h):
        return np.real(val)
    return val


def k_c_principal(s, q):
    """k_c(1/2 + i s) (real, negative): -(q-1) C_q |G(1/4+1/q+is/2)|^2 / |G(5/4-1/q+is/2)|^2."""
    q = float(q)
    s = np.asarray(s, float)
    z1 = 0.25 + 1 / q + 0.5j * s
    z2 = 1.25 - 1 / q + 0.5j * s
    return -(q - 1) * _cq(q) * np.exp(2 * (loggamma(z1).real - loggamma(z2).real))


def kc_edge(q):
    """Lower edge of the translation-invariant conformal band, k_c(1/2) (q=np.inf allowed)."""
    if np.isinf(q):
        return -8.0
    return float(k_c_principal(0.0, q))


def k_c_large_q(h):
    """q -> infinity limit, MS (3.76): k_c(h) = 2 / (h (h-1))."""
    h = np.asarray(h)
    return 2.0 / (h * (h - 1.0))


def x_max(q):
    """Largest linear mixing x keeping |1 - x(1-k)| < 1 on the band [kc_edge(q), 0]."""
    return 2.0 / (1.0 - kc_edge(q))


def x_opt(q):
    """Mixing minimising max |1 - x(1-k)| on [kc_edge(q), 0]."""
    return 2.0 / (2.0 - kc_edge(q))


def rate_opt(q):
    """Asymptotic contraction factor per step at x_opt (conformal band)."""
    k = kc_edge(q)
    return -k / (2.0 - k)


def roots_kc(target, q, hmin=0.5, hmax=12.0, n=24001):
    """Real roots h in (hmin, hmax) of k_c(h, q) = target (poles excluded)."""
    hs = np.linspace(hmin + 1e-9, hmax, n)
    f = k_c(hs, q) - target
    roots = []
    for i in range(n - 1):
        a, b = f[i], f[i + 1]
        if not (np.isfinite(a) and np.isfinite(b)) or a * b > 0:
            continue
        if abs(a) > 1e3 or abs(b) > 1e3:       # sign change through a pole
            continue
        r = brentq(lambda h: k_c(h, q) - target, hs[i], hs[i + 1], xtol=1e-14)
        if abs(k_c(r, q) - target) < 1e-8:
            roots.append(r)
    return np.array(roots)


# ----------------------------------------------------------------------------- q = 2 exact


def q2_G_iw(wn, J=1.0):
    """Exact q=2 Matsubara propagator, MS (2.21): G = i sgn(w)(sqrt(w^2+4J^2)-|w|)/(2J^2)."""
    wn = np.asarray(wn, float)
    return 2j * np.sign(wn) / (np.sqrt(wn**2 + 4 * J**2) + np.abs(wn))


def q2_rho(eps, J=1.0):
    """Semicircle spectral density, int rho = 1, G(i w) = int rho(e)/(e - i w)."""
    eps = np.asarray(eps, float)
    return np.sqrt(np.clip(4 * J**2 - eps**2, 0, None)) / (2 * np.pi * J**2)


def _theta_quad(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * np.pi * (x + 1), 0.5 * np.pi * w


def q2_G_tau(tau, beta, J=1.0, nquad=400):
    """Exact q=2 G(tau), 0<tau<beta, MS (2.24): int dtheta/pi cos^2 cosh[(tau/beta-1/2)2J beta sin]/cosh(J beta sin)."""
    th, w = _theta_quad(nquad)
    a = (np.asarray(tau, float)[..., None] / beta - 0.5) * 2 * J * beta * np.sin(th)
    b = J * beta * np.sin(th)
    ratio = np.exp(np.abs(a) - b) * (1 + np.exp(-2 * np.abs(a))) / (1 + np.exp(-2 * b))
    return np.sum(w * np.cos(th) ** 2 * ratio, axis=-1) / np.pi


def q2_log_z(beta, J=1.0, nquad=400):
    """Exact q=2 log Z/N = int_0^pi dtheta/pi cos^2 log(2 cosh(beta J sin theta))."""
    th, w = _theta_quad(nquad)
    x = beta * J * np.sin(th)
    return float(np.sum(w * np.cos(th) ** 2 * (x + np.log1p(np.exp(-2 * x)))) / np.pi)


def q2_energy(beta, J=1.0, nquad=400):
    """Exact q=2 E/N = -int_0^pi dtheta/pi cos^2 J sin tanh(beta J sin)."""
    th, w = _theta_quad(nquad)
    return float(-np.sum(w * np.cos(th) ** 2 * J * np.sin(th) * np.tanh(beta * J * np.sin(th))) / np.pi)


Q2_E0 = -2.0 / (3.0 * np.pi)   # q=2 ground-state energy per Majorana in units of J


def q2_kernel_eigs(wn, J=1.0):
    """Translation-invariant kernel eigenvalues at q=2: k(w_n) = J^2 G(i w_n)^2 in (-1, 0)."""
    wn = np.asarray(wn, float)
    return -4 * J**2 / (np.sqrt(wn**2 + 4 * J**2) + np.abs(wn)) ** 2


# ----------------------------------------------------------------------------- high temperature


def high_T_log_z(beta, J=1.0, q=4):
    """log Z/N = log2/2 + beta^2 J^2/(2 q 2^q) - beta^4 J^4/(12 4^q) + O(beta^6) (large N).

    kappa_2/N = J^2/(q 2^q); kappa_4/N = -2 J^4/4^q (fourth moment 2 + eta, eta = 1 - 2q^2/N + ...).
    """
    return 0.5 * np.log(2) + beta**2 * J**2 / (2 * q * 2.0**q) - beta**4 * J**4 / (12 * 4.0**q)


def high_T_energy(beta, J=1.0, q=4):
    """E/N = -beta J^2/(q 2^q) + beta^3 J^4/(3 4^q) + O(beta^5)."""
    return -beta * J**2 / (q * 2.0**q) + beta**3 * J**4 / (3 * 4.0**q)


# ----------------------------------------------------------------------------- large q


def calJ(J, q):
    """MS (2.16): calJ^2 = q J^2 / 2^{q-1}."""
    return np.sqrt(q * J**2 / 2.0 ** (q - 1))


def large_q_v(beta_calJ):
    """Solve beta calJ = pi v / cos(pi v / 2) for v in [0, 1), MS (2.19)."""
    if beta_calJ <= 0:
        return 0.0
    return brentq(lambda v: np.pi * v / np.cos(np.pi * v / 2) - beta_calJ, 0.0, 1 - 1e-15, xtol=1e-15)


def large_q_g(tau, beta, Jc):
    """g(tau) of MS (2.18): e^g = [cos(pi v/2)/cos(pi v (1/2 - tau/beta))]^2, 0<=tau<=beta."""
    v = large_q_v(beta * Jc)
    return 2 * np.log(np.cos(np.pi * v / 2) / np.cos(np.pi * v * (0.5 - np.asarray(tau) / beta)))


def large_q_G(tau, beta, J, q):
    """Leading large-q propagator G = (1/2)(1 + g/q), MS (2.14)."""
    return 0.5 * (1 + large_q_g(tau, beta, calJ(J, q)) / q)


def large_q_log_z(beta, J, q):
    """MS (2.30): log Z/N = log2/2 + (pi v/q^2)[tan(pi v/2) - pi v/4]."""
    v = large_q_v(beta * calJ(J, q))
    return 0.5 * np.log(2) + np.pi * v / q**2 * (np.tan(np.pi * v / 2) - np.pi * v / 4)


def large_q_energy(beta, J, q):
    """E/N = -d log Z/d beta from (2.30) with v(beta) from (2.19)."""
    Jc = calJ(J, q)
    v = large_q_v(beta * Jc)
    t = np.tan(np.pi * v / 2)
    dphi = np.pi * (t - np.pi * v / 4) + np.pi * v * (np.pi / 2 * (1 + t**2) - np.pi / 4)
    dbj_dv = np.pi / np.cos(np.pi * v / 2) * (1 + np.pi * v / 2 * t)
    return -dphi / q**2 * Jc / dbj_dv


# ----------------------------------------------------------------------------- conformal limit


def b_conf(q, J=1.0):
    """MS (2.10): J^2 b^q pi = (1/2 - 1/q) tan(pi/q); the q -> 2 limit is b = 1/(pi J)."""
    if q == 2:
        return 1.0 / (np.pi * J)
    return ((0.5 - 1 / q) * np.tan(np.pi / q) / (np.pi * J**2)) ** (1 / q)


def G_conf(tau, beta, J=1.0, q=4):
    """Finite-temperature conformal propagator, MS (2.9), 0<tau<beta."""
    return b_conf(q, J) * (np.pi / (beta * np.sin(np.pi * np.asarray(tau) / beta))) ** (2 / q)


def f0(theta):
    """MS (3.121): f0 = 2 + (pi - |theta|)/tan(|theta|/2), theta = 2 pi tau / beta."""
    th = np.abs(np.asarray(theta, float))
    return 2 + (np.pi - th) / np.tan(th / 2)


# MS App. G, text below (G.236): alpha_G(q) from the numerical SD solution (alpha_G(2) = 0 exactly).
ALPHA_G_MS = {2: 0.0, 4: 0.1872, 6: 0.1737, 8: 0.1522, 10: 0.1336}


def alpha_G_pade(q):
    """MS (G.237): alpha_G ~ 2(q-2) / (16/pi + 6.18 (q-2) + (q-2)^2)."""
    return 2 * (q - 2) / (16 / np.pi + 6.18 * (q - 2) + (q - 2) ** 2)


def conformal_correction(tau, beta, J=1.0, q=4, alpha=None):
    """Leading non-conformal correction, MS (3.122): G = G_c [1 - alpha_G/(beta calJ) f0(2 pi tau/beta)]."""
    alpha = ALPHA_G_MS[q] if alpha is None else alpha
    return G_conf(tau, beta, J, q) * (1 - alpha / (beta * calJ(J, q)) * f0(2 * np.pi * np.asarray(tau) / beta))


# ----------------------------------------------------------------------------- 0-d melonic toy
# Z(u): melonic two-point function obeys G = 1 + u G^4  <=>  G = 1/(1 - Sigma), Sigma = u G^3
# (Bonzom-Gurau-Riello-Rivasseau 1105.3122, eqs (4.25)-(4.26) with D = 3; g_c from (5.43)).

U_C = 27.0 / 256.0
G_C = 4.0 / 3.0


def toy_coeffs(n):
    """Exact Fuss-Catalan numbers C_p^{(4)} = binom(4p, p)/(3p+1), p = 0..n-1 (python ints)."""
    return [comb(4 * p, p) // (3 * p + 1) for p in range(n)]


def toy_solution(u):
    """Branch of G = 1 + u G^4 continuously connected to G = 1 at u = 0 (0 <= u <= U_C)."""
    if u < 0 or u > U_C * (1 + 1e-14):
        raise ValueError("no real melonic solution outside 0 <= u <= 27/256")
    if u == 0:
        return 1.0
    u = min(u, U_C)
    return brentq(lambda G: u * G**4 - G + 1, 1.0, G_C, xtol=1e-15)


def toy_iterate(u, n, G0=1.0, form="dyson"):
    """Iterates G_0..G_n of the 0-d SD map.

    form="dyson": G <- 1/(1 - u G^3)   (structure of G <- (G0^{-1} - Sigma[G])^{-1}); slope 3(G-1)
    form="tree" : G <- 1 + u G^4       (generating function of 4-ary trees);       slope 4(G-1)/G
    Iteration stops (NaN-padded) if G leaves the physical range (overflow or sign change).
    """
    out = np.full(n + 1, np.nan)
    G = float(G0)
    out[0] = G
    for k in range(1, n + 1):
        if form == "dyson":
            den = 1 - u * G**3
            if den <= 0:
                break
            G = 1 / den
        elif form == "tree":
            G = 1 + u * G**4
        else:
            raise ValueError(form)
        if not np.isfinite(G) or G > 1e12:
            break
        out[k] = G
    return out


def toy_series_iterate(k, order, form="dyson"):
    """Exact integer Taylor coefficients (to u^{order}) of the k-th iterate from G_0 = 1."""
    def mul(a, b):
        c = [0] * (order + 1)
        for i, ai in enumerate(a):
            if ai:
                for j in range(order + 1 - i):
                    c[i + j] += ai * b[j]
        return c
    G = [1] + [0] * order
    for _ in range(k):
        G3 = mul(G, mul(G, G))
        if form == "tree":
            G4 = mul(G3, G)
            G = [1] + G4[:order]
        else:
            P = [0] + G3[:order]                  # P = u G^3
            S, Pm = [1] + [0] * order, [1] + [0] * order
            for _m in range(order):              # 1/(1-P) = sum_m P^m
                Pm = mul(Pm, P)
                S = [s + p for s, p in zip(S, Pm)]
            G = S
    return G


def toy_rung(u, form="dyson"):
    """Slope of the iterated map at the fixed point (0-d ladder rung): 3uG^4 = 3(G-1) or 4(G-1)/G."""
    G = toy_solution(u)
    return 3 * (G - 1) if form == "dyson" else 4 * (G - 1) / G


# ----------------------------------------------------------------------------- matched discrete action
# The functional below is the midpoint/FFT discretisation of MS (2.26) per Majorana, using the SAME
# free subtraction as tmcore/sdlib's Dyson map, so it is stationary EXACTLY at their discrete fixed point
# (single class, particle-hole symmetric G(tau) = G(beta - tau)).


def _grid(beta, M, grid):
    return grid if grid is not None else MatsubaraGrid(beta, M)


def free_correction(grid):
    """c_k = 1/2 - Re w2t(i/w_n)_k: free propagator minus its truncated Fourier series."""
    return 0.5 - grid.w2t(1j / grid.wn).real


def dyson_map(G, beta, J=1.0, q=4, grid=None):
    """Single-class discrete SD map of tmcore/sdlib: G -> 1/2 + Re w2t[(-i w - Sigma_w)^{-1} - i/w]."""
    G = np.asarray(G, float)
    grid = _grid(beta, G.shape[-1], grid)
    Sw = 1j * grid.t2w(J**2 * G ** (q - 1)).imag
    Gw = 1.0 / (-1j * grid.wn - Sw)
    return 0.5 + grid.w2t(Gw - 1j / grid.wn).real


def action_LW(G, beta, J=1.0, q=4, grid=None, Sigma=None, tail=True):
    r"""Matched discrete G-Sigma functional per Majorana (Sigma = J^2 G^{q-1} if Sigma is None):

    L = log2/2 + (1/2) sum_n log(1 + Sigma_n/(i w_n)) - (beta d/2) sum_k Sigma_k (G_k - c_k)
        + (beta d J^2/(2q)) sum_k G_k^q  [+ G-independent constants if tail=True].

    dL/dSigma = 0 and dL/dG = 0 reproduce dyson_map exactly; with Sigma = Sigma[G]:
    grad L = (beta d/2) D (F[G] - G), D = (q-1) J^2 G^{q-2}  (see action_gradient).
    With tail=True the value at the fixed point approaches log Z/N with O(d^2) error
    (the constants remove the O(d) high-frequency/edge pieces); the gradient is unaffected.
    """
    G = np.asarray(G, float)
    grid = _grid(beta, G.shape[-1], grid)
    S = J**2 * G ** (q - 1) if Sigma is None else np.asarray(Sigma, float)
    Sw = 1j * grid.t2w(S).imag
    ratio = np.real(1 + Sw / (1j * grid.wn))
    if np.any(ratio <= 0):
        return np.nan
    d = grid.d
    c = free_correction(grid)
    out = (0.5 * np.log(2) + 0.5 * np.sum(np.log(ratio)) - 0.5 * beta * d * np.sum(S * (G - c))
           + beta * d * J**2 / (2 * q) * np.sum(G**q))
    if tail:   # G-independent constants (no effect on the gradient), a0 = Sigma(0+) = J^2 2^{1-q}:
        a0, w = J**2 * 2.0 ** (1 - q), grid.wn
        out += a0 * beta**2 / (2 * np.pi**2) * polygamma(1, grid.M / 2 + 0.5)   # 1/w^2 tail beyond grid
        out -= 0.5 * a0 * np.sum(d / (w * np.sin(w * d / 2)) - 2 / w**2)      # midpoint aliasing of the jump
        out -= 0.5 * beta * d * a0 * np.sum(c)                                # edge part of the c_k term
    return float(out)


def action_gradient(G, beta, J=1.0, q=4, grid=None):
    """Exact gradient of action_LW(G) (Sigma = Sigma[G]): (beta d/2) D (dyson_map(G) - G)."""
    G = np.asarray(G, float)
    grid = _grid(beta, G.shape[-1], grid)
    D = (q - 1) * J**2 * G ** (q - 2)
    return 0.5 * beta * grid.d * D * (dyson_map(G, beta, J, q, grid) - G)


def kernel_blocks(G, beta, J=1.0, q=4, grid=None):
    """Dense pieces of the exact Jacobian of dyson_map: dF/dG = C diag(D).

    C_kl = (1/M) sum_n G_n^2 sin(w_n tau_k) sin(w_n tau_l)  (real symmetric, <= 0 since G_n^2 = -|G_n|^2;
    it annihilates reflection-odd vectors and equals (1/M) sum_n G_n^2 cos(w_n(tau_k - tau_l)) on even ones),
    D_l  = (q-1) J^2 G_l^{q-2}.  Hence dF/dG ~ D^{1/2} C D^{1/2} (Hermitian, spectrum <= 0 for even q),
    and the Hessian of action_LW at the fixed point is (beta d/2)(D C D - D) (negative definite).
    """
    G = np.asarray(G, float)
    grid = _grid(beta, G.shape[-1], grid)
    Sw = 1j * grid.t2w(J**2 * G ** (q - 1)).imag
    g2 = ((1.0 / (-1j * grid.wn - Sw)) ** 2).real
    S = np.sin(np.outer(grid.tau, grid.wn))
    C = (S * g2) @ S.T / grid.M
    D = (q - 1) * J**2 * G ** (q - 2)
    return C, D


# ----------------------------------------------------------------------------- real frequency (conformal)


def rho_conf(omega, beta, J=1.0, q=4):
    """Spectral function of the finite-T conformal propagator MS (2.9), convention rho = -Im G^R/pi:

    rho_c(w) = b/(pi Gamma(2D)) (2 pi/beta)^{2D-1} cosh(beta w/2) |Gamma(D + i beta w/(2 pi))|^2, D = 1/q,
    so that G_c(tau) = int dw rho_c(w) e^{-w tau}/(1 + e^{-beta w}); T -> 0: rho_c = b |w|^{2D-1}/Gamma(2D).
    (Our derivation: Fourier transform of (2.9) with int dx e^{phi x}|Gamma(D+ix)|^2 = 2 pi Gamma(2D)/(2cos(phi/2))^{2D}.)
    """
    D = 1.0 / q
    x = beta * np.asarray(omega, float) / (2 * np.pi)
    lg = 2 * loggamma(D + 1j * x).real + np.abs(np.pi * x) + np.log1p(np.exp(-2 * np.abs(np.pi * x))) - np.log(2)
    return b_conf(q, J) / (np.pi * gamma(2 * D)) * (2 * np.pi / beta) ** (2 * D - 1) * np.exp(lg)


def q2_GR(z, J=1.0):
    """Exact q=2 retarded propagator at complex z (Im z > 0): G^R = (z - sqrt(z-2J) sqrt(z+2J)) / (2 J^2)."""
    z = np.asarray(z, complex)
    return (z - np.sqrt(z - 2 * J) * np.sqrt(z + 2 * J)) / (2 * J**2)


def f0_generator(tau, beta, J=1.0, q=4, h=1e-6):
    """f0(theta) G_c = -(beta/D)(d_beta + d_tau/2) G_c, D = 1/q (finite differences; for checks).

    Hence the h = 2 correction delta G = -(alpha_G/beta calJ) f0 G_c = (alpha_G/(D calJ))(d_beta + d_tau/2) G_c,
    and in the spectral representation delta rho(0)/rho_c(0) = (q-2) alpha_G/(beta calJ).
    """
    D = 1.0 / q
    db = (G_conf(tau, beta + h, J, q) - G_conf(tau, beta - h, J, q)) / (2 * h)
    dt = (G_conf(tau + h, beta, J, q) - G_conf(tau - h, beta, J, q)) / (2 * h)
    return -(beta / D) * (db + 0.5 * dt)
