"""Model-to-SD dictionaries, finite-rank checks, and flavoured infrared predictions.

Majoranas obey chi**2 = 1/2. All SD energies/entropies are per Majorana.
Tensor ranks are taken large at fixed positive ratios; a small-rank Hamiltonian
is used only to check normalization, not to justify melonic dominance.

The flavoured equations follow Gross--Rosenhaus, arXiv:1610.01569,
eqs. (2.17), (2.20), (2.22). Their J_GR**2 = J**2 * prod(mult)/q.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import prod

import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.special import softmax

GW_EDGES = ("01", "02", "03", "12", "13", "23")


def _ranks(values, length: int) -> tuple[int, ...]:
    if np.isscalar(values):
        values = (values,) * length
    values = tuple(values)
    if len(values) != length or any(
        not np.isfinite(v) or int(v) != v or v < 1 for v in values
    ):
        raise ValueError(f"expected {length} positive integer ranks")
    return tuple(int(v) for v in values)


def _classes(mult, weights=None):
    mult = tuple(mult)
    if not mult or any(int(m) != m or m < 1 for m in mult):
        raise ValueError("multiplicities must be positive integers")
    mult = tuple(int(m) for m in mult)
    q = sum(mult)
    if q < 2 or q % 2:
        raise ValueError("the total interaction order must be even and at least two")
    weights = np.asarray(mult, float) / q if weights is None else np.asarray(weights, float)
    if weights.shape != (len(mult),) or not np.all(np.isfinite(weights)):
        raise ValueError("one finite weight is required for every class")
    if np.any(weights <= 0) or not np.isclose(weights.sum(), 1, atol=1e-12, rtol=0):
        raise ValueError("weights must be positive and sum to one")
    return mult, tuple(float(w) for w in weights)


@dataclass(frozen=True)
class SDInput:
    """A coupling convention and class decomposition ready for ``sdlib.solve``."""

    kind: str
    mult: tuple[int, ...]
    weights: tuple[float, ...]
    J: float
    n_maj: int | None = None
    g: float | None = None
    ranks: tuple[int, ...] | None = None
    melon_loops: tuple[int, ...] | None = None

    @property
    def q(self):
        return sum(self.mult)

    @property
    def class_J2(self):
        return self.J**2 * np.asarray(self.mult) / (self.q * np.asarray(self.weights))

    def solve_kwargs(self):
        return dict(J=self.J, mult=self.mult, weights=self.weights)

    def total_energy(self, energy_per_majorana):
        if self.n_maj is None:
            raise ValueError("a finite Majorana count is needed for total energies")
        return self.n_maj * np.asarray(energy_per_majorana)

    def total_entropy(self, entropy_per_majorana):
        if self.n_maj is None:
            raise ValueError("a finite Majorana count is needed for total entropies")
        return self.n_maj * np.asarray(entropy_per_majorana)

    def energy_g_to_J(self, total_energy_over_g):
        """Convert a published E_total/g into E_total/(N_maj J)."""
        if self.g is None or self.n_maj is None:
            raise ValueError("a tensor coupling and Majorana count are required")
        return np.asarray(total_energy_over_g) * self.g / (self.n_maj * self.J)

    def beta_g_to_J(self, beta_times_g):
        """Convert beta*g into beta*J."""
        if self.g is None or self.g == 0:
            raise ValueError("a nonzero tensor coupling is required")
        return np.asarray(beta_times_g) * self.J / self.g


def flavoured_input(mult=(4,), weights=None, *, J=1.0, kind="flavoured SYK"):
    mult, weights = _classes(mult, weights)
    if not np.isfinite(J) or J <= 0:
        raise ValueError("J must be positive and finite")
    return SDInput(kind, mult, weights, float(J))


def syk_input(q=4, *, J=1.0):
    return flavoured_input((q,), J=J, kind=f"SYK_{q}")


def _tensor_coupling(factor, J, g):
    if g is None:
        if J is None or not np.isfinite(J) or J <= 0:
            raise ValueError("J must be positive and finite")
        return float(J), float(J / factor)
    if not np.isfinite(g) or g <= 0:
        raise ValueError("g must be positive and finite")
    return float(g * factor), float(g)


def kt_input(ranks=2, *, J=1.0, g=None):
    """KT: one field, V=N1*N2*N3, J**2=g**2*V."""
    ranks = _ranks(ranks, 3)
    volume = prod(ranks)
    J, g = _tensor_coupling(np.sqrt(volume), J, g)
    return SDInput("KT", (4,), (1.0,), J, volume, g, ranks, (volume,))


def gw_input(ranks=2, *, J=1.0, g=None):
    """GW: N_A=prod(incident ranks), J**2=4*g**2*P/sum(N_A)."""
    ranks = _ranks(ranks, 6)
    sizes = tuple(
        prod(n for edge, n in zip(GW_EDGES, ranks) if str(a) in edge)
        for a in range(4)
    )
    volume, n_maj = prod(ranks), sum(sizes)
    J, g = _tensor_coupling(np.sqrt(4 * volume / n_maj), J, g)
    return SDInput(
        "GW", (1, 1, 1, 1), tuple(n / n_maj for n in sizes), J,
        n_maj, g, ranks, tuple(volume // n for n in sizes),
    )


def kt_melon_count(ranks):
    """Enumerate the three freely summed indices a',b',c' of an external 000 melon."""
    ranks = _ranks(ranks, 3)
    internal_triples = [
        ((0, b, c), (a, 0, c), (a, b, 0))
        for a, b, c in product(*(range(n) for n in ranks))
    ]
    return len(internal_triples)


def gw_melon_counts(model):
    """Count allowed vertex completions for one fixed external field of each colour."""
    if model.info.get("kind") != "gw":
        raise ValueError("expected a tmcore GW Hamiltonian")
    colours = np.asarray(model.info["colour"])
    return tuple(
        sum(int(np.flatnonzero(colours == a)[0]) in idx for _, idx in model.terms)
        for a in range(4)
    )


def kt_center(ranks, *, g=1.0):
    """Tr H/dim of the raw, ordering-dependent KT Hamiltonian."""
    a, b, c = _ranks(ranks, 3)
    return g * a * b * c * (a - b + c) / 16


def kt_quartic_count(ranks):
    """Number of distinct quartics, each with coefficient magnitude g.

    There are two tetrahedra per box with all three indices varying, plus a
    rectangle whenever just two indices vary. Zero/one varying index is scalar.
    """
    ranks = _ranks(ranks, 3)
    return prod(ranks) * (prod(ranks) - sum(ranks) + 2) // 4


def kt_second_moment(ranks, *, g=1.0, centered=True):
    """Exact Tr (H-Tr H/dim)**2/dim; add the scalar square for the raw moment."""
    out = g**2 * kt_quartic_count(ranks) / 16
    return out if centered else out + kt_center(ranks, g=g)**2


def kt_moment_ratio(ranks):
    """Exact centered moment divided by N_maj*J**2/64."""
    ranks = _ranks(ranks, 3)
    return 1 - (sum(ranks) - 2) / prod(ranks)


def gw_second_moment(ranks, *, g=1.0):
    """Exact Tr H**2/dim: distinct colour monomials are trace-orthogonal."""
    return g**2 * prod(_ranks(ranks, 6)) / 16


def high_temperature_energy(beta, *, J=1.0, q=4):
    return -np.asarray(beta) * J**2 / (q * 2**q)


def ir_factor(delta):
    """(1/2-delta)*tan(pi*delta), continuously evaluated at delta=1/2."""
    t = 0.5 - np.asarray(delta, float)
    return np.cos(np.pi * t) / (np.pi * np.sinc(t))


def _ir_log_derivative(delta):
    x = np.minimum(delta, 1 - delta)
    t = 0.5 - x
    safe = np.minimum(x, 0.499)
    direct = -np.tan(np.pi * safe) + np.pi * (0.5 - safe) / np.cos(np.pi * safe)**2
    # The series avoids cancellation of two singular terms at Delta=1/2.
    derivative = np.where(t < 1e-3, 2 * np.pi * t / 3 + 4 * np.pi**3 * t**3 / 45, direct)
    return np.sign(0.5 - delta) * derivative / ir_factor(delta)


def ir_dimensions(mult, weights):
    """Solve sum m_a*Delta_a=1 and (w_a/m_a)*ir_factor(Delta_a)=constant.

    An interacting power-law solution need not exist (GR footnote 4).
    Delta>1/2 is permitted for a class entering once; Delta must remain <1.
    An unresolved numerical fit raises ValueError; that alone is not a proof
    that no conformal solution exists.
    """
    mult, weights = _classes(mult, weights)
    m, w = np.asarray(mult, float), np.asarray(weights)
    if len(m) == 1:
        return np.asarray([1 / m[0]])

    def dimensions(y):
        return softmax(np.r_[y, 0]) / m

    def residual(y):
        d = dimensions(y)
        logs = np.log(w * ir_factor(d) / m)
        return logs[:-1] - logs[-1]

    def jacobian(y):
        d = dimensions(y)
        p = m * d
        jd = d[:, None] * (np.eye(len(d))[:, :-1] - p[None, :-1])
        jl = _ir_log_derivative(d)[:, None] * jd
        return jl[:-1] - jl[-1]

    # Enforce sum(m*Delta)=1 exactly. Analytic derivatives resolve small
    # dimensions near the interacting branch's boundary.
    guesses = [m / m.sum(), (m * m / w) / np.sum(m * m / w)]
    best = None
    for guess in guesses:
        fit = least_squares(
            residual, np.clip(np.log(guess[:-1] / guess[-1]), -23, 23),
            jac=jacobian, bounds=(-24, 24), x_scale="jac",
            xtol=1e-13, ftol=1e-13, gtol=1e-15, max_nfev=2000,
        )
        if best is None or np.linalg.norm(fit.fun) < np.linalg.norm(best.fun):
            best = fit
    delta = dimensions(best.x)
    if np.max(np.abs(best.fun)) > 1e-8 or np.min(delta) < 1e-8 or np.max(delta) > 1 - 1e-8:
        raise ValueError("could not resolve an interior interacting IR power-law solution for these weights")
    return delta


def gw_one_vs_three_dimensions(ratio):
    """Ranks L*(1,1,1,r,r,r): the interacting solution exists iff 0<r<sqrt(3).

    This is GR's (m1,m2)=(1,3) case with w1=1/(1+3*r**2).
    At r=sqrt(3), w1=1/10 and Delta0->1, Delta_other->0.
    """
    if not np.isfinite(ratio) or not 0 < ratio < np.sqrt(3):
        raise ValueError("this interacting branch requires 0 < rank ratio < sqrt(3)")

    def equation(d0):
        return ir_factor(d0) / ir_factor((1 - d0) / 3) - ratio**2

    d0 = brentq(equation, 1e-10, 1 - 1e-7, xtol=1e-13)
    return np.r_[d0, np.full(3, (1 - d0) / 3)]


def chord_log_slopes(tau, G, beta, *, window=(0.12, 0.35)):
    """Fit G_a ~ [beta/pi*sin(pi*tau/beta)]**(-2*Delta_a) on a stated window."""
    tau, G = np.asarray(tau), np.atleast_2d(G)
    u = tau / beta
    keep = (u >= window[0]) & (u <= window[1])
    if keep.sum() < 3 or np.any(G[:, keep] <= 0):
        raise ValueError("need at least three positive Green-function samples in the window")
    x = np.log(beta / np.pi * np.sin(np.pi * u[keep]))
    return np.array([-0.5 * np.polyfit(x, np.log(row[keep]), 1)[0] for row in G])


def weighted_energy(G, beta, *, J=1.0, mult=(4,)):
    """The common interaction term; weights enter through the solved G_a."""
    G = np.asarray(G)
    return float(-J**2 / sum(mult) * beta * np.mean(np.prod(G**np.asarray(mult)[:, None], axis=0)))
