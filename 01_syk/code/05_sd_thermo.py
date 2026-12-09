"""05 - Large-N Schwinger-Dyson (SD) solution of SYK_4: G(tau), thermodynamics, and the low-T constants.

    Sigma(tau) = J^2 G(tau)^3,   G(i w_n)^{-1} = -i w_n - Sigma(i w_n)          (tmcore.sd.solve_sd)

Low-temperature expansion (Maldacena-Stanford 2016 eq. 5.180; Cotler et al. 2016 eqs. 18-20), per Majorana:
    log Z/N = -beta E0 + S0 + c/(2 beta) + B/beta^2 + ...
    E/N     = E0 + (c/2) T^2 + c2 T^3 + ...,         c2 = 2 B
    S/N     = S0 + c T + (3/2) c2 T^2 + ...
The lightest operator above the h = 2 (Schwarzian) mode has dimension h1 = 3.7735 (k_c(h1) = 1); a correction
~ T^(h1 - 1) in log Z/N gives the non-analytic terms T^h1 in E and T^(h1 - 1) in S.  We fit E and S with and
without such a term (and with a T^4 term instead), on SD data at beta J in [20, 1000] that are Richardson-
extrapolated to d tau -> 0 (the midpoint-rule error is ~ d tau^2), and compare with the semi-analytic value
    c = 4 pi^2 alpha_S / calJ,  calJ = sqrt(q) J / 2^{(q-1)/2} = J/sqrt(2),
    alpha_S = alpha_G |k_c'(2)| (q-1)(q-2) tan(pi/q) / (12 pi q^2)      (Kitaev-Suh 2017 eq. 81)
with alpha_G(4) = 0.1872 (MS 2016 App. G) and k_c(h) from MS eq. (3.74).

Every SD solution used here must converge (residual < 1e-11); otherwise the script stops.
Writes data/syk_sd_G.npz, data/syk_sd_thermo.json, figures syk_G_tau.pdf, syk_sd_c_fit.pdf.
Cost: 25-50 s (2 threads).
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, NullFormatter
from scipy.optimize import brentq
from scipy.special import digamma, gamma

from syklib import DATA, S0_LARGE_N as S0, check_threads, save_json, savefig
from tmcore import sd, style

Q = 4
CALJ = np.sqrt(Q) / 2 ** ((Q - 1) / 2)            # script-J of MS for J = 1:  1/sqrt(2)
B_CONF = ((0.5 - 1 / Q) * np.tan(np.pi / Q) / np.pi) ** (1 / Q)      # (4 pi)^(-1/4) for q = 4
ALPHA_G_MS = 0.1872                                # MS 2016, App. G (numerical)

G_BETAS = {1.0: 0.005, 10.0: 0.005, 100.0: 0.005, 1000.0: 0.01}    # beta J -> d tau for the G(tau) figure
SCAN_BETAS = np.r_[np.geomspace(0.05, 1.0, 12, endpoint=False), np.geomspace(1.0, 1000.0, 46)]
LOW_T_BETAS = np.array([20, 25, 30, 35, 40, 50, 60, 70, 80, 100, 120, 150, 200, 250, 300, 400, 500, 700, 1000.0])
RICHARDSON_DTAUS = (0.004, 0.002, 0.001)
S_FIT_MAX_BETA = 400                               # S loses accuracy at large beta (error ~ beta d tau^2)
QUOTED_BETAS = (100.0, 200.0)                      # E/N and S/N quoted on the slides (must be in LOW_T_BETAS)


# ------------------------------------------------------------------ semi-analytic alpha_S
def kc(h, q=Q):
    """Eigenvalue of the conformal ladder kernel on antisymmetric h-states, MS 2016 eq. (3.74)."""
    D = 1.0 / q
    pre = -(q - 1) * gamma(1.5 - D) * gamma(1 - D) / (gamma(0.5 + D) * gamma(D))
    return pre * gamma(D + h / 2) * gamma(0.5 + D - h / 2) / (gamma(1.5 - D - h / 2) * gamma(1 - D + h / 2))


def kc_prime_at_2(q=Q):
    """d k_c / dh at h = 2, from the logarithmic derivative (digamma functions) of eq. (3.74)."""
    D = 1.0 / q
    dlog = 0.5 * (digamma(D + 1) - digamma(D - 0.5) + digamma(0.5 - D) - digamma(2 - D))
    return kc(2.0, q) * dlog


def first_operator_dimension(q=Q) -> float:
    """h1, the smallest solution h > 2 of k_c(h) = 1: the lightest operator above the Schwarzian mode
    (3.7735 for q = 4).  The bracket (3.6, 4.0) excludes the pole of k_c at h = 3.5 and is valid for q = 4."""
    return brentq(lambda h: kc(h, q) - 1.0, 3.6, 4.0, xtol=1e-14)


H1 = first_operator_dimension()


def semi_analytic(q=Q, alpha_G=ALPHA_G_MS):
    kp = kc_prime_at_2(q)
    alpha_S = alpha_G * (-kp) * (q - 1) * (q - 2) * np.tan(np.pi / q) / (12 * np.pi * q * q)
    alpha_K = -q * kp * alpha_G
    calJ = np.sqrt(q) / 2 ** ((q - 1) / 2)
    c = 4 * np.pi**2 * alpha_S / calJ
    B = -2 * np.pi**2 * alpha_S * alpha_K / (calJ**2 * abs(kp))           # Cotler et al. footnote 13
    return dict(kc2=kc(2.0, q), kc_prime_2=kp, alpha_K=alpha_K, alpha_S=alpha_S, c=c, c2=2 * B)


# ------------------------------------------------------------------ SD solutions
def solve(beta: float, **kwargs) -> sd.SDResult:
    """tmcore.sd.solve_sd, refusing unconverged solutions."""
    result = sd.solve_sd(beta, **kwargs)
    if not result.converged:
        raise RuntimeError(f"SD equations not converged at beta J = {beta:g}: residual {result.err:.1e} after "
                           f"{result.n_iter} iterations")
    return result


def green_functions() -> dict:
    """G(tau) at beta J = 1, 10, 100, 1000 on a subset of the tau grid (dense near tau = 0 and uniform)."""
    out = {}
    for beta, dtau in G_BETAS.items():
        r = solve(beta, dtau=dtau)
        idx = np.unique(np.r_[np.geomspace(1, r.grid.M // 2, 300).astype(int) - 1,
                              np.linspace(0, r.grid.M - 1, 400).astype(int)])
        out[f"tau_{beta:g}"] = r.tau[idx]
        out[f"G_{beta:g}"] = r.G[0, idx]
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA / "syk_sd_G.npz", **out)
    return out


def scan(betas, dtau: float = 0.004) -> dict:
    """E/N and S/N along an increasing list of beta, each solution starting from the previous one."""
    rows, prev = [], None
    for beta in betas:
        r = solve(beta, dtau=dtau, init=prev)
        rows.append((beta, r.energy(), r.entropy()))
        prev = r
    a = np.array(rows, float)
    return dict(beta=a[:, 0], E=a[:, 1], S=a[:, 2])


def richardson_point(beta: float) -> dict:
    """E and S at d tau -> 0 from d tau = 0.004, 0.002, 0.001.
    E: error a d tau^2 (checked: successive differences shrink by 4.00); S: a d tau^2 + b d tau^3."""
    E, S = [], []
    prev = None
    for dtau in RICHARDSON_DTAUS:
        M = int(2 * round(beta / dtau / 2))
        r = solve(beta, M=M, init=prev)
        E.append(r.energy())
        S.append(r.entropy())
        prev = r
    h = np.array(RICHARDSON_DTAUS)
    E_inf = (4 * E[2] - E[1]) / 3
    A = np.c_[np.ones(3), h**2, h**3]
    S_inf = np.linalg.solve(A, np.array(S))[0]
    S_dtau2_only = (4 * S[2] - S[1]) / 3                 # d tau^2-only extrapolation: systematic error estimate
    return dict(beta=beta, E=E, S=S, E_inf=E_inf, S_inf=S_inf, S_err=abs(S_inf - S_dtau2_only),
                E_err=abs(E_inf - (4 * E[1] - E[0]) / 3) + 1e-12)


# ------------------------------------------------------------------ low-T fits
def fit_energy(T, E, extra=H1):
    """Least squares E = E0 + (c/2) T^2 + c2 T^3 + d T^extra  (extra=None: three parameters)."""
    cols = [np.ones_like(T), T**2 / 2, T**3] + ([T**extra] if extra else [])
    p, *_ = np.linalg.lstsq(np.array(cols).T, E, rcond=None)
    return p


def fit_entropy(T, S, extra=H1 - 1):
    """Least squares S - S0 = c T + (3/2) c2 T^2 + d T^extra  (extra=None: two parameters)."""
    cols = [T, 1.5 * T**2] + ([T**extra] if extra else [])
    p, *_ = np.linalg.lstsq(np.array(cols).T, S - S0, rcond=None)
    return p


def low_T_analysis() -> dict:
    """Richardson-extrapolated E, S at LOW_T_BETAS and fits over several windows and forms.
    Quoted values: E0, c, c2 from the E fit with beta J >= 30 and the T^h1 term; c from S likewise."""
    points = [richardson_point(beta) for beta in LOW_T_BETAS]
    E = np.array([p["E_inf"] for p in points])
    S = np.array([p["S_inf"] for p in points])
    T = 1 / LOW_T_BETAS
    e_forms = {"T3": None, f"T{H1:.2f}": H1, "T4": 4.0}
    s_forms = {"T2": None, f"T{H1 - 1:.2f}": H1 - 1}
    fits = {}
    for beta_min in (20, 30, 50):
        sel = LOW_T_BETAS >= beta_min
        for name, extra in e_forms.items():
            pE = fit_energy(T[sel], E[sel], extra)
            fits[f"E_bmin{beta_min}_{name}"] = dict(E0=pE[0], c=pE[1], c2=pE[2])
    for beta_min in (20, 30, 50):
        sel = (LOW_T_BETAS >= beta_min) & (LOW_T_BETAS <= S_FIT_MAX_BETA)
        for name, extra in s_forms.items():
            pS = fit_entropy(T[sel], S[sel], extra)
            fits[f"S_bmin{beta_min}_{name}"] = dict(c=pS[0], c2=pS[1])
    energy_fits = [v for k, v in fits.items() if k.startswith("E_")]
    c_E = np.array([v["c"] for v in energy_fits])
    c_S = np.array([v["c"] for k, v in fits.items() if k.startswith("S_")])
    E0_all = np.array([v["E0"] for v in energy_fits])
    c2_E = np.array([v["c2"] for v in energy_fits])
    best = fits[f"E_bmin30_T{H1:.2f}"]
    summary = dict(E0=best["E0"], E0_spread=np.ptp(E0_all), c=best["c"], c_spread_E=np.ptp(c_E),
                   c_from_S=fits[f"S_bmin30_T{H1 - 1:.2f}"]["c"], c_spread_S=np.ptp(c_S), c2=best["c2"],
                   c2_spread=np.ptp(c2_E),
                   alpha_S=best["c"] * CALJ / (4 * np.pi**2), alpha_S_err=np.ptp(c_E) * CALJ / (4 * np.pi**2))
    return dict(points=points, betas=LOW_T_BETAS, E_inf=E, S_inf=S, fits=fits, summary=summary)


# ------------------------------------------------------------------ figures
def fig_G(green: dict):
    style.use()
    fig, axs = plt.subplots(1, 2, figsize=style.FULL)
    ax = axs[0]
    colours = {1: style.COLORS["sky"], 10: style.COLORS["syk"], 100: style.COLORS["theory"]}
    for beta, colour in colours.items():
        u = green[f"tau_{beta:g}"] / beta
        order = np.argsort(u)
        ax.plot(u[order], green[f"G_{beta:g}"][order], color=colour, label=fr"$\beta J={beta}$")
        if beta >= 10:
            u_line = np.linspace(0.02, 0.98, 300)
            ax.plot(u_line, sd.conformal_G(u_line * beta, beta), color=colour, ls="--", lw=0.9)
    ax.axhline(0.5, color=style.COLORS["grey"], ls=":", lw=1.0)
    ax.text(0.5, 0.47, r"free: $G_0=\frac{1}{2}$", ha="center", va="top", fontsize=7, color=style.COLORS["grey"])
    ax.set_xlabel(r"$\tau/\beta$")
    ax.set_ylabel(r"$G(\tau)$")
    ax.set_ylim(0, 0.53)
    ax.set_xlim(0, 1)
    ax.legend(loc="lower center", ncol=1, fontsize=7, bbox_to_anchor=(0.5, 0.18))
    ax.text(0.03, 0.03, "dashed: conformal $G_c$", fontsize=7, transform=ax.transAxes)
    ax = axs[1]
    beta = 1000.0
    tau, G = green[f"tau_{beta:g}"], green[f"G_{beta:g}"]
    sel = tau < beta / 2
    ax.loglog(tau[sel], G[sel], color=style.COLORS["syk"], label=r"SD, $\beta J=1000$")
    tau_line = np.geomspace(0.05, 500, 200)
    ax.loglog(tau_line, B_CONF / np.sqrt(tau_line), color=style.COLORS["theory"], ls="--", lw=0.9,
              label=r"$b\,(J\tau)^{-1/2}$, $b=(4\pi)^{-1/4}$")
    ax.axhline(0.5, color=style.COLORS["grey"], ls=":", lw=1.0)
    ax.set_xlabel(r"$J\tau$")
    ax.set_ylabel(r"$G(\tau)$")
    ax.set_xlim(0.03, 500)
    ax.set_ylim(0.015, 0.8)
    ax.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.legend(loc="lower left", fontsize=7)
    savefig(fig, "syk_G_tau.pdf")
    plt.close(fig)


def fig_c_fit(low: dict, sa: dict):
    """c_eff(T) from S and from E against the semi-analytic low-T lines c + (3/2) c2 T and c + 2 c2 T."""
    style.use()
    fig, ax = plt.subplots(figsize=style.HALF)
    T = 1 / low["betas"]
    E0 = low["summary"]["E0"]
    c_from_S = (low["S_inf"] - S0) / T
    c_from_E = 2 * (low["E_inf"] - E0) / T**2
    ax.plot(T, c_from_S, "o", color=style.COLORS["syk"], ms=3.5, label=r"$\beta\,(S-S_0)$")
    ax.plot(T, c_from_E, "s", color=style.COLORS["kt"], ms=3.0, label=r"$2\beta^2\,(E-E_0)$")
    T_line = np.linspace(0, 0.05, 50)
    c, c2 = sa["c"], sa["c2"]
    ax.plot(T_line, c + 1.5 * c2 * T_line, color=style.COLORS["syk"], lw=0.9, ls="--")
    ax.plot(T_line, c + 2 * c2 * T_line, color=style.COLORS["kt"], lw=0.9, ls="--")
    ax.plot([0], [c], "*", color=style.COLORS["theory"], ms=8, label=fr"$c={c:.3f}$ (semi-analytic)")
    ax.set_xlabel(r"$T/J$")
    ax.set_ylabel(r"$c_{\mathrm{eff}}(T)$")
    ax.set_xlim(-0.001, 0.051)
    ax.set_ylim(0.34, 0.40)
    ax.legend(loc="lower left", fontsize=7)
    savefig(fig, "syk_sd_c_fit.pdf")
    plt.close(fig)


def main():
    check_threads()
    sa = semi_analytic()
    print("semi-analytic:", {k: round(float(v), 6) for k, v in sa.items()}, f" h1 = {H1:.6f}")
    green = green_functions()
    thermo = scan(SCAN_BETAS)
    print(f"scan: {thermo['beta'].size} temperatures, all converged; E(beta J = 0.05) = {thermo['E'][0]:.6e}"
          f" vs high-T limit -beta/64 = {-0.05 / 64:.6e}")
    low = low_T_analysis()
    s = low["summary"]
    for name, fit in low["fits"].items():
        print(f"  {name:20s} " + "  ".join(f"{k}={v:.6f}" for k, v in fit.items()))
    print(f"E0 = {s['E0']:.7f} (spread {s['E0_spread']:.1e});  c = {s['c']:.4f} (E-fit spread {s['c_spread_E']:.4f});"
          f"  c from S = {s['c_from_S']:.4f} (spread {s['c_spread_S']:.4f});  c2 = {s['c2']:.3f};"
          f"  alpha_S = {s['alpha_S']:.5f}")
    by_beta = {float(p["beta"]): p for p in low["points"]}
    save_json("syk_sd_thermo.json", dict(
        S0=S0, b=B_CONF, calJ=CALJ, h1=H1, semi_analytic=sa, alpha_G_MS=ALPHA_G_MS,
        high_T=dict(beta=thermo["beta"][0], E=thermo["E"][0], minus_beta_over_64=-thermo["beta"][0] / 64),
        scan=thermo, low_T=dict(betas=low["betas"], E_inf=low["E_inf"], S_inf=low["S_inf"], fits=low["fits"],
                                summary=s, points=low["points"]),
        S_at={f"{b:g}": by_beta[b]["S_inf"] for b in QUOTED_BETAS},
        E_at={f"{b:g}": by_beta[b]["E_inf"] for b in QUOTED_BETAS}))
    fig_G(green)
    fig_c_fit(low, sa)


if __name__ == "__main__":
    main()
