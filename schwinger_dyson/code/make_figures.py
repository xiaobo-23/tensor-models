"""
make_figures.py -- every figure of the slides, from the solvers in this folder.

    python make_figures.py            # writes ../figures/*.pdf and *.png   (about one minute)

The finite-N panel reads ../data/finite_n.npz, which is produced by run_finite_n.py.
"""
import glob
import logging
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib import font_manager

import syk_sd as sd
import syk_sd_real as sdr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "figures")
DATA = os.path.join(HERE, "..", "data", "finite_n.npz")

# ----------------------------------------------------------------------------- style
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"        # categorical slots 1-3
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]         # one hue, light -> dark (ordered quantities)

for f in glob.glob("/usr/share/texmf/fonts/opentype/public/lm/lmsans10-*.otf"):
    font_manager.fontManager.addfont(f)
_family = "Latin Modern Sans" if any(f.name == "Latin Modern Sans" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
logging.getLogger("matplotlib.mathtext").setLevel(logging.ERROR)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
logging.getLogger("fontTools").setLevel(logging.ERROR)
plt.rcParams.update({
    "font.family": _family, "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "mathtext.fontset": "custom", "mathtext.rm": _family, "mathtext.it": f"{_family}:italic",
    "mathtext.bf": f"{_family}:bold", "mathtext.fallback": "cm", "axes.unicode_minus": True,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.3, "lines.solid_capstyle": "round",
    "legend.frameon": False, "pdf.fonttype": 3, "savefig.dpi": 300, "figure.dpi": 150,
})
REF = dict(color=INK2, lw=0.9, ls=(0, (4, 2)))               # analytic reference curves
WIDE = (5.6, 1.95)                                           # two panels, full width of a 16:9 Beamer slide
PANELS = dict(wspace=0.31, left=0.095, right=0.975, bottom=0.2, top=0.95)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"))
    plt.close(fig)
    print("wrote", name)


def label(ax, x, y, text, **kw):
    kw.setdefault("fontsize", 7.5)
    kw.setdefault("color", INK)
    ax.text(x, y, text, **kw)


def grid_size(beta, dtau=0.004, m_min=2**12):
    return max(m_min, int(2 ** np.ceil(np.log2(beta / dtau))))


# ----------------------------------------------------------------------------- G(tau)
def fig_gtau():
    fig, (a, b) = plt.subplots(1, 2, figsize=WIDE, gridspec_kw=PANELS)
    betas = [1, 5, 20, 100]
    for beta, col in zip(betas, RAMP):
        s = sd.solve(beta, M=grid_size(beta))
        x = np.concatenate([[0.0], s.grid.tau / beta, [1.0]])
        a.plot(x, np.concatenate([[0.5], s.G_tau, [0.5]]), color=col)
    x = np.linspace(0.02, 0.98, 400)
    a.plot(x, sd.conformal_G(x * 100.0, 100.0), **REF)
    a.set(xlim=(0, 1), ylim=(0, 0.52), xlabel=r"$\tau/\beta$", ylabel=r"$G(\tau)$")
    a.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    for beta, y, va in zip(betas, [0.47, 0.35, 0.222, 0.075], ["top", "top", "bottom", "top"]):
        label(a, 0.5, y, rf"$\beta J = {beta}$", ha="center", va=va)
    label(a, 0.5, 0.15, "dashed: conformal solution", ha="center", va="center", color=INK2)

    for beta, col in zip([100, 1000], [RAMP[1], RAMP[3]]):
        s = sd.solve(beta, M=grid_size(beta, dtau=0.01))
        keep = s.grid.tau <= beta / 2
        b.loglog(s.grid.tau[keep], s.G_tau[keep], color=col)
    t = np.logspace(-0.3, 2.9, 50)
    b.loglog(t, sd.conformal_b() / np.sqrt(t), **REF)
    b.set(xlim=(0.02, 600), ylim=(0.018, 0.9), xlabel=r"$J\tau$   (shown for $\tau \leq \beta/2$)", ylabel=r"$G(\tau)$")
    b.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5])
    b.set_yticklabels(["0.02", "0.05", "0.1", "0.2", "0.5"])
    b.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    label(b, 0.026, 0.66, r"$G(0^+) = \frac{1}{2}$", va="center")
    label(b, 62, 0.102, r"$\beta J = 100$", ha="left", va="center")
    label(b, 150, 0.029, r"$\beta J = 1000$", ha="right", va="center")
    label(b, 2.4, 0.60, r"$b\,(J\tau)^{-1/2}$,  $b = (4\pi)^{-1/4}$", color=INK2, va="center")
    save(fig, "fig_gtau")


def fig_gtau_small():
    """Compact version for the one-slide summary (included at 1:1, 47 mm wide)."""
    fig, a = plt.subplots(figsize=(1.85, 0.92))
    fig.subplots_adjust(left=0.2, right=0.97, bottom=0.31, top=0.95)
    a.tick_params(labelsize=6.5, pad=1.5)
    betas = [1, 10, 100]
    for beta, col in zip(betas, [RAMP[0], RAMP[2], RAMP[3]]):
        s = sd.solve(beta, M=grid_size(beta))
        a.plot(np.concatenate([[0.0], s.grid.tau / beta, [1.0]]), np.concatenate([[0.5], s.G_tau, [0.5]]), color=col, lw=1.1)
    x = np.linspace(0.03, 0.97, 300)
    a.plot(x, sd.conformal_G(x * 100.0, 100.0), color=INK2, lw=0.8, ls=(0, (4, 2)))
    a.set_xlabel(r"$\tau/\beta$", fontsize=7, labelpad=0.5)
    a.set_ylabel(r"$G(\tau)$", fontsize=7, labelpad=2)
    a.set(xlim=(0, 1), ylim=(0, 0.53))
    a.set_yticks([0, 0.25, 0.5])
    a.set_xticks([0, 0.5, 1])
    for beta, y, va in zip(betas, [0.465, 0.292, 0.108], ["top", "bottom", "bottom"]):
        label(a, 0.5, y, rf"$\beta J = {beta}$", ha="center", va=va, fontsize=6)
    save(fig, "fig_gtau_small")


# ----------------------------------------------------------------------------- thermodynamics
def fig_thermo():
    T = np.concatenate([np.linspace(0.004, 0.05, 12), np.linspace(0.06, 1.0, 48)])
    rows = [sd.thermodynamics(sd.solve(1 / t, M=grid_size(1 / t))) for t in T]
    S, E = np.array([r["S"] for r in rows]), np.array([r["E"] for r in rows])
    S0, E0, gamma = sd.zero_temperature_entropy(4), -0.040630, 0.3960
    fig, (a, b) = plt.subplots(1, 2, figsize=WIDE, gridspec_kw=PANELS)
    a.axhline(0.5 * np.log(2), color=INK2, lw=0.6)
    a.plot(T, S, color=BLUE)
    t = np.linspace(0, 0.17, 10)
    a.plot(t, S0 + gamma * t, **REF)
    a.plot([0], [S0], "o", ms=4.5, color=BLUE, mec="white", mew=1.0, clip_on=False, zorder=5)
    a.set(xlim=(0, 1), ylim=(0.2, 0.36), xlabel=r"$T/J$", ylabel=r"$S/N$")
    a.set_yticks([0.20, 0.25, 0.30, 0.35])
    label(a, 0.98, 0.5 * np.log(2) + 0.003, r"free Majoranas, $\frac{1}{2}\ln 2$", ha="right", color=INK2)
    label(a, 0.035, 0.219, rf"$S_0 = {S0:.4f}$", ha="left")
    label(a, 0.19, 0.277, r"$S_0 + \gamma T$," + "\n" + r"$\gamma = 0.396/J$", ha="left", va="top", color=INK2)

    b.plot(T, E, color=BLUE)
    t = np.linspace(0, 0.17, 30)
    b.plot(t, E0 + 0.5 * gamma * t**2, **REF)
    t = np.linspace(0.42, 1.0, 30)
    b.plot(t, -1 / (64 * t), **REF)
    b.plot([0], [E0], "o", ms=4.5, color=BLUE, mec="white", mew=1.0, clip_on=False, zorder=5)
    b.set(xlim=(0, 1), ylim=(-0.045, 0), xlabel=r"$T/J$", ylabel=r"$E/(NJ)$")
    label(b, 0.035, -0.0432, r"$E_0 = -0.0406\,NJ$", ha="left")
    label(b, 0.20, -0.0385, r"$E_0 + \frac{1}{2}\gamma T^2$", ha="left", color=INK2)
    label(b, 0.60, -0.0325, r"$-J^2/(64\,T)$", ha="left", color=INK2)
    save(fig, "fig_thermo")


# ----------------------------------------------------------------------------- spectral function
def fig_spectral():
    fig, (a, b) = plt.subplots(1, 2, figsize=WIDE, gridspec_kw=PANELS)
    for beta, col in zip([5, 20, 100, 1000], RAMP):
        r = sdr.solve_real(beta)
        keep = r.w > 0                                     # rho is even and flat for |w| << T: extend to the left edge
        a.loglog(np.concatenate([[1e-4], r.w[keep]]), np.concatenate([[r.rho[len(r.w) // 2]], r.rho[keep]]), color=col)
    w = np.logspace(-2.6, 0.7, 50)
    a.loglog(w, 0.2996 / np.sqrt(w), **REF)
    a.set(xlim=(2e-4, 5), ylim=(0.02, 30), xlabel=r"$\omega/J$", ylabel=r"$J\,\rho(\omega)$")
    label(a, 0.02, 9.0, r"$T = 0$:  $0.2996\,(J\omega)^{-1/2}$", color=INK2, ha="left", va="center")
    label(a, 2.8e-4, 0.03, r"$\beta J = 5,\ 20,\ 100,\ 1000$" + "\n(light to dark)", ha="left", va="bottom")

    for beta, col in zip([20, 50, 200], [RAMP[0], RAMP[2], RAMP[3]]):
        r = sdr.solve_real(beta)
        keep = np.abs(r.w * beta) <= 12
        b.plot(r.w[keep] * beta, r.rho[keep] / np.sqrt(beta), color=col)
    x = np.linspace(-12, 12, 481)
    b.plot(x, sdr.rho_conformal(x, 1.0), **REF)
    b.set(xlim=(-12, 12), ylim=(0, 0.55), xlabel=r"$\omega/T$", ylabel=r"$(JT)^{1/2}\rho(\omega)$")
    label(b, -11.5, 0.52, r"$\beta J = 20,\ 50,\ 200$" + "\n(light to dark)", va="top")
    label(b, 11.8, 0.52, "dashed: conformal\nscaling function", color=INK2, ha="right", va="top")
    save(fig, "fig_spectral")


# ----------------------------------------------------------------------------- the iteration
def fig_iteration():
    fig, (a, b) = plt.subplots(1, 2, figsize=WIDE, gridspec_kw=PANELS)
    for beta, col in zip([1, 10, 100, 1000], RAMP):
        h = []
        sd.solve(beta, M=grid_size(beta, dtau=0.01), history=h)
        a.semilogy(np.arange(1, len(h) + 1), h, color=col)
    # undamped iteration (x = 1) at beta J = 20, written out
    g = sd.MatsubaraGrid(20.0, 4096)
    G_tau, G_w, h = np.full(4096, 0.5), None, []
    G_w = g.to_freq(G_tau)
    for _ in range(60):
        new = 1j * (1.0 / (-1j * g.w_lat - g.to_freq(G_tau**3))).imag
        h.append(np.linalg.norm(new - G_w) / np.linalg.norm(G_w))
        G_w, G_tau = new, g.to_time(new).real
    a.semilogy(np.arange(1, len(h) + 1), h, color=ORANGE)
    a.set(xlim=(0, 60), ylim=(1e-13, 300), xlabel="iteration", ylabel="change of $G$ per step")
    a.set_yticks([1e-12, 1e-8, 1e-4, 1])
    label(a, 59, 6.0, r"$x = 1$,  $\beta J = 20$:  no convergence", ha="right", va="bottom")
    label(a, 30, 1.5e-6, r"$x = \frac{1}{2}$" + "\n" + r"$\beta J = 1 \ldots 1000$", ha="left", va="center")

    betas = np.array([1, 2, 3, 5, 7, 10, 14, 20, 30, 50, 80, 120, 200, 400, 800])
    low = [sd.iteration_kernel(sd.solve(be, M=2048), +1)[0] for be in betas]
    b.axhline(-0.75 * np.pi, **REF)
    b.axhline(-1.0, color=ORANGE, lw=0.9)
    b.semilogx(betas, low, "o-", color=BLUE, ms=4.5, mec="white", mew=0.9)
    b.set(xlim=(0.8, 1000), ylim=(-2.6, 0.1), xlabel=r"$\beta J$", ylabel="lowest eigenvalue")
    label(b, 900, -2.30, r"$k_c(\frac{1}{2}) = -3\pi/4$", ha="right", va="bottom", color=INK2)
    label(b, 900, -0.95, "$x = 1$ diverges below this line", ha="right", va="bottom")
    save(fig, "fig_iteration")
    return dict(zip(betas.tolist(), np.round(low, 4).tolist()))


# ----------------------------------------------------------------------------- colours of the Gurau-Witten model
def fig_colours():
    fig, a = plt.subplots(figsize=(2.05, 1.75))
    fig.subplots_adjust(left=0.26, right=0.965, bottom=0.215, top=0.95)
    out = {}
    for beta, col in zip([5, 20, 100], [RAMP[0], RAMP[2], RAMP[3]]):
        h = []
        grid, G, it, res = sd.solve_colored(beta, M=4096, history=h)
        ref = sd.solve(beta, M=4096)
        out[beta] = (it, float(np.abs(G - ref.G_tau).max()))
        a.semilogy(np.arange(1, len(h) + 1), [v[1] for v in h], color=col)
    a.set(xlim=(0, 120), ylim=(1e-13, 2), xlabel="iteration", ylabel=r"$\max_{\tau}\,[\max_c G_c - \min_c G_c]$")
    a.set_yticks([1e-12, 1e-8, 1e-4, 1])
    label(a, 17, 1e-10, r"$\beta J = 5$", ha="center", rotation=0)
    label(a, 58, 1e-10, r"$20$", ha="right")
    label(a, 112, 2e-8, r"$100$", ha="right")
    save(fig, "fig_colours")
    return out


# ----------------------------------------------------------------------------- finite N
def fig_finite_n():
    d = np.load(DATA)
    x, betas, T = d["x"], d["betas"], d["T"]
    systems = [("SYK24", BLUE, r"SYK, $N = 24$"), ("KT3", ORANGE, r"KT, $N = 3$"), ("GW2", AQUA, r"GW, $n = 2$")]
    fig, axes = plt.subplots(1, 3, figsize=(5.6, 2.0), gridspec_kw=dict(wspace=0.42, left=0.075, right=0.99, bottom=0.195, top=0.86))
    handles = [plt.Line2D([], [], color=INK, lw=1.0, label="large $N$ (Schwinger–Dyson)")]
    handles += [plt.Line2D([], [], color=col, label=lab) for _, col, lab in systems]
    fig.legend(handles=handles, loc="upper center", ncol=4, handlelength=1.6, columnspacing=1.6, bbox_to_anchor=(0.53, 1.02))
    for ax, beta in zip(axes[:2], (2.0, 5.0)):
        n = int(np.argmin(np.abs(betas - beta)))
        s = sd.solve(beta, M=grid_size(beta))
        ax.plot(np.concatenate([[0.0], s.grid.tau / beta, [1.0]]), np.concatenate([[0.5], s.G_tau, [0.5]]), color=INK, lw=1.0, zorder=4)
        for key, col, _ in systems:
            ax.plot(x, d[f"{key}_G"][n], color=col)
        ax.set(xlim=(0, 1), xlabel=r"$\tau/\beta$", ylabel=r"$G(\tau)$")
        ax.set_xticks([0, 0.5, 1])
        label(ax, 0.5, 0.955, rf"$\beta J = {beta:.0f}$", ha="center", va="top", transform=ax.transAxes)
    axes[0].set_ylim(0.44, 0.502)
    axes[1].set_ylim(0.27, 0.51)
    c = axes[2]
    Tg = np.logspace(-1.7, 0.7, 60)
    E_sd = [sd.thermodynamics(sd.solve(1 / t, M=grid_size(1 / t)))["E"] for t in Tg]
    for key, col, _ in systems:
        c.semilogx(T, d[f"{key}_E"], color=col)
    c.semilogx(Tg, E_sd, color=INK, lw=1.0, zorder=4)
    c.set(xlim=(0.02, 5), ylim=(-0.09, 0.0), xlabel=r"$T/J$", ylabel=r"$E/(N_{\mathrm{M}}J)$")
    label(c, 0.97, 0.06, "energy per Majorana", ha="right", va="bottom", transform=c.transAxes)
    save(fig, "fig_finite_n")
    return d


if __name__ == "__main__":
    fig_gtau()
    fig_gtau_small()
    fig_thermo()
    fig_spectral()
    print("lowest kernel eigenvalue:", fig_iteration())
    print("coloured solver (iterations, max |G_c - G_SYK|):", fig_colours())
    fig_finite_n()
