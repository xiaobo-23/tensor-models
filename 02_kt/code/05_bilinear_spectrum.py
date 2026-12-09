"""05 - Bilinear operator dimensions at large N: roots of the ladder-kernel eigenvalue equations.

Singlets O_n = psi^{abc} d_t^{2n+1} psi^{abc} (and the symmetric-traceless non-singlets) obey the SYK equation
    k_c(h) = -(3/2) tan(pi (h - 1/2) / 2) / (h - 1/2) = 1     [MS 1604.07818 eq. (3.75); BKMT 1707.09347 eq. (3.3)]
Antisymmetric non-singlets psi^{a1 bc} d_t^{2n} psi^{a2 bc} - (a1 <-> a2) obey
    g~(h) = -(1/2) tan(pi (h + 1/2) / 2) / (h - 1/2) = 1      [BKMT 1707.09347 eq. (3.7)]
Outputs: data/kt_bilinear.json, slides/figures/kt_bilinear_kernel.pdf
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from tmcore import style
import ktlib


def k_sym(h):
    return -1.5 * np.tan(np.pi * (h - 0.5) / 2) / (h - 0.5)


def k_anti(h):
    return -0.5 * np.tan(np.pi * (h + 0.5) / 2) / (h - 0.5)


def roots(f, poles, eps=1e-9):
    """One root of f(h) = 1 between consecutive poles (f runs from +inf to -inf there)."""
    return [brentq(lambda h: f(h) - 1, a + eps, b - eps, xtol=1e-14) for a, b in zip(poles[:-1], poles[1:])]


def main():
    h_sym = roots(k_sym, [1.5 + 2 * n for n in range(6)])            # poles at h = 3/2 + 2n
    h_anti = roots(k_anti, [0.5 + 2 * n for n in range(1, 6)])      # poles at h = 1/2 + 2n (h > 1/2)
    # g~(h) = 1 also holds exactly at h = 0 and h = 1 (conserved-charge modes; BKMT list h = 0, KT list h = 1)
    out = dict(h_singlet=h_sym, h_antisym=[0.0, 1.0] + h_anti, k_sym_at_2=float(k_sym(2.0)),
               k_anti_at_0=float(k_anti(0.0)), k_anti_at_1=float(k_anti(1.0)))
    ktlib.save_json("kt_bilinear.json", out)
    print("singlet / symmetric-traceless h:", np.round(h_sym, 4))
    print("antisymmetric h: 0, 1 and", np.round(h_anti, 4), " (g~(0) =", k_anti(0.0), ", g~(1) =", k_anti(1.0), ")")

    style.use()
    fig, ax = plt.subplots(figsize=(3.2, 2.5))
    h = np.linspace(-0.4, 10.4, 6000)
    for f, col, lab, ls in [(k_sym, style.COLORS["syk"], r"$k_c(h)$: singlets (= SYK)", "-"),
                            (k_anti, style.COLORS["kt"], r"$\tilde g(h)$: antisym. non-singlets", "--")]:
        y = f(h)
        y[np.abs(y) > 6] = np.nan
        ax.plot(h, y, color=col, ls=ls, lw=1.4, label=lab)
    ax.axhline(1, color=style.COLORS["theory"], lw=0.8)
    ax.plot(h_sym, np.ones(len(h_sym)), "o", color=style.COLORS["syk"], ms=5)
    ax.plot(out["h_antisym"], np.ones(len(out["h_antisym"])), "s", mfc="none", color=style.COLORS["kt"], ms=5)
    for x in h_sym[:4]:
        ax.annotate(f"{x:.2f}", (x, 1), xytext=(x, 2.3), fontsize=6.5, ha="center", color=style.COLORS["syk"],
                    bbox=dict(fc="white", ec="none", pad=0.6))
    ax.set_xlim(-0.4, 10.4)
    ax.set_ylim(-3, 4)
    ax.set_xlabel(r"$h$")
    ax.set_ylabel("kernel eigenvalue")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.5,
              handlelength=1.6, columnspacing=1.0)
    fig.savefig(ktlib.FIG / "kt_bilinear_kernel.pdf")


if __name__ == "__main__":
    main()
