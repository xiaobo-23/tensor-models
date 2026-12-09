"""03 - Full spectrum of the N = 3 KT model (27 Majoranas -> 2^13 = 8192-dim irrep) with O(3)^3 labels.

Block-diagonalise H by the O(3)_a Cartan charge Q^a_{01} (10 sectors, largest 2016), diagonalise
H + sum_x eps_x C_x in each block so every eigenvector has definite Casimirs, and group the 8192 states into
O(3)_a x O(3)_b x O(3)_c multiplets.  A dense diagonalisation of the full 8192 block (cached) cross-checks
the eigenvalues.  Units: J = 1, g = J / N^{3/2} = 3^{-3/2}; H traceless.
Outputs: data/kt_n3_rows.npz, data/kt_n3_levels.json, slides/figures/kt_n3_spectrum.pdf
"""
import time

import matplotlib.pyplot as plt
import numpy as np

from tmcore import ed, models, style
import ktlib

N = 3
G = N ** -1.5


def dense_check():
    path = ktlib.DATA / "kt_n3_dense_eigs.npy"
    if not path.exists():
        t0 = time.time()
        E = ed.spectrum(models.kt(N, J=1.0), traceless=True, parity=0)
        np.save(path, np.sort(E))
        print(f"dense 8192 eigvalsh: {time.time() - t0:.0f} s")
    return np.load(path)


def main():
    t0 = time.time()
    s = ktlib.SectorED((N, N, N), g=G)
    sizes = {float(q / 2): int(np.sum(s.charge2 == q)) for q in s.sectors()}
    rows = s.solve()
    print(f"sector ED with Casimir labels: {time.time() - t0:.1f} s, sectors {sizes}")
    np.savez(ktlib.DATA / "kt_n3_rows.npz", rows=rows)

    E = np.sort(rows[:, 0])
    Ed = dense_check()
    dev = float(np.max(np.abs(E - Ed)))
    print("max |E_sector - E_dense| =", dev)
    assert dev < 1e-9

    mult = ktlib.group_levels(np.column_stack([rows[:, 0] / G, rows[:, 1:]]), tol=1e-6)
    multiplets = []
    for (Eg, Ca, Cb, Cc), deg in sorted(mult.items()):
        j = ktlib.spin_from_casimir([Ca, Cb, Cc])
        dim = int(np.prod(2 * j + 1).round())
        multiplets.append(dict(E_over_g=Eg, E_over_J=Eg * G, j=[float(x) for x in j], Casimirs=[Ca, Cb, Cc],
                               degeneracy=int(deg), irrep_dim=dim, multiplicity=deg / dim))
    assert all(abs(m["multiplicity"] - round(m["multiplicity"])) < 1e-9 for m in multiplets)
    levels, counts = np.unique(np.round(E / G, 6), return_counts=True)
    E0 = float(E[0])
    gs = multiplets[0]
    first_exc = next(m for m in multiplets if m["E_over_g"] > gs["E_over_g"] + 1e-6)
    out = dict(
        n_states=int(E.size), sector_sizes=sizes, dense_max_dev=dev,
        E0_over_J=E0, E0_over_g=E0 / G, E0_exact_over_g=-1.25 * np.sqrt(41), E0_per_maj=E0 / N ** 3,
        Emax_over_J=float(E[-1]), spectrum_symmetric=bool(np.allclose(E, -E[::-1], atol=1e-9)),
        ground_multiplet=gs, first_excited=first_exc, gap_over_J=(first_exc["E_over_g"] - gs["E_over_g"]) * G,
        n_distinct_levels=int(levels.size), n_multiplets=len(multiplets),
        min_degeneracy=int(counts.min()), n_singlet_states=int(sum(m["degeneracy"] for m in multiplets
                                                                   if max(m["Casimirs"]) < 1e-9)),
        min_casimir=float(rows[:, 2:].min()),
        distinct_levels_over_g=levels.tolist(), level_degeneracies=counts.tolist(),
        multiplets=multiplets,
        second_moment_per_maj=float(np.mean(E ** 2) / N ** 3),
    )
    ktlib.save_json("kt_n3_levels.json", out)
    print(f"E0 = {E0:.6f} J = {E0 / G:.6f} g  (-(5/4)sqrt(41) = {-1.25 * np.sqrt(41):.6f});"
          f" E0/N_maj = {E0 / N ** 3:.5f}")
    print(f"ground multiplet j = {gs['j']} deg {gs['degeneracy']}; first excited {first_exc['j']} "
          f"deg {first_exc['degeneracy']}; gap = {out['gap_over_J']:.5f} J")
    print(f"{out['n_distinct_levels']} distinct energies, {out['n_multiplets']} multiplets, min degeneracy "
          f"{out['min_degeneracy']}, singlet states {out['n_singlet_states']}, symmetric {out['spectrum_symmetric']}")
    print(f"Tr H^2/(d N_maj) = {out['second_moment_per_maj']:.6f}")
    for m in multiplets[:8]:
        print(f"  E/J = {m['E_over_J']:+.5f}  j = {m['j']}  deg {m['degeneracy']}  mult {m['multiplicity']:.0f}")

    style.use()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.4, 2.4))
    ax1.hist(E, bins=np.linspace(-1.6, 1.6, 65), color=style.COLORS["kt"])
    ax1.set_xlabel(r"$E/J$")
    ax1.set_ylabel("states per bin")
    # one marker per distinct (Casimir sum, E); marker area grows with the number of states there
    pts = {}
    for m in multiplets:
        key = (round(sum(m["Casimirs"]), 6), round(m["E_over_J"], 9))
        pts[key] = pts.get(key, 0) + m["degeneracy"]
    xy = np.array(list(pts.keys()))
    n_states = np.array(list(pts.values()))
    ax2.scatter(xy[:, 0], xy[:, 1], s=3 + 2.2 * np.sqrt(n_states), color=style.COLORS["kt"], lw=0)
    ax2.scatter([sum(gs["Casimirs"])], [gs["E_over_J"]], s=36, facecolor="none", edgecolor="k", lw=0.9)
    ax2.annotate(r"$(\frac{1}{2},\frac{1}{2},\frac{1}{2})$", (sum(gs["Casimirs"]), gs["E_over_J"]),
                 xytext=(11, -1.62), fontsize=7, va="center", arrowprops=dict(arrowstyle="->", lw=0.6))
    ax2.set_xlabel(r"$C_a+C_b+C_c$")
    ax2.set_ylabel(r"$E/J$", labelpad=1)
    ax2.set_ylim(-1.75, 1.75)
    fig.savefig(ktlib.FIG / "kt_n3_spectrum.pdf")
    print("wrote", ktlib.FIG / "kt_n3_spectrum.pdf")


if __name__ == "__main__":
    main()
