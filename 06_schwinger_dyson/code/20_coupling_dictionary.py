"""20 -- Verify tensor SD normalizations by free-index counts and exact moments."""
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from tmcore import models, style

from sdmodels import (
    gw_input, gw_melon_counts, gw_second_moment, kt_center, kt_input,
    kt_melon_count, kt_moment_ratio, kt_quartic_count, kt_second_moment,
)

DATA, FIG = Path("../data"), Path("../slides/figures")


def dense_moment(model):
    if model.n_maj > 16:
        return None
    parity = 0 if model.n_maj % 2 else None
    H = model.matrix(parity=parity, sparse=False, traceless=True)
    return float(np.vdot(H, H).real / len(H))


def main():
    start = perf_counter()
    DATA.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    out = {"normalization": "Majorana chi^2=1/2; centered KT H; per Majorana", "kt": [], "gw": []}
    for ranks in [(1, 1, 2), (1, 2, 2), (2, 2, 2), (2, 2, 3), (2, 3, 3), (2, 3, 4), (3, 3, 3)]:
        spec = kt_input(ranks)
        model = models.kt(ranks, g=spec.g)
        moment = model.second_moment()
        exact = kt_second_moment(ranks, g=spec.g)
        row = dict(
            ranks=ranks, n_maj=model.n_maj, g=spec.g, J=spec.J,
            loops_enumerated=kt_melon_count(ranks), loops_expected=spec.melon_loops[0],
            center=model.trace_per_dim(), center_formula=kt_center(ranks, g=spec.g),
            quartic_count=kt_quartic_count(ranks), moment=moment, moment_formula=exact,
            dense_moment=dense_moment(model), moment_per_majorana=moment / model.n_maj,
            ratio_to_SD=kt_moment_ratio(ranks),
        )
        assert row["loops_enumerated"] == row["loops_expected"]
        assert np.isclose(moment, exact, atol=1e-14)
        assert np.isclose(row["center"], row["center_formula"], atol=1e-14)
        if row["dense_moment"] is not None:
            assert np.isclose(row["dense_moment"], moment, atol=1e-14)
        out["kt"].append(row)

    for ranks in [(1,) * 6, (1, 2, 1, 2, 1, 1), (1, 1, 1, 2, 2, 2), (2,) * 6]:
        spec = gw_input(ranks)
        model = models.gw(ranks=ranks, g=spec.g)
        moment = model.second_moment()
        row = dict(
            ranks=ranks, n_maj=model.n_maj, g=spec.g, J=spec.J, weights=spec.weights,
            colour_sizes=[int(np.sum(model.info["colour"] == a)) for a in range(4)],
            class_J2=spec.class_J2.tolist(), loops_enumerated=gw_melon_counts(model),
            loops_expected=spec.melon_loops, moment=moment,
            moment_formula=gw_second_moment(ranks, g=spec.g),
            dense_moment=dense_moment(model), moment_per_majorana=moment / model.n_maj,
            ratio_to_SD=moment / model.n_maj / (spec.J**2 / 64),
        )
        assert row["loops_enumerated"] == row["loops_expected"]
        assert np.allclose(spec.class_J2, spec.g**2 * np.asarray(spec.melon_loops))
        assert np.isclose(moment, row["moment_formula"], atol=1e-14)
        assert np.isclose(row["ratio_to_SD"], 1, atol=1e-14)
        if row["dense_moment"] is not None:
            assert np.isclose(row["dense_moment"], moment, atol=1e-14)
        out["gw"].append(row)

    out["runtime_s"] = perf_counter() - start
    (DATA / "mod_dictionary.json").write_text(json.dumps(out, indent=2) + "\n")
    style.use()
    fig, ax = plt.subplots(figsize=style.HALF)
    ranks = np.arange(2, 41)
    ax.plot(ranks, [kt_moment_ratio(int(n)) for n in ranks], color=style.COLORS["kt"], label="KT, equal ranks")
    ax.axhline(1, color=style.COLORS["gw"], ls="--", label="GW, any ranks")
    ax.scatter([2, 3], [kt_moment_ratio(2), kt_moment_ratio(3)], color=style.COLORS["kt"], zorder=3)
    ax.set_xlabel(r"equal index rank $N$")
    ax.set_ylabel(r"$\mathrm{Tr}\,H_c^2/(\dim\,N_{\rm maj})\,/\,(J^2/64)$")
    ax.set_xlim(1.5, 40)
    ax.set_ylim(0.45, 1.04)
    ax.legend(loc="lower right", fontsize=9)
    fig.savefig(FIG / "sd_mod_moments.pdf")
    plt.close(fig)
    print(f"KT/GW dictionary verified: {len(out['kt'])}+{len(out['gw'])} ranks; {out['runtime_s']:.2f} s")
    for row in out["kt"]:
        print(f"  KT {tuple(row['ranks'])}: m2/N={row['moment_per_majorana']:.9f}, ratio={row['ratio_to_SD']:.9f}")
    print("  GW (1,1,1,2,2,2): w=(1,4,4,4)/13, J_A^2=(13/4,13/16,13/16,13/16)")


if __name__ == "__main__":
    main()
