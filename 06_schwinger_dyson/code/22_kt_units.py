"""22 -- Translate KT's tensor coupling into SD units and reproduce small-N ED."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from tmcore import ed, models

from sdmodels import kt_input, kt_moment_ratio

DATA = Path("../data")


def compute():
    start = perf_counter()
    rows = []
    for ranks in [(2, 2, 2), (3, 3, 3), (2, 3, 4)]:
        spec = kt_input(ranks)
        model = models.kt(ranks, g=spec.g)
        e0 = ed.ground_energy(model)
        ratio = kt_moment_ratio(ranks)
        row = dict(
            ranks=ranks, n_maj=spec.n_maj, J=spec.J, g=spec.g, J_over_g=spec.J / spec.g,
            E0_total=e0, E0_total_over_g=e0 / spec.g,
            E0_per_majorana=e0 / spec.n_maj, moment_ratio=ratio,
            J_moment_over_J=np.sqrt(ratio), E0_moment_matched=e0 / spec.n_maj / np.sqrt(ratio),
            moment_per_majorana=model.second_moment() / spec.n_maj,
            raw_center=model.trace_per_dim(),
        )
        assert np.isclose(spec.energy_g_to_J(row["E0_total_over_g"]), row["E0_per_majorana"])
        
        if ranks == (2, 2, 2):
            spectrum = ed.spectrum(model)
            levels, degeneracies = ed.unique_levels(spectrum)
            row["levels"] = levels.tolist()
            row["degeneracies"] = degeneracies.tolist()
        rows.append(row)
        
        print(f"KT {ranks}: g={spec.g:.8f}, E0={e0:.9f}, E0/N={e0/spec.n_maj:.9f}")
    
    return dict(schema=1, convention="centered Hamiltonian, J=1", rows=rows, runtime_s=perf_counter() - start)


def main():
    DATA.mkdir(exist_ok=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    path = DATA / "mod_kt_units.json"
    out = compute() if args.refresh or not path.exists() else json.loads(path.read_text())
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"KT units/ED cache ready; recorded compute time {out['runtime_s']:.2f} s")


if __name__ == "__main__":
    main()
