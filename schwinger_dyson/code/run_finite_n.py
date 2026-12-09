"""
run_finite_n.py -- finite-size data for the comparison with the large-N Schwinger-Dyson solution.

Writes ../data/finite_n.npz with, for each system, G(tau) at several beta, and E(T), S(T) per Majorana.
SYK data are averaged over disorder realisations (the standard error of the mean is stored as well).

    python run_finite_n.py            # N = 12, 16, 20, 24 for SYK; KT N=3; GW n=2   (about 15 minutes on 2 cores)
    python run_finite_n.py --quick    # fewer samples, no N = 24
"""
import sys
import time
import numpy as np
from finite_n import syk_model, kt_model, gw_model, hamiltonian, diagonalize, thermodynamics, two_point, ground_energy

X = np.linspace(0.0, 1.0, 101)                    # tau / beta
BETAS = [2.0, 5.0, 10.0, 20.0, 50.0]
TEMPS = np.logspace(-2.5, 0.7, 81)


def one_system(model, n_chi):
    H, chi, labels = hamiltonian(model)
    blocks = diagonalize(H, labels)
    nm = model["n_majorana"]
    picks = np.linspace(0, nm - 1, n_chi).astype(int)
    G = np.mean([two_point(blocks, chi[m], BETAS, X) for m in picks], axis=0)
    th = thermodynamics(blocks, nm, TEMPS)
    E_all = np.sort(np.concatenate([E for _, E, _ in blocks]))
    deg = int(np.sum(E_all - E_all[0] < 1e-9))
    return dict(G=G, E=th["E"], S=th["S"], E0=E_all[0] / nm, degeneracy=deg, gap=E_all[deg] - E_all[0])


def main(quick=False):
    out = {"x": X, "betas": np.array(BETAS), "T": TEMPS}
    t0 = time.time()
    for name, model in (("KT3", kt_model(3)), ("GW2", gw_model(2))):
        r = one_system(model, n_chi=1)
        for k, v in r.items():
            out[f"{name}_{k}"] = v
        print(f"{model['name']}: E0/N = {r['E0']:+.6f}, ground-state degeneracy {r['degeneracy']}, gap {r['gap']:.4f}   [{time.time()-t0:.0f}s]", flush=True)
    plan = {12: 400, 16: 200, 20: 60} if quick else {12: 1000, 16: 400, 20: 100, 24: 16}
    for N, n_samples in plan.items():
        acc = {k: [] for k in ("G", "E", "S", "E0")}
        for seed in range(n_samples):
            r = one_system(syk_model(N, seed=seed), n_chi=min(N, 6))
            for k in acc:
                acc[k].append(r[k])
        for k, v in acc.items():
            v = np.array(v)
            out[f"SYK{N}_{k}"] = v.mean(axis=0)
            out[f"SYK{N}_{k}_err"] = v.std(axis=0, ddof=1) / np.sqrt(n_samples)
        out[f"SYK{N}_samples"] = n_samples
        print(f"SYK N={N}: {n_samples} samples, E0/N = {out[f'SYK{N}_E0']:+.6f} +- {out[f'SYK{N}_E0_err']:.6f}   [{time.time()-t0:.0f}s]", flush=True)
        np.savez("../data/finite_n.npz", **out)
    np.savez("../data/finite_n.npz", **out)
    print("saved ../data/finite_n.npz")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
