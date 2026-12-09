"""02 - The N = 2 KT model exactly: 8 Majoranas, 16 states, spectrum {-2g, 0 x 14, +2g}.

For N = 2 every O(2) is a U(1), so the Casimirs are squared charges, C_x = Q_x^2.  We label all 16 states
(both fermion-parity blocks) by (E, Q_a^2, Q_b^2, Q_c^2) and check
  * E = +-2g are the two O(2)^3 singlets  (KMPT 1802.10263, Table 1: 2 singlets for N = 2),
  * the 14 E = 0 states carry charge,
  * H^3 = 4 g^2 H  (minimal polynomial),
  * E0 = -2g saturates the KMPT bound |E| <= (g/16) N^3 (N + 2) sqrt(N - 1)  [KMPT eq. (3.24)].
Output: data/kt_n2.json
"""
import numpy as np

import ktlib

G = 1 / np.sqrt(8)          # J = 1  ->  g = J / N^{3/2}


def main():
    states = []
    for parity in (0, 1):
        s = ktlib.SectorED((2, 2, 2), g=G, parity=parity)
        for E, q, Ca, Cb, Cc in s.solve():
            states.append(dict(parity=parity, E_over_g=E / G, E_over_J=E, Qa2=Ca, Qb2=Cb, Qc2=Cc))
        Hd = s.H.toarray()
        assert np.allclose(Hd @ Hd @ Hd, 4 * G ** 2 * Hd)
    E = np.array([st["E_over_g"] for st in states])
    singlets = [st for st in states if max(st["Qa2"], st["Qb2"], st["Qc2"]) < 1e-9]
    levels, counts = np.unique(np.round(E, 9), return_counts=True)
    bound = 8 * 4 * 1 / 16          # (g/16) N^3 (N+2) sqrt(N-1) in units of g
    out = dict(levels_over_g=levels.tolist(), degeneracies=counts.tolist(),
               singlet_energies_over_g=sorted(st["E_over_g"] for st in singlets),
               charged_zero_modes=sorted({(round(st["Qa2"]), round(st["Qb2"]), round(st["Qc2"]))
                                          for st in states if abs(st["E_over_g"]) < 1e-9}),
               n_zero_by_parity=[int(sum(1 for st in states if st["parity"] == p and abs(st["E_over_g"]) < 1e-9))
                                 for p in (0, 1)],
               E0_over_g=float(E.min()), E0_over_J=float(E.min() * G), E0_per_maj=float(E.min() * G / 8),
               kmpt_bound_over_g=bound, states=states)
    ktlib.save_json("kt_n2.json", out)
    print("levels/g", out["levels_over_g"], "deg", out["degeneracies"])
    print("singlets at E/g =", out["singlet_energies_over_g"])
    print("zero modes: |Q|^2 patterns", out["charged_zero_modes"], "per parity", out["n_zero_by_parity"])
    print("E0 =", out["E0_over_g"], "g =", out["E0_over_J"], "J; per Majorana", out["E0_per_maj"])


if __name__ == "__main__":
    main()
