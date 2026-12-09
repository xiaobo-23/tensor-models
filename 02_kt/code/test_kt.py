"""Tests for Part 2 (KT): every number quoted on the slides is either recomputed here (small cases)
or read back from data/ (large cases) and checked against closed forms / the literature.
Run:  R/.venv/bin/python -m pytest -q test_kt.py      (< 60 s)
"""
import importlib
from collections import Counter

import numpy as np
import pytest
from scipy.sparse.linalg import eigsh

import ktlib

counting = importlib.import_module("01_counting")
bilinear = importlib.import_module("05_bilinear_spectrum")
unequal = importlib.import_module("04_unequal_ranks")


# ---------------------------------------------------------------- 1. counting and normalisation
@pytest.mark.parametrize("ranks", [(2, 2, 2), (3, 3, 3), (2, 2, 3), (2, 3, 4)])
def test_raw_sum_brute_force(ranks):
    """Normal-order all N1^2 N2^2 N3^2 raw tuples: only quartic monomials (coef +-g) and a constant."""
    res = counting.analyse(ranks)
    assert res["n_distinct"] == ktlib.distinct_terms_formula(ranks)
    assert res["lengths"] == [0, 4]                           # no bilinears are generated
    assert res["coef_abs"] == [1.0] and res["tuples_per_monomial"] == [4] and res["klein_orbits"]
    assert res["constant"] == pytest.approx(ktlib.constant_formula(ranks))
    assert res["constant"] == pytest.approx(res["constant_tmcore"])
    assert res["moment_ratio"] == pytest.approx(ktlib.moment_ratio(ranks))   # Tr H^2 from tmcore


def test_counting_numbers():
    assert [ktlib.distinct_terms_formula((N, N, N)) for N in (2, 3, 4, 5)] == [8, 135, 864, 3500]
    assert [N ** 3 * (N - 1) ** 2 * (N + 2) // 4 for N in (2, 3, 4, 5)] == [8, 135, 864, 3500]
    assert [ktlib.constant_formula((N, N, N)) for N in (2, 3, 4)] == [N ** 4 / 16 for N in (2, 3, 4)]
    for N in (2, 3, 4, 5, 10):
        assert ktlib.moment_ratio((N, N, N)) == pytest.approx(1 - 3 / N ** 2 + 2 / N ** 3)
    assert ktlib.moment_ratio((3, 3, 3)) / 64 == pytest.approx(0.011574, abs=1e-6)


# ---------------------------------------------------------------- 2. N = 2 exactly
def test_n2_spectrum_and_singlets():
    g = 2 ** -1.5                                             # J^2 = g^2 N^3 = 1
    rows = np.vstack([ktlib.SectorED((2, 2, 2), g=g, parity=p).solve() for p in (0, 1)])
    E = np.sort(rows[:, 0])
    assert np.allclose(E, [-2 * g] + [0] * 14 + [2 * g], atol=1e-12)
    singlet = np.all(np.abs(rows[:, 2:]) < 1e-9, axis=1)
    assert np.allclose(np.sort(rows[singlet, 0]), [-2 * g, 2 * g])
    assert E[0] / 8 == pytest.approx(-0.088388, abs=1e-6)
    d = ktlib.load_json("kt_n2.json")
    assert d["degeneracies"] == [1, 14, 1] and d["n_zero_by_parity"] == [6, 8]


# ---------------------------------------------------------------- 3. N = 3 (8192-dim irrep)
def test_n3_ground_state_lanczos():
    g = 3 ** -1.5
    s = ktlib.SectorED((3, 3, 3), g=g)
    idx = np.flatnonzero(s.charge2 == 1)                      # Q^a_01 = +1/2 sector (2016 states)
    assert idx.size == 2016
    e0 = eigsh(s.H[idx][:, idx].tocsr(), k=1, which="SA", tol=1e-12)[0][0]
    assert e0 == pytest.approx(-1.25 * np.sqrt(41) * g, abs=1e-9)
    assert e0 == pytest.approx(-1.540352, abs=1e-6)
    assert e0 / 27 == pytest.approx(-0.05705, abs=1e-5)


def test_n3_levels_data():
    d = ktlib.load_json("kt_n3_levels.json")
    assert d["n_states"] == 8192 and d["dense_max_dev"] < 1e-10
    assert d["E0_over_g"] == pytest.approx(-1.25 * np.sqrt(41), abs=1e-9)
    assert d["ground_multiplet"]["j"] == [0.5, 0.5, 0.5] and d["ground_multiplet"]["degeneracy"] == 8
    assert d["first_excited"]["j"] == [1.5, 1.5, 1.5] and d["first_excited"]["degeneracy"] == 64
    assert d["gap_over_J"] == pytest.approx(0.13611, abs=1e-5)
    assert d["n_distinct_levels"] == 34 and d["n_multiplets"] == 110        # Krishnan et al.: 34 levels
    assert d["min_degeneracy"] == 8 and d["n_singlet_states"] == 0 and d["spectrum_symmetric"]
    assert sum(d["level_degeneracies"]) == 8192
    assert d["second_moment_per_maj"] == pytest.approx(20 / 27 / 64)
    sizes = {float(k): v for k, v in d["sector_sizes"].items()}
    assert sizes[0.5] == 2016 and sizes[4.5] == 16


def test_n3_level_statistics_data():
    d = ktlib.load_json("kt_level_stats.json")
    assert d["fraction_zero_spacings"] > 0.99
    assert d["n_distinct"] == 34 and d["max_levels_per_sector"] == 4 and d["n_sectors"] == 57


# ---------------------------------------------------------------- 4. unequal ranks O(N1) x O(N2) x O(2)
@pytest.mark.parametrize("pair", [(2, 3), (3, 3), (2, 4)])
def test_o2_family_integer_spectrum_matches_kmpt_table6(pair):
    E = unequal.full_spectrum((*pair, 2), g=1.0)
    x = 4 * E
    assert np.max(np.abs(x - np.round(x))) < 1e-9
    assert dict(Counter(np.round(x).astype(int).tolist())) == unequal.KMPT_TABLE6[pair]


def test_o2_family_data():
    d = ktlib.load_json("kt_unequal.json")
    fam = {tuple(r["ranks"]): r for r in d["o2_family"]}
    assert all(r["matches_kmpt_table6"] for r in fam.values() if "matches_kmpt_table6" in r)
    assert len([r for r in fam.values() if "matches_kmpt_table6" in r]) == 5
    assert all(r["integer_dev"] < 1e-9 for r in fam.values())
    assert fam[(4, 3, 2)]["E0_over_g"] == pytest.approx(-8.5) and not fam[(4, 3, 2)]["symmetric"]
    assert fam[(3, 4, 2)]["E0_over_g"] == pytest.approx(-9.5)            # = -Emax of (4,3,2)
    assert fam[(4, 2, 2)]["E0_over_g"] == pytest.approx(-6.0) == fam[(4, 2, 2)]["E0_kmpt_over_g"]
    o = d["o442"]
    assert o["E0_over_g"] == pytest.approx(-16.0) and o["Emax_over_g"] == pytest.approx(16.0)
    assert np.allclose(o["singlets_over_g"], [-16, -4, 4, 16], atol=1e-8)   # KMPT Table 3 / Fig. 1
    tr = {tuple(t["ranks"]): t for t in d["trend"]}
    assert tr[(3, 3, 3)]["E0_per_maj_matched"] == pytest.approx(-0.06629, abs=1e-5)
    assert d["pakrouski_n4"]["E0_over_J"] == pytest.approx(-5.00438, abs=1e-5)


# ---------------------------------------------------------------- 5. bilinear spectrum
def test_bilinear_roots():
    h_s = bilinear.roots(bilinear.k_sym, [1.5 + 2 * n for n in range(6)])
    assert np.allclose(h_s, [2.0, 3.7735, 5.6795, 7.6320, 9.6040], atol=1e-4)     # BKMT eq. (3.3)
    h_a = bilinear.roots(bilinear.k_anti, [0.5 + 2 * n for n in range(1, 6)])
    assert np.allclose(h_a, [2.6457, 4.5777, 6.5525, 8.5395], atol=1e-4)          # BKMT eq. (3.7); KT: 8.54
    assert bilinear.k_anti(0.0) == pytest.approx(1.0)                             # h = 0: O(N) charges
    assert bilinear.k_anti(1.0) == pytest.approx(1.0)                             # h = 1 is an exact root too
    assert bilinear.k_sym(2.0) == pytest.approx(1.0)                              # h = 2: Schwarzian mode
