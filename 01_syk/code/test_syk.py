"""Tests for Part 1 (SYK): every number quoted on the slides is either recomputed here (small cases) or read
back from data/ (large runs) and checked.   Run:  ../../.venv/bin/python -m pytest -q test_syk.py   (< 60 s)."""
from __future__ import annotations

import json
from math import comb

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

import syklib
from syklib import (E0_LARGE_N, S0_LARGE_N, block_spectra, eta_commute, load_spectra, mean_second_moment_exact,
                    rmt_class, seed_of, spectra, syk_couplings)
from tmcore import ed, majorana as mj, models, sd

DATA = syklib.DATA


def load(name):
    p = DATA / name
    if not p.exists():
        pytest.skip(f"{name} missing - run the numbered scripts first")
    return json.loads(p.read_text())


# ----------------------------------------------------------------------------- Majoranas and normalisation
def test_jordan_wigner_worked_example():
    chi = [mj.majorana_matrix(i, 4).toarray() for i in range(4)]
    Z = np.diag([1.0, -1.0])
    Z0, Z1 = np.kron(np.eye(2), Z), np.kron(Z, np.eye(2))          # qubit 0 = least significant bit
    assert np.allclose(chi[0] @ chi[1], 0.5j * Z0)
    assert np.allclose(chi[0] @ chi[1] @ chi[2] @ chi[3], -0.25 * Z0 @ Z1)
    for i in range(4):
        for j in range(4):
            assert np.allclose(chi[i] @ chi[j] + chi[j] @ chi[i], (i == j) * np.eye(4))


def test_n4_syk_spectrum():
    m = models.syk(4, seed=1)
    J = m.terms[0][0].real
    assert np.allclose(np.linalg.eigvalsh(m.matrix(0, sparse=False)), [-J / 4, -J / 4])
    assert np.allclose(np.linalg.eigvalsh(m.matrix(1, sparse=False)), [J / 4, J / 4])


def test_couplings_and_second_moment():
    for N in (8, 12):
        m = models.syk(N, seed=seed_of(N, 5))
        c = syk_couplings(N, seed_of(N, 5))
        assert np.allclose([t[0].real for t in m.terms], c, atol=1e-15)
        assert m.second_moment() == pytest.approx(np.sum(c**2) / 16, rel=1e-12)     # Tr H^2/dim = sum J^2 / 16
    assert mean_second_moment_exact(32) == pytest.approx(0.012860, abs=5e-7)
    assert comb(32, 4) == 35960
    b = load("syk_basics.json")
    for r in b["second_moment"]:
        assert abs(r["mean"] - r["exact"]) < 4 * r["std"] / np.sqrt(200)


# ----------------------------------------------------------------------------- symmetry classes (N mod 8)
@pytest.mark.parametrize("N", [8, 10, 12, 14])
def test_mod8_degeneracies(N):
    m = models.syk(N, seed=123)
    Ee = np.linalg.eigvalsh(m.matrix(0, sparse=False))
    Eo = np.linalg.eigvalsh(m.matrix(1, sparse=False))
    deg = np.bincount(ed.unique_levels(Ee)[1])
    iso = np.allclose(Ee, Eo, atol=1e-10)
    if N % 8 == 0:
        assert not iso and deg[1] == Ee.size                # GOE: non-degenerate, unrelated blocks
    elif N % 8 == 4:
        assert not iso and deg[2] == Ee.size // 2           # GSE: Kramers pairs inside each block
    else:
        assert iso and deg[1] == Ee.size                    # GUE: blocks isospectral
    cls = rmt_class(N)                                      # the table used by the scripts agrees
    assert iso == cls["isospectral_blocks"]
    assert np.all(ed.unique_levels(Ee)[1] == cls["block_degeneracy"])


def test_moment_ratio_wick():
    # GGV eq. (8): excess kurtosis eta_N - 1 = -32 (N-4)(N^2-11N+36) / [N(N-1)(N-2)(N-3)]
    for N in range(8, 41):
        ggv = -32 * (N - 4) * (N * N - 11 * N + 36) / (N * (N - 1) * (N - 2) * (N - 3))
        assert eta_commute(N) - 1 == pytest.approx(ggv, rel=1e-12)
    assert 2 + eta_commute(24) == pytest.approx(2.1267, abs=5e-5)
    s = load("syk_ed_summary.json")             # ED: <m4>/<m2>^2 (ratio of disorder averages, jackknife error)
    assert s["24"]["moment_ratio"] == pytest.approx(2.1269, abs=5e-5)
    for row in s.values():
        assert row["moment_ratio_wick"] == pytest.approx(2 + eta_commute(row["N"]), rel=1e-12)
        assert abs(row["moment_ratio"] - row["moment_ratio_wick"]) < 3 * row["moment_ratio_err"], row["N"]


def test_level_statistics_data():
    d = load("syk_levelstats.json")
    for r in d["r_vs_N"]:
        assert abs(r["r"] - r["r_ref"]) < max(0.006, 4 * r["r_err"]), r
    assert d["sff"]["plateau_beta0"] == pytest.approx(1 / 4096, rel=1e-6)          # N = 24: sum d_k^2/(sum d_k)^2


# ----------------------------------------------------------------------------- large N
def test_conformal_and_zero_T_entropy():
    b = ((0.5 - 0.25) * np.tan(np.pi / 4) / np.pi) ** 0.25
    assert b == pytest.approx((4 * np.pi) ** -0.25) and b == pytest.approx(0.53113, abs=1e-5)
    S0_MS = 0.5 * np.log(2) - quad(lambda x: np.pi * (0.5 - x) * np.tan(np.pi * x), 0, 0.25)[0]   # MS (2.33)
    assert S0_MS == pytest.approx(sd.zero_T_entropy(4), abs=1e-12)
    assert S0_MS == pytest.approx(0.2324238, abs=1e-7)
    assert S0_LARGE_N == pytest.approx(S0_MS, abs=1e-12)


def test_sd_quick():
    r = sd.solve_sd(0.05)
    assert r.energy() == pytest.approx(-0.05 / 64, rel=2e-3)                       # high-T: -beta J^2/64
    r = sd.solve_sd(10.0)
    assert r.energy() == pytest.approx(-0.03902, abs=1e-5)
    assert r.entropy() == pytest.approx(0.2664, abs=1e-4)


def test_sd_low_T_fits():
    d = load("syk_sd_thermo.json")
    s = d["low_T"]["summary"]
    assert s["E0"] == pytest.approx(-0.0406303, abs=2e-7)
    assert E0_LARGE_N == pytest.approx(s["E0"], abs=1e-8)                           # constant used by 02 and 08
    assert s["c"] == pytest.approx(0.3960, abs=5e-4)
    assert s["c_from_S"] == pytest.approx(0.3960, abs=5e-4)
    assert s["c2"] == pytest.approx(-0.42, abs=0.02)
    assert d["h1"] == pytest.approx(3.7735, abs=1e-4)                               # k_c(h1) = 1, first h > 2
    sa = d["semi_analytic"]
    assert sa["kc2"] == pytest.approx(1.0, abs=1e-12)                               # k_c(2) = 1: the h = 2 mode
    assert sa["kc_prime_2"] == pytest.approx(-3.8083, abs=1e-3)
    assert sa["alpha_S"] == pytest.approx(0.00709, abs=2e-5)
    assert sa["c"] == pytest.approx(4 * np.pi**2 * np.sqrt(2) * sa["alpha_S"], rel=1e-10)   # c = 4 pi^2 alpha_S / calJ
    assert sa["c"] == pytest.approx(0.396, abs=5e-4)                                       # MS: c ~ 0.396 N/J
    assert d["S_at"]["100"] == pytest.approx(0.23632, abs=2e-5)


def test_large_q():
    v_of = lambda x: brentq(lambda v: np.pi * v / np.cos(np.pi * v / 2) - x, 0, 1 - 1e-15)   # noqa: E731
    assert v_of(10.0) == pytest.approx(0.83171, abs=1e-5)
    assert v_of(100.0) == pytest.approx(0.98039, abs=1e-5)
    d = load("syk_large_q.json")
    dev = [abs(d["curves"][str(q)]["g_mid_num"] - d["curves"][str(q)]["g_mid_th"]) for q in (4, 8, 16)]
    assert dev[0] > dev[1] > dev[2] and dev[1] / dev[2] == pytest.approx(2.0, rel=0.1)   # O(1/q) approach


# ----------------------------------------------------------------------------- finite N
def test_ed_reproducible():
    d = load_spectra(12)
    if d is None:
        pytest.skip("no N = 12 spectra - run 02_ed_spectra.py first")
    result = block_spectra(12, seed_of(12, 0))
    assert np.allclose(result.E_even, d["E_even"][0]) and np.allclose(result.E_odd, d["E_odd"][0])


def test_spectra_cache_is_validated_and_resumed(tmp_path, monkeypatch):
    monkeypatch.setattr(syklib, "DATA", tmp_path)
    first = spectra(8, 2, verbose=False)
    assert list(first["seeds"]) == [seed_of(8, 0), seed_of(8, 1)]
    extended = spectra(8, 3, verbose=False)                   # reuses samples 0, 1 and appends sample 2
    assert np.array_equal(extended["E_even"][:2], first["E_even"]) and extended["seeds"][2] == seed_of(8, 2)
    assert np.allclose(extended["E_even"][2], block_spectra(8, seed_of(8, 2)).E_even)
    wrong = dict(extended, seeds=extended["seeds"] + 1)       # a cache with foreign seeds is not reused
    np.savez_compressed(tmp_path / "syk_spectra_N8.npz", **wrong)
    assert load_spectra(8) is None
    assert list(spectra(8, 2, verbose=False)["seeds"]) == [seed_of(8, 0), seed_of(8, 1)]


def test_isospectral_odd_block_checked_on_sample_0(tmp_path, monkeypatch):
    monkeypatch.setattr(syklib, "DATA", tmp_path)
    d = spectra(10, 2, isospectral_odd_up_to=8, verbose=False)        # N = 10 is GUE: above the cut-off
    assert list(d["odd_computed"]) == [True, False]
    assert np.abs(d["E_odd"][0] - d["E_even"][0]).max() < 1e-12       # diagonalised and isospectral
    assert np.array_equal(d["E_odd"][1], d["E_even"][1])              # copied


def test_ed_numbers():
    s = load("syk_ed_summary.json")
    assert s["24"]["E0_mean"] == pytest.approx(-0.0478, abs=3e-4)
    assert s["26"]["E0_mean"] == pytest.approx(-0.0473, abs=3e-4)
    for N in ("10", "14", "18", "22", "26"):
        assert s[N]["max_block_difference"] < 1e-12                                   # isospectral (GUE) blocks
    assert s["26"]["isospectral_samples_checked"] == 1                                # N = 26: sample 0 only
    v = load("syk_ed_vs_sd.json")
    f = v["fits"]["GUE_sizes"]
    assert abs(f["e_inf"] - (-0.04063)) < 2.5 * f["e_inf_err"] + 5e-4
    for N in ("16", "20", "24"):                       # ED and SD compared at exactly the same beta
        assert [v["lowT"][N][f"beta_{b}"]["beta"] for b in (10, 100)] == [10.0, 100.0]
    assert v["lowT"]["24"]["beta_10"]["E"] == pytest.approx(-0.04134, abs=1e-5)
    assert v["lowT"]["24"]["beta_100"]["S"] == pytest.approx(0.0835, abs=1e-4)
    assert v["lowT_SD"]["beta_10"]["E"] == pytest.approx(-0.03902, abs=1e-5)
    assert v["lowT_SD"]["beta_10"]["S"] == pytest.approx(0.2664, abs=1e-4)


def test_lanczos_matches_dense():
    lan = load("syk_lanczos_e0.json")
    d = load_spectra(28)
    if d is None:
        pytest.skip("N = 28 dense spectra missing")
    for s in range(d["E_even"].shape[0]):
        row = next(r for r in lan["28"] if r["seed"] == seed_of(28, s))
        assert row["E0"] == pytest.approx(min(d["E_even"][s][0], d["E_odd"][s][0]), abs=1e-8)
