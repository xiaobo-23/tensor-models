"""Tests for section A (theory): every number quoted on the sd_theory slides is asserted here.

Fast analytic checks run directly; numbers from the production scripts 01-09 are checked from data/th_*.json.
Run: pytest -q -p no:cacheprovider test_sd_theory.py   (from 06_schwinger_dyson/code)
"""
import json
from math import comb
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad

import sdtheory as T
from sdlib import solve

DATA = Path(__file__).resolve().parent.parent / "data"


def load(name):
    return json.loads((DATA / name).read_text())


# ----------------------------------------------------------------------------- conformal kernel (A9)

def test_kc_edges_and_special_values():
    assert T.kc_edge(4) == pytest.approx(-3 * np.pi / 4, abs=1e-12)
    assert T.kc_edge(2) == pytest.approx(-1.0, abs=1e-12)
    assert T.kc_edge(6) == pytest.approx(-3.29588, abs=1e-5)
    assert T.kc_edge(8) == pytest.approx(-3.97474, abs=1e-5)
    assert T.kc_edge(np.inf) == -8.0
    for q in (4, 6, 8, 10):
        assert T.k_c(2.0, q) == pytest.approx(1.0, abs=1e-12)
        assert T.k_c(0.0, q) == pytest.approx(-(q - 1), abs=1e-12)
        assert T.k_c(0.3, q) == pytest.approx(T.k_c(0.7, q), rel=1e-12)
    s = np.linspace(0, 8, 33)
    for q in (4, 6):
        k = T.k_c_principal(s, q)
        assert np.all(k < 0) and np.all(np.diff(k) > 0)
        assert np.allclose(k, T.k_c(0.5 + 1j * s, q).real, rtol=1e-10)
    assert np.allclose(T.k_c_principal(s, 2), -1.0, atol=1e-12)
    assert np.allclose(T.k_c_principal(s, 4), np.r_[-3 * np.pi / 4, -1.5 * np.tanh(np.pi * s[1:] / 2) / s[1:]])
    assert T.k_c(3.3, 1e7) == pytest.approx(T.k_c_large_q(3.3), rel=1e-5)


def test_kc_roots_and_mixing_bounds():
    assert np.allclose(T.roots_kc(1.0, 4, hmax=8.0), [2, 3.77354, 5.67946, 7.63197], atol=1e-5)
    assert np.allclose(T.roots_kc(1.0, 6, hmax=8.0), [2, 3.57763, 5.45427, 7.40849], atol=1e-5)
    assert T.roots_kc(1.0, 2).size == 0
    for q, xm, xo, r in ((4, 0.59591, 0.45912, 0.54088), (6, 0.46556, 0.37765, 0.62235),
                         (8, 0.40203, 0.33474, 0.66526)):
        assert T.x_max(q) == pytest.approx(xm, abs=1e-5)
        assert T.x_opt(q) == pytest.approx(xo, abs=1e-5)
        assert T.rate_opt(q) == pytest.approx(r, abs=1e-5)


def test_kmin_heuristic_against_numerics_data():
    d = load("th_kc.json")
    assert d["c2_q4"] == pytest.approx(np.pi**2 / 12, rel=1e-6)
    for row in d["heuristic_check"]:
        if row["beta"] >= 100:
            assert abs(row["heuristic"] - row["measured"]) < 4e-3
    num = {r["beta"]: r["k_min"] for r in load("num_stability.json")["spectra"] if r["q"] == 4}
    assert num[20] == pytest.approx(-1.37251434, abs=1e-7)
    assert all(T.kc_edge(4) < k < 0 for k in num.values())


# ----------------------------------------------------------------------------- 0-d toy (A3)

def test_toy_counting_and_iterates():
    fc = [comb(4 * n, n) // (3 * n + 1) for n in range(8)]
    assert fc == [1, 1, 4, 22, 140, 969, 7084, 53820]
    assert np.array_equal(T.toy_coeffs(8), fc)
    assert T.U_C == pytest.approx(27 / 256) and T.G_C == pytest.approx(4 / 3)
    assert T.toy_solution(T.U_C) == pytest.approx(4 / 3, abs=1e-6)
    for k in (1, 2, 3, 4, 5):
        c = T.toy_series_iterate(k, 8)
        assert np.array_equal(c[: k + 1], fc[: k + 1])
        assert c[k + 1] < fc[k + 1]
    assert np.array_equal(T.toy_series_iterate(2, 3)[:4], [1, 1, 4, 13])
    G = T.toy_solution(0.9 * T.U_C)
    assert T.toy_rung(0.9 * T.U_C) == pytest.approx(3 * (G - 1), rel=1e-10)
    assert T.toy_rung(0.9 * T.U_C, form="tree") == pytest.approx(4 * (G - 1) / G, rel=1e-10)
    assert T.toy_rung(T.U_C) == pytest.approx(1.0, abs=1e-5)
    assert T.toy_rung(T.U_C, form="tree") == pytest.approx(1.0, abs=1e-5)


def test_toy_production_numbers():
    d = load("th_toy.json")
    for r in d["rates"].values():
        assert r["measured"] == pytest.approx(r["predicted_3(G-1)"], abs=2e-3)
    for r in d["escape"].values():
        assert abs(r["steps_measured"] - r["pi/sqrt(a delta)"]) < 3
    assert d["critical_k_times_error_k200"] == pytest.approx(2 / 3, abs=0.02)


def test_closure_vector_model():
    d = load("th_closure.json")
    assert d["max_ward_violation"] < 1e-12
    assert d["N_times_err_at_1024"] == pytest.approx(-0.2471, abs=1e-3)


# ----------------------------------------------------------------------------- exact benchmarks (A6)

def test_q2_exact_identities():
    w = np.pi * (2 * np.arange(-50, 50) + 1) / 7.0
    G = T.q2_G_iw(w)
    assert np.allclose(G, 1 / (-1j * w - G), atol=1e-14)
    assert np.allclose(T.q2_kernel_eigs(w), (G**2).real, atol=1e-14)
    assert np.all((T.q2_kernel_eigs(w) > -1) & (T.q2_kernel_eigs(w) < 0))
    assert T.q2_G_tau(0.0, 10.0) == pytest.approx(0.5, abs=1e-12)
    assert T.q2_energy(400.0) == pytest.approx(T.Q2_E0, abs=1e-4)
    h = 1e-4
    assert T.q2_energy(3.0) == pytest.approx(-(T.q2_log_z(3 + h) - T.q2_log_z(3 - h)) / (2 * h), abs=1e-8)
    z = np.array([0.3, -1.5, 2.5]) + 0.02j
    assert np.allclose(T.q2_GR(z), 1 / (z - T.q2_GR(z)), atol=1e-13)
    assert T.b_conf(2) == pytest.approx(1 / np.pi) and T.b_conf(4) == pytest.approx((4 * np.pi) ** -0.25)


def test_large_q_formulae():
    for bj in (0.5, 5.0, 50.0):
        v = T.large_q_v(bj)
        assert np.pi * v / np.cos(np.pi * v / 2) == pytest.approx(bj, rel=1e-12)
    J, q, h = 3.0, 8, 1e-5
    dlz = (T.large_q_log_z(2 + h, J, q) - T.large_q_log_z(2 - h, J, q)) / (2 * h)
    assert T.large_q_energy(2.0, J, q) == pytest.approx(-dlz, rel=1e-7)


def test_high_T_series_against_solver():
    errs = []
    for b in (0.1, 0.2):
        s = solve(b, mult=(4,), M=2048, tol=1e-15)
        errs.append(abs(s.energy() - T.high_T_energy(b, 1.0, 4)))
    assert np.log2(errs[1] / errs[0]) == pytest.approx(5.0, abs=0.05)


def test_benchmark_production_numbers():
    d = load("th_benchmarks.json")
    for key in ("q2_slopes_10", "q2_slopes_50"):
        assert d[key]["G"] == pytest.approx(2.0, abs=0.03) and d[key]["E"] == pytest.approx(2.0, abs=0.03)
    e = [r["err"] for r in d["highT"]]
    assert np.log2(e[1] / e[0]) == pytest.approx(5.0, abs=0.05)
    qd = np.array(d["largeq_q_times_diff"])
    assert np.all(np.abs(qd + 0.345) < 0.01)
    assert d["largeq"][-1]["q2_logz_largeq"] == pytest.approx(3.24639, abs=1e-5)


# ----------------------------------------------------------------------------- Phi-derivable / matched action (A4, A5)

def test_matched_action_gradient_and_stationarity():
    q, beta, M = 4, 10.0, 512
    s = solve(beta, mult=(q,), M=M, tol=1e-14)
    G = s.G[0]
    assert np.max(np.abs(T.action_gradient(G, beta, 1.0, q))) < 1e-12
    rng = np.random.default_rng(0)
    Gp = G + 0.05 * np.sin(np.pi * s.tau / beta) * (1 + 0.3 * rng.standard_normal(M))
    g = T.action_gradient(Gp, beta, 1.0, q)
    for l in (3, 100, 256):
        e = np.zeros(M)
        e[l] = 1e-5
        fd = (T.action_LW(Gp + e, beta, 1.0, q) - T.action_LW(Gp - e, beta, 1.0, q)) / 2e-5
        assert fd == pytest.approx(g[l], rel=1e-4, abs=1e-9)


def test_matched_action_converges_to_logz():
    diffs = []
    for M in (1000, 2000):
        s = solve(10.0, mult=(4,), M=M, tol=1e-14)
        diffs.append(T.action_LW(s.G[0], 10.0, 1.0, 4) - s.log_z(improved=True))
    assert diffs[0] / diffs[1] == pytest.approx(4.0, rel=0.05)
    assert abs(diffs[1]) < 5e-6


def test_phi_and_variational_production_numbers():
    for r in load("th_phi.json")["rows"]:
        assert abs(r["diff_matched"]) < 1e-9
        assert abs(r["diff_sdlib"]) < 2e-6
    v = load("th_variational.json")["grids"]
    for M in ("1024", "4096"):
        assert v[M]["c2_measured"] == pytest.approx(v[M]["c2_predicted"], rel=2e-4)
        assert v[M]["c2_predicted"] == pytest.approx(-6.8600, abs=1e-3)
        assert v[M]["hessian_max_eig"] < 0
        assert v[M]["dE_slope"] == pytest.approx(-0.1952, abs=1e-3)
    assert abs(v["1024"]["sdlib_linear_defect"]) == pytest.approx(2.0e-5, rel=0.05)
    assert abs(v["4096"]["sdlib_linear_defect"]) < 1e-6


# ----------------------------------------------------------------------------- conformal limit (A7, A10)

def test_alphaG_production_numbers():
    d = load("th_alphaG.json")
    assert d["alpha_extrap_quadratic"] == pytest.approx(0.1872, abs=2e-4)
    assert abs(d["grid_shift"]) < 1e-6
    a = [r["alpha"] for r in d["rows"]]
    assert a[0] == pytest.approx(0.2034, abs=1e-4) and a[-1] == pytest.approx(0.18769, abs=1e-5)
    assert T.alpha_G_pade(4) == pytest.approx(0.1872, rel=0.01)


def test_conformal_spectral_function_and_f0_generator():
    beta = 50.0
    for tau in (5.0, 25.0):
        f = lambda w: T.rho_conf(w, beta) * np.exp(-np.logaddexp(w * tau, w * (tau - beta)))
        assert quad(f, -np.inf, np.inf, limit=500, epsabs=1e-13)[0] == pytest.approx(T.G_conf(tau, beta), rel=1e-9)
    tau = np.array([0.5, 3.0, 5.0])
    ratio = T.f0_generator(tau, 10.0) / (T.f0(2 * np.pi * tau / 10.0) * T.G_conf(tau, 10.0))
    assert np.allclose(ratio, 1.0, atol=1e-6)


def test_spectral_production_numbers():
    d = load("th_spectral.json")
    assert d["q2"]["converged"] and d["q2"]["max_err"] < 1e-3
    for r in d["q4"]:
        assert r["converged"] and abs(r["sum_rule"] - 1) < 1e-6
    assert d["bJc_times_extrap"] == pytest.approx(2 * 0.1872, abs=2e-3)


# ----------------------------------------------------------------------------- kernel = Jacobian = ladder (A8)

def test_kernel_production_numbers():
    d = load("th_kernel.json")
    assert d["jacobian_fd_rel_err"] < 1e-6
    assert d["k_min"] == pytest.approx(-1.3725143, abs=1e-6)
    assert d["max_abs_imag_eig_K"] < 1e-12 and d["k_max_nonzero"] < 0 and d["n_zero_modes"] == d["M"] // 2
    assert d["ift_rel_err"] < 1e-7
    assert d["neumann_growth_per_step"] == pytest.approx(abs(d["k_min"]), rel=1e-6)
    assert d["q2_eig_err"] < 1e-12
    assert d["q2_k_min"] == pytest.approx(d["q2_k_min_continuum"], abs=1e-5)


def test_kernel_blocks_small_grid():
    q, beta, M = 4, 5.0, 128
    s = solve(beta, mult=(q,), M=M, tol=1e-14)
    G = s.G[0]
    C, D = T.kernel_blocks(G, beta, 1.0, q)
    assert np.allclose(C, C.T) and np.linalg.eigvalsh(C).max() < 1e-12
    l, h = 17, 1e-6
    e = np.zeros(M)
    e[l] = h
    fd = (T.dyson_map(G + e, beta, 1.0, q) - T.dyson_map(G - e, beta, 1.0, q)) / (2 * h)
    assert np.allclose(fd, C[:, l] * D[l], atol=1e-8)


# ----------------------------------------------------------------------------- numbers exactly as printed on the slides

def _printed(value, text):
    """True if `value` rounds to the slide string `text` (fixed decimals or one-digit mantissa 'm e-k')."""
    if "e" in text:
        m, e = text.split("e")
        return abs(value / 10.0 ** int(e) - float(m)) <= 0.5 * 10.0 ** -(len(m.split(".")[1]) if "." in m else 0) + 1e-12
    nd = len(text.split(".")[1]) if "." in text else 0
    return abs(value - float(text)) <= 0.5 * 10.0**-nd + 1e-12


def test_slide_numbers_as_printed():
    toy, clo, phi = load("th_toy.json"), load("th_closure.json"), load("th_phi.json")
    var, ben, alp = load("th_variational.json"), load("th_benchmarks.json"), load("th_alphaG.json")
    ker, kc, spe = load("th_kernel.json"), load("th_kc.json"), load("th_spectral.json")
    num_stab, num_low = load("num_stability.json"), load("num_low_temperature.json")
    newton = [r for r in load("num_accelerators.json")["runs"]
              if r["beta"] == 1000 and r["method"] == "newton" and r["start"] == "free"][0]
    hc = {r["beta"]: r for r in kc["heuristic_check"]}
    g4 = var["grids"]
    checks = [  # (value, as printed, slide)
        (clo["G_inf"], "0.6180", "A2"), (clo["max_ward_violation"], "2e-14", "A2"),
        (clo["N_times_err_at_1024"], "-0.247", "A2"), (clo["N_times_err_at_1024"], "-0.25", "A11"),
        (toy["rates"]["0.5"]["measured"], "0.2064", "A3"), (toy["rates"]["0.9"]["measured"], "0.5727", "A3"),
        (toy["rates"]["0.5"]["predicted_3(G-1)"], "0.2065", "A3"),
        (toy["rates"]["0.9"]["predicted_3(G-1)"], "0.5729", "A3"),
        (toy["critical_k_times_error_k200"], "0.657", "A3"), (toy["escape"]["1.01"]["steps_measured"], "37", "A3"),
        (toy["escape"]["1.01"]["pi/sqrt(a delta)"], "38.5", "A3"),
        (phi["rows"][0]["E_formula"], "-0.0144773", "A4"), (phi["rows"][1]["E_formula"], "-0.0390228", "A4"),
        (phi["rows"][2]["E_formula"], "-0.0405539", "A4"),
        (phi["rows"][0]["diff_matched"], "-4e-11", "A4"), (phi["rows"][1]["diff_matched"], "-1e-11", "A4"),
        (phi["rows"][2]["diff_matched"], "-1e-12", "A4"), (phi["rows"][0]["diff_sdlib"], "3e-10", "A4"),
        (phi["rows"][1]["diff_sdlib"], "6e-8", "A4"), (phi["rows"][2]["diff_sdlib"], "1.5e-6", "A4"),
        (g4["1024"]["c2_predicted"], "-6.8600", "A5"), (g4["1024"]["c2_measured"], "-6.8608", "A5"),
        (g4["1024"]["hessian_max_eig"], "-0.011", "A5"), (-g4["1024"]["dE_slope"], "0.195", "A5"),
        (-g4["1024"]["sdlib_linear_defect"], "2e-5", "A5"), (-g4["4096"]["sdlib_linear_defect"], "4e-7", "A5"),
        (ben["q2_slopes_10"]["G"], "1.986", "A6"), (ben["q2_slopes_50"]["G"], "1.986", "A6"),
        (ben["q2_slopes_10"]["E"], "1.998", "A6"), (ben["q2_slopes_50"]["E"], "1.998", "A6"),
        (ben["highT_slope"], "4.89", "A6"), (ben["highT_slope_lowest"], "2.91", "A6"),
        (ben["largeq"][0]["q2_logz_largeq"], "3.2464", "A6"),
        (ben["largeq_q_times_diff"][0], "-0.352", "A6"), (ben["largeq_q_times_diff"][-1], "-0.344", "A6"),
        (T.b_conf(4), "0.5311", "A7"), (alp["rows"][0]["bJc"], "17.7", "A7"), (alp["rows"][0]["alpha"], "0.2034", "A7"),
        (alp["rows"][-1]["bJc"], "566", "A7"), (alp["rows"][-1]["alpha"], "0.1877", "A7"),
        (alp["alpha_extrap_quadratic"], "0.18723", "A7"), (-alp["grid_shift"], "7e-8", "A7"),
        (ker["jacobian_fd_rel_err"], "3.5e-8", "A8"), (ker["max_abs_imag_eig_K"], "7e-18", "A8"),
        (ker["k_min"], "-1.3725", "A8"), (ker["ift_rel_err"], "1.1e-9", "A8"),
        (ker["neumann_growth_per_step"], "1.3725", "A8"),
        (num_stab["threshold"]["dtau_0.0025"], "9.2", "A8"), (newton["residual"], "5e-12", "A8"),
        (kc["x_max"]["4"], "0.596", "A9"), (kc["x_max"]["6"], "0.466", "A9"), (kc["x_max"]["8"], "0.402", "A9"),
        (kc["x_opt"]["4"], "0.459", "A9"), (kc["x_opt"]["6"], "0.378", "A9"), (kc["x_opt"]["8"], "0.335", "A9"),
        (kc["roots_k1"]["4"][1], "3.7735", "A9"), (kc["roots_k1"]["4"][2], "5.6795", "A9"),
        (kc["roots_k1"]["4"][3], "7.6320", "A9"), (kc["edge"]["4"], "-2.356", "A9"), (kc["edge"]["6"], "-3.296", "A9"),
        (kc["edge"]["8"], "-3.975", "A9"), (kc["edge_inf"], "-8", "A9"),
        (hc[50]["measured"], "-1.670", "A9"), (hc[1000]["measured"], "-2.076", "A9"),
        (hc[10000]["measured"], "-2.184", "A9"), (kc["heuristic_a"], "0.26", "A9"),
        (abs(hc[50]["heuristic"] - hc[50]["measured"]), "0.007", "A9"),
        (abs(hc[3000]["heuristic"] - hc[3000]["measured"]), "3e-4", "A9"),
        (spe["q2"]["max_err"], "2.1e-6", "A10"), (spe["q4"][0]["bJc_times"], "0.3796", "A10"),
        (spe["q4"][1]["bJc_times"], "0.3758", "A10"), (spe["q4"][2]["bJc_times"], "0.3749", "A10"),
        (spe["bJc_times_extrap"], "0.3746", "A10"), (2 * T.ALPHA_G_MS[4], "0.3744", "A10"),
        (num_low["summary"]["c_from_E"]["value"], "0.396", "A11"), (num_low["S0_exact"], "0.2324", "A11"),
        (num_low["summary"]["c_from_E"]["value"], "0.4", "A11"),
        (kc["roots_k1"]["4"][1], "3.77", "A12"), (kc["roots_k1"]["4"][2], "5.68", "A12"),
    ]
    bad = [(s, t, v) for v, t, s in checks if not _printed(v, t)]
    assert not bad, bad
    assert not newton["physical"] and newton["converged"]
    assert [r["beta"] for r in spe["q4"]] == [50.0, 200.0, 800.0]
