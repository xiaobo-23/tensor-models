"""Focused solver checks plus cached quantitative claims in section B."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad

from tmcore import sd
from sdlib import (MatsubaraGrid, _hermitian_jacobian, jacobian, jacobian_spectrum,
                   pade, scan, sd_map, solve, solve_real)

DATA = Path(__file__).resolve().parents[1] / "data"


def cached(name):
    return json.loads((DATA / name).read_text())


@pytest.mark.parametrize("mult", [(4,), (1, 1, 1, 1), (2, 2)])
def test_default_weights_reproduce_tmcore(mult):
    a = solve(20, M=2048, mult=mult, tol=1e-12)
    b = sd.solve_sd(20, M=2048, mult=mult, tol=1e-12)
    assert a.converged and b.converged
    np.testing.assert_allclose(a.G, b.G, atol=1e-12, rtol=0)
    np.testing.assert_allclose(a.Gw, b.Gw, atol=1e-12, rtol=0)
    assert abs(a.energy() - b.energy()) < 1e-12
    assert abs(a.log_z() - b.log_z()) < 1e-12
    assert abs(a.entropy() - b.entropy()) < 1e-12


@pytest.mark.parametrize("method", ["plain", "linear", "adaptive", "anderson", "newton"])
def test_methods_reach_same_saddle(method):
    ref = solve(2, M=256, tol=1e-13)
    sol = solve(2, M=256, method=method, tol=1e-11, maxiter=1000)
    assert sol.converged
    assert sol.history.size and sol.info["n_map"] >= 1
    np.testing.assert_allclose(sol.G, ref.G, atol=1e-9, rtol=0)


def test_weighted_thermodynamics_and_per_class_tail():
    weights = np.array([1, 4, 4, 4]) / 13
    sol = solve(0.1, mult=(1, 1, 1, 1), weights=weights, M=1024, tol=1e-13)
    np.testing.assert_allclose(sol.couplings_squared, 1 / (4 * weights))
    np.testing.assert_allclose(sol.diagnostics()["sigma_zero_plus"], 1 / (32 * weights))
    assert abs(sol.energy() / (-0.1 / 64) - 1) < 0.002
    h = 0.0001
    lo = solve(3 - h, mult=sol.mult, weights=weights, M=4096, tol=1e-13)
    hi = solve(3 + h, mult=sol.mult, weights=weights, M=4096, tol=1e-13)
    mid = solve(3, mult=sol.mult, weights=weights, M=4096, tol=1e-13)
    assert abs(-(hi.log_z() - lo.log_z()) / (2 * h) - mid.energy()) < 2e-7
    assert abs(mid.log_z(stable=True) - mid.log_z()) < 1e-12


@pytest.mark.parametrize("weights", [None, np.array([1, 4, 4, 4]) / 13])
def test_full_colour_jacobian_is_map_derivative(weights):
    sol = solve(10, mult=(1, 1, 1, 1), weights=weights, M=128, tol=1e-13)
    rng = np.random.default_rng(7)
    v = rng.normal(size=sol.G.shape)
    eps = 2e-6
    kw = dict(grid=sol.grid, J=sol.J, mult=sol.mult, weights=sol.weights)
    fd = (sd_map(sol.G + eps * v, **kw) - sd_map(sol.G - eps * v, **kw)) / (2 * eps)
    np.testing.assert_allclose(jacobian(sol) @ v.ravel(), fd.ravel(), atol=2e-9, rtol=2e-6)
    H = _hermitian_jacobian(sol)
    a, b = rng.normal(size=(2, H.shape[0]))
    assert abs(a @ (H @ b) - b @ (H @ a)) < 1e-11


def test_physical_spectrum_and_colour_channels():
    sol = solve(20, M=64, tol=1e-13)
    K = jacobian(sol)
    full = np.linalg.eigvals(K.matmat(np.eye(sol.M)))
    ev = jacobian_spectrum(sol)
    assert max(abs(full.imag)) < 1e-12
    np.testing.assert_allclose(np.sort(full.real)[:sol.M // 2], ev, atol=1e-12)
    assert ev.min() < -1 and ev.max() < 0
    gw = solve(20, M=64, mult=(1, 1, 1, 1), tol=1e-13)
    sym = jacobian_spectrum(gw, channel="symmetric")
    tr = jacobian_spectrum(gw, channel="traceless")
    np.testing.assert_allclose(sym, ev, atol=1e-12)
    np.testing.assert_allclose(tr, -sym[::-1] / 3, atol=1e-12)
    free = solve(2, J=0, M=8)
    np.testing.assert_array_equal(jacobian_spectrum(free, k=2),
                                  jacobian_spectrum(free))


def test_q2_exact_frequency_limit_and_rate():
    sol = solve(20, mult=(2,), M=8192, tol=1e-13)
    w = sol.wn
    exact = 2j * np.sign(w) / (np.sqrt(w**2 + 4) + np.abs(w))
    keep = abs(w) < 2
    np.testing.assert_allclose(sol.Gw[0, keep], exact[keep], atol=2e-7, rtol=0)
    smallest = jacobian_spectrum(sol, k=1, which="SA")[0]
    assert abs(smallest + abs(sol.Gw[0, 0])**2) < 1e-11
    assert -1 < smallest < 0


def test_continuation_and_validation():
    seq = scan([4, 2], M=256, tol=1e-12)
    assert [s.beta for s in seq] == [2, 4]
    assert all(s.converged for s in seq)
    sol = solve(4, M=256, init_kind="conformal", tol=1e-12)
    np.testing.assert_allclose(sol.G, seq[-1].G, atol=1e-10)
    for kw in (dict(weights=[0]), dict(weights=[0.7]), dict(mult=(3,)), dict(M=33)):
        with pytest.raises(ValueError):
            solve(2, **kw)


def test_midpoint_transform_and_free_solution():
    grid = MatsubaraGrid(7, 64)
    x = np.random.default_rng(1).normal(size=(2, 64))
    np.testing.assert_allclose(grid.w2t(grid.t2w(x)), x, atol=1e-14)
    sol = solve(50, J=0, M=128)
    np.testing.assert_allclose(sol.G, 0.5, atol=1e-14)
    assert sol.energy() == 0
    assert sol.entropy() == 0.5 * np.log(2)


def test_improved_tail_q2_against_exact_entropy():
    beta = 10
    def integrand(w):
        x = beta*w/2
        rho = np.sqrt(max(0, 4-w*w))/(2*np.pi)
        return 0.5*rho*(np.logaddexp(x, -x)-x*np.tanh(x))
    exact = quad(integrand, -2, 2, epsabs=1e-13, points=[0])[0]
    coarse = solve(beta, mult=(2,), M=500, tol=1e-13)
    fine = solve(beta, mult=(2,), M=1000, tol=1e-13)
    extrap = (4*fine.entropy(improved=True)-coarse.entropy(improved=True))/3
    assert abs(extrap-exact) < 2e-6
    assert abs(fine.entropy(improved=True)-exact) < abs(fine.entropy()-exact)
    np.testing.assert_allclose(fine.sigma_second_derivative_zero(), [0.5], atol=1e-14)


def test_improved_weighted_tail_and_thermodynamic_derivative():
    weights = np.array([25, 108])/133
    kw = dict(mult=(1, 3), weights=weights, M=8192, tol=1e-13)
    h = 0.001
    lo, mid, hi = [solve(10+x, **kw) for x in (-h, 0, h)]
    derivative = -(hi.log_z(improved=True)-lo.log_z(improved=True))/(2*h)
    assert abs(derivative-mid.energy()) < 2e-7
    assert abs(mid.entropy(cut=0.125, improved=True)-mid.entropy(cut=0.25, improved=True)) < 1e-7
    assert mid.diagnostics()["physical_per_class"].all()


def test_real_frequency_and_pade_contract():
    real = solve_real(10, N=2**14, dt=0.1, tol=1e-9)
    imag = solve(10, M=4096, tol=1e-12)
    assert real.converged
    assert abs(real.rho().sum()*real.grid.dw-1) < 2e-5
    tau = [1, 2.5, 5]
    np.testing.assert_allclose(real.euclidean(tau), np.interp(tau, imag.tau, imag.G[0]), atol=2e-6)
    z = 1j*np.arange(1, 9)
    points = np.linspace(-2, 2, 20)+0.01j
    np.testing.assert_allclose(pade(z, 1/(z+0.5j), points), 1/(points+0.5j), atol=1e-12)


def test_cached_stability_and_mixing_numbers():
    r = cached("num_stability.json")
    assert abs(r["threshold"]["dtau_0.0025"]-9.198456) < 1e-6
    assert abs(r["threshold"]["dtau_0.005"]-r["threshold"]["dtau_0.0025"]) < 4e-6
    assert all(v["converged"] and v["k_min"] < 0 for v in r["spectra"])
    for v in r["spectra"]:
        if v["q"] == 2:
            assert abs(v["k_min"]-v["k_min_discrete_exact"]) < 1e-9
            assert abs(v["k_min"]-v["k_min_continuum"]) < 2e-5
    low = next(v for v in r["spectra"] if v["q"] == 4 and v["beta"] == 10000)
    assert abs(low["k_min"]+2.1844146518) < 1e-8
    m = r["mixing"]
    assert abs(m["x_optimal"]-0.5237733711) < 1e-9
    assert abs(m["x_stable_max"]-0.7096176412) < 1e-9
    assert max(abs(v["predicted"]-v["measured"]) for v in m["runs"]) < 0.005
    assert abs(r["conformal"]["x_stable_max"]-0.5959130217) < 1e-9
    assert abs(r["conformal"]["x_optimal"]-0.4591163238) < 1e-9
    assert abs(r["conformal"]["optimal_rate"]-0.5408836762) < 1e-9
    assert r["theory_comparison"]["q4_principal_max_abs_difference"] < 1e-12
    assert r["theory_comparison"]["q2_principal_max_abs_difference"] < 1e-12


def test_cached_accelerators_and_starts():
    r = cached("num_accelerators.json")
    assert all(v["converged"] for v in r["runs"]+r["starts"])
    failed_physics = [v for v in r["runs"] if not v["physical"]]
    assert [(v["beta"], v["method"]) for v in failed_physics] == [(1000, "newton")]
    assert all(v["converged"] and v["physical"] for v in r["newton_guarded"]+r["starts"])
    assert [v["n_iter"] for v in r["newton_guarded"]] == [3, 4, 4, 4]
    assert [v["n_map"] for v in r["newton_guarded"]] == [23, 58, 61, 62]
    assert [v["n_iter"] for v in r["runs"] if v["method"] == "linear"] == [18, 25, 36, 43]
    assert [v["n_iter"] for v in r["runs"] if v["method"] == "anderson"] == [13, 16, 25, 55]
    assert [v["n_iter"] for v in r["runs"] if v["method"] == "newton"] == [5, 7, 37, 30]
    assert [v["n_map"] for v in r["runs"] if v["method"] == "newton"] == [39, 56, 271, 196]
    conformal = [v for v in r["starts"] if v["start"] == "conformal"][-1]
    cold = [v for v in r["starts"] if v["start"] == "free"][-1]
    assert conformal["n_iter"] == 16 < cold["n_iter"]
    assert all(v["wall"] > 0 and v["n_map"] >= v["n_iter"] for v in r["runs"])


def test_adaptive_halves_on_growth_and_minimal_slide_solver():
    base = solve(20, M=512, tol=1e-13)
    adaptive = solve(20, M=512, method="adaptive", mix=1, init=base.G*(1+1e-3),
                     tol=1e-9, maxiter=500)
    assert adaptive.converged and min(adaptive.info["mix_history"]) < 1
    slide = (DATA.parent / "slides" / "sd_numerics.tex").read_text()
    example = slide.split(r"\begin{verbatim}", 1)[1].split(r"\end{verbatim}", 1)[0]
    namespace = {}
    exec(compile(example, "minimal_sd_slide", "exec"), namespace)
    reference = solve(20, M=4096, tol=1e-12)
    assert abs(namespace["E"]-reference.energy()) < 1e-10
    np.testing.assert_allclose(namespace["G"], reference.G, atol=1e-9)


def test_cached_error_budget_and_low_temperature():
    errors = cached("num_errors.json")
    for b in errors["budgets"]:
        e = np.array([r["abs_error"] for r in b["grids"]])
        assert e[-1, 0] < e[0, 0]/100
        assert e[-1, 1] < e[0, 1]/100
        fine = b["grids"][-1]
        assert abs(fine["values"][1]-b["reference"][1]) < abs(fine["values_default"][1]-b["reference"][1])
        tol = next(r for r in b["tolerances"] if r["tol"] == 1e-10)
        assert max(tol["abs_error"]) < 3e-9
    low = cached("num_low_temperature.json")
    s = low["summary"]
    assert abs(s["E0"]["value"]+0.04063027) < 2e-9
    assert abs(s["S0"]["value"]-low["S0_exact"]) < s["S0"]["envelope"] < 5e-6
    assert abs(s["c_from_E"]["value"]-0.3959365) < 1e-6
    assert s["c_from_E"]["envelope"] < 3e-4
    assert abs(s["c_from_S"]["value"]-s["c_from_E"]["value"]) < s["c_from_S"]["envelope"]
    assert low["rows"][-1]["beta"] == 10000
    assert max(v["M"] for r in low["rows"] for v in r["levels"]) == 2000000
    assert low["peak_rss_MiB"] < 8192
    assert low["wall"] < 600


def test_cached_real_frequency_numbers():
    r = cached("num_real_frequency.json")
    assert abs(r["sum_rule"]-1) < 2e-7
    assert r["min_rho"] > -2e-9
    assert r["max_dG"] < 1e-7
    clean = next(v for v in r["rows"] if v["n"] == 64 and v["noise"] == 0)
    noisy = next(v for v in r["rows"] if v["n"] == 64 and v["noise"] == 1e-8)
    assert 2e-5 < clean["L1"] < 3e-5
    assert 0.006 < noisy["L1"] < 0.007
