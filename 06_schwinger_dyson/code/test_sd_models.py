"""Focused normalization, units, flavoured-IR, and reproducible slide checks."""
import json
from pathlib import Path

import numpy as np
import pytest
from tmcore import models

from sdlib import jacobian, jacobian_spectrum, solve
from sdmodels import (
    chord_log_slopes, gw_input, gw_melon_counts, gw_one_vs_three_dimensions,
    gw_second_moment, ir_dimensions, ir_factor, kt_center, kt_input,
    kt_melon_count, kt_moment_ratio, kt_second_moment, syk_input, weighted_energy,
)

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.parametrize("ranks", [(1, 1, 2), (1, 2, 2), (2, 2, 2), (2, 2, 3), (2, 3, 4), (3, 3, 3)])
def test_kt_exact_centered_moment_and_melon_count(ranks):
    spec = kt_input(ranks, g=0.37)
    model = models.kt(ranks, g=spec.g)
    assert kt_melon_count(ranks) == np.prod(ranks)
    assert spec.J**2 == pytest.approx(spec.g**2 * kt_melon_count(ranks))
    assert model.trace_per_dim() == pytest.approx(kt_center(ranks, g=spec.g))
    assert model.second_moment() == pytest.approx(kt_second_moment(ranks, g=spec.g), abs=1e-15)
    assert model.second_moment() / spec.n_maj == pytest.approx(spec.J**2 / 64 * kt_moment_ratio(ranks))
    assert kt_second_moment(ranks, g=spec.g, centered=False) == pytest.approx(
        model.second_moment() + model.trace_per_dim()**2
    )


@pytest.mark.parametrize("ranks", [(1,) * 6, (1, 2, 1, 2, 1, 1), (1, 1, 1, 2, 2, 2), (2,) * 6])
def test_gw_exact_moment_and_index_completions(ranks):
    spec = gw_input(ranks, g=0.31)
    model = models.gw(ranks=ranks, g=spec.g)
    assert spec.n_maj == model.n_maj
    assert gw_melon_counts(model) == spec.melon_loops
    np.testing.assert_allclose(spec.class_J2, spec.g**2 * np.asarray(gw_melon_counts(model)))
    np.testing.assert_allclose(np.asarray(spec.weights) * spec.class_J2, spec.J**2 / 4)
    assert model.second_moment() == pytest.approx(gw_second_moment(ranks, g=spec.g))
    assert model.second_moment() / spec.n_maj == pytest.approx(spec.J**2 / 64)


def test_tensor_units_and_common_rank_scaling():
    for build, ranks in [(kt_input, (2, 3, 4)), (gw_input, (1, 2, 1, 2, 1, 1))]:
        natural = build(ranks, J=1)
        doubled = build(tuple(2 * r for r in ranks), J=1)
        assert doubled.n_maj == 8 * natural.n_maj
        np.testing.assert_allclose(doubled.weights, natural.weights)
        assert doubled.g == pytest.approx(natural.g / np.sqrt(8))
        total_over_g = -3.1
        assert natural.energy_g_to_J(total_over_g) == pytest.approx(
            total_over_g * natural.g / natural.n_maj
        )
        assert natural.beta_g_to_J(0.4) == pytest.approx(0.4 / natural.g)


def test_flavoured_ir_dimensions_and_absent_branch():
    weights = gw_input((5, 5, 5, 6, 6, 6)).weights
    delta = ir_dimensions((1, 1, 1, 1), weights)
    np.testing.assert_allclose(delta, gw_one_vs_three_dimensions(1.2), atol=1e-11)
    assert delta.sum() == pytest.approx(1, abs=1e-12)
    amp = np.asarray(weights) * ir_factor(delta)
    np.testing.assert_allclose(amp, amp[0], atol=1e-12)
    merged = ir_dimensions((1, 3), (weights[0], 3 * weights[1]))
    np.testing.assert_allclose(merged, delta[:2], atol=1e-11)
    with pytest.raises(ValueError, match="interior"):
        ir_dimensions((1, 3), (1 / 13, 12 / 13))
    with pytest.raises(ValueError, match="sqrt"):
        gw_one_vs_three_dimensions(2)
    assert gw_one_vs_three_dimensions(1.5)[0] > 0.5


def test_flavoured_ir_near_existence_boundary():
    w0 = 0.100001
    ratio = np.sqrt((1 / w0 - 1) / 3)
    expected = gw_one_vs_three_dimensions(ratio)
    reduced = ir_dimensions((1, 3), (w0, 1 - w0))
    full = ir_dimensions((1, 1, 1, 1), (w0, *((1 - w0) / 3,) * 3))
    np.testing.assert_allclose(reduced, expected[:2], atol=1e-9)
    np.testing.assert_allclose(full, expected, atol=1e-9)
    with pytest.raises(ValueError, match="interior"):
        ir_dimensions((1, 3), (0.1, 0.9))


def test_unequal_solver_has_weighted_energy_and_reduced_class_equivalence():
    spec = gw_input((5, 5, 5, 6, 6, 6))
    full = solve(10, M=2048, tol=1e-12, **spec.solve_kwargs())
    reduced = solve(10, M=2048, mult=(1, 3), weights=(spec.weights[0], 3 * spec.weights[1]), tol=1e-12)
    assert full.converged and reduced.converged
    np.testing.assert_allclose(full.G[:2], reduced.G, atol=3e-11)
    assert full.energy() == pytest.approx(weighted_energy(full.G, 10, mult=spec.mult), abs=1e-13)
    assert full.energy() == pytest.approx(reduced.energy(), abs=1e-12)
    assert full.entropy(stable=True) == pytest.approx(reduced.entropy(stable=True), abs=1e-11)
    assert full.G_half()[0] < full.G_half()[1]


def test_invalid_dictionary_inputs():
    with pytest.raises(ValueError):
        kt_input((1, 2, 2.5))
    with pytest.raises(ValueError):
        gw_input((1, 1, 1, 0, 1, 1))
    with pytest.raises(ValueError):
        syk_input(3)


def test_dictionary_slide_data():
    data = json.loads((DATA / "mod_dictionary.json").read_text())
    for row in data["kt"]:
        assert row["moment_per_majorana"] == pytest.approx(
            kt_second_moment(row["ranks"], g=row["g"]) / row["n_maj"]
        )
        assert row["ratio_to_SD"] == pytest.approx(kt_moment_ratio(row["ranks"]))
    for row in data["gw"]:
        spec = gw_input(row["ranks"])
        np.testing.assert_allclose(row["weights"], spec.weights)
        np.testing.assert_allclose(row["class_J2"], spec.class_J2)
        assert row["ratio_to_SD"] == pytest.approx(1, abs=2e-14)


def test_syk_family_slide_values_and_exact_entropy():
    data = json.loads((DATA / "mod_syk_family.json").read_text())
    from tmcore.sd import zero_T_entropy

    targets = [-0.212206591, -0.040630270, -0.011363029, -0.003741730]
    for row, target in zip(data["rows"], targets):
        assert row["Delta"] == 1 / row["q"]
        assert row["E0"] == pytest.approx(target, abs=2e-9)
        assert row["S0_exact"] == pytest.approx(zero_T_entropy(row["q"]), abs=1e-13)
        assert abs(row["S0_fit"] - row["S0_exact"]) < 2e-6
        assert np.max(row["residuals"]) < 1e-12
        assert row["E0_grid_shift"] < 2e-9
        assert row["S0_grid_shift"] < 1e-6
    assert abs(data["rows"][0]["E0"] + 2 / (3 * np.pi)) < 1e-8


def test_kt_units_slide_values():
    data = json.loads((DATA / "mod_kt_units.json").read_text())
    targets = [-0.7071067811865476, -1.540352293, -1.939179380]
    for row, expected in zip(data["rows"], targets):
        assert row["E0_total"] == pytest.approx(expected, abs=2e-8)
        spec = kt_input(row["ranks"])
        assert row["g"] == pytest.approx(spec.g)
        assert row["E0_per_majorana"] == pytest.approx(row["E0_total"] / spec.n_maj)
        assert row["E0_moment_matched"] == pytest.approx(
            row["E0_per_majorana"] / np.sqrt(kt_moment_ratio(row["ranks"]))
        )
    np.testing.assert_allclose(data["rows"][0]["levels"], [-1 / np.sqrt(2), 0, 1 / np.sqrt(2)], atol=1e-12)
    assert data["rows"][0]["degeneracies"] == [1, 14, 1]
    assert round(data["rows"][1]["E0_moment_matched"], 5) == -0.06629


def test_gw_colour_channel_action():
    common = solve(20, M=256, tol=1e-13)
    coloured = solve(20, M=256, mult=(1, 1, 1, 1), tol=1e-13)
    v = np.cos(2 * np.pi * common.tau / common.beta)
    single = jacobian(common) @ v
    same = (jacobian(coloured) @ np.tile(v, 4)).reshape(4, -1)
    tracefree = np.array([v, -v, np.zeros_like(v), np.zeros_like(v)])
    different = (jacobian(coloured) @ tracefree.ravel()).reshape(4, -1)
    np.testing.assert_allclose(same, np.tile(single, (4, 1)), atol=1e-12)
    np.testing.assert_allclose(different[0], -single / 3, atol=1e-12)
    np.testing.assert_allclose(different[1], single / 3, atol=1e-12)
    np.testing.assert_allclose(different[2:], 0, atol=1e-12)


def test_gw_part3_reproduction_and_predicted_rate():
    data = json.loads((DATA / "mod_gw_channels.json").read_text())
    history = np.load(DATA / "mod_gw_channels.npz")["history"]
    reference = solve(data["beta"], M=data["M"], tol=1e-13)
    kmin = float(jacobian_spectrum(reference, k=1, which="SA")[0])
    assert kmin == pytest.approx(-1.3725173572, abs=2e-9)
    assert data["k_min"] == pytest.approx(kmin, abs=1e-10)
    prediction = 1 - data["mix"] * (1 + kmin / 3)
    assert data["predicted_rate"] == pytest.approx(prediction, abs=1e-12)
    assert data["measured_rate"] == pytest.approx(prediction, abs=3e-6)
    assert data["n_iter"] == 160
    assert data["asymmetry_at_160"] == pytest.approx(1.30e-13, abs=4e-16)
    assert history[-1, 1] == data["asymmetry_at_160"]
    assert history[-1, 2] < 1e-13 <= np.min(history[:-1, 2])
    assert data["energy"] == pytest.approx(-0.0401841620, abs=2e-10)
    assert data["colour_symmetric_deviation"] < 2e-15
    assert max(data["traceless_channel_error"], data["singlet_channel_error"]) < 1e-12


def test_unequal_gw_slide_data_and_measured_dimensions():
    data = json.loads((DATA / "mod_gw_unequal.json").read_text())
    spec = gw_input(data["ranks_ratio"])
    np.testing.assert_allclose(data["weights"], spec.weights)
    assert spec.n_maj == 665
    delta = ir_dimensions(spec.mult, spec.weights)
    np.testing.assert_allclose(data["Delta_IR"], delta, atol=1e-12)
    np.testing.assert_allclose(delta[:2], [0.4111838904, 0.1962720365], atol=1e-10)
    cache = np.load(DATA / "mod_gw_unequal.npz")
    slopes = chord_log_slopes(cache["tau"], cache["G"], float(cache["beta"]), window=data["fit_window"])
    np.testing.assert_allclose(data["fine_ir"]["Delta_fit"], slopes, atol=1e-12)
    np.testing.assert_allclose(slopes[:2], [0.4107381078, 0.1960685859], atol=1e-8)
    assert np.max(data["fine_ir"]["grid_shift"]) < 5e-9
    errors = [np.max(np.abs(np.asarray(row["Delta_fit"]) - delta)) for row in data["ir"]]
    assert np.all(np.diff(errors) < 0)
    assert 0 < np.max(np.abs(slopes - delta)) < 5e-4
    for row in data["high_temperature"]:
        assert row["energy"] == pytest.approx(row["leading"], rel=2e-5)
    for row in data["thermo"]:
        assert row["energy_grid_shift"] < 8e-8
        assert row["entropy_grid_shift"] < 3e-5
    row = next(r for r in data["thermo"] if r["beta"] == 20 and abs(r["ratio"] - 1.2) < 1e-10)
    assert row["energy"] == pytest.approx(-0.0395594547, abs=1e-9)
    assert row["entropy"] == pytest.approx(0.2539353675, abs=1e-8)
    assert data["extreme"]["weights"][0] < data["extreme"]["critical_weight"]
    assert data["extreme"]["energy"] == pytest.approx(-0.0313582440, abs=1e-9)


def test_weighted_improved_thermodynamic_derivative():
    spec = gw_input((5, 5, 5, 6, 6, 6))
    h = 0.005
    sols = [solve(beta, M=8192, tol=1e-13, **spec.solve_kwargs()) for beta in (10 - h, 10, 10 + h)]
    assert all(sol.converged for sol in sols)
    derivative = -(sols[2].log_z(improved=True) - sols[0].log_z(improved=True)) / (2 * h)
    assert derivative == pytest.approx(sols[1].energy(), abs=3e-8)
