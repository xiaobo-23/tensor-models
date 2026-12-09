"""
tests.py -- checks of the Schwinger-Dyson solvers and of the finite-N diagonalisation.

    python tests.py            # runs everything and prints one line per check (about two minutes)
    pytest tests.py            # the same checks under pytest

Every number quoted in the slides is either checked here or produced by make_figures.py.
"""
import itertools
import math
import time
import numpy as np
from scipy import integrate

import syk_sd as sd
import syk_sd_real as sdr
import finite_n as fn


# ============================================================ imaginary-time solver
def test_transform_pair_is_exact():
    g = sd.MatsubaraGrid(beta=7.0, M=512)
    f = np.random.default_rng(0).normal(size=512)
    assert np.allclose(g.to_time(g.to_freq(f)), f, atol=1e-12)
    # the free propagator G_0(tau) = 1/2 transforms to i / (lattice frequency), exactly
    assert np.allclose(g.to_freq(np.full(512, 0.5)), 1j / g.w_lat, atol=1e-12)


def test_q2_against_exact_solution():
    """q = 2 is a random-hopping model: semicircular density of states of half-width 2J."""
    beta, J, M = 20.0, 1.0, 2**14
    s = sd.solve(beta, J=J, q=2, M=M)
    rho = lambda w: np.sqrt(4 * J**2 - w**2) / (2 * np.pi * J**2)
    for x in (0.1, 0.25, 0.5):
        tau = x * beta
        exact, _ = integrate.quad(lambda w: rho(w) * np.exp(-tau * w) / (1 + np.exp(-beta * w)), -2 * J, 2 * J)
        assert abs(np.interp(tau, s.grid.tau, s.G_tau) - exact) < 2e-6
    th = sd.richardson(beta, J=J, q=2, M=M)
    E_exact, _ = integrate.quad(lambda w: -0.5 * rho(w) * w * np.tanh(beta * w / 2), 0, 2 * J)
    logZ_exact, _ = integrate.quad(lambda w: rho(w) * (beta * w / 2 + np.log1p(np.exp(-beta * w))), 0, 2 * J)
    assert abs(th["E"] - E_exact) < 1e-8 and abs(th["logZ"] - logZ_exact) < 1e-8


def test_energy_is_minus_dlogZ_dbeta():
    """Holds on the grid (fixed M), because the discrete equations extremise the discrete action."""
    beta, M, h = 12.0, 4096, 1e-4
    E = sd.thermodynamics(sd.solve(beta, M=M, tol=1e-14))["E"]
    lp = sd.thermodynamics(sd.solve(beta + h, M=M, tol=1e-14))["logZ"]
    lm = sd.thermodynamics(sd.solve(beta - h, M=M, tol=1e-14))["logZ"]
    assert abs(E + (lp - lm) / (2 * h)) < 1e-8


def test_high_temperature_limit():
    """E/N -> -beta J^2 / 64 and S/N -> (1/2) log 2 - beta^2 J^2 / 128  (second moment of H)."""
    beta = 0.02
    th = sd.thermodynamics(sd.solve(beta, M=1024))
    assert abs(th["E"] / (-beta / 64) - 1) < 1e-3
    assert abs((0.5 * math.log(2) - th["S"]) / (beta**2 / 128) - 1) < 1e-2


def test_discretisation_error_is_second_order():
    E = [sd.thermodynamics(sd.solve(20.0, M=M))["E"] for M in (1024, 2048, 4096)]
    ratio = (E[0] - E[1]) / (E[1] - E[2])
    assert abs(ratio - 4.0) < 0.2


def test_low_temperature_constants():
    """E_0 = -0.04063 J,  S_0 = 0.2324 (exact formula),  S = S_0 + gamma T with gamma = 0.396 / J."""
    betas = np.array([100.0, 200.0, 400.0])
    th = [sd.richardson(b, M=int(2**14 * b / 100)) for b in betas]
    T, S, E = 1 / betas, np.array([t["S"] for t in th]), np.array([t["E"] for t in th])
    c2, gamma, S0 = np.polyfit(T, S, 2)                       # S = S0 + gamma T + c2 T^2
    E0 = (4 * E[2] - E[1]) / 3                                # E = E0 + (gamma/2) T^2 + ...
    assert abs(S0 - sd.zero_temperature_entropy(4)) < 1e-5
    assert abs(sd.zero_temperature_entropy(4) - 0.232424) < 1e-6
    assert abs(gamma - 0.396) < 2e-3
    assert abs(E0 + 0.040630) < 2e-6


def test_conformal_limit():
    assert abs(sd.conformal_b(4) - (4 * np.pi) ** -0.25) < 1e-14
    dev = []
    for beta in (100.0, 400.0):
        s = sd.solve(beta, M=2**16)
        mid = s.grid.M // 2
        dev.append(1 - s.G_tau[mid] / sd.conformal_G(s.grid.tau[mid], beta))
    assert 0 < dev[1] < dev[0] < 0.05                         # approaches G_c from below, slowly
    assert 3.0 < dev[0] / dev[1] < 5.0                        # leading correction ~ 1 / (beta J)


def test_ladder_kernel():
    assert abs(sd.kernel_eigenvalue(2.0) - 1.0) < 1e-12                       # h = 2: reparametrisations
    assert abs(sd.kernel_eigenvalue(0.5) + 0.75 * np.pi) < 1e-12              # edge of the continuum
    assert np.allclose(sd.operator_dimensions(4, 5), [2.0, 3.7735, 5.6795, 7.6320, 9.6040], atol=2e-4)


def test_stability_of_the_iteration():
    """Linearised map: all eigenvalues negative, lowest one in (-3 pi / 4, 0); x = 1 fails below T ~ J/10."""
    low = []
    for beta in (5.0, 20.0, 100.0):
        ev = sd.iteration_kernel(sd.solve(beta, M=1024), parity=+1)
        assert ev[-1] < 1e-9 and ev[0] > -0.75 * np.pi
        low.append(ev[0])
    assert low[0] > -1.0 > low[1] > low[2]

    def undamped(beta, steps=400, M=1024):                    # x = 1, no safeguard
        g = sd.MatsubaraGrid(beta, M)
        G_tau, res = np.full(M, 0.5), []
        for _ in range(steps):
            G_w = 1j * (1.0 / (-1j * g.w_lat - g.to_freq(G_tau**3))).imag
            new = g.to_time(G_w).real
            res.append(np.abs(new - G_tau).max())
            G_tau = new
        return res[-1]
    assert undamped(5.0) < 1e-12 and undamped(20.0) > 1e-3
    h = []
    sd.solve(2000.0, M=2**17, history=h)                      # x = 1/2: monotonic, no halving needed
    assert all(b <= a for a, b in zip(h[:-1], h[1:])) and len(h) < 100


def test_gurau_witten_colours_converge_to_syk():
    for beta in (5.0, 100.0):
        ref = sd.solve(beta, M=2048)
        grid, G, it, res = sd.solve_colored(beta, M=2048)     # four different starting functions
        assert np.abs(G - ref.G_tau[None, :]).max() < 1e-10


def test_unconstrained_colour_equations_have_a_spurious_solution():
    """If G_c(tau) = G_c(beta - tau) is not imposed, the colour-symmetric solution of the four-colour
    equations is an unstable fixed point for beta J >~ 21: colour-asymmetric, tau-odd perturbations are
    multiplied by 1 + x (|k_odd| / 3 - 1) per step, and the iteration ends at another solution."""
    def unconstrained(beta, M=2048, x=0.25, steps=2000):
        g = sd.MatsubaraGrid(beta, M)
        ref = sd.solve(beta, M=M)
        seed = 1e-6 * np.array([1, -1, -1, 1])[:, None] * np.cos(np.pi * g.tau / beta)[None, :]
        G = ref.G_tau[None, :] + seed                         # tau-odd, colour-asymmetric perturbation
        G_w, odd = g.to_freq(G), []
        for _ in range(steps):
            Sig = np.array([np.prod(np.delete(G, c, axis=0), axis=0) for c in range(4)])
            new = 1.0 / (-1j * g.w_lat - g.to_freq(Sig))      # no projection
            res = np.linalg.norm(new - G_w) / np.linalg.norm(G_w)
            G_w = (1 - x) * G_w + x * new
            G = g.to_time(G_w).real
            odd.append(np.abs(0.5 * (G - G[:, ::-1])).max())
        k_odd = sd.iteration_kernel(ref, parity=-1)[0]
        return res, np.array(odd), 1 + x * (abs(k_odd) / 3 - 1)
    res, odd, factor = unconstrained(10.0)                    # stable: the perturbation dies out
    assert factor < 1 and abs((odd[40] / odd[20]) ** 0.05 - factor) < 1e-3 and odd[-1] < 1e-12
    res, odd, factor = unconstrained(30.0)                    # unstable: a different fixed point is reached
    assert factor > 1 and abs((odd[40] / odd[20]) ** 0.05 - factor) < 1e-3
    assert res < 1e-12 and odd[-1] > 0.1
    try:                                                      # the library routine with the safeguard on: stalls
        sd.solve_colored(100.0, M=2048, majorana=False, max_iter=2000)
        raise AssertionError("expected no convergence")
    except RuntimeError:
        pass


# ============================================================ real-frequency solver
def test_real_frequency_solution():
    beta = 20.0
    r = sdr.solve_real(beta)
    dw = r.w[1] - r.w[0]
    assert abs(r.rho.sum() * dw - 1.0) < 1e-5                                  # sum rule
    assert np.abs(r.rho[1:] - r.rho[1:][::-1]).max() < 1e-8                    # rho(w) = rho(-w)
    m = sd.solve(beta, M=2**14)
    taus = beta * np.array([0.05, 0.25, 0.5])
    G_cont = sdr.G_tau_from_rho(r.w, r.rho, beta, taus)
    assert np.abs(G_cont - np.interp(taus, m.grid.tau, m.G_tau)).max() < 1e-5  # same G(tau) as Matsubara


def test_spectral_function_scaling():
    """rho(w) sqrt(J T) -> conformal scaling function of w/T; rho_c(0) sqrt(J T) = 0.5002."""
    assert abs(sdr.rho_conformal(0.0, 1.0) - 0.5002) < 1e-4
    r = sdr.solve_real(200.0)
    for x in (0.0, 1.0, 5.0):
        val = np.interp(x / 200.0, r.w, r.rho) * math.sqrt(1 / 200.0)
        assert abs(val / (sdr.rho_conformal(x / 200.0, 200.0) * math.sqrt(1 / 200.0)) - 1) < 0.02


# ============================================================ finite-N diagonalisation
def _full_spectrum(H):
    return np.linalg.eigvalsh(H.toarray() if hasattr(H, "toarray") else H)


def test_block_diagonalisation_reproduces_the_full_spectrum():
    for model in (fn.kt_model(2), fn.syk_model(12, seed=3)):
        H, chi, labels = fn.hamiltonian(model)
        blocks = fn.diagonalize(H, labels)
        E_blocks = np.sort(np.concatenate([E for _, E, _ in blocks]))
        assert np.allclose(E_blocks, _full_spectrum(H), atol=1e-12)


def test_majorana_algebra():
    for n, slot in ((8, None), (27, fn.kt_model(3)["slot"])):
        gam, nq = fn.majorana_operators(n, slot)
        for a, b in ((0, 0), (0, 1), (n - 1, n - 1), (n - 1, 2), (3, n - 2)):
            anti = gam[a] @ gam[b] + gam[b] @ gam[a]
            assert abs(anti - 2 * (a == b) * np.eye(2**nq)).max() < 1e-12


def _commutator_norm(H, Q):
    C = H @ Q - Q @ H
    return abs(C).max() if C.nnz else 0.0


def test_tensor_model_symmetries():
    """[H, Q] = 0 for the generators Q = i sum chi chi of the O(N) rotations acting on one index."""
    for N in (2, 3):
        H, chi, _ = fn.hamiltonian(fn.kt_model(N))
        idx = lambda a, b, c: a * N * N + b * N + c
        rng = range(N)
        gens = [sum(2j * chi[idx(0, b, c)] @ chi[idx(1, b, c)] for b in rng for c in rng),
                sum(2j * chi[idx(a, 0, c)] @ chi[idx(a, 1, c)] for a in rng for c in rng),
                sum(2j * chi[idx(a, b, 0)] @ chi[idx(a, b, 1)] for a in rng for b in rng)]
        if N == 3:
            gens.append(sum(2j * chi[idx(0, b, c)] @ chi[idx(2, b, c)] for b in rng for c in rng))
        assert max(_commutator_norm(H, Q) for Q in gens) < 1e-12
        assert abs(H - H.conj().T).max() < 1e-14 and abs(H.diagonal().sum()) < 1e-10
    # Gurau-Witten, n = 2: one O(2) for each pair of colours
    H, chi, _ = fn.hamiltonian(fn.gw_model(2))
    idx = lambda col, i, j, k: col * 8 + i * 4 + j * 2 + k
    position = {(0, 1): (0, 0), (0, 2): (1, 0), (0, 3): (2, 0), (1, 2): (1, 1), (1, 3): (2, 1), (2, 3): (2, 2)}
    for (c1, c2), (p1, p2) in position.items():
        Q = 0
        for col, p in ((c1, p1), (c2, p2)):
            for u, v in itertools.product(range(2), repeat=2):
                t0, t1 = [u, v], [u, v]
                t0.insert(p, 0)
                t1.insert(p, 1)
                Q = Q + 2j * chi[idx(col, *t0)] @ chi[idx(col, *t1)]
        assert _commutator_norm(H, Q) < 1e-12


def test_second_moments():
    """Tr H^2 / (dim N_M) = (J^2/64) * f:  f = 1 - 3/N^2 + 2/N^3 (KT),  1 (GW),  (N-1)(N-2)(N-3)/N^3 (SYK, mean)."""
    m2 = lambda H: (abs(H.data) ** 2).sum() / H.shape[0] if hasattr(H, "data") and not isinstance(H, np.ndarray) \
        else (abs(H) ** 2).sum() / H.shape[0]
    for N in (2, 3):
        H, _, _ = fn.hamiltonian(fn.kt_model(N))
        assert abs(m2(H) / N**3 * 64 - (1 - 3 / N**2 + 2 / N**3)) < 1e-12
    H, _, _ = fn.hamiltonian(fn.gw_model(2))
    assert abs(m2(H) / 32 * 64 - 1) < 1e-12
    N, vals = 12, []
    for seed in range(200):
        H, _, _ = fn.hamiltonian(fn.syk_model(N, seed=seed))
        vals.append(m2(H) / N * 64)
    f = (N - 1) * (N - 2) * (N - 3) / N**3
    assert abs(np.mean(vals) - f) < 4 * np.std(vals) / math.sqrt(len(vals))


def test_two_point_function_identities():
    """G(0) = 1/2, G(tau) = G(beta - tau), all Majoranas equivalent, and q E / N = dG/dtau at tau = 0+."""
    beta, eps = 4.0, 1e-6
    x = np.array([0.0, eps, 0.3, 0.5, 0.7, 1.0])
    for model in (fn.kt_model(3), fn.gw_model(2)):
        H, chi, labels = fn.hamiltonian(model)
        blocks = fn.diagonalize(H, labels)
        nm = model["n_majorana"]
        G = np.array([fn.two_point(blocks, chi[m], [beta], x)[0] for m in (0, nm // 2, nm - 1)])
        assert np.abs(G[:, 0] - 0.5).max() < 1e-12 and np.abs(G[:, 2] - G[:, 4]).max() < 1e-12
        assert np.abs(G - G[0]).max() < 1e-12                 # includes the Majorana represented by Z..Z (KT, N = 3)
        E = fn.thermodynamics(blocks, nm, [1 / beta])["E"][0]
        slope = (G[0, 1] - G[0, 0]) / (eps * beta)
        assert abs(slope - 4 * E) < 1e-5


def test_exact_ground_states_of_the_smallest_tensor_models():
    """Exact values found here: KT, N = 2: E_0 = -2 g;  GW, n = 2: E_0 = -sqrt(7) J  (g = J / 2^(3/2))."""
    H, chi, labels = fn.hamiltonian(fn.kt_model(2))
    g = 1.0 / 2**1.5
    assert abs(fn.ground_energy(fn.diagonalize(H, labels)) + 2 * g) < 1e-12
    H, chi, labels = fn.hamiltonian(fn.gw_model(2))
    assert abs(fn.ground_energy(fn.diagonalize(H, labels)) + math.sqrt(7.0)) < 1e-10


def test_finite_n_approaches_large_n_at_high_temperature():
    """At beta J = 1 the three finite systems agree with the SD solution to within a few per cent."""
    beta = 1.0
    ref = sd.solve(beta, M=4096)
    G_sd = np.interp(0.5 * beta, ref.grid.tau, ref.G_tau)
    vals = {}
    for name, model in (("KT", fn.kt_model(3)), ("GW", fn.gw_model(2))):
        H, chi, labels = fn.hamiltonian(model)
        vals[name] = fn.two_point(fn.diagonalize(H, labels), chi[0], [beta], [0.5])[0, 0]
    syk = []
    for seed in range(20):
        H, chi, labels = fn.hamiltonian(fn.syk_model(16, seed=seed))
        blocks = fn.diagonalize(H, labels)
        syk.append(np.mean([fn.two_point(blocks, chi[m], [beta], [0.5])[0, 0] for m in (0, 5, 10, 15)]))
    vals["SYK"] = np.mean(syk)
    for name, v in vals.items():
        assert abs(v / G_sd - 1) < 0.02, (name, v, G_sd)


# ============================================================ runner
if __name__ == "__main__":
    tests = [(name, f) for name, f in sorted(globals().items()) if name.startswith("test_") and callable(f)]
    t_all, failed = time.time(), 0
    for name, f in tests:
        t0 = time.time()
        try:
            f()
            status = "ok"
        except AssertionError as err:
            status, failed = f"FAILED {err}", failed + 1
        print(f"{name:62s} {status:8s} [{time.time() - t0:5.1f}s]", flush=True)
    print(f"{len(tests) - failed}/{len(tests)} checks passed in {time.time() - t_all:.0f}s")
    raise SystemExit(1 if failed else 0)
