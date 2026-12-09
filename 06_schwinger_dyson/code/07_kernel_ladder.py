"""Jacobian of the SD map = ladder kernel (q = 4, beta J = 20, dense M = 1024 grid, sdtheory.dyson_map).

1. kernel_blocks (C diag D, C_kl = dF_k/dSigma_l) equals the finite-difference Jacobian of dyson_map.
2. Its spectrum is real and <= 0 (similar to D^1/2 C D^1/2); k_min below -1 for beta J > 9.198 (numerics).
3. Implicit-function theorem: dG*/dJ^2 = (1 - K)^{-1} dF/dJ^2 = (1 - K)^{-1} C G^{q-1} matches two solves.
4. Ladder (Neumann) series sum_n K^n dF/dJ^2 diverges geometrically like |k_min|^n when |k_min| > 1,
   while the resummed (1 - K)^{-1} exists because 1 - k >= 1.
5. q = 2: grid eigenvalues on reflection-even modes are J^2 G_d(i w_n)^2 (discrete propagator), in (-1, 0).
Outputs: ../data/th_kernel.json.
"""
import json
from pathlib import Path

import numpy as np

import sdtheory as T
from sdlib import solve

DATA = Path("../data")


def main():
    q, beta, M = 4, 20.0, 1024
    s = solve(beta, mult=(q,), M=M, tol=1e-14)
    G = s.G[0]
    C, D = T.kernel_blocks(G, beta, 1.0, q)
    K = C * D[None, :]
    h = 1e-6
    rng = np.random.default_rng(1)
    cols = rng.choice(M, 12, replace=False)
    fd = np.array([(T.dyson_map(G + h * np.eye(M)[l], beta, 1.0, q) - T.dyson_map(G - h * np.eye(M)[l], beta, 1.0, q))
                   / (2 * h) for l in cols]).T
    jac_err = float(np.max(np.abs(fd - K[:, cols])) / np.max(np.abs(K[:, cols])))
    sq = np.sqrt(D)
    Hm = sq[:, None] * C * sq[None, :]
    ev = np.linalg.eigvalsh(Hm)
    even = np.abs(ev) > 1e-12
    kmin, kmax_nonzero = float(ev.min()), float(ev[even].max())
    ev_K = np.linalg.eigvals(K)
    dFdJ2 = C @ G ** (q - 1)
    resolvent = np.linalg.solve(np.eye(M) - K, dFdJ2)
    dJ2 = 1e-5
    sp = solve(beta, J=np.sqrt(1 + dJ2), mult=(q,), M=M, tol=1e-14, init=s)
    sm = solve(beta, J=np.sqrt(1 - dJ2), mult=(q,), M=M, tol=1e-14, init=s)
    fd_resp = (sp.G[0] - sm.G[0]) / (2 * dJ2)
    ift_err = float(np.max(np.abs(resolvent - fd_resp)) / np.max(np.abs(fd_resp)))
    neumann, term, acc = [], dFdJ2.copy(), np.zeros(M)
    for n in range(41):
        acc = acc + term
        neumann.append(float(np.max(np.abs(acc - resolvent))))
        term = K @ term
    growth = float((neumann[40] / neumann[30]) ** 0.1)
    # q = 2 check against the discrete propagator
    s2 = solve(beta, mult=(2,), M=M, tol=1e-14)
    C2, D2 = T.kernel_blocks(s2.G[0], beta, 1.0, 2)
    ev2 = np.sort(np.linalg.eigvalsh(np.sqrt(D2)[:, None] * C2 * np.sqrt(D2)[None, :]))
    grid = s2.grid
    Sw = 1j * grid.t2w(s2.G[0]).imag
    Gd = 1.0 / (-1j * grid.wn - Sw)
    pos = grid.wn > 0
    pred = np.sort((Gd[pos] ** 2).real)
    nz = ev2[np.abs(ev2) > 1e-12]
    q2_err = float(np.max(np.abs(np.sort(nz) - pred[: len(nz)]))) if len(nz) == len(pred) else None
    out = dict(q=q, beta=beta, M=M, jacobian_fd_rel_err=jac_err, k_min=kmin, k_max_nonzero=kmax_nonzero,
               max_abs_imag_eig_K=float(np.max(np.abs(ev_K.imag))), n_zero_modes=int((~even).sum()),
               ift_rel_err=ift_err, neumann_err=neumann, neumann_growth_per_step=growth,
               q2_n_nonzero=int(len(nz)), q2_n_pred=int(len(pred)), q2_eig_err=q2_err,
               q2_k_min=float(nz.min()), q2_k_min_continuum=float(T.q2_kernel_eigs(np.pi / beta)),
               q2_k_min_estimate=-1 + np.pi / beta)
    (DATA / "th_kernel.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "neumann_err"}, indent=1))
    print("neumann err n=0,10,20,30,40:", [neumann[i] for i in (0, 10, 20, 30, 40)])


if __name__ == "__main__":
    main()
