"""Phi-derivability on the grid: E from the formula equals -d log Z/d beta.

The matched functional L_M (sdtheory.action_LW) depends on beta, J only through beta*J at fixed M,
and is stationary at the discrete solution, so -dL_M/dbeta = E_grid = -(J^2/q) dtau sum_k G_k^q exactly.
sdlib's tail-corrected log_z(improved=True) satisfies the identity up to its O(dtau^2) discretisation error.
Outputs: ../data/th_phi.json.
"""
import json
from pathlib import Path

import sdtheory as T
from sdlib import solve

DATA = Path("../data")


def main():
    q, M, rows = 4, 4096, []
    for beta in (1.0, 10.0, 50.0):
        s = solve(beta, mult=(q,), M=M, tol=1e-14)
        h = 1e-4 * beta
        sp = solve(beta + h, mult=(q,), M=M, tol=1e-14, init=s)
        sm = solve(beta - h, mult=(q,), M=M, tol=1e-14, init=s)
        L = lambda x, b: T.action_LW(x.G[0], b, 1.0, q)
        dL = (L(sp, beta + h) - L(sm, beta - h)) / (2 * h)
        dl = (sp.log_z(improved=True) - sm.log_z(improved=True)) / (2 * h)
        E = s.energy()
        rows.append(dict(beta=beta, M=M, E_formula=E, minus_dL_matched=-dL, minus_dlogz_sdlib=-dl,
                         diff_matched=E + dL, diff_sdlib=E + dl, logZ_matched=L(s, beta),
                         logZ_sdlib=s.log_z(improved=True)))
        print(rows[-1], flush=True)
    (DATA / "th_phi.json").write_text(json.dumps({"q": q, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
