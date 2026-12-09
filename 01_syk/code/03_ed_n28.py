"""03 - Dense exact diagonalisation of SYK_4 at N = 28.

N mod 8 = 4 (GSE): the two parity blocks (dimension 8192 each) are not related by symmetry, so both are
diagonalised.  Only 2 disorder samples: one 8192 x 8192 complex Hermitian matrix takes 1.07 GB (plus the LAPACK
copy) and ~100 s on 2 threads.  Writes data/syk_spectra_N28.npz (same format as 02_ed_spectra.py).
Cost: ~7 min idle, 18 min measured under load (2 threads).
"""
from __future__ import annotations

from syklib import check_threads, full_spectrum, spectra

N = 28
N_SAMPLES = 2                   # run plan (raise to scale up; cached samples are reused and extended)


def main():
    check_threads()
    d = spectra(N, N_SAMPLES)
    for s in range(N_SAMPLES):
        E = full_spectrum(d, s)
        print(f"N={N} sample {s}: E0/N = {E[0] / N:.6f}, Tr H^2/(dim N) = {d['second_moment'][s] / N:.6f}")


if __name__ == "__main__":
    main()
