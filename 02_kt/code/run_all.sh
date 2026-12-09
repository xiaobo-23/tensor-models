#!/usr/bin/env bash
# Part 2 (KT): run every teaching script in order, then the tests, then build the deck.
# Total runtime on a shared 12-core box with 2 threads: ~6 min on the first run (the dense N = 3
# cross-check in 03 takes ~4.5 min and is cached in data/kt_n3_dense_eigs.npy), ~1 min afterwards.
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PY="$ROOT/.venv/bin/python"
cd "$HERE"
for script in 01_counting.py 02_kt_n2_exact.py 03_kt_n3_ed.py 04_unequal_ranks.py 05_bilinear_spectrum.py \
              06_level_statistics.py; do
    echo "=== $script"
    start=$SECONDS
    "$PY" "$script"
    echo "    ($((SECONDS - start)) s)"
done
echo "=== pytest"
"$PY" -m pytest -q test_kt.py
echo "=== build deck"
cd "$ROOT"                                     # build_deck.sh expects a path relative to the tutorial root
bash common/beamer/build_deck.sh 02_kt
