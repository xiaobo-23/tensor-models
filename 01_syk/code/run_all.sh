#!/usr/bin/env bash
# Part 1 (SYK): run every teaching script in order, then the tests, then build the deck.
#
#   bash code/run_all.sh          # local run (laptop / workstation); cached data in ../data are reused
#
# Optional settings (environment variables):
#   PYTHON=...                  Python interpreter            (default: <tutorial>/.venv/bin/python)
#   THREADS=n                   BLAS/OpenMP threads           (default: $OMP_NUM_THREADS, else 2)
#   SKIP_DECK=1                 do not build the Beamer deck  (e.g. on a cluster without LaTeX)
#   SYK_DATA_DIR, SYK_FIG_DIR   output folders                (default: ../data, ../slides/figures)
# Recompute the exact diagonalisation from scratch: delete data/syk_spectra_N*.npz and data/syk_lanczos_e0.json.
# On Perlmutter use code/perlmutter/syk_part1.sbatch, which calls this script.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
THREADS="${THREADS:-${OMP_NUM_THREADS:-2}}"
export OMP_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS"
SCRIPTS=(01_majorana_basics.py 02_ed_spectra.py 03_ed_n28.py 04_lanczos_e0.py 05_sd_thermo.py
         06_level_statistics.py 07_large_q.py 08_ed_vs_sd.py)
cd "$HERE"
echo "python: $PY ($("$PY" --version 2>&1)), threads: $THREADS"

run_timed() {          # run one script, report wall time and peak memory
    local script="$1"
    echo "=== $script"
    if [ -x /usr/bin/time ]; then
        /usr/bin/time -f "    [$script: %e s, %M kB]" "$PY" -u "$script"
    else
        local start=$SECONDS
        "$PY" -u "$script"
        echo "    [$script: $((SECONDS - start)) s]"
    fi
}

for script in "${SCRIPTS[@]}"; do
    run_timed "$script"
done
echo "=== pytest"
"$PY" -m pytest -q test_syk.py
if [ "${SKIP_DECK:-0}" = 1 ]; then
    echo "=== deck skipped (SKIP_DECK=1)"
else
    echo "=== deck"
    bash "$ROOT/common/beamer/build_deck.sh" 01_syk          # expects the topic name relative to the tutorial root
fi
