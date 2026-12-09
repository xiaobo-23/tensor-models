#!/usr/bin/env bash
# Part 6 (Schwinger-Dyson equations): run every teaching script in order, then the tests, then build the deck.
#
#   bash code/run_all.sh          # cached data in ../data are reused; see ../README.md for per-script runtimes
#
# Scripts: 01-09 theory, 10-19 numerics, 20-29 models. The numerics scripts run first, because
# 08_kc_spectrum.py plots the Jacobian edges that 10_stability.py writes to ../data/num_stability.json;
# within each section the order is numerical.
# Optional settings (environment variables):
#   PYTHON=...     Python interpreter            (default: <tutorial>/.venv/bin/python)
#   THREADS=n      BLAS/OpenMP threads           (default: $OMP_NUM_THREADS, else 2)
#   SKIP_DECK=1    do not build the Beamer deck  (e.g. on a cluster without LaTeX)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
THREADS="${THREADS:-${OMP_NUM_THREADS:-2}}"
export OMP_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS"
cd "$HERE"
shopt -s nullglob
SCRIPTS=(1[0-9]_*.py 0[1-9]_*.py [2-9][0-9]_*.py)
echo "python: $PY ($("$PY" --version 2>&1)), threads: $THREADS, ${#SCRIPTS[@]} scripts"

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
"$PY" -m pytest -q -p no:cacheprovider test_sd_*.py
rm -rf __pycache__
if [ "${SKIP_DECK:-0}" = 1 ]; then
    echo "=== deck skipped (SKIP_DECK=1)"
else
    echo "=== deck"
    bash "$ROOT/common/beamer/build_deck.sh" 06_schwinger_dyson
fi
