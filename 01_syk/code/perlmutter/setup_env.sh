#!/bin/bash
# One-time Python setup for Part 1 (SYK) on a Perlmutter login node.
#
#   bash code/perlmutter/setup_env.sh        # from 01_syk/, after copying the tutorial folder to Perlmutter
#
# Creates the virtual environment $VENV (default $HOME/venvs/tm, the same one 05_numerics/code/slurm uses) from
# NERSC's python module, installs numpy, scipy, matplotlib, pytest and the shared tmcore package (editable install
# of <tutorial>/common), and runs the Part-1 tests as a check (tests that need data/ are skipped if it is empty).
if type module > /dev/null 2>&1; then
    module load python
else
    echo "note: no 'module' command here; using $(command -v python3)"
fi
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"      # .../tutorial/01_syk/code/perlmutter
ROOT="$(cd "$HERE/../../.." && pwd)"                      # .../tutorial
VENV="${VENV:-$HOME/venvs/tm}"
[ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
PY="$VENV/bin/python"
"$PY" -m pip install --upgrade pip
"$PY" -m pip install "numpy>=2.0" "scipy>=1.11" "matplotlib>=3.7" pytest
"$PY" -m pip install -e "$ROOT/common"
"$PY" -c "import numpy, scipy, matplotlib, tmcore; print('numpy', numpy.__version__, '| scipy', scipy.__version__, '| matplotlib', matplotlib.__version__)"
cd "$HERE/.."
"$PY" -m pytest -q test_syk.py
echo "environment ready: $VENV (submit with: sbatch code/perlmutter/syk_part1.sbatch from 01_syk/)"
