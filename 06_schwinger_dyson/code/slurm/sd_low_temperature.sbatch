#!/bin/bash
# SYK q=4 low-temperature SD scan on one Perlmutter CPU node.
# Expected per task: ~2-4 GiB and a few minutes for the default beta<=10000 scan
# (workstation measurement: 1.95 GiB, ~50 s on two threads; Perlmutter not measured).
# The 48 h limit follows Part 5's templates, not this small demonstration's needs.
#
# One-time setup (login node):
#   module load python
#   python -m venv $HOME/venvs/tm && source $HOME/venvs/tm/bin/activate
#   pip install numpy scipy matplotlib && pip install -e <repo>/tensor_models/tutorial/common
# Submit from 06_schwinger_dyson/code:   sbatch slurm/sd_low_temperature.sbatch
# One scan does not fill a node: batch independent production scans with distinct
# output locations, preserving continuation within each scan.
#SBATCH -J sd-lowT
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 48:00:00
#SBATCH -o %x-%j.out
##SBATCH -A <your_project>        # remove one '#' and set your NERSC project if needed

set -euo pipefail
module load python
source "$HOME/venvs/tm/bin/activate"
NT=$((SLURM_CPUS_PER_TASK / 2))    # two hardware threads per physical core
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT
export OMP_PLACES=cores OMP_PROC_BIND=spread PYTHONDONTWRITEBYTECODE=1
srun -n 1 -c "$SLURM_CPUS_PER_TASK" --cpu-bind=cores "${SD_PYTHON:-python}" 13_low_temperature.py --refresh
