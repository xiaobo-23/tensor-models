#!/bin/bash
# Part 1 (SYK) on Perlmutter: the whole pipeline (scripts 01-08, then the tests; no deck) as one CPU job.
#
#   one-time setup (login node):   bash code/perlmutter/setup_env.sh
#   submit, from 01_syk/:          sbatch code/perlmutter/syk_part1.sbatch
#   results back to the laptop:    rsync -av <user>@perlmutter.nersc.gov:<path>/tutorial/01_syk/data/ 01_syk/data/
#                                  then locally `bash code/run_all.sh` re-plots from the cached data (~1 min)
#                                  and builds the deck.
#
# Cached exact-diagonalisation results in data/ are reused and extended, so a resubmitted job continues where
# the previous one stopped (02 and 03 write checkpoints at least every 60 s, 04 after every sample).  To compute
# everything from scratch in a separate place, submit with an empty data folder:
#   SYK_DATA_DIR=$SCRATCH/syk/data SYK_FIG_DIR=$SCRATCH/syk/figures sbatch code/perlmutter/syk_part1.sbatch
# To scale up, raise SAMPLES in 02_ed_spectra.py, N_SAMPLES in 03_ed_n28.py or PLAN in 04_lanczos_e0.py
# (the tests in test_syk.py check the default plan, i.e. the numbers on the slides).
#
# Resources: one task with 16 physical cores (-c 32 hardware threads, 2 per core) in the shared QOS, which is
# charged only for the fraction of the node used.  Peak memory measured on the laptop: 2.5 GB (04, sparse N = 30)
# and 2.2 GB (03, dense N = 28), so 16 GB is ample.
# Quick test with cached data:  sbatch -q debug -t 00:30:00 code/perlmutter/syk_part1.sbatch
#SBATCH -J syk_part1
#SBATCH -C cpu
#SBATCH -q shared
#SBATCH -t 48:00:00
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --mem=16G
#SBATCH -o %x-%j.out
##SBATCH -A <your_project>       # remove one '#' and set your NERSC project if you have several

module load python
set -euo pipefail
VENV="${VENV:-$HOME/venvs/tm}"
CODE_DIR=""
for d in "$SLURM_SUBMIT_DIR/code" "$SLURM_SUBMIT_DIR" "$SLURM_SUBMIT_DIR/.."; do   # 01_syk/, code/ or perlmutter/
    if [ -f "$d/run_all.sh" ] && [ -f "$d/syklib.py" ]; then
        CODE_DIR="$(cd "$d" && pwd)"
        break
    fi
done
[ -n "$CODE_DIR" ] || { echo "submit from 01_syk/ (code/run_all.sh not found from $SLURM_SUBMIT_DIR)"; exit 2; }
export PYTHON="$VENV/bin/python"
export THREADS=$(( SLURM_CPUS_PER_TASK / 2 ))        # one BLAS thread per physical core
export OMP_PLACES=cores OMP_PROC_BIND=spread
export SKIP_DECK=1                                     # build the deck on the laptop (needs LaTeX)
echo "job ${SLURM_JOB_ID} on $(hostname): ${THREADS} threads, code in ${CODE_DIR}"
bash "$CODE_DIR/run_all.sh"
