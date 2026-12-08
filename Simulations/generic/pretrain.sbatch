#!/bin/bash
# Pretrain one MDPL RNN on Discovery.
# Submit from this folder, e.g.:
#   mkdir -p logs
#   sbatch pretrain.sbatch                                         # bio, seed 0
#   sbatch --export=ALL,PRESET=generic,SEED=0 pretrain.sbatch      # generic, seed 0
#   sbatch --export=ALL,PRESET=bio,SEED=1,EXTRA="--no-dale" pretrain.sbatch
#SBATCH --job-name=mdpl_pretrain
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x_%j.out
##SBATCH --account=soltani      # remove one '#' once you are on the lab's Slurm account

PRESET=${PRESET:-bio}
SEED=${SEED:-0}
NITER=${NITER:-2000}
NAME=${NAME:-${PRESET}_seed${SEED}}

source /dartfs/rc/lab/S/SoltaniA/f008m4g/MDPL_task/bin/activate
cd /dartfs/rc/lab/S/SoltaniA/f008m4g/Multi-dimensional-probablistic-learning/Simulations/generic

echo "Job $SLURM_JOB_ID on $(hostname): preset=$PRESET seed=$SEED n_iter=$NITER extra='$EXTRA'"
# --resume continues from runs/$NAME/latest.p if this run was started before
python pretrain.py --preset "$PRESET" --seed "$SEED" --n-iter "$NITER" --out "$NAME" --resume $EXTRA
