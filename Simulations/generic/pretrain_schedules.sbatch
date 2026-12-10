#!/bin/bash
# Pretrain one MDPL RNN on a saved set of training schedules (add-on; pretrain.sbatch is unchanged).
# Submit from the generic folder, e.g.:
#   mkdir -p logs
#   sbatch --export=ALL,PRESET=generic,SEED=0,ENVFILE=schedule_sets/train_mix.npz,NITER=50 pretrain_schedules.sbatch   # short pilot
#   sbatch --export=ALL,PRESET=generic,SEED=0,ENVFILE=schedule_sets/train_mix.npz pretrain_schedules.sbatch            # full run
# Same NAME + --resume means the full run continues from the pilot instead of starting over.
#SBATCH --job-name=mdpl_sched
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x_%j.out
##SBATCH --account=soltani      # remove one '#' once you are on the lab's Slurm account

PRESET=${PRESET:-generic}
SEED=${SEED:-0}
NITER=${NITER:-2000}
ENVFILE=${ENVFILE:-schedule_sets/train_mix.npz}
SETNAME=$(basename "$ENVFILE" .npz)
NAME=${NAME:-${PRESET}_${SETNAME}_seed${SEED}}

source /dartfs/rc/lab/S/SoltaniA/f008m4g/MDPL_task/bin/activate
cd /dartfs/rc/lab/S/SoltaniA/f008m4g/Multi-dimensional-probablistic-learning/Simulations/generic

if [ ! -f "$ENVFILE" ]; then
    echo "Schedule file not found: $ENVFILE (make it with make_schedules.py first)"; exit 1
fi

echo "Job $SLURM_JOB_ID on $(hostname): preset=$PRESET seed=$SEED n_iter=$NITER schedules=$ENVFILE name=$NAME extra='$EXTRA'"
python pretrain_schedules.py --env-file "$ENVFILE" --preset "$PRESET" --seed "$SEED" \
    --n-iter "$NITER" --out "$NAME" --resume $EXTRA
