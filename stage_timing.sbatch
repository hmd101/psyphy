#!/bin/bash -l
#SBATCH --job-name=stage-timing
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

module purge
module load python/3.12.9
cd ~/code/psyphy
source .venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MPLBACKEND=Agg
python -c "import psyphy; print(psyphy.__file__)"
git log --oneline -1
nvidia-smi

cd ~/timing/wppm
echo "=== GPU"
python hong2025_stage_timing.py --label cluster-gpu --mode full --threshold-settings paper
echo "=== CPU, same node"
JAX_PLATFORMS=cpu python hong2025_stage_timing.py --label cluster-cpu --mode full --threshold-settings paper --skip-mc-refit
