#!/bin/bash
#SBATCH --job-name=pressmint_ocr
#SBATCH --cpus-per-task=8
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=50GB
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=.slurm/pressmint_ocr.out
#SBATCH --error=.slurm/pressmint_ocr.err

# Usage:  sbatch scripts/run_batch_ocr.slurm <input_dir> [extra batch_ocr flags]
# Submit from the repository root.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p .slurm

# Use the project env if it exists (create it with scripts/setup_env.sh),
# otherwise fall back to the shared cluster env.
if [ -f "$REPO_ROOT/env/bin/activate" ]; then
    source "$REPO_ROOT/env/bin/activate"
else
    source /gscratch6/users/asagasti036/vllmenv/bin/activate
fi

input_dir="${1:?Usage: sbatch scripts/run_batch_ocr.slurm <input_dir>}"

python3 -m src.batch_ocr "$input_dir" "${@:2}"
