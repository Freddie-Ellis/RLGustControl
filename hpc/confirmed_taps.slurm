#!/bin/bash
# Score the confirmed tap layout (src/ml/taps/confirmed_taps.py) on Iridis 6: extract the CFD runs, then run the
# tap selection backwards on the confirm sheet and check how well the taps see each actuator.
#
# Submit from the repository root. The job activates the Python environment itself: the repo's .venv, or VENV
# (Python 3.14 with torch, polars, pydantic, numpy and matplotlib):
#     sbatch hpc/confirmed_taps.slurm
#     sbatch --export=ALL,VENV=/path/to/venv hpc/confirmed_taps.slurm
#     sbatch hpc/confirmed_taps.slurm "src/ml/taps/selections/Confirm Tap locations.xlsx"   another confirm sheet
# Settings, as environment variables (sbatch --export=ALL,NAME=value ...):
#     BATCHES   glob of the batch folders in the runs dir to use (default batch3_*: the runs the selections used)
#     DATA_DIR  where the extracted data goes (default on scratch, ~6 MB per run); runs already there are skipped
#
# Writes src/ml/taps/selections/<YYYYmmdd-HHMMSS>_C_L+C_m+C_l_confirmed/ in the repo (lift, pitch, roll): download that.

#SBATCH --job-name=confirmed_taps
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_%x_%j.out
#SBATCH --error=slurm_%x_%j.out

set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
repo_root="$(git rev-parse --show-toplevel)"
cd "${repo_root}"

venv="${VENV:-${repo_root}/.venv}"
if [ ! -f "${venv}/bin/activate" ]; then
    echo "No Python environment at ${venv}; pass one with sbatch --export=ALL,VENV=<path to venv>" >&2
    exit 1
fi
source "${venv}/bin/activate"
if ! python -c 'import sys; sys.exit(sys.version_info < (3, 14))'; then
    echo "$(command -v python) is Python $(python --version 2>&1); the project needs 3.14" >&2
    exit 1
fi

confirm_file="${1:-src/ml/taps/selections/Confirm Tap locations.xlsx}"
batches="${BATCHES:-batch3_*}"
data_dir="${DATA_DIR:-/iridisfs/scratch/${USER}/RLGustControl/cfd_data}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg   # no display on a compute node

echo "Python:        $(command -v python) ($(python --version 2>&1))"
echo "Confirm sheet: ${confirm_file}"
echo "Batches:       ${batches}"
echo "Data dir:      ${data_dir}"
if [ ! -f "${confirm_file}" ]; then
    echo "No confirm sheet at ${confirm_file}: copy it up (it is not in git)." >&2
    exit 1
fi

echo
echo "=== Extracting the CFD runs ==="
python - "${data_dir}" "${batches}" <<'EOF'
import sys
from pathlib import Path

from src.cfd.case import RUNS_DIR
from src.data.cfd import extract

out_dir, pattern = Path(sys.argv[1]), sys.argv[2]
batches = sorted(d for d in RUNS_DIR.glob(pattern) if (d / "solve").is_dir())
if not batches:
    sys.exit(f"no batches matching {pattern} with a solve/ folder in {RUNS_DIR}")
print(f"{len(batches)} batches in {RUNS_DIR}")
for batch in batches:
    runs = extract(batch, out_dir)
print(f"{runs.height} runs in {out_dir}")
EOF

echo
echo "=== Scoring the confirmed layout ==="
python -m src.ml.taps.confirmed_taps "${confirm_file}" --data-dir "${data_dir}"
