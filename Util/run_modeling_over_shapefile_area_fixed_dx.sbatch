#!/bin/bash
#SBATCH --job-name=GravMagFFT
#SBATCH --array=0-4999%640
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$PROJECT_ROOT"
mkdir -p logs

PYTHON="${PYTHON:-python}"
SCRIPT="${SCRIPT:-$PROJECT_ROOT/main.py}"
CONFIG="${CONFIG:-$PROJECT_ROOT/config.local.yaml}"
OFFSET="${OFFSET:-0}"

if [ ! -f "$CONFIG" ]; then
  echo "Configuration file not found: $CONFIG" >&2
  echo "Copy config.example.yaml to config.local.yaml or set CONFIG to an existing file." >&2
  exit 1
fi

echo "--------------------------------------"
echo "Job ID     : ${SLURM_JOB_ID:-}"
echo "Array Task : ${SLURM_ARRAY_TASK_ID:-}"
echo "Offset     : $OFFSET"
echo "Node       : ${SLURMD_NODENAME:-}"
echo "Start time : $(date)"
echo "--------------------------------------"

# CONSTANTS (floats OK)
gminx=223158.8037014862
gminy=5983334.0
gmaxx=484106.91000000015
gmaxy=6126959.7447

dx=50               # meters (x-spacing)
dy=50               # meters (y-spacing)
overlap=11000       # meters
hpadding=1000       # meters

# AOI PATCH SIZE IN METERS (coordinates passed to main.py exclude hpadding)
x_extent=$((256 * dx))
y_extent=$((256 * dy))

IDX=$((SLURM_ARRAY_TASK_ID + OFFSET))

echo "gminx=$gminx gmaxx=$gmaxx gminy=$gminy gmaxy=$gmaxy"
echo "dx=$dx dy=$dy overlap=$overlap hpadding=$hpadding"
echo "x_extent=$x_extent y_extent=$y_extent IDX=$IDX"
echo "--------------------------------------"

# Compute npanels + coordinates in Python (handles floats safely)
read -r TOTAL npanels_x npanels_y ii jj minx maxx miny maxy <<EOF
$(
"$PYTHON" - <<PY
import math

gminx=float("$gminx"); gmaxx=float("$gmaxx")
gminy=float("$gminy"); gmaxy=float("$gmaxy")
x_extent=float("$x_extent"); y_extent=float("$y_extent")
overlap=float("$overlap")
idx=int("$IDX")

stepx = x_extent - overlap
stepy = y_extent - overlap
if stepx <= 0 or stepy <= 0:
    raise ValueError(f"Invalid step: stepx={stepx}, stepy={stepy} (check overlap vs extent)")

# number of panels needed to cover range (ceil ensures coverage)
npanels_x = math.ceil((gmaxx - gminx - x_extent) / stepx) + 1
npanels_y = math.ceil((gmaxy - gminy - y_extent) / stepy) + 1
npanels_x = max(1, npanels_x)
npanels_y = max(1, npanels_y)

total = npanels_x * npanels_y

# map idx -> (ii, jj)
ii = idx // npanels_y
jj = idx %  npanels_y

# begin-of-map logic (first tile no overlap back-shift)
begin_of_mapx = 0 if ii == 0 else 1
begin_of_mapy = 0 if jj == 0 else 1

minx = gminx + ii * (x_extent - begin_of_mapx * overlap)
maxx = minx + x_extent
miny = gminy + jj * (y_extent - begin_of_mapy * overlap)
maxy = miny + y_extent

print(total, npanels_x, npanels_y, ii, jj, minx, maxx, miny, maxy)
PY
)
EOF

# Guard: if Python failed, these will be empty
if [ -z "${TOTAL:-}" ]; then
  echo "Failed to compute panel geometry (TOTAL is empty). Exiting."
  exit 1
fi

# CHECK AGAINST OUT-OF-RANGE TASKS
if [ "$IDX" -ge "$TOTAL" ]; then
  echo "IDX $IDX >= TOTAL $TOTAL → nothing to do, exiting."
  exit 0
fi

echo "Computed panels: npanels_x=$npanels_x npanels_y=$npanels_y TOTAL=$TOTAL"
echo "IDX=$IDX  ii=$ii  jj=$jj"
echo "minx=$minx  maxx=$maxx"
echo "miny=$miny  maxy=$maxy"
echo "--------------------------------------"

# RUN PYTHON (ONE TASK ONLY); main.py writes a pickle-free NPZ schema-v2 archive.
echo "Output format: pickle-free NPZ schema v2 (native NumPy arrays + JSON metadata)"
"$PYTHON" "$SCRIPT" \
  --config "$CONFIG" \
  --minx "$minx" \
  --maxx "$maxx" \
  --miny "$miny" \
  --maxy "$maxy" \
  --hpadding "$hpadding" \
  --random_seed "$IDX" \
  --dx "$dx" \
  --dy "$dy"

echo "Finished at: $(date)"
