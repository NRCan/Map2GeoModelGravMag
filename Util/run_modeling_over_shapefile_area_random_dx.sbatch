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

if [ ! -f "$CONFIG" ]; then
  echo "Configuration file not found: $CONFIG" >&2
  echo "Copy config.example.yaml to config.local.yaml or set CONFIG to an existing file." >&2
  exit 1
fi

# -----------------------------
# USER CONTROL: OFFSET + TARGET
# -----------------------------
OFFSET="${OFFSET:-0}"              # Set to 0, 5000, 10000, ... for additional batches.
N_SAMPLES="${N_SAMPLES:-10000}"   # Total number of samples across all OFFSET batches.

IDX=$((SLURM_ARRAY_TASK_ID + OFFSET))

# -----------------------------
# Environment hygiene (critical on clusters)
# -----------------------------
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export CV2_NUM_THREADS=1
export PYTHONUNBUFFERED=1

echo "--------------------------------------"
echo "Job ID      : ${SLURM_JOB_ID:-}"
echo "Array Task  : ${SLURM_ARRAY_TASK_ID:-}"
echo "OFFSET      : ${OFFSET}"
echo "IDX         : ${IDX}"
echo "Node        : ${SLURMD_NODENAME:-}"
echo "CPUs        : ${SLURM_CPUS_PER_TASK:-1}"
echo "Memory      : 8G"
echo "Start time  : $(date)"
echo "--------------------------------------"

# Stop cleanly if beyond desired sample count
if [ "$IDX" -ge "$N_SAMPLES" ]; then
  echo "IDX $IDX >= N_SAMPLES $N_SAMPLES -> nothing to do, exiting."
  exit 0
fi

# -----------------------------
# GLOBAL BOUNDS (meters)
# -----------------------------
gminx=223158.8037014862
gminy=5983334.0
gmaxx=484106.91000000015
gmaxy=6126959.7447

# -----------------------------
# OVERLAP & PADDING POLICY
# -----------------------------
overlap_cap_m=38000
hpadding_floor_m=750

# -----------------------------
# Compute dx + bbox in Python (deterministic per IDX)
# Outputs: dx hpadding npanels_x npanels_y ii jj minx maxx miny maxy overlap_used extent stride pad_px
# -----------------------------
read -r dx hpadding npanels_x npanels_y ii jj minx maxx miny maxy overlap_used extent stride pad_px <<EOF
$(
"$PYTHON" - <<PY
import math
import random

IDX = int("$IDX")

gminx=float("$gminx"); gmaxx=float("$gmaxx")
gminy=float("$gminy"); gmaxy=float("$gmaxy")

overlap_cap_m = float("$overlap_cap_m")
hpadding_floor_m = float("$hpadding_floor_m")

# ---- Control knobs ----
dx_values = list(range(50, 201, 5))   # 50,55,...,200 (change step to 10 if desired)
pad_samples = 15                      # >= 12–15 samples on each side
min_stride_frac = 0.25                # stride >= 1/4 extent => overlap <= 3/4 extent

# Deterministic RNG per sample IDX
rng = random.Random(12345 + IDX)

# Pick dx as INT (avoid bash float issues)
dx = int(rng.choice(dx_values))

# --- Pixel-aligned padding ---
# Make padding an integer number of pixels, then convert to meters: hpadding = pad_px * dx
pad_px_floor = int(math.ceil(hpadding_floor_m / dx)) if hpadding_floor_m > 0 else 0
pad_px = max(pad_samples, pad_px_floor)

hpadding = pad_px * dx                 # meters, exactly divisible by dx
extent_px = 256                        # AOI pixels (hpadding handled separately)
extent = extent_px * dx                # meters, exactly divisible by dx

# --- Overlap cap + minimum stride ---
stride_min = extent * min_stride_frac
overlap_used = min(overlap_cap_m, extent - stride_min)
overlap_used = max(0.0, overlap_used)

# Snap overlap to pixels as well (keeps stride pixel-aligned)
overlap_px = int(round(overlap_used / dx))
overlap_used = overlap_px * dx

stride = extent - overlap_used
if stride <= 0:
    raise ValueError(
        f"Invalid stride: dx={dx}, extent={extent}, overlap_used={overlap_used}, stride={stride}"
    )

# Panels needed to cover range
npanels_x = math.ceil((gmaxx - gminx - extent) / stride) + 1
npanels_y = math.ceil((gmaxy - gminy - extent) / stride) + 1
npanels_x = max(1, npanels_x)
npanels_y = max(1, npanels_y)

total = npanels_x * npanels_y

# Choose a tile index uniformly (deterministic per IDX)
local = rng.randrange(total)
ii = local // npanels_y
jj = local %  npanels_y

# Begin-of-map logic
begin_of_mapx = 0 if ii == 0 else 1
begin_of_mapy = 0 if jj == 0 else 1

minx = gminx + ii * (extent - begin_of_mapx * overlap_used)
maxx = minx + extent
miny = gminy + jj * (extent - begin_of_mapy * overlap_used)
maxy = miny + extent

print(dx, hpadding, npanels_x, npanels_y, ii, jj, minx, maxx, miny, maxy, overlap_used, extent, stride, pad_px)
PY
)
EOF

# Guard
if [ -z "${dx:-}" ] || [ -z "${minx:-}" ]; then
  echo "Failed to compute geometry for IDX=$IDX. Exiting."
  exit 1
fi
dy="$dx"

echo "gminx=$gminx gmaxx=$gmaxx gminy=$gminy gmaxy=$gmaxy"
echo "IDX=$IDX"
echo "dx=$dx dy=$dy"
echo "pad_px=$pad_px  (pad_samples_min=15)"
echo "hpadding=$hpadding m  (15 samples = $((15 * dx)) m)"
echo "extent=$extent m  stride=$stride m  overlap_used=$overlap_used m  (cap=$overlap_cap_m)"
echo "npanels_x=$npanels_x npanels_y=$npanels_y  ii=$ii jj=$jj"
echo "minx=$minx  maxx=$maxx"
echo "miny=$miny  maxy=$maxy"
echo "--------------------------------------"

# -----------------------------
# RUN PYTHON PIPELINE (ONE SAMPLE); main.py writes a pickle-free NPZ schema-v2 archive.
# -----------------------------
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

