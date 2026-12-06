#!/bin/bash
# Run the remaining stages of both models, one model after the other. Finished runs are skipped,
# so the script can be re-run after an interruption. Usage, from the project folder:
#   bash common/run_queue.sh            # stages 1-5 for the CNN, then for the ViT
#   bash common/run_queue.sh 6          # stage 6 (80-epoch schedule) for both
# Set PYTHON to use a specific interpreter (default: python3 on PATH).
cd "$(dirname "$0")/.." || exit 1
PY=${PYTHON:-python3}
STAGES=${1:-1,2,3,4,5}
for m in cnn_experiments vit_experiments; do
  mkdir -p "$m/results"
  echo "=== $m started $(date '+%Y-%m-%d %H:%M') ==="
  (cd "$m" && "$PY" run_experiments.py --stages "$STAGES" >> results/driver.log 2>&1)
  echo "=== $m exited with code $? at $(date '+%Y-%m-%d %H:%M') ==="
done
