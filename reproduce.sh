#!/bin/sh
# Run from the repository root with the pinned Python environment activated.
set -eu
data=${1:-data}
work=${2:-work}
cache="$work/cache"
parts="$work/parts"
baseline="$work/baseline"
mkdir -p "$parts" "$baseline"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 LOKY_MAX_CPU_COUNT=2

python prepare.py "$data" "$cache"
for day in 2 3 4; do
    python prepare.py "$data" "$cache" --validation-only --days "$day"
done
python location.py "$data" "$parts"

# The baseline classifier and ranking loss use independent training snapshots.
for day in 2 3; do
    python previous/ranker.py train "$cache" "$baseline" --day "$day"
done
python previous/ranker.py groups "$cache" "$baseline" --day 4
python previous/ranker.py fit "$cache" "$baseline"
python previous/ranker.py fit-rank "$cache" "$baseline"
python previous/ranker.py predict "$cache" "$baseline" --blend 0.5

for day in 2 3; do
    python run.py train "$cache" "$parts" --day "$day"
    python demand.py extract "$cache" "$parts" --day "$day"
done
python run.py fit "$cache" "$parts"
python demand.py fit "$cache" "$parts"
# Frozen fusion coefficients selected on the calibration buyers.
printf '%s\n' '{"weight":3.5,"stale_penalty":0.0,"demand_weight":0.0}' > "$parts/config.json"
python run.py test-data "$cache" "$parts" --previous-csv "$baseline/pred_*.csv"
python run.py score "$cache" "$parts"
python finish.py "$data" "$parts" "$work/result"
python - "$work/result/answer.csv" <<'PY'
import hashlib
import sys
from pathlib import Path

digest = hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()
print("answer.csv SHA-256:", digest)
if digest != "19a8756b38147201eb28e1b9d492b5c0eba0122d127bcaa1e0fbb9d17f0124d5":
    raise SystemExit("Prediction file differs from the submission")
PY
