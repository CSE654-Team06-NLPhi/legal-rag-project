#!/usr/bin/env bash
# Rebuilds the main results table (test set, 80 questions) from the saved judge scores.
# No GPU and no API key needed.
#   pip install -r requirements.txt && bash reproduce.sh
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
OUT="${OUT:-results/test/reproduced}"

"$PY" evaluation/load_saved_scores.py --out "$OUT"
"$PY" evaluation/kvkk_degerlendirme.py metrik --anahtar "$OUT/questions.xlsx" --cikti "$OUT" \
  --sistemler baseline_inst,inst_madde --karsilastirmalar inst_madde:baseline_inst \
  --rapor main_results.xlsx --B 10000 --seed 42
echo "Main results table: $OUT/main_results.xlsx"
