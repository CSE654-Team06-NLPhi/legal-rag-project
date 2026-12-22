#!/usr/bin/env bash
# Rebuilds the main results table (test set, 80 questions) from the saved answers
# and the saved judge scores. No GPU and no API key needed.
#   pip install -r requirements.txt && bash reproduce.sh
set -euo pipefail
cd "$(dirname "$0")"

KEY="${KEY:-data/KVKK_6698_cevap_anahtari_120_v2.xlsx}"
OUT="${OUT:-results/test}"
PY="${PYTHON:-python3}"
ANSWERS="$OUT/test_answers_for_eval.xlsx"
SYSTEMS="baseline_inst,inst_madde"

for f in "$KEY" "$OUT/judge_sonuclari.jsonl"; do
  [ -f "$f" ] || { echo "Missing file: $f (see 'Files still to add' in README.md)"; exit 1; }
done

"$PY" evaluation/prepare_test_answers.py --out "$ANSWERS"
"$PY" evaluation/kvkk_degerlendirme.py retrieval --anahtar "$KEY" --cevaplar "$ANSWERS" \
  --cikti "$OUT" --kanun data/KVKK.pdf --sistemler "$SYSTEMS"
"$PY" evaluation/kvkk_degerlendirme.py metrik --anahtar "$KEY" --cikti "$OUT" \
  --sistemler "$SYSTEMS" --karsilastirmalar "inst_madde:baseline_inst" \
  --rapor main_results.xlsx --B 10000 --seed 42
echo "Main results table: $OUT/main_results.xlsx"
