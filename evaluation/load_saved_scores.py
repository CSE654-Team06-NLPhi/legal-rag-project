"""Read the saved judge scores in results/test/test80_raporu.xlsx and write the
input files that the 'metrik' step of kvkk_degerlendirme.py needs.

Only the per-question sheets are used (7_Soru_bazinda and 8_Judge_gerekceleri).
The summary sheets are not read, so the main table is computed again from the scores.
"""
import argparse
import ast
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = ["baseline_inst", "inst_madde"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", default=ROOT / "results/test/test80_raporu.xlsx")
    ap.add_argument("--out", required=True, help="folder for the generated files")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    q = pd.read_excel(a.report, sheet_name="7_Soru_bazinda")
    j = pd.read_excel(a.report, sheet_name="8_Judge_gerekceleri")
    if len(q) != 80 or len(j) != 160 or set(j["sistem"]) != set(SYSTEMS):
        raise SystemExit("Expected 80 questions and 160 scores (two systems).")

    q[["ID", "Set", "Soru Tipi", "Beklenen Davranış", "7499 ile Değişti mi"]].to_excel(
        out / "questions.xlsx", sheet_name="Soru_Seti", index=False)
    q[["ID"] + [c for c in q.columns if c.endswith(("_madde_recall", "_madde_geldi"))]].to_excel(
        out / "retrieval.xlsx", index=False)
    with open(out / "judge_sonuclari.jsonl", "w", encoding="utf-8") as f:
        for r in j.to_dict("records"):
            facts = r["anahtar_bilgiler"]
            r["anahtar_bilgiler"] = ast.literal_eval(facts) if isinstance(facts, str) else []
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(q)} questions, {len(j)} saved scores -> {out}")


if __name__ == "__main__":
    main()
