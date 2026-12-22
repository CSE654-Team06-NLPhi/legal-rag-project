"""Convert results/test/final_test_answers.xlsx (output of notebooks/final_test_run.ipynb)
into the format that kvkk_degerlendirme.py reads.

Output columns : id, question, baseline_inst, inst_madde
Output sheets  : Cevaplar (answers), Getirilen_maddeler (retrieved articles)
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HEADER_ROW = 8  # the notebook writes 8 lines of run information above the table


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--answers", default=ROOT / "results/test/final_test_answers.xlsx")
    ap.add_argument("--questions", default=ROOT / "data/Questions_test80.csv")
    ap.add_argument("--out", default=ROOT / "results/test/test_answers_for_eval.xlsx")
    a = ap.parse_args()

    q = pd.read_csv(a.questions, sep=";")
    q["Soru"] = q["Soru"].astype(str).str.strip()
    base = pd.read_excel(a.answers, sheet_name="Baseline_Instruction", header=HEADER_ROW)
    rag = pd.read_excel(a.answers, sheet_name="RAG_Article_Instruction", header=HEADER_ROW)

    # Answers are matched by position, so stop if the question order is not identical.
    for name, d in (("baseline", base), ("rag", rag)):
        if list(d["question"].astype(str).str.strip()) != list(q["Soru"]):
            raise SystemExit(f"Question order in the {name} sheet does not match {a.questions}")

    answers = pd.DataFrame({"id": q["ID"], "question": q["Soru"],
                            "baseline_inst": base["answer"], "inst_madde": rag["answer"]})
    articles = pd.DataFrame({"id": q["ID"], "inst_madde": rag["retrieved_articles"]})
    with pd.ExcelWriter(a.out, engine="openpyxl") as w:
        answers.to_excel(w, sheet_name="Cevaplar", index=False)
        articles.to_excel(w, sheet_name="Getirilen_maddeler", index=False)
    print(f"{len(answers)} questions -> {a.out}")


if __name__ == "__main__":
    main()
