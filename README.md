# Legal RAG Project: RAG vs. no-RAG on KVKK

**Course:** CSE 654 Natural Language Processing
**Team:** Team 06 NLPhi (Ceyda Nur Uçan Adıgüzel, Berfin Kösemen, Cansu Künar)

## Goal
We compare a no-RAG baseline with a RAG system on Turkish legal question answering, using the Turkish Personal Data Protection Law (KVKK, No. 6698). We test whether RAG helps the model **answer**, **refuse** (when the law does not cover the question) and **correct false premises**.

## Final systems (test set)
| | Baseline | RAG |
|---|---|---|
| Name in the files | `baseline_inst` | `inst_madde` |
| Model | Qwen/Qwen3-8B, 4-bit NF4, thinking off | same |
| Prompt | legal assistant + instruction | same |
| Decoding | greedy, max 512 new tokens, repetition penalty 1.1 | same |
| Retrieved text | none | top 2 chunks (BAAI/bge-m3 + ChromaDB) |

**The one change:** only the retrieved text.

**Instruction:** if the law does not answer the question, say so; if the question has a wrong assumption, correct it first.

**Chunks:** the law is split by article (57 chunks). Long articles are split at paragraph boundaries, with a target of 1500 characters. Every chunk starts with the law, section, article number and title.

## Data
- **Knowledge source:** KVKK No. 6698, consolidated text including Law 7499. Official legislation, free to reuse (FSEK Art. 31).
  - Official text: [KVKK on mevzuat.gov.tr](https://www.mevzuat.gov.tr/mevzuat?MevzuatNo=6698&MevzuatTur=1&MevzuatTertip=5)
  - The copy we used (downloaded 11 November 2026): [`data/KVKK.pdf`](data/KVKK.pdf)
- **Questions:** 120 team-authored Turkish questions. No training set.

| Split | File | Total | Answer | Refuse | Correct |
|---|---|---|---|---|---|
| Dev | `data/Questions(in).csv` | 40 | 26 | 7 | 7 |
| Test (frozen) | `data/Questions_test80.csv` | 80 | 60 | 10 | 10 |

## Experiments
| Step | Committed | Notebook | What we ran | Output |
|---|---|---|---|---|
| 1. Pilot | 10–11 Nov 2026 | `notebooks/Baseline.ipynb`, `notebooks/Baseline_vs_RAG.ipynb` | Qwen2.5-1.5B, baseline and RAG, 20 questions | `results/pilot/` |
| 2. Mid-project | 24 Nov 2026 | `notebooks/nlpmidtermproject.ipynb` | Qwen3-8B, baseline and RAG (512 characters, top 2) | shown in the notebook |
| 3. Instruction | 1 Dec 2026 | `notebooks/instructionablation_.ipynb` | baseline and RAG with the instruction | `results/dev/instruction_ablation.xlsx` |
| 4. More context | 6 Dec 2026 | `notebooks/topk_chuncksize_ablation.ipynb` | 1024/top 2, 512/top 3, 1024/top 3 | `results/dev/instruction_ablation_extended.xlsx` |
| 5. Split by article | 16 Dec 2026 | `notebooks/rag_article_chunking.ipynb` | article chunks, with and without the instruction | `results/dev/article_chunking_results.xlsx` |
| 6. Final test | 21 Dec 2026 | `notebooks/final_test_run.ipynb` | the two final systems, 80 questions | `results/test/final_test_answers.xlsx` |

Steps 2 to 5 use the 40 dev questions (9 systems). Their judge scores are in `results/dev/ablasyon_raporu.xlsx`.

## Reproduce the main results table
No GPU and no API key needed. It computes the table again from the saved judge score of each answer (`results/test/test80_raporu.xlsx`).

```bash
pip install -r requirements.txt && bash reproduce.sh
```

Output: `results/test/reproduced/main_results.xlsx` (paired bootstrap, 10,000 resamples, seed 42).

## Generate the answers again
1. Open `notebooks/final_test_run.ipynb` in Google Colab and choose a **T4 GPU**.
2. Run all cells. When asked, upload `data/Questions_test80.csv` and `data/KVKK.pdf`.
3. The notebook downloads `final_test_answers.xlsx`. The test run took about 42 minutes.

The notebooks install the latest library versions, so small differences are possible. Decoding is greedy, so there is no sampling seed.

## Evaluation
`evaluation/kvkk_degerlendirme.py` has the retrieval check, the LLM judge (Gemini 3.5 Flash-Lite, temperature 0) and the metrics. The notebooks in `evaluation/` run it in Colab:

| Notebook | Used for |
|---|---|
| `evaluation/Degerlendirme_deney.ipynb` | dev set, first evaluation and human check |
| `evaluation/Degerlendirme.ipynb` | dev set, 40 questions, 9 systems |
| `evaluation/Degerlendirme_final_test80.ipynb` | test set, 80 questions, 2 final systems |

The last two use the same script, judge model and rubric. To score new test answers, first run `evaluation/prepare_test_answers.py` and rename its output to `KVKK_cevaplar_test80.xlsx`. Then set `GEMINI_API_KEY`; never commit the key.

**Saved scores**
| File | Content |
|---|---|
| `results/test/test80_raporu.xlsx` | test set: 80 questions, 2 systems |
| `results/dev/ablasyon_raporu.xlsx` | dev set: 40 questions, 9 systems |
| `results/dev/uyum.xlsx` | agreement between one human rater and the judge on 40 dev answers |

## Repository maintenance
On 22 December 2026 we moved the files into folders, updated this README and added the scripts for the main results table. Because of the move, GitHub shows a new date next to these files. The contents of the existing notebooks, data and result files did not change. On the same day we added the saved scores and the article chunking answers. On 23 December 2026 we added the notebook for the test set evaluation.

The original dates and all earlier work are in the [commit history](https://github.com/CSE654-Team06-NLPhi/legal-rag-project/commits/main). The repository before the maintenance is [here](https://github.com/CSE654-Team06-NLPhi/legal-rag-project/tree/2bfc6b0).
