# RAG vs. no-RAG on KVKK

CSE 654, Team 06 NLPhi: Ceyda Nur Uçan Adıgüzel, Berfin Kösemen, Cansu Künar

***All experiments were run in Colab and uploaded manually, step by step ([commit history](https://github.com/CSE654-Team06-NLPhi/legal-rag-project/commits/main)). Claude was used just before submission to organize this repository.***

## Setup and main results table
```bash
pip install -r requirements.txt && bash reproduce.sh
```
Output: `results/test/reproduced/main_results.xlsx`, computed from the saved judge scores. No GPU needed.

**Versions:** Python 3.12, pandas 3.1.2, numpy 2.5.5, openpyxl 3.1.5, pypdf 7.4.2, matplotlib 3.11.2, requests 2.34.2.

**New answers:** run `notebooks/final_test_run.ipynb` in Colab (T4 GPU, latest library versions).

## Seeds
Bootstrap: seed 42, 10,000 resamples. Answers: greedy decoding, no sampling seed.

## Data
The datasets are not in this repository.
- Law: KVKK No. 6698, download from [mevzuat.gov.tr](https://www.mevzuat.gov.tr/mevzuat?MevzuatNo=6698&MevzuatTur=1&MevzuatTertip=5)
- Questions: 40 dev and 80 test, written by the team. They are listed next to the model answers in `results/dev/` and `results/test/final_test_answers.xlsx`.
