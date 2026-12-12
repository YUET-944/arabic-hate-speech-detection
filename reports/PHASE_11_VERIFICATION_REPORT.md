# Phase 11 — Independent Verification & Colab Execution Readiness Report

**Date:** 2026-12-10  
**Project:** Arabic Hate Speech Detection — OSACT5 (`arabic_hate_speech/`)  
**Colab Archive:** `arabic_hate_speech_colab.zip`  
**Verified Completion Status:** **88%** *(All local verification complete; 6/6 full-scale Transformer experiments remain pending Google Colab T4 GPU execution)*

---

## 1. Independent Verifications Performed

| # | Verification Area | Command / Method | Exit Code / Outcome |
|---:|---|---|---|
| 1 | **Background Task Check** | `manage_task(Action='list')` | `No background tasks are currently running.` |
| 2 | **Classical Official Test (`2,541` rows)** | Recalculated Accuracy, Macro-P/R/F1, Pos-P/R/F1, and 2×2 CM directly from `results/classical_test_predictions_*.csv` vs raw `data/OSACT2022-sharedTask-test-*.txt` | **Exit 0** — `mismatches=0` across all 12 runs; exact ID & gold-label alignment (`2,541` rows, 0 nulls) |
| 3 | **McNemar & Error Analysis** | Independent recalculation of discordant pairs (`b`, `c`), `scipy.stats.binomtest` p-values, and `OFF`-not-`HS` FP overlap (`66/148 = 44.6%`) | **Exit 0** — `100% VERIFIED` |
| 4 | **Figure Inspection (PNG + PDF)** | Visual inspection of `fig4`, `fig5`, `fig6` PNGs + Pillow dimension & `%PDF-` header check across `fig1`–`fig7` | **Exit 0** — All 7 PNGs (300 DPI) and 7 PDFs valid |
| 5 | **Research Report Parity** | `zipfile` + XML text extraction of `RESEARCH_REPORT.docx` (`10,252` chars) vs `RESEARCH_REPORT.md` | **Exit 0** — All metrics, provisional markers, and citations match |
| 6 | **Colab ZIP Extraction & Preflight** | `unzip -tq arabic_hate_speech_colab.zip` + clean extraction to scratch + `environment_check.py` + `notebooks/02_transformers_colab.ipynb` JSON check | **Exit 0** — `Environment check PASSED.`, 6 `(model, task)` pairs verified |

---

## 2. Discrepancies Discovered & Corrections Applied

1. **Confusion Matrix Subplot Label Overlap (`fig5_taskA_classical_cm.png`, `fig6_taskB_classical_cm.png`):**  
   Visual inspection revealed the right subplot's `True` y-axis label slightly overlapping the `NOT_OFF` / `NOT_HS` tick label.  
   **Fix:** Updated `scripts/generate_figures.py` to use `figsize=(8.8, 3.5), constrained_layout=True`, regenerated all figures, and re-verified `fig5` visually (zero overlap).
2. **Multiple-Comparison Adjustment (`ERROR_ANALYSIS_REPORT.md`):**  
   Added explicit Bonferroni-adjusted threshold ($\alpha_{\text{adj}} = 0.05 / 3 = 0.0167$) for the 3 pairwise McNemar comparisons per task, noting that Subtask B's `SVM(char 2-5)` vs `SVM(word+char)` ($p=0.0204$) and `LogReg(word)` ($p=0.0361$) are significant at unadjusted $\alpha=0.05$ but borderline above $\alpha_{\text{adj}}=0.0167$.
3. **Rebuilt Colab ZIP:** Rebuilt `arabic_hate_speech_colab.zip` after the above fixes and verified clean extraction (`task-323`, Exit 0).

---

## 3. Exact Commands for All Six Full-Scale Transformer Experiments (Google Colab T4 GPU)

After uploading `arabic_hate_speech_colab.zip` to Google Colab (`Runtime > Change runtime type > T4 GPU`) and unzipping (`unzip -q arabic_hate_speech_colab.zip -d /content && cd /content/arabic_hate_speech`):

### Option A: Automated Runner (Recommended — includes OOM fallback, `--resume`, `--skip_completed`, `--eval_test`)
```bash
HF_HUB_DISABLE_XET=1 python scripts/run_all_transformers.py \
  --project_dir . --batch_size 16 --epochs 5 --lr 2e-5 --max_length 128 \
  --resume --skip_completed --eval_test
```

### Option B: Individual Commands for All Six Runs
```bash
# 1. MARBERT — Task A (Offensive Language)
HF_HUB_DISABLE_XET=1 python -m training.train_transformer --model MARBERT --task A_offensive --project_dir . --batch_size 16 --epochs 5 --lr 2e-5 --max_length 128 --resume --eval_test

# 2. MARBERT — Task B (Hate Speech)
HF_HUB_DISABLE_XET=1 python -m training.train_transformer --model MARBERT --task B_hate --project_dir . --batch_size 16 --epochs 5 --lr 2e-5 --max_length 128 --resume --eval_test

# 3. AraBERTv02-twitter — Task A (Offensive Language)
HF_HUB_DISABLE_XET=1 python -m training.train_transformer --model AraBERTv02-twitter --task A_offensive --project_dir . --batch_size 16 --epochs 5 --lr 2e-5 --max_length 128 --resume --eval_test

# 4. AraBERTv02-twitter — Task B (Hate Speech)
HF_HUB_DISABLE_XET=1 python -m training.train_transformer --model AraBERTv02-twitter --task B_hate --project_dir . --batch_size 16 --epochs 5 --lr 2e-5 --max_length 128 --resume --eval_test

# 5. mBERT — Task A (Offensive Language)
HF_HUB_DISABLE_XET=1 python -m training.train_transformer --model mBERT --task A_offensive --project_dir . --batch_size 16 --epochs 5 --lr 2e-5 --max_length 128 --resume --eval_test

# 6. mBERT — Task B (Hate Speech)
HF_HUB_DISABLE_XET=1 python -m training.train_transformer --model mBERT --task B_hate --project_dir . --batch_size 16 --epochs 5 --lr 2e-5 --max_length 128 --resume --eval_test
```

Each run saves:
- Best checkpoint & tokenizer: `models/{model}/{task}/`
- Recoverable epoch checkpoints: `checkpoints/{model}/{task}/`
- Training/validation loss logs: `logs/{model}_{task}_log.json`
- Predictions, confusion matrices & metrics: `transformer_results/`

---

## 4. Colab Readiness Verdict
**READY FOR GOOGLE COLAB GPU EXECUTION.** No local blockers remain; the only remaining requirement for `100%` completion is running the 6 Transformer experiments on a CUDA GPU and syncing `transformer_results/` and `logs/` back into `arabic_hate_speech/`.
