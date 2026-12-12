# Phase 10 — Final Publication Content Audit & Clean-History Preparation Plan

**Repository:** `arabic-hate-speech-osact5/`  
**Target Remote:** `https://github.com/YUET-944/arabic-hate-speech-detection`  
**Audit Mode:** STRICTLY READ-ONLY *(zero Git commands executed, zero existing files modified)*  
**Audit Date:** 2026-12-12  
**Final Verdict:** **`READY FOR CLEAN-HISTORY PREPARATION`**

---

## 1. Audit A — Raw Tweet Leakage Scan (Working Tree: `94` Files)

Every `.py`, `.md`, `.json`, `.txt`, `.csv`, `.cff`, and `.ipynb` file in the current working tree was scanned for Arabic Unicode runs (`[\u0600-\u06FF]{3,}`) and OSACT5 tweet markers (`@USER`, `<LF>`, `NOT_OFF\t`, `NOT_HS\t`).

| Classification | Count | Exact Files & Verification |
|---|---:|---|
| **1. Safe for Publication** | **92** | All source code (`training/`, `scripts/`, `run_experiments.py`, `make_figures.py`, `environment_check.py`), `notebooks/` (including `02_transformers_colab_executed_record.ipynb`), `results/classical/*.{json,csv,png}`, `results/classical_original/*` (no `text` column), `results/transformer/*`, `figures/*`, `reports/*`, `docs/*`, `README.md`, `CITATION.cff`, `data/README.md`. Arabic/marker hits in code/docs are strictly regexes (`إأآا`, `@USER`, `<LF>`) or `[مستخدم]`. |
| **2. Contains Raw Tweet Text (Working Tree)** | **0** | All 5 `data/*.txt` files and 4 `results/classical/*predictions*.csv` files have already been removed from the working tree and added to `.gitignore`. |
| **3. Potentially Sensitive / Restricted** | **0** | `0` API keys/tokens, `0` `/Users/...` private paths, `0` Yummy Desserts files. |
| **4. Requires Manual Review** | **2** | `tests/test_pipeline.py` (contains synthetic test string `"@USER هتهزر معايا <LF> URL"` & `"تجربة نص عربي"`) and `scripts/run_arabert_mps_pilot.py` (`"تجربة نص عربي"`) — both are benign synthetic unit-test/inference strings, safe for publication. |

---

## 2. Audit B — Git History Inspection

- **Historical Commits:** `1` commit only: `e8504c3 (HEAD -> main) Initial commit: Arabic Hate Speech Detection (OSACT5) research repository`.
- **Historical Raw-Tweet Leakage (`e8504c3`):** Contains **9** files with raw OSACT5 data/tweet text (currently marked `D` in `git status`):
  1. `data/OSACT2022-sharedTask-train.txt` (8,887 rows)
  2. `data/OSACT2022-sharedTask-dev.txt` (1,270 rows)
  3. `data/OSACT2022-sharedTask-test-tweets.txt` (2,541 rows)
  4. `data/OSACT2022-sharedTask-test-taskA-gold-labels.txt` (2,541 rows)
  5. `data/OSACT2022-sharedTask-test-taskB-gold-labels.txt` (2,541 rows)
  6. `results/classical/predictions_A_offensive.csv` (1,271 lines, has `text`)
  7. `results/classical/predictions_B_hate.csv` (1,271 lines, has `text`)
  8. `results/classical/classical_test_predictions_A_offensive.csv` (2,542 lines, has `text`)
  9. `results/classical/classical_test_predictions_B_hate.csv` (2,542 lines, has `text`)
- **Orphan Branch Impact:** Creating an orphan publication branch from the current working tree (with `.gitignore` active) will **100% exclude** all 9 historical files from the new commit history while preserving `main` locally.

---

## 3. Audit C — Publication Integrity
- **`README.md` & `docs/*.md` Links:** **PASS** (`0` broken links).
- **Seven `docs/images/*.png` Assets:** **PASS** (all 7 valid and generated from verified CSVs).
- **Benchmark & CM Parity:** **PASS** (6 Transformer + 12 Classical rows match CSVs; CMs verified at `n = 2,541`).
- **`CITATION.cff` & `.gitignore`:** **PASS** (`CITATION.cff` valid CFF 1.2.0; `.gitignore` excludes `data/*.txt`, `results/classical/*predictions*.csv`, `.venv/`, caches, binary checkpoints).
- **Remaining Licensing Concern:** Root `LICENSE` is intentionally uncreated until co-authors (Sana Shah, Urooj Idrees, Zaheen Ahmad) confirm a code license (`MIT` or `Apache-2.0` recommended for original code only).

---

## 4. Audit D — Clean Publication Plan (NOT EXECUTED)

Run these commands only after you explicitly authorize publishing:

```bash
# 1. Create a recoverable local backup of the full repository state
cp -R "/Users/myounaskhan/Downloads/Urooj Aws Project/arabic-hate-speech-osact5" \
      "/Users/myounaskhan/Downloads/Urooj Aws Project/arabic-hate-speech-osact5-backup"

# 2. Preserve original 'main' branch and create an independent orphan publication branch
cd "/Users/myounaskhan/Downloads/Urooj Aws Project/arabic-hate-speech-osact5"
git checkout --orphan publish_main

# 3. Stage only .gitignore-approved working-tree files and verify zero raw-tweet files are staged
git add -A
git status --short
# Confirm NONE of data/*.txt or results/classical/*predictions*.csv appear in `git ls-files`

# 4. Commit clean publication history
git commit -m "Initial public release: Arabic Hate Speech Detection (OSACT5)"

# 5. Verify no raw tweets or >100 MiB files exist in the new commit
git ls-tree -r --name-only HEAD | grep -E "OSACT2022|predictions_.*\.csv" || echo "Clean: zero raw tweets"

# 6. Configure target remote and push ONLY publish_main -> main (do NOT push original local 'main')
git remote add origin https://github.com/YUET-944/arabic-hate-speech-detection.git
git remote -v
git push -u origin publish_main:main
```
