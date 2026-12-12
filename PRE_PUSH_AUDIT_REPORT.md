# Phase 9 — Updated GitHub Pre-Push Audit Report

**Repository:** `arabic-hate-speech-osact5/`  
**Target Remote:** `https://github.com/YUET-944/arabic-hate-speech-detection`  
**Date:** 2026-12-12  
**Status:** Local documentation & hygiene blockers resolved; **ready for clean orphan-commit/stage & push upon explicit user approval**

---

## 1. Changes Made in Phase 9
1. **Google Drive Placeholder (`README.md`):** Replaced `[INSERT_GOOGLE_DRIVE_ARCHIVE_URL_HERE]` with **`Full project archive: Coming soon`** without inventing any URL.
2. **Dataset Redistribution Exclusion (`.gitignore`, `data/README.md`, `docs/DATASET.md`):**
   - Removed raw OSACT5 tweet files (`data/*.txt`) and tweet-text-bearing prediction CSVs (`results/classical/*predictions*.csv`) from the public repository working tree (`arabic_hate_speech/data/` and `arabic_hate_speech/results/` remain 100% preserved).
   - Retained `results/classical_original/predictions_*.csv` (IDs, labels, and predictions only; zero raw tweet text).
   - Updated `.gitignore` with `data/*.txt` and `results/classical/*predictions*.csv`.
   - Updated `docs/DATASET.md` with official QCRI download instructions (`https://alt.qcri.org/resources/OSACT2022/`), dataset structure, and redistribution caveat.
3. **License & Attribution:**
   - Kept `LICENSE` **uncreated** because explicit copyright/licensing authorization from all co-authors (Sana Shah, Urooj Idrees, instructor Zaheen Ahmad) is not yet confirmed, and OSACT5 data / pretrained model weights (`MARBERT`, `AraBERTv02-twitter`, `mBERT`) carry separate third-party terms.
   - **Recommended License Options for Original Code:** `MIT` (permissive, commercial-friendly) or `Apache-2.0` (permissive with explicit patent grant) — applied strictly to original source code, excluding OSACT5 data and third-party model weights.
   - Kept `CITATION.cff` with verified metadata only.

---

## 2. Files Excluded from Public Publication
- `data/OSACT2022-sharedTask-train.txt`, `dev.txt`, `test-tweets.txt`, `test-taskA-gold-labels.txt`, `test-taskB-gold-labels.txt`
- `results/classical/predictions_A_offensive.csv`, `predictions_B_hate.csv`, `classical_test_predictions_A_offensive.csv`, `classical_test_predictions_B_hate.csv`
- Binary checkpoints (`models/*/`, `checkpoints*/`), local `.venv/`, `__pycache__/`, `*_smoke*/`, `audit_diagnostics/`

---

## 3. Current Git Status & Remaining Warning
- **Modified:** `.gitignore`, `README.md`
- **Deleted from working tree:** `data/*.txt` (5 files), `results/classical/*predictions*.csv` (4 files)
- **Untracked:** `CITATION.cff`, `PRE_PUSH_AUDIT_REPORT.md`, `data/README.md`, `docs/`
- **CRITICAL HISTORY WARNING:** Because `data/*.txt` and `results/classical/*predictions*.csv` were present in the initial local commit (`HEAD`), simply committing their deletion would still leave raw tweets inside `.git` history. When you authorize publishing, create a clean orphan commit (`git checkout --orphan publish_main && git add -A && git commit ...`) before pushing to `https://github.com/YUET-944/arabic-hate-speech-detection` so zero raw tweets ever enter GitHub history.
- **Unresolved License Question:** Confirm whether to add an `MIT` or `Apache-2.0` `LICENSE` file for the original source code before/after publishing.
