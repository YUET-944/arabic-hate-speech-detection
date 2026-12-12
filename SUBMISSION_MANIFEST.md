# GitHub Repository Submission Manifest — Arabic Hate Speech Detection (OSACT5)

**Repository Directory:** `arabic-hate-speech-osact5/`  
**Date:** 2026-12-12

---

## 1. Included Components (Git-Tracked)
- `README.md`, `.gitignore`, `SUBMISSION_MANIFEST.md`
- **Source Code:** `training/` (`config.py`, `device.py`, `evaluate.py`, `train_transformer.py`), `scripts/` (`run_all_transformers.py`, `evaluate_classical_test.py`, `error_analysis.py`, `generate_figures.py`, `run_arabert_mps_pilot.py`), `tests/test_pipeline.py`, `run_experiments.py`, `make_figures.py`, `environment_check.py`
- **Notebooks:** `notebooks/01_baselines.ipynb`, `notebooks/02_transformers_colab.ipynb`, `notebooks/02_transformers_colab_executed_record.ipynb`
- **Dependencies & Docs:** `requirements.txt`, `requirements_colab.txt`, `DATASET.md`, `environment_setup.md`, `COLAB_EXECUTION_GUIDE.md`
- **Dataset (`data/`):** All 5 official OSACT5 files (`8,887` train / `1,270` dev / `2,541` test + gold labels, `~2.0 MB` total)
- **Results & Figures:** `results/classical/` (Dev + Official Test), `results/classical_original/` (immutable reference), `results/transformer/` (`FINAL_TRANSFORMER_COMPARISON.csv`, `FINAL_EXPERIMENT_STATUS.json`), `figures/` (`fig1`–`fig7` PNG + PDF + `VISUALIZATION_INDEX.md`)
- **Reports (`reports/`):** `RESEARCH_REPORT.{md,docx}`, `FINAL_RESULTS_REPORT.md`, `ERROR_ANALYSIS_REPORT.md`, `DATASET_VALIDATION_REPORT.md`, `REPRODUCIBILITY_REPORT.md`, `FINAL_COMPLETION_AUDIT.md`, `COLAB_MIGRATION_READINESS_REPORT.md`, `PHASE_11_VERIFICATION_REPORT.md`, `PHASE_12_COLAB_PREFLIGHT_REPORT.md`, `MBERT_TASK_A_CHECKPOINT_DISCREPANCY_REPORT.md`, `NOTEBOOK_CLEANUP_AUDIT_REPORT.md`, `FINAL_ARTIFACT_INTEGRITY_REPORT.md`, `FINAL_SCIENTIFIC_REPRODUCIBILITY_AUDIT.md`
- **Model Metadata:** `models/CHECKPOINTS_MANIFEST.md`

---

## 2. Excluded Large Artifacts & Caches
- **Complete Google Drive Submission Archive (`~9 GB`):** Excluded from Git history and Git LFS; referenced via placeholder URL in `README.md`.
- **Trained Model Binary Weights (`~3.5+ GB` total):** `models/*/` and `checkpoints*/` (`*.bin`, `*.safetensors`, `*.pt`) hosted externally on Google Drive (`/content/drive/MyDrive/arabic_hate_speech_runs/`).
- **Local Virtual Environment & Caches:** `.venv/`, `__pycache__/`, `*.pyc`, `.DS_Store`, `*_smoke*/`, `audit_diagnostics/`.
- **Unrelated Workspace & Credentials:** Yummy Desserts Node.js/SQLite project files (`server.js`, `node_modules/`, `.env`, etc.) and any API keys/tokens.
