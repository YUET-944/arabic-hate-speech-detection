# Reproducibility & Audit Guide

## 1. Determinism & Verification
- **Random Seed:** `SEED = 42` across `run_experiments.py`, `training/config.py`, and `transformers.set_seed(42)`.
- **Classical Reproduction:** All 12 Dev classical experiments in `results/classical/results.json` match `results/classical_original/results.json` identically (`100%` exact match).
- **Unit & Integration Suite (`tests/test_pipeline.py`):** Verifies dataset counts/alignment, model-specific preprocessing, evaluation metrics, classical reproduction integrity, notebook JSON validity, and device-selection policies (`7/7` tests passing).

## 2. Audit Reports (`reports/`)
- `DATASET_VALIDATION_REPORT.md` — Full SHA-256 checksums, split sizes, and imbalance analysis.
- `ERROR_ANALYSIS_REPORT.md` — Paired McNemar exact tests (with Bonferroni $\alpha_{\text{adj}} = 0.0167$) and linguistic FP/FN breakdown.
- `MBERT_TASK_A_CHECKPOINT_DISCREPANCY_REPORT.md` — Reconciles Epoch 3 early stop vs Epoch 1 best checkpoint (`0.7172` Dev Macro-F1).
- `FINAL_SCIENTIFIC_REPRODUCIBILITY_AUDIT.md` — Documents `mBERT` Task B `0` warmup steps and test alignment verification.
- `FINAL_ARTIFACT_INTEGRITY_REPORT.md` — SHA-256 verification between Colab VM and Google Drive backups.
