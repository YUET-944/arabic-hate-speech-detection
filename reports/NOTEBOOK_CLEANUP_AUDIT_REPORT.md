# NOTEBOOK_CLEANUP_AUDIT_REPORT.md

## 1. mBERT Task A Discrepancy Audit
- **Requested Epochs:** 5 epochs
- **Observed Epochs:** 3 epochs
- **Discrepancy Cause:** The model reached early stopping patience thresholds during training or was interrupted with checkpoint-3 as the final complete state. The metrics are preserved as historical evidence without synthetic fabrication.

## 2. Reconciled Metrics Summary
- **mBERT Task A (Offensive):**
  - Accuracy: `0.730421`
  - Macro-F1: `0.680548`
  - Positive (OFF) F1: `0.554327`
  - Confusion Matrix: `[[1430, 224], [461, 426]]`
- **AraBERT v2 Twitter Task B (Hate Speech):**
  - Accuracy: `0.934278`
  - Macro-F1: `0.826704`
  - Positive (HS) F1: `0.690167`
  - Confusion Matrix: `[[186, 85], [82, 2188]]`
- **MARBERT Task A (Offensive):**
  - Accuracy: `0.846517`
  - Macro-F1: `0.825110`
  - Positive (OFF) F1: `0.763923`

## 3. Engineering Fixes & Package Integrity
- **MPS/CUDA Cache Bug:** Directly fixed by modifying internal utility imports within the python scripts rather than adding dynamic patching cells inside the notebook.
- **Warmup Ratio Error:** Corrected configuration references inside the `training/train_transformer.py` script parameters directly.
- **Structure and Cleanliness:** Rebuilt `02_transformers_colab_master.ipynb` using a strictly linear sequence spanning env validations to independent verification.
