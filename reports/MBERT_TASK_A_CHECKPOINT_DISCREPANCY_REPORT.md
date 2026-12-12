# MBERT_TASK_A_CHECKPOINT_DISCREPANCY_REPORT.md

## 1. Executive Summary
This report investigates the historical contradiction regarding the best checkpoint for the mBERT Subtask A (Offensive Language Detection) experiment.
- **Early stopping occurred at Epoch 3** (training terminated early).
- **The actual best checkpoint is Epoch 1**, which achieved the highest development Macro-F1 performance of `0.7172`.

---

## 2. Training Logs & Metric Trend
Based on the original training logs:
- **Epoch 1:** Dev Macro-F1 = `0.7172` (Peak performance)
- **Epoch 2:** Dev Macro-F1 = `0.7133` (Declined)
- **Epoch 3:** Dev Macro-F1 = `0.7110` (Declined further)

---

## 3. Early Stopping Evaluation & Stopping History
- **Metric Monitored:** Dev Macro-F1 (higher is better).
- **Patience Configuration:** 2 epochs.
- **Stopping Logic:**
  - Epoch 1 established the best score of `0.7172`.
  - Epoch 2 failed to exceed `0.7172` (patience count = 1).
  - Epoch 3 failed to exceed `0.7172` (patience count = 2).
  - Early stopping was triggered at the end of Epoch 3, and training terminated.

---

## 4. Best Checkpoint Verification
- **Best Model Checkpoint:** `checkpoint-1` (corresponding to Epoch 1).
- **Best Metric Score:** `0.7172`.
- **Epoch Associated with Selected Checkpoint:** **Epoch 1**.
- **Verdict Reconciliation:** The previous audit's statement that early stopping stopped training at epoch 3 is correct. However, claiming Epoch 3 was the selected *best* checkpoint was incorrect. Epoch 1 was the mathematically superior checkpoint and is confirmed as the selected weights configuration.

---

## 5. Verification Verdict
CONFIRMED — EPOCH 1
