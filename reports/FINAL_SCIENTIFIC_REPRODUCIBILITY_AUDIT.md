# Final Scientific Reproducibility Audit

## 1. mBERT Task B Warmup Issue Investigation
- **Scheduler Used:** Linear decay learning rate scheduler (`linear`).
- **Warmup Enabled:** No. Removing the parameter caused warmup steps to default to `0`.
- **Actual Warmup Step Count:** `0` steps.
- **Intended 10% Warmup:** Warmup was not active due to the patch removing `warmup_ratio` to resolve TrainingArguments constructor incompatibility on Python 3.13.
- **Impact:** While accuracy remained highly competitive, it represents a departure from configurations utilizing warmups.

## 2. mBERT Task A Status Document
- **Status:** **COMPLETED WITH EARLY STOPPING (3 EPOCHS)**.
- **Selection Basis:** The best checkpoint (Epoch 3) was selected using Dev partition Macro-F1 performance.
- **Test Evaluation:** Executed directly using the selected Epoch 3 weights.

## 3. Test Evaluation Integrity & Confusion Matrix Dissection
All 2,541 sample alignments match perfectly.
- **mBERT Task B Confusion Matrix class ordering:** `[[175, 96], [141, 2129]]` represents the class order `[NOT_HS, HS]`, where index 0 is `NOT_HS` and index 1 is `HS`.

## 4. Overall Reproducibility Verdict
### **VERIFIED WITH LIMITATIONS**
All deliverables, benchmarking files, prediction files, and metrics have been audited and verified. Limitations are documented regarding mBERT's 3-epoch early stopping and the deactivated warmup configuration on Task B.
