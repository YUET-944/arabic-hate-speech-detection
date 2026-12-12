# Visualization Index — OSACT5 Arabic Hate Speech Detection

All figures are exported in both high-resolution **PNG (300 DPI)** and vector **PDF** inside `arabic_hate_speech/figures/` by `scripts/generate_figures.py`.

## Generated Figures (Verified Local Data & Classical Experiments)
| Figure | Files | Description | Data Source |
|---|---|---|---|
| **Figure 1** | `fig1_dataset_distribution.{png,pdf}` | OSACT5 Train (`8,887`), Dev (`1,270`), and Test (`2,541`) split sizes and positive counts | Official `data/` |
| **Figure 2** | `fig2_taskA_distribution.{png,pdf}` | Subtask A (`OFF` vs `NOT_OFF`) class counts across Train, Dev, and Test | Official `data/` |
| **Figure 3** | `fig3_taskB_distribution.{png,pdf}` | Subtask B (`HS` vs `NOT_HS`) binary distribution and `HS1`–`HS6` subtype counts | Official `data/` |
| **Figure 4** | `fig4_classical_comparison.{png,pdf}` | Macro-F1 comparison of all 6 classical models on Dev vs Official Test | `results/results.json`, `results/classical_test_results.json` |
| **Figure 5** | `fig5_taskA_classical_cm.{png,pdf}` | Subtask A Official Test confusion matrices for top 2 classical models (`SVM w+c`, `SVM char`) | `results/classical_test_results.json` |
| **Figure 6** | `fig6_taskB_classical_cm.{png,pdf}` | Subtask B Official Test confusion matrices for top 2 classical models (`SVM char`, `SVM w+c`) | `results/classical_test_results.json` |
| **Figure 7** | `fig7_classical_training_time.{png,pdf}` | Classical baseline CPU training time across Subtask A & B (`n = 8,887`) | `results/classical_test_results.json` |

## Pending Figures (Auto-Generated After Colab GPU Execution)
Once `transformer_results/results.json` and `logs/*_log.json` are populated from Colab GPU runs, re-running `python scripts/generate_figures.py` will generate:
- **Figure 8:** Transformer model comparison (`MARBERT`, `AraBERTv02-twitter`, `mBERT`)
- **Figure 9:** Combined Classical vs Transformer comparison
- **Figure 10:** Transformer confusion matrices (Subtask A & B)
- **Figure 11:** Training & validation loss curves
- **Figure 12:** Training & validation Macro-F1 curves
