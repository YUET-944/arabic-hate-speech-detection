# Experiments & Benchmark Results

![Transformer Comparison](images/transformer-comparison.png)

## 1. Official Test Set Results (`n = 2,541`)

### Subtask A: Offensive Language Detection (`OFF` = Positive Class)
| Model | Family | Test Accuracy | Test Macro-F1 | Test Pos-F1 (`OFF`) | Notes |
|---|---|---:|---:|---:|---|
| Majority class | Classical | 0.6509 | 0.3943 | 0.0000 | Predicts `NOT_OFF` |
| Naive Bayes (word TF-IDF) | Classical | 0.7485 | 0.7056 | 0.5933 | `alpha=0.1` |
| Logistic Regression (word TF-IDF) | Classical | 0.7438 | 0.7210 | 0.6413 | `C=3`, balanced |
| Linear SVM (word TF-IDF) | Classical | 0.7430 | 0.7202 | 0.6402 | `C=0.3`, balanced |
| Linear SVM (char 2-5 TF-IDF) | Classical | 0.7895 | 0.7704 | 0.7043 | `C=0.3`, balanced |
| Linear SVM (word + char TF-IDF) | Classical | 0.7957 | 0.7754 | 0.7079 | Best classical Task A |
| `mBERT` | Transformer | 0.730421 | 0.680548 | 0.554327 | Stopped Epoch 3; best Epoch 1 (Dev Macro-F1 `0.7172`) |
| `MARBERT` | Transformer | **0.846517** | 0.825110 | 0.763923 | Best Epoch 1 |
| **`AraBERTv02-twitter`** | Transformer | 0.845336 | **0.827746** | **0.772701** | **Best overall Task A** |

### Subtask B: Hate Speech Detection (`HS` = Positive Class)
| Model | Family | Test Accuracy | Test Macro-F1 | Test Pos-F1 (`HS`) | Notes |
|---|---|---:|---:|---:|---|
| Majority class | Classical | 0.8933 | 0.4718 | 0.0000 | Predicts `NOT_HS` |
| Naive Bayes (word TF-IDF) | Classical | 0.8930 | 0.6132 | 0.2842 | `alpha=0.05` |
| Logistic Regression (word TF-IDF) | Classical | 0.8953 | 0.7262 | 0.5110 | `C=10`, balanced |
| Linear SVM (word TF-IDF) | Classical | 0.8933 | 0.7141 | 0.4877 | `C=1`, balanced |
| Linear SVM (char 2-5 TF-IDF) | Classical | 0.9067 | 0.7764 | 0.6057 | Best classical Task B |
| Linear SVM (word + char TF-IDF) | Classical | 0.8993 | 0.7629 | 0.5831 | `C=0.1`, balanced |
| `mBERT` | Transformer | 0.906730 | 0.771763 | 0.596252 | `0` warmup steps (linear scheduler) |
| `MARBERT` | Transformer | 0.918536 | 0.802984 | 0.652101 | Best Epoch 3 |
| **`AraBERTv02-twitter`** | Transformer | **0.934278** | **0.826704** | **0.690167** | **Best overall Task B** |

## 2. Known Experimental Limitations
- **`mBERT` Task A:** Training stopped early after **3 epochs** (`patience=2`); the actual best checkpoint was **Epoch 1** (`Dev Macro-F1 = 0.7172`), reconciled in `reports/MBERT_TASK_A_CHECKPOINT_DISCREPANCY_REPORT.md`.
- **`mBERT` Task B:** Executed with **`0` warmup steps** (linear decay scheduler) due to a `warmup_ratio` compatibility patch on Colab (`reports/FINAL_SCIENTIFIC_REPRODUCIBILITY_AUDIT.md`).
