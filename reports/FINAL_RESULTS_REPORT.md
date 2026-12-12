# Final Results Report — Arabic Hate Speech Detection (OSACT5)

**Date:** 2026-12-10  
**Status:** Classical Baselines **100% Complete** (Dev + Official Test); Full-Scale Transformers **Pending Colab GPU Execution (`0 / 6`)**

---

## 1. Subtask A: Offensive Language Detection (`OFF` = Positive Class)

### A1. Classical Models — Official Dev (`n = 1,270`) & Official Test (`n = 2,541`)
| Model | Family | Dev Macro-F1 | Test Acc | Test Macro-P | Test Macro-R | Test Macro-F1 | Test Pos-P | Test Pos-R | Test Pos-F1 | Train (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority class | Classical | 0.4054 | 0.6509 | 0.3255 | 0.5000 | 0.3943 | 0.0000 | 0.0000 | 0.0000 | 0.32 |
| Naive Bayes (word TF-IDF) | Classical | 0.6880 | 0.7485 | 0.7273 | 0.6968 | 0.7056 | 0.6813 | 0.5254 | 0.5933 | 0.32 |
| Logistic Regression (word TF-IDF) | Classical | 0.7040 | 0.7438 | 0.7190 | 0.7235 | 0.7210 | 0.6272 | 0.6561 | 0.6413 | 0.41 |
| Linear SVM (word TF-IDF) | Classical | 0.7015 | 0.7430 | 0.7182 | 0.7226 | 0.7202 | 0.6261 | 0.6550 | 0.6402 | 0.36 |
| Linear SVM (char 2-5 TF-IDF) | Classical | 0.7615 | 0.7895 | 0.7682 | 0.7729 | 0.7704 | 0.6909 | 0.7182 | 0.7043 | 2.58 |
| **Linear SVM (word + char TF-IDF)** | Classical | **0.7635** | **0.7957** | **0.7752** | **0.7757** | **0.7754** | **0.7067** | **0.7091** | **0.7079** | 3.04 |

### A2. Transformer Models — Full-Scale (`0 / 6` Completed)
| Model | Family | Status | Dev Macro-F1 | Official Test Macro-F1 |
|---|---|---|---:|---:|
| `UBC-NLP/MARBERT` | Transformer | **Pending Colab GPU** | — | — |
| `aubmindlab/bert-base-arabertv02-twitter` | Transformer | **Pending Colab GPU** | — | — |
| `bert-base-multilingual-cased` (mBERT) | Transformer | **Pending Colab GPU** | — | — |

---

## 2. Subtask B: Hate Speech Detection (`HS` = Positive Class)

### B1. Classical Models — Official Dev (`n = 1,270`) & Official Test (`n = 2,541`)
| Model | Family | Dev Macro-F1 | Test Acc | Test Macro-P | Test Macro-R | Test Macro-F1 | Test Pos-P | Test Pos-R | Test Pos-F1 | Train (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority class | Classical | 0.4776 | 0.8933 | 0.4467 | 0.5000 | 0.4718 | 0.0000 | 0.0000 | 0.0000 | 0.45 |
| Naive Bayes (word TF-IDF) | Classical | 0.6187 | 0.8930 | 0.7031 | 0.5875 | 0.6132 | 0.4954 | 0.1993 | 0.2842 | 0.46 |
| Logistic Regression (word TF-IDF) | Classical | 0.6872 | 0.8953 | 0.7255 | 0.7269 | 0.7262 | 0.5092 | 0.5129 | 0.5110 | 0.51 |
| Linear SVM (word TF-IDF) | Classical | 0.6835 | 0.8933 | 0.7189 | 0.7096 | 0.7141 | 0.5000 | 0.4760 | 0.4877 | 0.38 |
| **Linear SVM (char 2-5 TF-IDF)** | Classical | **0.7513** | **0.9067** | **0.7556** | **0.8032** | **0.7764** | **0.5515** | **0.6716** | **0.6057** | 2.69 |
| Linear SVM (word + char TF-IDF) | Classical | 0.7365 | 0.8993 | 0.7400 | 0.7941 | 0.7629 | 0.5219 | 0.6605 | 0.5831 | 2.71 |

### B2. Transformer Models — Full-Scale (`0 / 6` Completed)
| Model | Family | Status | Dev Macro-F1 | Official Test Macro-F1 |
|---|---|---|---:|---:|
| `UBC-NLP/MARBERT` | Transformer | **Pending Colab GPU** | — | — |
| `aubmindlab/bert-base-arabertv02-twitter` | Transformer | **Pending Colab GPU** | — | — |
| `bert-base-multilingual-cased` (mBERT) | Transformer | **Pending Colab GPU** | — | — |

---

## 3. Best Model Summary (Current Verified Scope)
- **Best Classical Model (Subtask A):** `Linear SVM (word + char TF-IDF)` — Dev Macro-F1: **`0.7635`**, Official Test Macro-F1: **`0.7754`**.
- **Best Classical Model (Subtask B):** `Linear SVM (char 2-5 TF-IDF)` — Dev Macro-F1: **`0.7513`**, Official Test Macro-F1: **`0.7764`**.
- **Best Overall Model (Including Transformers):** *Pending completion of the 6 Colab GPU Transformer experiments.*
