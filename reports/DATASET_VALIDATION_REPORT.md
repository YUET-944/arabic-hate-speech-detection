# OSACT5 Dataset Validation Report

**Date:** 2026-12-10  
**Dataset:** OSACT5 (OSACT 2022) Arabic Offensive Language & Hate Speech Detection  
**Source Directory:** `arabic_hate_speech/data/` *(original raw files preserved unmodified)*

---

## 1. File Integrity & Full SHA-256 Checksums

| File | Rows | Bytes | Encoding | Full SHA-256 |
|---|---:|---:|---|---|
| `OSACT2022-sharedTask-train.txt` | 8,887 | 1,502,506 | UTF-8 | `f66d06d750342e2a9fdbddc4a71a1e817b5a904a070abe3a106a1de0785b3c0f` |
| `OSACT2022-sharedTask-dev.txt` | 1,270 | 211,355 | UTF-8 | `b0a00b89377cdceeec4e1c205350c6be2f3395f85b42e638396cc1f2dc9a3cd1` |
| `OSACT2022-sharedTask-test-tweets.txt` | 2,541 | 348,638 | UTF-8 | `4c884564db9eb120874362d34407420ab3d3d6b61362ce1b7430fc0daa565233` |
| `OSACT2022-sharedTask-test-taskA-gold-labels.txt` | 2,541 | 16,780 | UTF-8 | `42241f6bb9f381086f357175b5572f6803929dd80afc6534ce9fb749b7c50c42` |
| `OSACT2022-sharedTask-test-taskB-gold-labels.txt` | 2,541 | 16,703 | UTF-8 | `f790302c3fe49a9105dc92a1515af8ea6f6bc7b275954576772dc7270c39b88b` |

Total records across all 3 splits: **`12,698`** (`70.0%` train / `10.0%` dev / `20.0%` test).

---

## 2. Schema, Missing Values & Duplicate Audit

| Split | Shape | ID Range | Unique IDs | Dup Texts (Within Split) | Empty Texts | Null Values |
|---|---|---|---:|---:|---:|---:|
| `train` | `(8887, 6)` | `1`–`8887` | 8,887 | 0 | 0 | 0 |
| `dev` | `(1270, 6)` | `8888`–`10157` | 1,270 | 0 | 0 | 0 |
| `test-tweets` | `(2541, 2)` | `10158`–`12698` | 2,541 | 0 | 0 | 0 |
| `test-gold-A` | `(2541, 1)` | *(positional)* | N/A | N/A | N/A | 0 |
| `test-gold-B` | `(2541, 1)` | *(positional)* | N/A | N/A | N/A | 0 |

- **Cross-split ID overlap:** `0` across all pairs (`train-dev`, `dev-test`, `train-test`).
- **Cross-split exact text overlap:** `0` (`train-dev`), `0` (`dev-test`), `1` (`train-test`).
- **Positional Alignment:** `test-tweets` (`2,541` rows) aligns 1-to-1 by row index with `test-taskA-gold-labels.txt` (`2,541` rows) and `test-taskB-gold-labels.txt` (`2,541` rows).

---

## 3. Label Distributions & Class Imbalance

### Subtask A: Offensive Language Detection (`OFF` = 1, `NOT_OFF` = 0)
| Split | Total | `NOT_OFF` (0) | `OFF` (1) | Positive Rate | Imbalance Ratio (Neg:Pos) |
|---|---:|---:|---:|---:|---:|
| `train` | 8,887 | 5,715 | 3,172 | 35.69% | 1.80 : 1 |
| `dev` | 1,270 | 866 | 404 | 31.81% | 2.14 : 1 |
| `test` | 2,541 | 1,654 | 887 | 34.91% | 1.86 : 1 |

### Subtask B: Hate Speech Detection (`HS` = 1, `NOT_HS` = 0)
| Split | Total | `NOT_HS` (0) | `HS` (1) | Positive Rate | Imbalance Ratio (Neg:Pos) |
|---|---:|---:|---:|---:|---:|
| `train` | 8,887 | 7,928 | 959 | 10.79% | 8.27 : 1 |
| `dev` | 1,270 | 1,161 | 109 | 8.58% | 10.65 : 1 |
| `test` | 2,541 | 2,270 | 271 | 10.67% | 8.38 : 1 |

**Imbalance Impact:** Because `HS` represents only ~8.6%–10.8% of tweets, a Majority Class classifier achieves `89.33%`–`91.42%` accuracy while scoring `0.0000` positive-class F1. Therefore, **Macro-F1** is used as the primary model selection metric, paired with class-weighted training (`class_weight='balanced'` for classical linear models; inverse-frequency `cross_entropy` weights for Transformers).

---

## 4. Preprocessing Consistency Verification
- **Classical Baselines (`run_experiments.py`):** Applies Arabic normalization (`<LF>`→space, `@USER`/`URL` removal, diacritics & tatweel stripping, Alef/Yaa/Taa Marbuta normalization, elongation collapse `<=2`, underscore splitting) for TF-IDF feature extraction.
- **Transformers (`training/train_transformer.py`):** Uses model-specific preprocessing (`ArabertPreprocessor` for `AraBERTv02-twitter`; raw tweet preservation with `<LF>`/whitespace cleanup for `MARBERT` and `mBERT`).
