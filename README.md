# Arabic Hate Speech & Offensive Language Detection (OSACT5)

**Performance Comparison of State-of-the-Art NLP Models for Arabic Hate Speech Detection**

![Project Overview](docs/images/project-overview.png)

> [!IMPORTANT]
> **Full project archive: Coming soon**  
> *(Binary model checkpoints and raw OSACT5 datasets are excluded from this public repository. See [`models/CHECKPOINTS_MANIFEST.md`](models/CHECKPOINTS_MANIFEST.md), [`docs/DATASET.md`](docs/DATASET.md), and [`SUBMISSION_MANIFEST.md`](SUBMISSION_MANIFEST.md).)*

---

## Table of Contents
- [1. Project Introduction](#1-project-introduction)
- [2. Overview and Research Objectives](#2-overview-and-research-objectives)
- [3. Key Features](#3-key-features)
- [4. Two Classification Tasks](#4-two-classification-tasks)
- [5. OSACT5 Dataset Description](#5-osact5-dataset-description)
- [6. Classical ML Baseline Architectures](#6-classical-ml-baseline-architectures)
- [7. Transformer Architectures](#7-transformer-architectures)
- [8. System Architecture](#8-system-architecture)
- [9. End-to-End Workflow](#9-end-to-end-workflow)
- [10. Project Visuals & Charts](#10-project-visuals--charts)
- [11. Performance Comparison](#11-performance-comparison)
- [12. Confusion Matrix Visualizations](#12-confusion-matrix-visualizations)
- [13. Training Configuration](#13-training-configuration)
- [14. Installation Instructions](#14-installation-instructions)
- [15. Execution Instructions](#15-execution-instructions)
- [16. Evaluation Methodology](#16-evaluation-methodology)
- [17. Reproducibility and Audit Information](#17-reproducibility-and-audit-information)
- [18. Experimental Limitations](#18-experimental-limitations)
- [19. Repository Structure](#19-repository-structure)
- [20. Dataset and Pretrained Model References](#20-dataset-and-pretrained-model-references)
- [21. Acknowledgements and Citations](#21-acknowledgements-and-citations)

---

## 1. Project Introduction
Automated moderation of Arabic social media requires models capable of handling rich morphological inflection, regional dialects, orthographic variation, and severe class imbalance. This repository implements a reproducible benchmark comparing classical TF-IDF classifiers against Arabic-pretrained and multilingual Transformer models on the **OSACT5 (OSACT 2022)** shared-task dataset.

## 2. Overview and Research Objectives
1. Establish 100% reproducible classical machine learning baselines on OSACT5 Subtask A and Subtask B.
2. Fine-tune three Transformer architectures (`MARBERT`, `AraBERTv02-twitter`, and `mBERT`) with model-specific Arabic preprocessing and class-weighted loss.
3. Enforce strict zero-leakage evaluation on the held-out `2,541`-tweet official OSACT5 test set.
4. Provide full statistical testing (McNemar exact tests), error analysis, and audit documentation.

## 3. Key Features
- **Dual-Track Pipeline:** Classical TF-IDF (CPU) + Transformer fine-tuning (Colab T4 GPU / MPS / CPU).
- **Model-Specific Preprocessing:** `ArabertPreprocessor` for `AraBERTv02-twitter`; raw tweet preservation for `MARBERT` and `mBERT`.
- **Imbalance-Aware Training:** `class_weight='balanced'` for classical linear models and inverse-frequency `WeightedTrainer` loss for Transformers.
- **Zero Test-Set Leakage:** Official test labels are never used for training, preprocessing, class weights, or early stopping.
- **Full Audit Trail:** Includes SHA-256 dataset validation, McNemar significance tests, and Colab reproducibility audits.

## 4. Two Classification Tasks
- **Task A — Offensive Language Detection (`A_offensive`):** Binary classification distinguishing offensive tweets (`OFF`, positive class `1`) from non-offensive tweets (`NOT_OFF`, `0`).
- **Task B — Hate Speech Detection (`B_hate`):** Binary classification distinguishing hate speech (`HS` / `HS1`–`HS6`, positive class `1`) from non-hateful tweets (`NOT_HS`, `0`).

## 5. OSACT5 Dataset Description
Official QCRI OSACT5 (2022) dataset (`12,698` Arabic tweets total; see [`docs/DATASET.md`](docs/DATASET.md) & [`reports/DATASET_VALIDATION_REPORT.md`](reports/DATASET_VALIDATION_REPORT.md)):

| Split | File | Rows | Task A `OFF` (%) | Task B `HS` (%) |
|---|---|---:|---:|---:|
| **Train** | `data/OSACT2022-sharedTask-train.txt` | 8,887 | 3,172 (35.69%) | 959 (10.79%) |
| **Dev** | `data/OSACT2022-sharedTask-dev.txt` | 1,270 | 404 (31.81%) | 109 (8.58%) |
| **Official Test** | `data/OSACT2022-sharedTask-test-tweets.txt` + gold labels | 2,541 | 887 (34.91%) | 271 (10.67%) |

## 6. Classical ML Baseline Architectures
Implemented in [`run_experiments.py`](run_experiments.py) and [`scripts/evaluate_classical_test.py`](scripts/evaluate_classical_test.py):
- **Majority Class:** `DummyClassifier(strategy='most_frequent')`
- **Multinomial Naive Bayes:** Word TF-IDF `(1, 2)`
- **Logistic Regression:** Word TF-IDF `(1, 2)`, `class_weight='balanced'`
- **Linear SVM (`LinearSVC`):** Word TF-IDF `(1, 2)`, Character `char_wb` TF-IDF `(2, 5)`, and `FeatureUnion` Word + Char TF-IDF (`class_weight='balanced'`)

## 7. Transformer Architectures
Implemented in [`training/train_transformer.py`](training/train_transformer.py):
- **MARBERT (`UBC-NLP/MARBERT`):** Pretrained on 1B Arabic tweets; preserves raw tweet orthography (`@USER`, `URL`, diacritics, emojis).
- **AraBERT v2 Twitter (`aubmindlab/bert-base-arabertv02-twitter`):** Twitter-adapted Arabic BERT using official `ArabertPreprocessor` (`@USER` → `[مستخدم]`).
- **mBERT (`bert-base-multilingual-cased`):** 104-language cased BERT (`119k` WordPiece vocabulary); preserves casing and raw tweet tokens.

## 8. System Architecture
![System Architecture](docs/images/system-architecture.png)

Detailed component breakdown: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## 9. End-to-End Workflow
![Experiment Workflow](docs/images/experiment-workflow.png)

## 10. Project Visuals & Charts
### Transformer Official Test Comparison
![Transformer Comparison](docs/images/transformer-comparison.png)

### Classical ML Baseline Comparison (Dev vs Official Test)
![Classical ML Comparison](docs/images/classical-ml-comparison.png)

## 11. Performance Comparison
All metrics below are evaluated on the **Official OSACT5 Test Set (`n = 2,541`)**; full tables are in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) and [`results/`](results/).

### Transformer Models (Official Test, `n = 2,541`)
| Model | Task A Accuracy | Task A Macro-F1 | Task A Pos-F1 (`OFF`) | Task B Accuracy | Task B Macro-F1 | Task B Pos-F1 (`HS`) |
|---|---:|---:|---:|---:|---:|---:|
| **MARBERT** | **0.846517** | 0.825110 | 0.763923 | 0.918536 | 0.802984 | 0.652101 |
| **AraBERT v2 Twitter** | 0.845336 | **0.827746** | **0.772701** | **0.934278** | **0.826704** | **0.690167** |
| **mBERT** | 0.730421 | 0.680548 | 0.554327 | 0.906730 | 0.771763 | 0.596252 |

> **Key Result:** **AraBERT v2 Twitter** achieved the highest reported Macro-F1 on both **Task A (`0.827746`)** and **Task B (`0.826704`)**, outperforming `MARBERT` (`0.825110` / `0.802984`), `mBERT` (`0.680548` / `0.771763`), and the best classical Linear SVM baselines (`0.7754` / `0.7764`).

### Classical ML Baselines (Official Test, `n = 2,541`)
| Model | Task A Acc | Task A Macro-F1 | Task A Pos-F1 | Task B Acc | Task B Macro-F1 | Task B Pos-F1 |
|---|---:|---:|---:|---:|---:|---:|
| Majority class | 0.6509 | 0.3943 | 0.0000 | 0.8933 | 0.4718 | 0.0000 |
| Naive Bayes (word TF-IDF) | 0.7485 | 0.7056 | 0.5933 | 0.8930 | 0.6132 | 0.2842 |
| Logistic Regression (word TF-IDF) | 0.7438 | 0.7210 | 0.6413 | 0.8953 | 0.7262 | 0.5110 |
| Linear SVM (word TF-IDF) | 0.7430 | 0.7202 | 0.6402 | 0.8933 | 0.7141 | 0.4877 |
| Linear SVM (char 2-5 TF-IDF) | 0.7895 | 0.7704 | 0.7043 | **0.9067** | **0.7764** | **0.6057** |
| Linear SVM (word + char TF-IDF) | **0.7957** | **0.7754** | **0.7079** | 0.8993 | 0.7629 | 0.5831 |

## 12. Confusion Matrix Visualizations
### Task A — Offensive Language Detection (Official Test, `n = 2,541`)
![Task A Confusion Matrix](docs/images/task-a-confusion-matrix.png)

### Task B — Hate Speech Detection (Official Test, `n = 2,541`)
![Task B Confusion Matrix](docs/images/task-b-confusion-matrix.png)

## 13. Training Configuration
Defined in [`training/config.py`](training/config.py):
- **Colab T4 GPU:** `learning_rate=2e-5`, `batch_size=16`, `epochs=5`, `max_length=128`, `weight_decay=0.01`, `warmup_ratio=0.1`, `fp16=True`, `seed=42`, `EarlyStoppingCallback(patience=2)` on `eval_macro_f1`.
- **Hardware-Aware Local Fallback (`training/device.py`):** Explicit `cuda` / `mps` / `cpu` selection with no silent post-failure device switching.

## 14. Installation Instructions
See [`docs/INSTALLATION.md`](docs/INSTALLATION.md):
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python environment_check.py
```

## 15. Execution Instructions
- **Local Classical Baselines:** `python run_experiments.py --data_dir data --out_dir results/classical` followed by `python scripts/evaluate_classical_test.py`.
- **Google Colab Transformers:** Open [`notebooks/02_transformers_colab.ipynb`](notebooks/02_transformers_colab.ipynb) on a T4 GPU runtime (see [`COLAB_EXECUTION_GUIDE.md`](COLAB_EXECUTION_GUIDE.md)).

## 16. Evaluation Methodology
Models are trained on `train` (`8,887`), tuned/selected solely on `dev` (`1,270`) using **Macro-F1**, and evaluated once post-selection on `official test` (`2,541`). Paired statistical significance for classical baselines is assessed using two-sided exact McNemar tests with Bonferroni adjustment ($\alpha_{\text{adj}} = 0.0167$).

## 17. Reproducibility and Audit Information
See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) and [`reports/`](reports/):
- `tests/test_pipeline.py` (`7/7` unit & integration tests passing).
- `results/classical/` reproduces `results/classical_original/` with `100%` exact match.

## 18. Experimental Limitations
- **`mBERT` Task A:** Training stopped early after **3 epochs** (`patience=2`); its actual best checkpoint was **Epoch 1** (`Dev Macro-F1 = 0.7172`). See [`reports/MBERT_TASK_A_CHECKPOINT_DISCREPANCY_REPORT.md`](reports/MBERT_TASK_A_CHECKPOINT_DISCREPANCY_REPORT.md).
- **`mBERT` Task B:** Executed with **`0` warmup steps** (linear decay scheduler) due to a `warmup_ratio` compatibility patch on Colab. See [`reports/FINAL_SCIENTIFIC_REPRODUCIBILITY_AUDIT.md`](reports/FINAL_SCIENTIFIC_REPRODUCIBILITY_AUDIT.md).
- **Binary Checkpoints:** Full trained weights (`~3.5+ GB`) are hosted externally on Google Drive ([`models/CHECKPOINTS_MANIFEST.md`](models/CHECKPOINTS_MANIFEST.md)).

## 19. Repository Structure
```text
arabic-hate-speech-osact5/
├── README.md
├── CITATION.cff
├── SUBMISSION_MANIFEST.md
├── requirements.txt / requirements_colab.txt
├── run_experiments.py / make_figures.py / environment_check.py
├── training/              # config.py, device.py, evaluate.py, train_transformer.py
├── scripts/               # run_all_transformers.py, evaluate_classical_test.py, error_analysis.py, generate_figures.py
├── tests/                 # test_pipeline.py
├── notebooks/             # 01_baselines.ipynb, 02_transformers_colab.ipynb, 02_transformers_colab_executed_record.ipynb
├── data/                  # Official OSACT5 train/dev/test/gold-label files
├── results/               # classical/, classical_original/, transformer/
├── figures/               # Publication PNG/PDF figures
├── reports/               # Research report (MD/DOCX) and audit reports
├── models/                # CHECKPOINTS_MANIFEST.md
└── docs/                  # ARCHITECTURE.md, EXPERIMENTS.md, DATASET.md, REPRODUCIBILITY.md, INSTALLATION.md, images/
```

## 20. Dataset and Pretrained Model References
- **OSACT5:** H. Mubarak, H. Al-Khalifa, A. Al-Thubaity (2022), *"Overview of OSACT5 Shared Task on Arabic Offensive Language and Hate Speech Detection,"* LREC OSACT5. https://alt.qcri.org/resources/OSACT2022/
- **MARBERT:** M. Abdul-Mageed et al. (2021), `UBC-NLP/MARBERT`, ACL-IJCNLP. https://aclanthology.org/2021.acl-long.551/
- **AraBERTv02-twitter:** W. Antoun et al. (2020/2021), `aubmindlab/bert-base-arabertv02-twitter`, OSACT4. https://aclanthology.org/2020.osact-1.2/
- **mBERT:** J. Devlin et al. (2019), `bert-base-multilingual-cased`, NAACL-HLT. https://aclanthology.org/N19-1423/

## 21. Acknowledgements and Citations
Project by **Sana Shah (23MDBCS512)** and **Urooj Idrees (23MDBCS536)**, supervised by **Zaheen Ahmad**. See [`CITATION.cff`](CITATION.cff).
