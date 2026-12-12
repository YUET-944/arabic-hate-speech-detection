# Performance Comparison of State-of-the-Art NLP Models for Arabic Offensive Language and Hate Speech Detection

**Authors:** Sana Shah (23MDBCS512), Urooj Idrees (23MDBCS536)  
**Instructor:** Zaheen Ahmad  
**Dataset:** OSACT5 (OSACT 2022)  
**Report Status:** **PROVISIONAL DRAFT** *(Classical Baselines 100% Verified on Dev & Official Test; Full-Scale Transformer Experiments 0/6 Pending Colab GPU Execution)*

---

## 1. Abstract *(Provisional)*
This study investigates Arabic offensive language detection (Subtask A) and hate speech detection (Subtask B) on the OSACT5 benchmark (12,698 tweets: 8,887 train, 1,270 dev, 2,541 test). We establish reproducible classical baselines (Majority Class, Naive Bayes, Logistic Regression, and Linear SVM with word, character 2–5, and word+char TF-IDF features) and implement a modular Transformer fine-tuning pipeline for `MARBERT`, `AraBERTv02-twitter`, and `mBERT`. On the official 2,541-tweet test set, `Linear SVM (word + char TF-IDF)` achieves the highest classical Macro-F1 on Subtask A (`0.7754`), while `Linear SVM (char 2–5 TF-IDF)` achieves the highest classical Macro-F1 on Subtask B (`0.7764`), significantly outperforming word-only baselines under paired McNemar testing ($p < 0.05$). Full-scale GPU fine-tuning of the three Transformer architectures (`0 / 6` executed locally due to hardware constraints) is prepared for Google Colab T4 GPU execution; final cross-family conclusions remain provisional until those runs complete.

## 2. Keywords
Arabic NLP, Offensive Language Detection, Hate Speech Detection, OSACT5, TF-IDF, Linear SVM, MARBERT, AraBERTv02-twitter, mBERT, Class Imbalance.

## 3. Introduction
Arabic social media content exhibits rich morphological inflection, orthographic variation, code-switching, and diverse regional dialects (e.g., Gulf, Egyptian, Levantine). Automated moderation requires distinguishing general profanity or offensive remarks from targeted hate speech against protected groups.

## 4. Research Problem
Severe class imbalance in Arabic hate speech corpora (only `10.79%` positive in OSACT5 train and `10.67%` in official test) causes accuracy-driven models to over-predict the majority class, while lexical ambiguity causes surface-level classifiers to conflate offensive language with hate speech.

## 5. Research Objectives
1. Reproduce and validate classical machine learning baselines on OSACT5 Subtask A and Subtask B.
2. Evaluate classical models on the held-out 2,541-tweet official OSACT5 test set without test-set leakage.
3. Implement a reproducible, model-specific Transformer fine-tuning pipeline (`MARBERT`, `AraBERTv02-twitter`, `mBERT`).
4. Compare model families using Macro-F1, positive-class metrics, confusion matrices, paired statistical tests, and linguistic error analysis.

## 6. Research Questions
- **RQ1:** How strongly do character n-grams (`2–5`) improve classical Arabic offensive and hate speech detection over word n-grams (`1–2`)?
- **RQ2:** To what extent do Arabic-pretrained Transformers (`MARBERT`, `AraBERTv02-twitter`) outperform multilingual `mBERT` and classical TF-IDF baselines? *(Pending Colab GPU runs)*
- **RQ3:** What linguistic and structural error patterns drive false positives and false negatives in Subtask A and Subtask B?

## 7. Literature Review
- **OSACT5 Shared Task:** Mubarak et al. (2022) introduced the OSACT5 Arabic Offensive Language and Hate Speech dataset (`12,698` tweets) with fine-grained hate subtypes (`HS1`–`HS6`).
- **MARBERT:** Abdul-Mageed et al. (2021) pretrained MARBERT on 1B Arabic tweets specifically to capture dialectal Arabic and social media orthography.
- **AraBERTv02-twitter:** Antoun et al. (2020, 2021) developed AraBERTv02 with a dedicated `ArabertPreprocessor` and Twitter-adapted pretraining.
- **Multilingual BERT (mBERT):** Devlin et al. (2019) introduced `bert-base-multilingual-cased` covering 104 languages with a shared 119k WordPiece vocabulary.

## 8. Dataset Description
Official OSACT5 splits verified with SHA-256 checksums (`DATASET_VALIDATION_REPORT.md`):
- **Train (`8,887`):** `OFF = 3,172` (35.69%), `HS = 959` (10.79%)
- **Dev (`1,270`):** `OFF = 404` (31.81%), `HS = 109` (8.58%)
- **Official Test (`2,541`):** `OFF = 887` (34.91%), `HS = 271` (10.67%), aligned 1-to-1 positionally with gold-label files.

## 9. Arabic Text Preprocessing
- **Classical Baselines (`run_experiments.py`):** Removes `<LF>`, `@USER`, `URL`, Arabic diacritics (`[\u0617-\u061a\u064b-\u0652\u0670]`), and tatweel (`ـ`); normalizes Alef (`إأآا`→`ا`), `ى`→`ي`, `ة`→`ه`; collapses elongation (`<=2`); splits underscores in tokens.
- **Transformers (`training/train_transformer.py`):** `AraBERTv02-twitter` uses `ArabertPreprocessor` (`@USER`→`[مستخدم]`); `MARBERT` and `mBERT` preserve `@USER`, `URL`, diacritics, emojis, and casing.

## 10. Experimental Methodology
- **Classical:** 10% stratified validation split (`SEED=42`) for hyperparameter grid search on `Macro-F1`, followed by refitting on full `train` (`8,887`) and evaluation on `dev` (`1,270`) and `official test` (`2,541`).
- **Transformers:** Fine-tuning on `train` (`8,887`), checkpoint selection & early stopping (`patience=2`) on `dev` (`1,270`) via `eval_macro_f1`, and post-selection single-pass evaluation on `official test` (`2,541`).

## 11. Classical Machine Learning Models
Majority Class (`DummyClassifier`), Multinomial Naive Bayes (`alpha` in `{0.05, 0.1, 0.3, 1.0}`), Logistic Regression (`class_weight='balanced'`, `C` in `{1, 3, 10, 30}`), and Linear SVM (`LinearSVC`, `class_weight='balanced'`, `C` in `{0.1, 0.3, 1, 3}`) across Word (1–2), Char `char_wb` (2–5, max 200k), and Word+Char TF-IDF.

## 12. Transformer Architectures
`UBC-NLP/MARBERT`, `aubmindlab/bert-base-arabertv02-twitter`, and `bert-base-multilingual-cased` with 2-class sequence classification heads and inverse-frequency class-weighted cross-entropy loss (`WeightedTrainer`).

## 13. Experimental Setup
- **Local Classical & Smoke Environment:** macOS `x86_64`, Python `3.12.10`, `scikit-learn==1.7.2`, `torch==2.2.2`, `transformers==4.48.3`.
- **Colab GPU Target:** NVIDIA T4 GPU (`fp16=True`, `batch_size=16`, `lr=2e-5`, `epochs=5`, `max_length=128`, `warmup_ratio=0.1`, `weight_decay=0.01`).

## 14. Evaluation Metrics
Primary metric: **Macro-F1**. Secondary metrics: Accuracy, Macro Precision, Macro Recall, Positive-class (`OFF` / `HS`) Precision, Recall, F1, and 2×2 Confusion Matrix.

## 15. Results
See `FINAL_RESULTS_REPORT.md` and `figures/fig4_classical_comparison.{png,pdf}` through `fig7_classical_training_time.{png,pdf}`:
- **Subtask A Best Classical (Official Test):** `Linear SVM (word + char TF-IDF)` — Macro-F1 `0.7754`, Accuracy `0.7957`, Pos-F1 `0.7079`.
- **Subtask B Best Classical (Official Test):** `Linear SVM (char 2-5 TF-IDF)` — Macro-F1 `0.7764`, Accuracy `0.9067`, Pos-F1 `0.6057`.
- **Transformers:** `0 / 6` full-scale runs completed locally; 3/3 pipeline smoke tests passed (`transformer_results_smoke/`).

## 16. Model Comparison *(Provisional)*
Within classical models, character n-grams (`2–5`) outperform word-only TF-IDF by `+0.050` Macro-F1 on Subtask A and `+0.062` Macro-F1 on Subtask B (Official Test). Cross-family comparison against Transformers awaits Colab GPU execution.

## 17. Statistical Analysis
Two-sided exact McNemar tests (`n = 2,541` official test, `ERROR_ANALYSIS_REPORT.md`):
- Subtask A: `SVM(word+char)` significantly beats `SVM(word)` ($p < 0.000001$) and `LogReg(word)` ($p < 0.000001$), but is not significantly different from `SVM(char 2-5)` ($p = 0.2888$).
- Subtask B: `SVM(char 2-5)` significantly beats `SVM(word+char)` ($p = 0.0204$), `SVM(word)` ($p = 0.0164$), and `LogReg(word)` ($p = 0.0361$).

## 18. Discussion
Character n-grams excel at capturing Arabic prefixes/suffixes, dialectal clitics, and spelling noise without out-of-vocabulary loss, explaining their strong classical performance on both tasks.

## 19. Error Analysis
On Subtask B official test, `44.6%` (`66/148`) of `SVM(char 2-5)` false positives are `OFF` but `NOT_HS`, confirming lexical conflation between general profanity and targeted hate speech. Rare subtypes (`HS2`, `HS4`, `HS5`) show lower recall on `dev` due to extreme scarcity (`ERROR_ANALYSIS_REPORT.md`).

## 20. Limitations
- Full-scale Transformer training (`0/6`) could not be executed locally due to macOS `x86_64` lack of CUDA and 6.77 GB MPS memory limits.
- `HS4` (disability) has only 1 sample in `dev`, limiting subtype-level statistical conclusions.

## 21. Ethical Considerations
OSACT5 contains offensive and hateful tweets; no raw PII is exposed in reports, `@USER`/`URL` are masked, and models are intended solely for research and content-moderation assistance.

## 22. Conclusion *(Provisional)*
All classical baselines are 100% reproduced on `dev` and evaluated on the 2,541-tweet official test set, and the Transformer pipeline is verified via 3/3 smoke tests and packaged for Google Colab. Final conclusions will be finalized after Colab GPU execution of all 6 Transformer runs.

## 23. Future Work
Execute the 6 Transformer experiments on Colab T4 GPU, add Transformer error analysis, and explore multi-task learning across Subtask A, Subtask B, and `HS1`–`HS6` subtypes.

## 24. References
1. Mubarak, H., Al-Khalifa, H., & Al-Thubaity, A. (2022). *Overview of OSACT5 Shared Task on Arabic Offensive Language and Hate Speech Detection.* Proceedings of the 5th Workshop on Open-Source Arabic Corpora and Processing Tools (OSACT5), LREC 2022. https://alt.qcri.org/resources/OSACT2022/
2. Abdul-Mageed, M., Elmadany, A., & Nagoudi, E. M. B. (2021). *ARBERT & MARBERT: Deep Bidirectional Transformers for Arabic.* Proceedings of ACL-IJCNLP 2021, 7088–7105. https://aclanthology.org/2021.acl-long.551/
3. Antoun, W., Baly, F., & Hajj, H. (2020). *AraBERT: Transformer-based Model for Arabic Language Understanding.* LREC OSACT4 Workshop. https://aclanthology.org/2020.osact-1.2/
4. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL-HLT 2019. https://aclanthology.org/N19-1423/

## 25. Appendices
- **Appendix A:** `DATASET_VALIDATION_REPORT.md` (SHA-256 checksums, split statistics)
- **Appendix B:** `COLAB_EXECUTION_GUIDE.md` & `REPRODUCIBILITY_REPORT.md`
- **Appendix C:** `figures/VISUALIZATION_INDEX.md`
