# System Architecture

![System Architecture](images/system-architecture.png)

## Dual-Track Design
The pipeline separates **Classical TF-IDF Baselines** from **Model-Specific Transformer Fine-Tuning** while enforcing identical split boundaries (`Train = 8,887`, `Dev = 1,270`, `Official Test = 2,541`) and `SEED = 42`.

### 1. Classical ML Track (`run_experiments.py`, `scripts/evaluate_classical_test.py`)
- **Normalization:** `<LF>` → space; removes `@USER`, `URL`, diacritics (`[\u0617-\u061a\u064b-\u0652\u0670]`), tatweel (`ـ`); normalizes Alef (`إأآا` → `ا`), `ى` → `ي`, `ة` → `ه`; collapses elongation (`<=2`); splits underscores in tokens.
- **Features:** Word TF-IDF `(1, 2)`, Char `char_wb` TF-IDF `(2, 5)`, and `FeatureUnion` Word + Char.
- **Classifiers:** `DummyClassifier` (`most_frequent`), `MultinomialNB`, `LogisticRegression` (`class_weight='balanced'`), `LinearSVC` (`class_weight='balanced'`).

### 2. Transformer Track (`training/`, `scripts/run_all_transformers.py`)
- **Device Layer (`training/device.py`):** Explicit `cuda` / `mps` / `cpu` selection with backend-isolated cache cleanup (`clear_backend_cache`) and zero silent post-failure device fallback.
- **Model-Specific Preprocessing (`training/train_transformer.py`):**
  - `AraBERTv02-twitter`: Uses `ArabertPreprocessor` (`@USER` → `[مستخدم]`).
  - `MARBERT` & `mBERT`: Preserve raw tweet tokens (`@USER`, `URL`, diacritics, emojis, casing).
- **Imbalance Handling (`WeightedTrainer`):** Inverse-frequency `cross_entropy` class weights computed strictly from the training split.
- **Dynamic Padding & Selection:** `DataCollatorWithPadding`, `EarlyStoppingCallback(patience=2)` on `eval_macro_f1`, and strict post-selection `--eval_test` evaluation.
