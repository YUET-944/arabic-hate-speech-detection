# Reproducibility Report — Arabic Hate Speech Detection (OSACT5)

**Date:** 2026-12-10  
**Project Directory:** `arabic_hate_speech/`  
**Test Suite:** `tests/test_pipeline.py` (`Ran 6 tests in 5.787s — OK`)

---

## 1. Local & Colab Reproducibility Checklist

| Audit Item | Status | Evidence |
|---|---|---|
| Python syntax & module imports | **PASS** | `py_compile` + imports of `training.*`, `scripts.*`, `run_experiments.py`, `make_figures.py` |
| Dataset integrity & alignment | **PASS** | `test_01_dataset_files_and_counts` (`8,887` train / `1,270` dev / `2,541` test; 0 nulls) |
| Model-specific preprocessing | **PASS** | `test_02_model_specific_preprocessing` (`ArabertPreprocessor` vs raw tweet preservation) |
| Evaluation metrics & CM | **PASS** | `test_03_full_evaluation_metrics` |
| Classical 100% reproduction | **PASS** | `test_04_classical_reproduction_integrity` (exact match vs `results_original/results.json`) |
| Smoke-test checkpoint loading | **PASS** | `test_05_smoke_checkpoints_loadable` (all 3 models load & infer `(1, 2)` logits) |
| Notebook JSON validity | **PASS** | `test_06_notebooks_valid_json` (`01_baselines.ipynb`, `notebooks/02_transformers_colab.ipynb`) |
| Random seed determinism | **PASS** | `SEED = 42` across `run_experiments.py`, `training/config.py`, and `set_seed(42)` |
| No hardcoded machine paths | **PASS** | All scripts resolve paths relative to `--project_dir` or `__file__` |
| No dependency on parent app | **PASS** | Zero imports or file references to parent Node.js application |

---

## 2. Exact Reproduction Commands

### Local Classical Baselines & Figures
```bash
cd arabic_hate_speech
./.venv/bin/python environment_check.py
./.venv/bin/python run_experiments.py --data_dir data --out_dir results
./.venv/bin/python scripts/evaluate_classical_test.py
./.venv/bin/python scripts/error_analysis.py
./.venv/bin/python scripts/generate_figures.py
./.venv/bin/python -m unittest discover -s tests -v
```

### Google Colab GPU Transformers
See `COLAB_EXECUTION_GUIDE.md` and `notebooks/02_transformers_colab.ipynb`.
