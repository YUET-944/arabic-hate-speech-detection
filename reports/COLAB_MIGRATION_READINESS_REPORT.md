# Colab Migration Readiness Report

**Audit Mode:** STRICTLY READ-ONLY *(zero source files, notebooks, datasets, checkpoints, or results modified)*  
**Audit Date:** 2026-12-11  
**Audit Verdict:** **`READY WITH ISSUES`**

---

## 1. Executive Verdict
The on-disk `training/` and `scripts/` code is **ready** for Google Colab T4 CUDA execution, and the unconditional `torch.mps.empty_cache()` cleanup issue is **fixed** in `training/device.py`. However, **two synchronization/operational issues** prevent an unconditional `READY` verdict until addressed:
1. **`arabic_hate_speech_colab.zip` is out of sync with disk:** It was built prior to the Dual/Triple Backend migration and is **missing `training/device.py`** while holding older versions of `training/config.py`, `training/train_transformer.py`, and `scripts/run_all_transformers.py`.
2. **Drive-to-VM Restore for Reported Completed Runs:** `MARBERT` (A & B) and `AraBERT` (A) are **not** present in local `transformer_results/`, `models/`, or `checkpoints/` (`[]`). They must be restored from Google Drive (`/content/drive/MyDrive/arabic_hate_speech_runs/`) into `/content/arabic_hate_speech/` before running `--skip_completed`, or `SELECTED_MODEL` / `SELECTED_TASK` must be set explicitly to the 3 pending runs.

---

## 2. Verified CUDA Execution Configuration
- **Colab GPU Guardrail (`notebooks/02_transformers_colab.ipynb`):** Cell 1 raises `RuntimeError` if `torch.cuda.is_available()` is `False` in Colab; Cell 6 asserts `torch.cuda.is_available()`.
- **T4 Hyperparameters (`training/config.py` `cuda` profile):**
  - `batch_size = 16`, `gradient_accumulation_steps = 1`, `gradient_checkpointing = False`
  - `fp16 = True`, `bf16 = False`, `dataloader_pin_memory = True`
  - `learning_rate = 2e-5`, `epochs = 5` (`EarlyStoppingCallback(patience=2)` on `eval_macro_f1`), `max_length = 128`, `weight_decay = 0.01`, `warmup_ratio = 0.1`, `seed = 42`.
- **Note on Explicit `--device cuda`:** Cell 6 currently relies on default `--device auto` (which resolves to `cuda` on Colab) rather than passing `--device cuda` explicitly.

---

## 3. Dependency Compatibility
- **Colab (`requirements_colab.txt`):** Preserves Colab's pre-installed CUDA `torch` and pins `transformers==4.48.3`, `tokenizers==0.21.4`, `datasets==3.6.0`, `accelerate==1.15.0`, `evaluate==0.4.6`, `sentencepiece==0.2.2`, `arabert==1.0.1`, `scikit-learn>=1.5,<1.8`.
- **Cleanup Bug Status (Check 11):** **FIXED on disk** in `training/device.py` (`clear_backend_cache(backend)` invokes `torch.cuda.empty_cache()` only when `backend == "cuda"`, and `torch.mps.empty_cache()` only when `backend == "mps"`).

---

## 4. Dataset Integrity & Leakage Checks
- All 5 official OSACT5 files are present in `data/`: `train` (`8,887`), `dev` (`1,270`), `test-tweets` (`2,541`), `test-taskA-gold-labels` (`2,541`), `test-taskB-gold-labels` (`2,541`).
- `train_transformer.py` fits on `train`, selects the best checkpoint on `dev` via `eval_macro_f1`, and invokes `load_osact5_test()` **only** after `trainer.save_model()` when `--eval_test` is passed. Test labels never enter training, preprocessing, class weights, or early stopping.

---

## 5. Experiment Completion Matrix

*(Distinguishing reported external Colab completion from locally verified artifacts)*

| Model | Task | Reported Status | Locally Verified in `arabic_hate_speech/` | Next Action |
|---|---|---|---|---|
| `MARBERT` | `A_offensive` | Reported Completed | **Not present locally** (`0` files in `models/`, `transformer_results/`) | Restore from Drive & verify |
| `MARBERT` | `B_hate` | Reported Completed | **Not present locally** | Restore from Drive & verify |
| `AraBERTv02-twitter` | `A_offensive` | Reported Completed | **Not present locally** | Restore from Drive & verify |
| `AraBERTv02-twitter` | `B_hate` | **Pending** | Not started (`pilot` stopped on MPS OOM) | **Run on Colab T4 (`SINGLE`)** |
| `mBERT` | `A_offensive` | **Pending** | Not started | **Run on Colab T4 (`SINGLE`)** |
| `mBERT` | `B_hate` | **Pending** | Not started | **Run on Colab T4 (`SINGLE`)** |

---

## 6. Artifact Preservation Assessment
- `results/` (12/12 Dev + 12/12 Official Test classical baselines) and `results_original/` remain **100% untouched**.
- `run_all_transformers.py` `--skip_completed` checks both `transformer_results/run_{model}_{task}.json` and `models/{model}/{task}/config.json` before skipping, preventing accidental overwrites once Drive artifacts are restored.
- **Individual Execution Confirmed:** Notebook Cell 5 (`RUN_MODE = 'SINGLE'`) passes `--models SELECTED_MODEL --tasks SELECTED_TASK` to `scripts/run_all_transformers.py`, allowing each pending experiment to run independently.

---

## 7. Exact Blockers & Recommended Corrections (Before Training)
1. **Rebuild `arabic_hate_speech_colab.zip`:** Repackage `arabic_hate_speech/` (excluding `.venv`, `_smoke`, `audit_diagnostics`, `__pycache__`) so `training/device.py` and the updated `training/` & `scripts/` files are included.
2. **Optional Hardening in Cell 6:** Pass `--device cuda` explicitly in `notebooks/02_transformers_colab.ipynb` Cell 6.
3. **Colab Execution Order for Remaining 3 Experiments:**
   - Mount Drive (`/content/drive/MyDrive/arabic_hate_speech_runs/`) and copy existing `transformer_results/`, `models/`, `logs/` into `/content/arabic_hate_speech/` so `MARBERT` (A, B) and `AraBERT` (A) are preserved and skipped.
   - Run Cell 5–6 in `SINGLE` mode for:
     1. `SELECTED_MODEL = 'AraBERTv02-twitter'`, `SELECTED_TASK = 'B_hate'`
     2. `SELECTED_MODEL = 'mBERT'`, `SELECTED_TASK = 'A_offensive'`
     3. `SELECTED_MODEL = 'mBERT'`, `SELECTED_TASK = 'B_hate'`
   - Run Cell 8 after each run to sync back to Google Drive.
