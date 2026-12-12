# Google Colab Execution Guide — Arabic Hate Speech Detection (OSACT5)

This guide explains how to run all **6 full-scale Transformer fine-tuning experiments** (`MARBERT`, `AraBERTv02-twitter`, `mBERT` × Subtask A & Subtask B) on Google Colab using `arabic_hate_speech_colab.zip`.

---

## Step 1: Open Google Colab & Enable GPU
1. Go to [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → Hardware accelerator: `T4 GPU`** (or A100/L4 if available).
3. Verify GPU availability by running `!nvidia-smi` (Cell 1 of the notebook).

---

## Step 2: Upload & Extract the Project Archive
Upload `arabic_hate_speech_colab.zip` to Colab `/content/` (or to Google Drive `MyDrive/` for persistent storage across disconnects), then run:

```bash
unzip -q /content/arabic_hate_speech_colab.zip -d /content/
cd /content/arabic_hate_speech
```

Open **`notebooks/02_transformers_colab.ipynb`** in Colab (or run the commands below directly in a Colab notebook).

---

## Step 3: Install Dependencies & Verify Environment
```bash
pip -q install "transformers>=4.41,<5.0" "datasets>=2.18,<4.0" "accelerate>=0.29" evaluate sentencepiece arabert scikit-learn pandas matplotlib seaborn
python environment_check.py
```
Expected output: `Environment check PASSED.` (verifying all 14 packages and all 5 OSACT5 files in `data/`).

---

## Step 4: Run All 6 Transformer Experiments
Execute the full pipeline with checkpoint recovery (`--resume`), completed-run skipping (`--skip_completed`), and post-selection official test evaluation (`--eval_test`):

```bash
HF_HUB_DISABLE_XET=1 python scripts/run_all_transformers.py \
  --project_dir . \
  --batch_size 16 \
  --epochs 5 \
  --lr 2e-5 \
  --max_length 128 \
  --resume \
  --skip_completed \
  --eval_test
```

### What Happens During Execution
1. **Training (`train` = 8,887 rows):** Fits `MARBERT`, `AraBERTv02-twitter`, and `mBERT` for Subtask A (`A_offensive`) and Subtask B (`B_hate`) with `SEED = 42`, dynamic padding, FP16 mixed precision (`torch.cuda.is_available()`), and inverse-frequency class weights.
2. **Validation & Model Selection (`dev` = 1,270 rows):** Selects the best checkpoint per run using validation `macro_f1` with `EarlyStoppingCallback(patience=2)`.
3. **Post-Selection Test Evaluation (`test` = 2,541 rows):** Only **after** the best model is selected and saved, `--eval_test` evaluates it once on the official OSACT5 test split.
4. **OOM Protection:** If `batch_size=16` exceeds GPU VRAM, `run_all_transformers.py` automatically falls back to `batch_size=8` with `gradient_accumulation_steps=2`.
5. **Disconnect Recovery:** If Colab disconnects, re-run the exact same command; `--skip_completed` skips finished runs and `--resume` resumes any interrupted `checkpoints/{model}/{task}/checkpoint-*`.

---

## Step 5: Retrieve Outputs
After completion, download or save the following directories from `arabic_hate_speech/`:
- `transformer_results/results.csv` and `transformer_results/results.json` (all 6 models' Dev + Official Test metrics)
- `transformer_results/predictions_*_dev.csv` and `predictions_*_test.csv`
- `transformer_results/cm_*.png` (confusion matrices)
- `models/{model}/{task}/` (best saved checkpoints + tokenizers)
- `logs/{model}_{task}_log.json` (train/val loss curves)
