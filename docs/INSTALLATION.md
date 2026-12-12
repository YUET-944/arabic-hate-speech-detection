# Installation & Execution Guide

## 1. Local Environment (Classical Baselines & Unit Tests)
Tested on macOS `x86_64` with Python `3.12.10` (`requirements.txt`):
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python environment_check.py
```

### Run Classical Baselines & Tests
```bash
python run_experiments.py --data_dir data --out_dir results/classical
python scripts/evaluate_classical_test.py
python scripts/error_analysis.py
python -m unittest discover -s tests -v
```

## 2. Google Colab T4 GPU (Transformers)
1. Upload `notebooks/02_transformers_colab.ipynb` and project files (or `arabic_hate_speech_colab.zip`).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Install Colab dependencies without overwriting CUDA PyTorch:
   ```bash
   pip install -r requirements_colab.txt
   ```
4. Execute a single `(model, task)` or all 6 runs:
   ```bash
   HF_HUB_DISABLE_XET=1 python scripts/run_all_transformers.py \
     --project_dir . --batch_size 16 --epochs 5 --lr 2e-5 --max_length 128 \
     --device cuda --resume --skip_completed --eval_test
   ```
