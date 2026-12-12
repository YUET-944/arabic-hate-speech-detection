# Environment Setup Guide — Arabic Hate Speech Detection (OSACT5)

This project uses an isolated Python virtual environment inside `arabic_hate_speech/.venv` so global Python installations and the unrelated Node.js project in the parent directory remain untouched.

## Verified Environment
- **OS / Architecture:** macOS (`Darwin x86_64`)
- **Python Version:** `3.12.10`
- **Virtual Environment:** `arabic_hate_speech/.venv`
- **PyTorch Accelerator:** `MPS available: True`, `CUDA available: False`

## Setup Instructions

```bash
cd arabic_hate_speech
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Dependency Compatibility Notes
1. **`numpy==1.26.4`:** `torch==2.2.2` (the latest PyTorch wheel for macOS `x86_64`) is compiled against NumPy 1.x. Installing NumPy 2.x triggers `_ARRAY_API not found` warnings and breaks PyTorch–NumPy interop.
2. **`pyarrow==18.1.0` & `datasets==3.6.0`:** Newer `pyarrow>=21` requires NumPy 2.x, and `datasets>=5.0` requires `pyarrow>=21`. Pinning `pyarrow==18.1.0` and `datasets==3.6.0` keeps the entire stack compatible with `numpy==1.26.4` and `torch==2.2.2`.
3. **`sentencepiece==0.2.2`:** Prebuilt wheel available for macOS `x86_64` Python 3.12 (`sentencepiece==0.2.3` lacks a wheel and fails source build without CMake/C++ toolchain).

## Verification

Run the readiness check:
```bash
./.venv/bin/python environment_check.py
```

Expected output: `Environment check PASSED.` with all 14 required packages and all 5 OSACT5 dataset files verified.
