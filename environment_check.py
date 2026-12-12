"""Environment and dataset readiness check for Arabic Hate Speech Detection (OSACT5)."""
import importlib
import os
import sys

REQUIRED_PACKAGES = [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scikit-learn", "sklearn"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("torch", "torch"),
    ("transformers", "transformers"),
    ("datasets", "datasets"),
    ("accelerate", "accelerate"),
    ("evaluate", "evaluate"),
    ("sentencepiece", "sentencepiece"),
    ("arabert", "arabert"),
    ("tqdm", "tqdm"),
    ("jupyter", "jupyter"),
]

EXPECTED_DATA_FILES = {
    "OSACT2022-sharedTask-train.txt": 8887,
    "OSACT2022-sharedTask-dev.txt": 1270,
    "OSACT2022-sharedTask-test-tweets.txt": 2541,
    "OSACT2022-sharedTask-test-taskA-gold-labels.txt": 2541,
    "OSACT2022-sharedTask-test-taskB-gold-labels.txt": 2541,
}


def main():
    print(f"Python executable: {sys.executable}")
    print(f"Python version:    {sys.version.split()[0]}")
    print("\n--- Package Checks ---")
    missing = []
    for pkg_name, import_name in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(import_name)
            ver = getattr(mod, "__version__", "installed")
            print(f"[OK]      {pkg_name:16s} {ver}")
        except ImportError:
            print(f"[MISSING] {pkg_name}")
            missing.append(pkg_name)

    print("\n--- PyTorch Accelerator Check ---")
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        mps_ok = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        print(f"CUDA available: {cuda_ok}")
        print(f"MPS  available: {mps_ok}")
    except ImportError:
        print("PyTorch not installed.")

    print("\n--- OSACT5 Dataset Check ---")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")
    data_issues = []
    for fname, expected_rows in EXPECTED_DATA_FILES.items():
        fpath = os.path.join(data_dir, fname)
        if not os.path.exists(fpath):
            print(f"[MISSING] {fname}")
            data_issues.append(fname)
            continue
        with open(fpath, "r", encoding="utf-8") as fh:
            rows = sum(1 for _ in fh)
        status = "OK" if rows == expected_rows else "MISMATCH"
        print(f"[{status:8s}] {fname} (rows={rows}, expected={expected_rows})")
        if rows != expected_rows:
            data_issues.append(fname)

    if missing or data_issues:
        print("\nEnvironment check FAILED.")
        sys.exit(1)
    print("\nEnvironment check PASSED.")


if __name__ == "__main__":
    main()
