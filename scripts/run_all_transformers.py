"""Run selected or all 6 OSACT5 Transformer experiments with OOM fallback, resume, and status tracking."""
import argparse
import gc
import glob
import json
import os
import sys
import time
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from training.config import MODEL_BACKEND_POLICY, MODELS, TASKS, TrainConfig
from training.device import clear_backend_cache, select_device
from training.train_transformer import run_experiment


def verify_checkpoint_compatible(ckpt_dir: str, expected_hf_id: str) -> bool:
    """Verify latest checkpoint-* folder has valid config.json and trainer_state.json."""
    ckpts = sorted(glob.glob(os.path.join(ckpt_dir, "checkpoint-*")))
    if not ckpts:
        return False
    latest = ckpts[-1]
    cfg_path = os.path.join(latest, "config.json")
    state_path = os.path.join(latest, "trainer_state.json")
    if not (os.path.exists(cfg_path) and os.path.exists(state_path)):
        return False
    try:
        with open(cfg_path, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        return cfg.get("num_labels", 2) == 2
    except Exception:
        return False


def save_matrix(matrix: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(matrix, fh, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project_dir", default=".")
    ap.add_argument("--models", nargs="+", default=list(MODELS.keys()), choices=list(MODELS.keys()))
    ap.add_argument("--tasks", nargs="+", default=list(TASKS.keys()), choices=list(TASKS.keys()))
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_length", type=int, default=128)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip_completed", action="store_true")
    ap.add_argument("--smoke_test", action="store_true")
    ap.add_argument("--eval_test", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--no_hardware_profile", action="store_true")
    args = ap.parse_args()

    req_dev = "cpu" if args.cpu else args.device
    probe_backend = select_device(requested=req_dev, allow_mps=True).backend
    suffix = "_smoke" if args.smoke_test else ("_local_mps" if probe_backend == "mps" else "")

    project_dir = os.path.abspath(args.project_dir)
    res_dir = os.path.join(project_dir, f"transformer_results{suffix}")
    os.makedirs(res_dir, exist_ok=True)
    matrix_path = os.path.join(res_dir, "experiment_matrix.json")

    if os.path.exists(matrix_path):
        with open(matrix_path, "r", encoding="utf-8") as fh:
            matrix = json.load(fh)
    else:
        matrix = {
            f"{m}|{t}": {"model": m, "task": t, "status": "NOT_STARTED"}
            for m in MODELS.keys() for t in TASKS.keys()
        }

    pairs = (
        [(m, "A_offensive") for m in args.models]
        if args.smoke_test
        else [(m, t) for m in args.models for t in args.tasks]
    )

    records = []
    for model_key, task in pairs:
        key = f"{model_key}|{task}"
        run_json = os.path.join(res_dir, f"run_{model_key}_{task}.json")
        model_cfg = os.path.join(
            project_dir,
            f"models{suffix}",
            model_key,
            task,
            "config.json",
        )
        ckpt_dir = os.path.join(
            project_dir,
            f"checkpoints{suffix}",
            model_key,
            task,
        )

        if args.skip_completed and os.path.exists(run_json) and os.path.exists(model_cfg):
            print(f"[SKIP] {model_key} | {task} already completed.")
            with open(run_json, "r", encoding="utf-8") as fh:
                rec = json.load(fh)
            records.append(rec)
            matrix[key] = {
                "model": model_key,
                "task": task,
                "status": "COMPLETED",
                "device": rec.get("device"),
                "train_seconds": rec.get("train_seconds"),
                "checkpoint_dir": rec.get("checkpoint_dir"),
                "result_file": run_json,
            }
            save_matrix(matrix, matrix_path)
            continue

        use_resume = args.resume and verify_checkpoint_compatible(ckpt_dir, MODELS[model_key])
        if args.resume and glob.glob(os.path.join(ckpt_dir, "checkpoint-*")) and not use_resume:
            print(f"[WARN] Incompatible checkpoint in {ckpt_dir}; starting fresh.")

        cfg = TrainConfig(
            learning_rate=args.lr,
            batch_size=args.batch_size,
            epochs=args.epochs,
            max_length=args.max_length,
        )

        matrix[key] = {
            "model": model_key,
            "task": task,
            "status": "RUNNING",
            "seed": cfg.seed,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        save_matrix(matrix, matrix_path)

        print(f"\n=== Running {model_key} | {task} (smoke={args.smoke_test}, resume={use_resume}) ===")
        try:
            rec = run_experiment(
                model_key=model_key,
                task=task,
                project_dir=project_dir,
                cfg=cfg,
                resume=use_resume,
                smoke_test=args.smoke_test,
                eval_test=args.eval_test,
                force_cpu=args.cpu,
                requested_device=req_dev,
                use_hardware_profile=(not args.no_hardware_profile),
            )
            records.append(rec)
            matrix[key] = {
                "model": model_key,
                "task": task,
                "status": "COMPLETED",
                "seed": cfg.seed,
                "device": rec.get("device"),
                "train_seconds": rec.get("train_seconds"),
                "checkpoint_dir": rec.get("checkpoint_dir"),
                "result_file": run_json,
            }
            save_matrix(matrix, matrix_path)
        except Exception as exc:
            # Never silently switch devices after a training failure
            matrix[key] = {"model": model_key, "task": task, "status": "FAILED", "device": req_dev, "error": str(exc)}
            save_matrix(matrix, matrix_path)
            raise
        finally:
            clear_backend_cache(probe_backend)

    # Merge any previously completed run_*.json files so partial/single runs still appear in results.csv/json
    all_records = []
    for m in MODELS.keys():
        for t in TASKS.keys():
            rj = os.path.join(res_dir, f"run_{m}_{t}.json")
            if os.path.exists(rj):
                with open(rj, "r", encoding="utf-8") as fh:
                    all_records.append(json.load(fh))

    out_json = os.path.join(res_dir, "results.json")
    out_csv = os.path.join(res_dir, "results.csv")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(all_records, fh, ensure_ascii=False, indent=2)

    flat = []
    for r in all_records:
        row = {k: v for k, v in r.items() if k not in ("config", "official_test_metrics")}
        if "official_test_metrics" in r:
            for tk, tv in r["official_test_metrics"].items():
                row[f"test_{tk}"] = tv
        flat.append(row)
    pd.DataFrame(flat).to_csv(out_csv, index=False)
    print(f"\nSaved aggregated results ({len(all_records)} runs) to {out_csv} and {out_json}")


if __name__ == "__main__":
    main()
