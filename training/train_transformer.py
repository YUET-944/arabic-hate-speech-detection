"""Single-run Transformer fine-tuning pipeline for OSACT5 (MARBERT, AraBERTv02-twitter, mBERT)."""
import argparse
import csv
import glob
import json
import os
import re
import time
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from training.config import (
    MODEL_BACKEND_POLICY,
    MODELS,
    SEED,
    TASKS,
    TrainConfig,
    apply_hardware_profile,
)
from training.device import (
    clear_backend_cache,
    get_backend_memory_stats,
    select_device,
)
from training.evaluate import (
    compute_trainer_metrics,
    full_evaluation,
    save_confusion_matrix_plot,
)


def preprocess_texts(texts: list[str], model_key: str) -> list[str]:
    """Model-specific preprocessing preserving Transformer tokenization conventions."""
    cleaned = [re.sub(r"\s+", " ", str(t).replace("<LF>", " ")).strip() for t in texts]
    if model_key == "AraBERTv02-twitter":
        from arabert.preprocess import ArabertPreprocessor
        arabert_prep = ArabertPreprocessor(model_name=MODELS[model_key])
        return [arabert_prep.preprocess(t) for t in cleaned]
    # MARBERT and cased mBERT: preserve @USER, URL, diacritics, emojis, and casing
    return cleaned


def load_osact5_labeled(path: str) -> pd.DataFrame:
    """Load official OSACT5 train or dev TSV with verified label mappings."""
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        quoting=csv.QUOTE_NONE,
        names=["id", "text", "off", "hs", "vlg", "vio"],
    )
    df["y_off"] = (df["off"] == "OFF").astype(int)
    df["y_hs"] = (df["hs"] != "NOT_HS").astype(int)
    return df


def load_osact5_test(data_dir: str) -> pd.DataFrame:
    """Load official 2,541-row test set with strict 1-to-1 positional gold-label alignment."""
    tw = pd.read_csv(
        os.path.join(data_dir, "OSACT2022-sharedTask-test-tweets.txt"),
        sep="\t",
        header=None,
        quoting=csv.QUOTE_NONE,
        names=["id", "text"],
    )
    ga = pd.read_csv(
        os.path.join(data_dir, "OSACT2022-sharedTask-test-taskA-gold-labels.txt"),
        sep="\t",
        header=None,
        quoting=csv.QUOTE_NONE,
        names=["off"],
    )
    gb = pd.read_csv(
        os.path.join(data_dir, "OSACT2022-sharedTask-test-taskB-gold-labels.txt"),
        sep="\t",
        header=None,
        quoting=csv.QUOTE_NONE,
        names=["hs"],
    )
    assert len(tw) == len(ga) == len(gb), "Test tweets and gold label row counts do not match!"
    df = tw.copy()
    df["off"] = ga["off"].values
    df["hs"] = gb["hs"].values
    df["y_off"] = (df["off"] == "OFF").astype(int)
    df["y_hs"] = (df["hs"] != "NOT_HS").astype(int)
    return df


class WeightedTrainer(Trainer):
    """Trainer with inverse-frequency class weights for imbalanced OSACT5 tasks."""

    def __init__(self, class_weights: torch.Tensor, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        outputs = model(**model_inputs)
        loss = torch.nn.functional.cross_entropy(
            outputs.logits, labels, weight=self.class_weights.to(outputs.logits.device)
        )
        return (loss, outputs) if return_outputs else loss


def extract_loss_history(log_history: list[dict]) -> tuple[list[dict], list[dict], int | None]:
    """Extract per-step/epoch training loss, validation loss, and best epoch."""
    train_losses = [
        {"step": x.get("step"), "epoch": x.get("epoch"), "loss": x["loss"]}
        for x in log_history if "loss" in x
    ]
    val_losses = [
        {
            "step": x.get("step"),
            "epoch": x.get("epoch"),
            "eval_loss": x["eval_loss"],
            "eval_macro_f1": x.get("eval_macro_f1"),
        }
        for x in log_history if "eval_loss" in x
    ]
    best_epoch = None
    if val_losses:
        best_entry = max(val_losses, key=lambda x: x.get("eval_macro_f1") or -1.0)
        best_epoch = best_entry.get("epoch")
    return train_losses, val_losses, best_epoch


def run_experiment(
    model_key: str,
    task: str,
    project_dir: str,
    cfg: TrainConfig,
    resume: bool = False,
    smoke_test: bool = False,
    eval_test: bool = False,
    force_cpu: bool = False,
    requested_device: str = "auto",
    use_hardware_profile: bool = True,
) -> dict:
    """Fine-tune one Transformer on one OSACT5 task and save all artifacts."""
    if model_key not in MODELS:
        raise ValueError(f"Unknown model_key={model_key}. Choose from {list(MODELS.keys())}")
    if task not in TASKS:
        raise ValueError(f"Unknown task={task}. Choose from {list(TASKS.keys())}")

    set_seed(cfg.seed)
    hf_model_id = MODELS[model_key]
    ycol = TASKS[task]["ycol"]
    labels = TASKS[task]["labels"]

    req_dev = "cpu" if force_cpu else requested_device
    allow_mps = MODEL_BACKEND_POLICY.get(model_key, {}).get("allow_mps", False)
    backend_info = select_device(requested=req_dev, allow_mps=allow_mps)
    device_label = backend_info.backend

    if use_hardware_profile:
        apply_hardware_profile(cfg, model_key, device_label)

    # Isolate local MPS artifacts from Colab CUDA results
    is_local_mps = (device_label == "mps") and (not smoke_test)
    suffix = "_smoke" if smoke_test else ("_local_mps" if is_local_mps else "")

    data_dir = os.path.join(project_dir, "data")
    ckpt_root = os.path.join(project_dir, f"checkpoints{suffix}")
    model_root = os.path.join(project_dir, f"models{suffix}")
    res_root = os.path.join(project_dir, f"transformer_results{suffix}")
    log_root = os.path.join(project_dir, "logs")

    output_dir = os.path.join(ckpt_root, model_key, task)
    best_model_dir = os.path.join(model_root, model_key, task)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(best_model_dir, exist_ok=True)
    os.makedirs(res_root, exist_ok=True)
    os.makedirs(log_root, exist_ok=True)

    train_df = load_osact5_labeled(os.path.join(data_dir, "OSACT2022-sharedTask-train.txt"))
    dev_df = load_osact5_labeled(os.path.join(data_dir, "OSACT2022-sharedTask-dev.txt"))

    if smoke_test:
        # Stratified tiny subset solely to verify pipeline end-to-end
        tr_pos = train_df[train_df[ycol] == 1].head(16)
        tr_neg = train_df[train_df[ycol] == 0].head(48)
        train_df = pd.concat([tr_pos, tr_neg]).sample(frac=1.0, random_state=cfg.seed).reset_index(drop=True)
        dv_pos = dev_df[dev_df[ycol] == 1].head(8)
        dv_neg = dev_df[dev_df[ycol] == 0].head(24)
        dev_df = pd.concat([dv_pos, dv_neg]).sample(frac=1.0, random_state=cfg.seed).reset_index(drop=True)
        cfg.epochs = 1

    train_df = train_df.copy()
    dev_df = dev_df.copy()
    train_df["proc_text"] = preprocess_texts(train_df["text"].tolist(), model_key)
    dev_df["proc_text"] = preprocess_texts(dev_df["text"].tolist(), model_key)

    tokenizer = AutoTokenizer.from_pretrained(hf_model_id)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    def to_hf_ds(df_in: pd.DataFrame) -> Dataset:
        ds = Dataset.from_dict({
            "text": df_in["proc_text"].tolist(),
            "label": df_in[ycol].tolist(),
        })
        return ds.map(
            lambda b: tokenizer(b["text"], truncation=True, max_length=cfg.max_length),
            batched=True,
            remove_columns=["text"],
        )

    ds_train = to_hf_ds(train_df)
    ds_dev = to_hf_ds(dev_df)

    counts = np.bincount(train_df[ycol].values, minlength=2)
    class_weights = torch.tensor(len(train_df) / (2.0 * np.maximum(counts, 1)), dtype=torch.float)

    model = AutoModelForSequenceClassification.from_pretrained(hf_model_id, num_labels=2)

    training_args = TrainingArguments(
        output_dir=output_dir,
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        gradient_checkpointing=cfg.gradient_checkpointing,
        num_train_epochs=cfg.epochs,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        seed=cfg.seed,
        fp16=backend_info.fp16,
        bf16=backend_info.bf16,
        use_cpu=backend_info.use_cpu,
        dataloader_pin_memory=backend_info.pin_memory,
        report_to=[],
    )

    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=ds_train,
        eval_dataset=ds_dev,
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=compute_trainer_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.early_stopping_patience)],
    )

    resume_ckpt = None
    if resume and glob.glob(os.path.join(output_dir, "checkpoint-*")):
        resume_ckpt = True

    t0 = time.time()
    try:
        trainer.train(resume_from_checkpoint=resume_ckpt)
    except Exception:
        clear_backend_cache(device_label)
        raise
    train_seconds = round(time.time() - t0, 2)
    mem_stats = get_backend_memory_stats(device_label)

    # Save best model + tokenizer + config
    trainer.save_model(best_model_dir)
    tokenizer.save_pretrained(best_model_dir)

    # Evaluate on official dev set (validation/model selection split)
    dev_pred_output = trainer.predict(ds_dev)
    dev_preds = np.argmax(dev_pred_output.predictions, axis=-1)
    dev_metrics = full_evaluation(dev_df[ycol].values, dev_preds)

    train_losses, val_losses, best_epoch = extract_loss_history(trainer.state.log_history)

    # Save training logs
    log_path = os.path.join(log_root, f"{model_key}_{task}{'_smoke' if smoke_test else ''}_log.json")
    with open(log_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "model": model_key,
                "hf_model_id": hf_model_id,
                "task": task,
                "smoke_test": smoke_test,
                "train_loss_history": train_losses,
                "val_loss_history": val_losses,
                "best_epoch": best_epoch,
                "train_seconds": train_seconds,
            },
            fh,
            indent=2,
        )

    # Save dev predictions
    pred_df = dev_df[["id", "text", "off", "hs", ycol]].copy()
    pred_df["pred"] = dev_preds
    pred_path = os.path.join(res_root, f"predictions_{model_key}_{task}_dev.csv")
    pred_df.to_csv(pred_path, index=False)

    # Save confusion matrix figure
    cm_path = os.path.join(res_root, f"cm_{model_key}_{task}_dev.png")
    save_confusion_matrix_plot(
        dev_metrics["cm"],
        labels,
        f"{model_key} — {task} (Dev)",
        cm_path,
    )

    record = {
        "model": model_key,
        "hf_model_id": hf_model_id,
        "task": task,
        "split_evaluated": "dev",
        "smoke_test": smoke_test,
        "n_train": int(len(train_df)),
        "n_eval": int(len(dev_df)),
        "device": device_label,
        "backend_info": backend_info.to_dict(),
        "memory_stats": mem_stats,
        "best_epoch": best_epoch,
        "train_seconds": train_seconds,
        "accuracy": dev_metrics["accuracy"],
        "macro_precision": dev_metrics["macro_precision"],
        "macro_recall": dev_metrics["macro_recall"],
        "macro_f1": dev_metrics["macro_f1"],
        "pos_precision": dev_metrics["pos_precision"],
        "pos_recall": dev_metrics["pos_recall"],
        "pos_f1": dev_metrics["pos_f1"],
        "cm": dev_metrics["cm"],
        "checkpoint_dir": best_model_dir,
        "config": cfg.to_dict(),
    }

    # Optional post-selection evaluation on official 2,541-tweet test set (never used for tuning)
    if eval_test and not smoke_test:
        test_df = load_osact5_test(data_dir)
        test_df["proc_text"] = preprocess_texts(test_df["text"].tolist(), model_key)
        ds_test = to_hf_ds(test_df)
        test_preds = np.argmax(trainer.predict(ds_test).predictions, axis=-1)
        test_metrics = full_evaluation(test_df[ycol].values, test_preds)

        test_pred_df = test_df[["id", "text", "off", "hs", ycol]].copy()
        test_pred_df["pred"] = test_preds
        test_pred_df.to_csv(os.path.join(res_root, f"predictions_{model_key}_{task}_test.csv"), index=False)
        save_confusion_matrix_plot(
            test_metrics["cm"],
            labels,
            f"{model_key} — {task} (Official Test)",
            os.path.join(res_root, f"cm_{model_key}_{task}_test.png"),
        )
        record["official_test_metrics"] = {
            k: test_metrics[k]
            for k in ["accuracy", "macro_precision", "macro_recall", "macro_f1", "pos_precision", "pos_recall", "pos_f1", "cm"]
        }

    # Save per-run JSON
    run_json = os.path.join(res_root, f"run_{model_key}_{task}.json")
    with open(run_json, "w", encoding="utf-8") as fh:
        json.dump(record, fh, ensure_ascii=False, indent=2)

    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS.keys()))
    ap.add_argument("--task", required=True, choices=list(TASKS.keys()))
    ap.add_argument("--project_dir", default=".")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--max_length", type=int, default=128)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke_test", action="store_true")
    ap.add_argument("--eval_test", action="store_true")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--no_hardware_profile", action="store_true")
    args = ap.parse_args()

    cfg = TrainConfig(
        learning_rate=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
        max_length=args.max_length,
    )
    rec = run_experiment(
        model_key=args.model,
        task=args.task,
        project_dir=os.path.abspath(args.project_dir),
        cfg=cfg,
        resume=args.resume,
        smoke_test=args.smoke_test,
        eval_test=args.eval_test,
        requested_device=args.device,
        use_hardware_profile=(not args.no_hardware_profile),
    )
    print(json.dumps({k: v for k, v in rec.items() if k != "config"}, indent=2))


if __name__ == "__main__":
    main()
