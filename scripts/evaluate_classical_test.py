"""Evaluate the 6 classical baselines on the official 2,541-row OSACT5 test set.

Uses the exact hyperparameters already selected on the 10% validation split in
results/results.json (zero tuning on test data). Never overwrites results/results.json
or results/results.csv.
"""
import json
import os
import sys
import time
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from run_experiments import load as load_labeled, models as classical_models, normalize, SEED
from training.evaluate import full_evaluation, save_confusion_matrix_plot
from training.train_transformer import load_osact5_test


def main():
    project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data_dir = os.path.join(project_dir, "data")
    out_dir = os.path.join(project_dir, "results")

    # Load pre-selected hyperparameters from dev/val-tuned results.json
    with open(os.path.join(out_dir, "results.json"), "r", encoding="utf-8") as fh:
        dev_results = json.load(fh)
    best_params = {(r["task"], r["model"]): r["param"] for r in dev_results}

    train_full = load_labeled(os.path.join(data_dir, "OSACT2022-sharedTask-train.txt"))
    test_df = load_osact5_test(data_dir)
    test_df["clean"] = test_df["text"].astype(str).map(normalize)

    model_builders = classical_models(balanced=True)
    records = []

    for task, ycol, labels in [
        ("A_offensive", "y_off", ["NOT_OFF", "OFF"]),
        ("B_hate", "y_hs", ["NOT_HS", "HS"]),
    ]:
        pred_export = test_df[["id", "text", "off", "hs", ycol]].copy()
        for name, (make, _) in model_builders.items():
            param = best_params[(task, name)]
            t0 = time.time()
            clf = make(param).fit(train_full["clean"], train_full[ycol])
            train_sec = round(time.time() - t0, 2)
            preds = clf.predict(test_df["clean"])

            ev = full_evaluation(test_df[ycol].values, preds)
            row = {
                "task": task,
                "model": name,
                "param": param,
                "split_evaluated": "official_test",
                "n_train": int(len(train_full)),
                "n_eval": int(len(test_df)),
                "accuracy": ev["accuracy"],
                "macro_precision": ev["macro_precision"],
                "macro_recall": ev["macro_recall"],
                "macro_f1": ev["macro_f1"],
                "pos_precision": ev["pos_precision"],
                "pos_recall": ev["pos_recall"],
                "pos_f1": ev["pos_f1"],
                "train_seconds": train_sec,
                "cm": ev["cm"],
            }
            print(row)
            records.append(row)
            col_slug = name.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "plus")
            pred_export[f"pred_{col_slug}"] = preds

            # Save confusion matrix for best/key models
            if "Linear SVM" in name or "Logistic Regression" in name:
                save_confusion_matrix_plot(
                    ev["cm"],
                    labels,
                    f"{name} — {task} (Official Test)",
                    os.path.join(out_dir, f"cm_classical_test_{task}_{col_slug}.png"),
                )

        # Also add 'pred' column for best model on this task
        best_row = max([r for r in records if r["task"] == task], key=lambda r: r["macro_f1"])
        best_slug = best_row["model"].replace(" ", "_").replace("(", "").replace(")", "").replace("+", "plus")
        pred_export["pred"] = pred_export[f"pred_{best_slug}"]
        pred_export.to_csv(os.path.join(out_dir, f"classical_test_predictions_{task}.csv"), index=False)

    pd.DataFrame(records).to_csv(os.path.join(out_dir, "classical_test_results.csv"), index=False)
    with open(os.path.join(out_dir, "classical_test_results.json"), "w", encoding="utf-8") as fh:
        json.dump(records, fh, ensure_ascii=False, indent=2)
    print("\nSaved official test classical results to results/classical_test_results.{csv,json}")


if __name__ == "__main__":
    main()
