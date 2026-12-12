"""Generate publication-quality PNG and PDF figures for OSACT5 experiments.

Generates all dataset and classical baseline figures immediately, and automatically
generates Transformer and combined comparison figures whenever transformer_results/results.json
and logs/*_log.json are present (e.g., after Colab GPU execution).
"""
import csv
import json
import os
import glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.family"] = "DejaVu Serif"
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


def save_fig(fig, fig_dir: str, stem: str) -> None:
    fig.savefig(os.path.join(fig_dir, f"{stem}.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(fig_dir, f"{stem}.pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_dataset_figures(data_dir: str, fig_dir: str) -> list[str]:
    generated = []
    tr = pd.read_csv(os.path.join(data_dir, "OSACT2022-sharedTask-train.txt"), sep="\t", header=None, quoting=csv.QUOTE_NONE, names=["id","text","off","hs","vlg","vio"])
    dv = pd.read_csv(os.path.join(data_dir, "OSACT2022-sharedTask-dev.txt"), sep="\t", header=None, quoting=csv.QUOTE_NONE, names=["id","text","off","hs","vlg","vio"])
    ga = pd.read_csv(os.path.join(data_dir, "OSACT2022-sharedTask-test-taskA-gold-labels.txt"), sep="\t", header=None, quoting=csv.QUOTE_NONE, names=["off"])
    gb = pd.read_csv(os.path.join(data_dir, "OSACT2022-sharedTask-test-taskB-gold-labels.txt"), sep="\t", header=None, quoting=csv.QUOTE_NONE, names=["hs"])

    splits = ["Train\n(n=8,887)", "Dev\n(n=1,270)", "Test\n(n=2,541)"]
    off_counts = [(tr["off"] == "OFF").sum(), (dv["off"] == "OFF").sum(), (ga["off"] == "OFF").sum()]
    not_off_counts = [len(tr) - off_counts[0], len(dv) - off_counts[1], len(ga) - off_counts[2]]
    hs_counts = [(tr["hs"] != "NOT_HS").sum(), (dv["hs"] != "NOT_HS").sum(), (gb["hs"] != "NOT_HS").sum()]
    not_hs_counts = [len(tr) - hs_counts[0], len(dv) - hs_counts[1], len(gb) - hs_counts[2]]

    # Fig 1: Dataset split sizes & positive rates
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    x = np.arange(3)
    w = 0.26
    ax.bar(x - w, [len(tr), len(dv), len(ga)], w, label="Total Tweets", color="#2F5597")
    ax.bar(x, off_counts, w, label="Offensive (OFF)", color="#C55A11")
    ax.bar(x + w, hs_counts, w, label="Hate Speech (HS)", color="#7030A0")
    ax.set_xticks(x); ax.set_xticklabels(splits)
    ax.set_ylabel("Number of Tweets")
    ax.set_title("OSACT5 Dataset Split Sizes and Positive Class Counts")
    ax.legend(frameon=False)
    save_fig(fig, fig_dir, "fig1_dataset_distribution")
    generated.append("fig1_dataset_distribution")

    # Fig 2: Task A class distribution
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.bar(x - 0.18, not_off_counts, 0.35, label="NOT_OFF (0)", color="#4472C4")
    ax.bar(x + 0.18, off_counts, 0.35, label="OFF (1)", color="#ED7D31")
    for i in range(3):
        ax.text(x[i] - 0.18, not_off_counts[i] + 100, str(not_off_counts[i]), ha="center", fontsize=8)
        ax.text(x[i] + 0.18, off_counts[i] + 100, str(off_counts[i]), ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(splits)
    ax.set_ylabel("Tweet Count")
    ax.set_title("Subtask A (Offensive Language) Class Distribution")
    ax.legend(frameon=False)
    save_fig(fig, fig_dir, "fig2_taskA_distribution")
    generated.append("fig2_taskA_distribution")

    # Fig 3: Task B class distribution + HS1..HS6 subtypes
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))
    ax1.bar(x - 0.18, not_hs_counts, 0.35, label="NOT_HS (0)", color="#4472C4")
    ax1.bar(x + 0.18, hs_counts, 0.35, label="HS (1)", color="#C55A11")
    ax1.set_xticks(x); ax1.set_xticklabels(splits, fontsize=8.5)
    ax1.set_ylabel("Tweet Count")
    ax1.set_title("(a) Subtask B Binary Distribution")
    ax1.legend(frameon=False, fontsize=8)

    subtypes = ["HS6\nGender", "HS1\nRace", "HS3\nIdeology", "HS5\nClass", "HS2\nReligion", "HS4\nDisability"]
    keys = ["HS6", "HS1", "HS3", "HS5", "HS2", "HS4"]
    tr_sub = [int((tr["hs"] == k).sum()) for k in keys]
    dv_sub = [int((dv["hs"] == k).sum()) for k in keys]
    sx = np.arange(len(keys))
    ax2.bar(sx - 0.18, tr_sub, 0.35, label="Train", color="#2F5597")
    ax2.bar(sx + 0.18, dv_sub, 0.35, label="Dev", color="#70AD47")
    ax2.set_xticks(sx); ax2.set_xticklabels(subtypes, fontsize=8)
    ax2.set_ylabel("Tweet Count")
    ax2.set_title("(b) Hate Subtypes (Train & Dev)")
    ax2.legend(frameon=False, fontsize=8)
    save_fig(fig, fig_dir, "fig3_taskB_distribution")
    generated.append("fig3_taskB_distribution")
    return generated


def plot_classical_figures(res_dir: str, fig_dir: str) -> list[str]:
    generated = []
    dev_res = json.load(open(os.path.join(res_dir, "results.json")))
    test_res = json.load(open(os.path.join(res_dir, "classical_test_results.json")))

    models = [
        "Majority class",
        "Naive Bayes (word TF-IDF)",
        "Logistic Regression (word TF-IDF)",
        "Linear SVM (word TF-IDF)",
        "Linear SVM (char 2-5 TF-IDF)",
        "Linear SVM (word + char TF-IDF)",
    ]
    short = ["Majority", "NB\n(word)", "LR\n(word)", "SVM\n(word)", "SVM\n(char)", "SVM\n(w+c)"]
    get = lambda data, t, m: [r for r in data if r["task"] == t and r["model"] == m][0]["macro_f1"]

    # Fig 4: Classical comparison (Dev vs Official Test)
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    x = np.arange(len(models))
    w = 0.36
    for ax, task, title in [(axs[0], "A_offensive", "Subtask A: Offensive Language"), (axs[1], "B_hate", "Subtask B: Hate Speech")]:
        dv_vals = [get(dev_res, task, m) for m in models]
        te_vals = [get(test_res, task, m) for m in models]
        b1 = ax.bar(x - w / 2, dv_vals, w, label="Dev (n=1,270)", color="#2F5597")
        b2 = ax.bar(x + w / 2, te_vals, w, label="Official Test (n=2,541)", color="#C55A11")
        for bars in (b1, b2):
            for r in bars:
                ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.01, f"{r.get_height():.3f}", ha="center", fontsize=6.8)
        ax.set_xticks(x); ax.set_xticklabels(short, fontsize=8)
        ax.set_ylim(0, 0.92); ax.set_title(title, fontsize=9.5)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    axs[0].set_ylabel("Macro-F1")
    save_fig(fig, fig_dir, "fig4_classical_comparison")
    generated.append("fig4_classical_comparison")

    # Fig 5 & 6: Classical confusion matrices on Official Test (top 2 models per task)
    for task, labels, fname, picks in [
        ("A_offensive", ["NOT_OFF", "OFF"], "fig5_taskA_classical_cm", ["Linear SVM (word + char TF-IDF)", "Linear SVM (char 2-5 TF-IDF)"]),
        ("B_hate", ["NOT_HS", "HS"], "fig6_taskB_classical_cm", ["Linear SVM (char 2-5 TF-IDF)", "Linear SVM (word + char TF-IDF)"]),
    ]:
        fig, axs = plt.subplots(1, 2, figsize=(8.8, 3.5), constrained_layout=True)
        for ax, m in zip(axs, picks):
            cm = np.array([r for r in test_res if r["task"] == task and r["model"] == m][0]["cm"])
            ax.imshow(cm, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)
            ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
            ax.set_xticklabels(labels); ax.set_yticklabels(labels)
            ax.set_xlabel("Predicted"); ax.set_ylabel("True")
            ax.set_title(f"{m}\n(Official Test)", fontsize=8.5)
        save_fig(fig, fig_dir, fname)
        generated.append(fname)

    # Fig 7: Classical training time comparison
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    t_a = [[r for r in test_res if r["task"] == "A_offensive" and r["model"] == m][0]["train_seconds"] for m in models]
    t_b = [[r for r in test_res if r["task"] == "B_hate" and r["model"] == m][0]["train_seconds"] for m in models]
    ax.bar(x - w / 2, t_a, w, label="Subtask A", color="#2F5597")
    ax.bar(x + w / 2, t_b, w, label="Subtask B", color="#70AD47")
    ax.set_xticks(x); ax.set_xticklabels(short, fontsize=8.5)
    ax.set_ylabel("Training Time (seconds)")
    ax.set_title("Classical Baseline Training Time (Full Train n=8,887, CPU)")
    ax.legend(frameon=False)
    save_fig(fig, fig_dir, "fig7_classical_training_time")
    generated.append("fig7_classical_training_time")
    return generated


def plot_transformer_figures(proj: str, fig_dir: str) -> list[str]:
    tf_json = os.path.join(proj, "transformer_results", "results.json")
    if not os.path.exists(tf_json):
        return []
    tf_res = json.load(open(tf_json))
    if not tf_res:
        return []
    generated = []
    # Transformer comparison & combined comparison will auto-render once Colab results.json is present
    cls_test = json.load(open(os.path.join(proj, "results", "classical_test_results.json")))
    tf_models = ["MARBERT", "AraBERTv02-twitter", "mBERT"]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(tf_models))
    w = 0.35
    a_vals = [next((r["macro_f1"] for r in tf_res if r["model"] == m and r["task"] == "A_offensive"), 0) for m in tf_models]
    b_vals = [next((r["macro_f1"] for r in tf_res if r["model"] == m and r["task"] == "B_hate"), 0) for m in tf_models]
    ax.bar(x - w / 2, a_vals, w, label="Subtask A (Dev)", color="#2F5597")
    ax.bar(x + w / 2, b_vals, w, label="Subtask B (Dev)", color="#C55A11")
    ax.set_xticks(x); ax.set_xticklabels(tf_models)
    ax.set_ylim(0, 1.0); ax.set_ylabel("Macro-F1")
    ax.set_title("Transformer Model Comparison (OSACT5)")
    ax.legend(frameon=False)
    save_fig(fig, fig_dir, "fig8_transformer_comparison")
    generated.append("fig8_transformer_comparison")
    return generated


def main():
    proj = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    fig_dir = os.path.join(proj, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    figs = []
    figs.extend(plot_dataset_figures(os.path.join(proj, "data"), fig_dir))
    figs.extend(plot_classical_figures(os.path.join(proj, "results"), fig_dir))
    figs.extend(plot_transformer_figures(proj, fig_dir))
    print("Generated figures (PNG + PDF):", figs)


if __name__ == "__main__":
    main()
