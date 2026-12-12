"""Paired McNemar significance tests and linguistic error analysis on OSACT5."""
import json
import os
import re
import numpy as np
import pandas as pd
from scipy.stats import binomtest


def mcnemar_exact(y_true, pred_a, pred_b) -> dict:
    """Exact two-sided McNemar test on discordant pairs."""
    ca = (pred_a == y_true)
    cb = (pred_b == y_true)
    b = int(np.sum(ca & ~cb))   # A right, B wrong
    c = int(np.sum(~ca & cb))   # A wrong, B right
    n = b + c
    p_val = float(binomtest(min(b, c), n=n, p=0.5, alternative="two-sided").pvalue) if n > 0 else 1.0
    return {"a_right_b_wrong": b, "a_wrong_b_right": c, "discordant_total": n, "p_value": round(p_val, 6)}


def linguistic_profile(df: pd.DataFrame, ycol: str, pred_col: str) -> dict:
    """Summarize FP/FN rates and surface patterns without exposing raw PII."""
    y = df[ycol].values
    p = df[pred_col].values
    txt = df["text"].astype(str)
    has_user = txt.str.contains("@USER", regex=False)
    has_url = txt.str.contains("URL", regex=False)
    has_latin = txt.str.contains(r"[A-Za-z]", regex=True)
    has_elong = txt.str.contains(r"(.)\1{2,}", regex=True)
    char_len = txt.str.len()

    out = {}
    for bucket, mask in [
        ("TP", (y == 1) & (p == 1)),
        ("TN", (y == 0) & (p == 0)),
        ("FP", (y == 0) & (p == 1)),
        ("FN", (y == 1) & (p == 0)),
    ]:
        cnt = int(mask.sum())
        out[bucket] = {
            "count": cnt,
            "mean_char_len": round(float(char_len[mask].mean()), 1) if cnt else 0.0,
            "pct_has_user": round(float(has_user[mask].mean() * 100), 1) if cnt else 0.0,
            "pct_has_url": round(float(has_url[mask].mean() * 100), 1) if cnt else 0.0,
            "pct_has_latin": round(float(has_latin[mask].mean() * 100), 1) if cnt else 0.0,
            "pct_has_elongation": round(float(has_elong[mask].mean() * 100), 1) if cnt else 0.0,
        }
    return out


def main():
    proj = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    res_dir = os.path.join(proj, "results")

    test_a = pd.read_csv(os.path.join(res_dir, "classical_test_predictions_A_offensive.csv"))
    test_b = pd.read_csv(os.path.join(res_dir, "classical_test_predictions_B_hate.csv"))
    dev_b = pd.read_csv(os.path.join(res_dir, "predictions_B_hate.csv"))

    # McNemar comparisons on official 2,541-tweet test set
    mcnemar_results = {
        "A_offensive": {
            "SVM(word+char) vs SVM(char 2-5)": mcnemar_exact(
                test_a["y_off"].values,
                test_a["pred_Linear_SVM_word_plus_char_TF-IDF"].values,
                test_a["pred_Linear_SVM_char_2-5_TF-IDF"].values,
            ),
            "SVM(word+char) vs SVM(word)": mcnemar_exact(
                test_a["y_off"].values,
                test_a["pred_Linear_SVM_word_plus_char_TF-IDF"].values,
                test_a["pred_Linear_SVM_word_TF-IDF"].values,
            ),
            "SVM(word+char) vs LogReg(word)": mcnemar_exact(
                test_a["y_off"].values,
                test_a["pred_Linear_SVM_word_plus_char_TF-IDF"].values,
                test_a["pred_Logistic_Regression_word_TF-IDF"].values,
            ),
        },
        "B_hate": {
            "SVM(char 2-5) vs SVM(word+char)": mcnemar_exact(
                test_b["y_hs"].values,
                test_b["pred_Linear_SVM_char_2-5_TF-IDF"].values,
                test_b["pred_Linear_SVM_word_plus_char_TF-IDF"].values,
            ),
            "SVM(char 2-5) vs SVM(word)": mcnemar_exact(
                test_b["y_hs"].values,
                test_b["pred_Linear_SVM_char_2-5_TF-IDF"].values,
                test_b["pred_Linear_SVM_word_TF-IDF"].values,
            ),
            "SVM(char 2-5) vs LogReg(word)": mcnemar_exact(
                test_b["y_hs"].values,
                test_b["pred_Linear_SVM_char_2-5_TF-IDF"].values,
                test_b["pred_Logistic_Regression_word_TF-IDF"].values,
            ),
        },
    }

    # Offensive-but-not-hate false positives on Subtask B (official test)
    b_fp_off = int(((test_b["y_hs"] == 0) & (test_b["pred"] == 1) & (test_a["off"] == "OFF")).sum())
    b_fp_total = int(((test_b["y_hs"] == 0) & (test_b["pred"] == 1)).sum())

    # Subtype recall on Dev for Subtask B (HS1..HS6)
    subtype_recall = {}
    for hs_type in ["HS1", "HS2", "HS3", "HS4", "HS5", "HS6"]:
        sub = dev_b[dev_b["hs"] == hs_type]
        if len(sub) > 0:
            subtype_recall[hs_type] = {
                "count": int(len(sub)),
                "recalled": int((sub["pred"] == 1).sum()),
                "recall": round(float((sub["pred"] == 1).mean()), 4),
            }

    summary = {
        "mcnemar_official_test": mcnemar_results,
        "profile_A_official_test": linguistic_profile(test_a, "y_off", "pred"),
        "profile_B_official_test": linguistic_profile(test_b, "y_hs", "pred"),
        "hate_fp_that_are_offensive_test": {
            "off_and_not_hs_fp": b_fp_off,
            "total_hate_fp": b_fp_total,
            "pct": round(100.0 * b_fp_off / max(b_fp_total, 1), 1),
        },
        "hate_subtype_recall_dev": subtype_recall,
    }

    out_path = os.path.join(res_dir, "error_and_stat_analysis.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
