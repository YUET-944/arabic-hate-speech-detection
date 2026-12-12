# Error & Statistical Analysis Report — OSACT5 Classical Baselines

**Date:** 2026-12-10  
**Scope:** Best Classical Models on Official Dev (`1,270`) and Official Test (`2,541`) Splits  
**Source Data:** `results/error_and_stat_analysis.json`, `results/classical_test_predictions_*.csv`, `results/predictions_B_hate.csv`  
**Note:** Transformer error analysis is pending completion of the 6 Colab GPU experiments (`0 / 6` run).

---

## 1. Paired Statistical Significance (McNemar Exact Test, Official Test `n = 2,541`)

Using two-sided exact binomial McNemar tests on discordant prediction pairs:

| Task | Comparison | Model A Right / B Wrong | Model A Wrong / B Right | Discordant | Exact $p$-value | Significant ($\alpha=0.05$)? |
|---|---|---:|---:|---:|---:|---|
| `A_offensive` | `SVM(word+char)` vs `SVM(char 2-5)` | 108 | 92 | 200 | `0.288820` | No |
| `A_offensive` | `SVM(word+char)` vs `SVM(word)` | 244 | 110 | 354 | `<0.000001` | **Yes** |
| `A_offensive` | `SVM(word+char)` vs `LogReg(word)` | 245 | 113 | 358 | `<0.000001` | **Yes** |
| `B_hate` | `SVM(char 2-5)` vs `SVM(word+char)` | 40 | 21 | 61 | `0.020415` | **Yes** |
| `B_hate` | `SVM(char 2-5)` vs `SVM(word)` | 112 | 78 | 190 | `0.016436` | **Yes** |
| `B_hate` | `SVM(char 2-5)` vs `LogReg(word)` | 104 | 75 | 179 | `0.036070` | **Yes** |

**Interpretation & Multiple-Comparison Consideration:** Under a Bonferroni-corrected threshold for 3 pairwise tests per task ($\alpha_{\text{adj}} = 0.05 / 3 = 0.0167$):
- On **Subtask A**, `SVM (word+char)` significantly outperforms both word-only baselines ($p < 0.000001 < 0.0167$), while its difference vs `SVM (char 2-5)` is not significant ($p = 0.2888$).
- On **Subtask B**, `SVM (char 2-5)` significantly outperforms `SVM (word)` ($p = 0.0164 < 0.0167$), while its advantages over `SVM (word+char)` ($p = 0.0204$) and `LogReg (word)` ($p = 0.0361$) are significant at unadjusted $\alpha = 0.05$ but borderline above Bonferroni $\alpha_{\text{adj}} = 0.0167$.

---

## 2. Linguistic & Surface Error Patterns (Official Test `n = 2,541`)

### Subtask A — Best Classical Model: `Linear SVM (word + char TF-IDF)`
| Bucket | Count | Mean Char Length | `% @USER` | `% URL` | `% Elongation` |
|---|---:|---:|---:|---:|---:|
| True Positive (`TP`) | 629 | 100.3 | 54.5% | 18.4% | 30.5% |
| True Negative (`TN`) | 1,393 | 55.4 | 66.5% | 15.9% | 26.5% |
| False Positive (`FP`) | 261 | 96.3 | 56.3% | 18.8% | 30.3% |
| False Negative (`FN`) | 258 | 69.0 | 67.4% | 18.2% | 29.8% |

### Subtask B — Best Classical Model: `Linear SVM (char 2-5 TF-IDF)`
| Bucket | Count | Mean Char Length | `% @USER` | `% URL` | `% Elongation` |
|---|---:|---:|---:|---:|---:|
| True Positive (`TP`) | 182 | 140.1 | 47.3% | 16.5% | 31.9% |
| True Negative (`TN`) | 2,122 | 61.0 | 64.8% | 16.8% | 27.2% |
| False Positive (`FP`) | 148 | 134.7 | 52.7% | 16.2% | 33.8% |
| False Negative (`FN`) | 89 | 93.5 | 57.3% | 24.7% | 36.0% |

### Key Error Findings
1. **Offensive-vs-Hate Conflation (`44.6%` of Subtask B FPs):** Out of `148` Hate Speech false positives on the official test set, **`66` (`44.6%`)** are tweets labeled `OFF` (offensive) and `NOT_HS` (not hate speech). Linear TF-IDF models struggle to distinguish personal insults/profanity from protected-group hate speech without contextual/syntactic understanding.
2. **Length Bias:** Subtask B `TP` (`140.1` chars) and `FP` (`134.7` chars) are more than twice as long as `TN` (`61.0` chars), showing that longer tweets accumulate more n-gram triggers.
3. **Context-Dependent & URL-Linked Hate (`FN`):** `24.7%` of Subtask B false negatives contain `URL` (vs `16.5%` in `TP`), where the hateful intent often depends on external linked media or implicit sarcasm.
4. **Hate Subtype Scarcity (`Dev` Breakdown):** On `dev` (`n = 1,270`), recall is highest for `HS6` (gender, `43/52 = 0.8269`) and `HS3` (ideology, `10/14 = 0.7143`), moderate for `HS1` (race, `16/28 = 0.5714`), and weak for rare subtypes `HS2` (religion, `2/4 = 0.5000`), `HS5` (social class, `4/10 = 0.4000`), and `HS4` (disability, `0/1 = 0.0000`).
