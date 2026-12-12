# Dataset: OSACT5 (OSACT 2022) Arabic Offensive Language and Hate Speech

- **Paper:** H. Mubarak, H. Al-Khalifa, A. Al-Thubaity, *"Overview of OSACT5 Shared Task on Arabic Offensive Language and Hate Speech Detection,"* OSACT Workshop, LREC 2022.
- **Official Page:** https://alt.qcri.org/resources/OSACT2022/
- **Language:** Arabic tweets (Modern Standard Arabic and dialects, mostly Gulf).
- **Total Size:** 12,698 tweets across 3 official splits:
  - **Training (`OSACT2022-sharedTask-train.txt`):** 8,887 tweets (IDs `1`–`8887`)
  - **Development (`OSACT2022-sharedTask-dev.txt`):** 1,270 tweets (IDs `8888`–`10157`)
  - **Test (`OSACT2022-sharedTask-test-tweets.txt` + gold labels):** 2,541 tweets (IDs `10158`–`12698`)

---

## Official Files & Verified Integrity (`data/`)

| File | Rows | Bytes | SHA-256 (prefix) | Format |
|---|---:|---:|---|---|
| `OSACT2022-sharedTask-train.txt` | 8,887 | 1,502,506 | `f66d06d750342e2a` | `id \t text \t off \t hs \t vlg \t vio` |
| `OSACT2022-sharedTask-dev.txt` | 1,270 | 211,355 | `b0a00b89377cdcee` | `id \t text \t off \t hs \t vlg \t vio` |
| `OSACT2022-sharedTask-test-tweets.txt` | 2,541 | 348,638 | `4c884564db9eb120` | `id \t text` |
| `OSACT2022-sharedTask-test-taskA-gold-labels.txt` | 2,541 | 16,780 | `42241f6bb9f38108` | Single column: `OFF` / `NOT_OFF` |
| `OSACT2022-sharedTask-test-taskB-gold-labels.txt` | 2,541 | 16,703 | `f790302c3fe49a91` | Single column: `HS` / `NOT_HS` |

> [!IMPORTANT]
> The official test gold-label files (`taskA-gold-labels.txt` and `taskB-gold-labels.txt`) are **single-column positional files** (no tweet ID column) aligned 1-to-1 by row index with `OSACT2022-sharedTask-test-tweets.txt`. Never shuffle or independently reorder test tweets and gold labels. Test labels must not be used for training, preprocessing decisions, or hyperparameter tuning.

---

## Verified Label Distributions

- **Subtask A — Offensive Language (`OFF` vs `NOT_OFF`):**
  - **Train:** `OFF` = 3,172 (35.69%), `NOT_OFF` = 5,715 (64.31%)
  - **Dev:** `OFF` = 404 (31.81%), `NOT_OFF` = 866 (68.19%)
  - **Test:** `OFF` = 887 (34.91%), `NOT_OFF` = 1,654 (65.09%)
- **Subtask B — Hate Speech (`HS` vs `NOT_HS`):**
  - **Train:** `HS` = 959 (10.79%) [`HS6`: 456, `HS1`: 260, `HS3`: 144, `HS5`: 72, `HS2`: 27], `NOT_HS` = 7,928 (89.21%)
  - **Dev:** `HS` = 109 (8.58%) [`HS6`: 52, `HS1`: 28, `HS3`: 14, `HS5`: 10, `HS2`: 4, `HS4`: 1], `NOT_HS` = 1,161 (91.42%)
  - **Test:** `HS` = 271 (10.67%), `NOT_HS` = 2,270 (89.33%)

*(Hate speech subtypes in train/dev: `HS1` race, `HS2` religion, `HS3` ideology, `HS4` disability, `HS5` social class, `HS6` gender.)*

---

## Licensing & Usage
- Released by the OSACT5 shared task organizers (QCRI) for academic/research use; tweet content is subject to X/Twitter's terms of service.
- User mentions and links are pre-masked as `@USER` and `URL`; `<LF>` marks line breaks.
- **Content Warning:** The dataset contains offensive and hateful language.
