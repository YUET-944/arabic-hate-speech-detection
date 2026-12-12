# OSACT5 Dataset Documentation

- **Paper:** H. Mubarak, H. Al-Khalifa, A. Al-Thubaity, *"Overview of OSACT5 Shared Task on Arabic Offensive Language and Hate Speech Detection,"* OSACT Workshop, LREC 2022.
- **Official Source:** https://alt.qcri.org/resources/OSACT2022/
- **Total Records:** `12,698` Arabic tweets (`0` nulls, `0` duplicate IDs).

## Redistribution Caveat
Raw OSACT5 tweet files (`OSACT2022-sharedTask-*.txt`) and tweet-text prediction exports are **not redistributed** in this public GitHub repository. Tweets are subject to X/Twitter's terms of service and QCRI's shared-task research license. Users must obtain the official files directly from QCRI.

## Download Instructions
Download the five official files from `https://alt.qcri.org/resources/OSACT2022/` into `data/`:
```bash
mkdir -p data
BASE="https://alt.qcri.org/resources/OSACT2022"
for f in \
  OSACT2022-sharedTask-train.txt \
  OSACT2022-sharedTask-dev.txt \
  OSACT2022-sharedTask-test-tweets.txt \
  OSACT2022-sharedTask-test-taskA-gold-labels.txt \
  OSACT2022-sharedTask-test-taskB-gold-labels.txt; do
  curl -fsSL "$BASE/$f" -o "data/$f"
done
```

## Dataset Structure & Splits
| Split | File | Rows | Columns / Format | Task A `OFF` (%) | Task B `HS` (%) |
|---|---|---:|---|---:|---:|
| **Train** | `data/OSACT2022-sharedTask-train.txt` | 8,887 | `id \t text \t off \t hs \t vlg \t vio` | 3,172 (35.69%) | 959 (10.79%) |
| **Dev** | `data/OSACT2022-sharedTask-dev.txt` | 1,270 | `id \t text \t off \t hs \t vlg \t vio` | 404 (31.81%) | 109 (8.58%) |
| **Official Test** | `data/OSACT2022-sharedTask-test-tweets.txt` | 2,541 | `id \t text` | 887 (34.91%) | 271 (10.67%) |
| **Test Gold A** | `data/OSACT2022-sharedTask-test-taskA-gold-labels.txt` | 2,541 | Single column: `OFF` / `NOT_OFF` | — | — |
| **Test Gold B** | `data/OSACT2022-sharedTask-test-taskB-gold-labels.txt` | 2,541 | Single column: `HS` / `NOT_HS` | — | — |

## Positional Alignment & Zero-Leakage Rule
`OSACT2022-sharedTask-test-taskA-gold-labels.txt` and `OSACT2022-sharedTask-test-taskB-gold-labels.txt` are single-column positional files aligned 1-to-1 by row index with `OSACT2022-sharedTask-test-tweets.txt`. Never shuffle or independently reorder test tweets and gold labels. Test labels are never used for training, preprocessing, class-weight calculation, or early stopping.
