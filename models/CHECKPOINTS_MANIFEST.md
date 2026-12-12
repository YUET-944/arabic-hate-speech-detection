# Trained Model Checkpoints Manifest

The 6 full-scale fine-tuned Transformer checkpoints (`MARBERT`, `AraBERTv02-twitter`, and `mBERT` × Subtask A & Subtask B) were trained on Google Colab T4 GPU and persisted to Google Drive (`/content/drive/MyDrive/arabic_hate_speech_runs/models/`).

## Why Checkpoints Are Not Bundled Directly in This ZIP
- **Size:** Each fine-tuned BERT checkpoint + tokenizer + optimizer state is ~500–700 MB (`~3.5+ GB` total across all 6 models).
- **Local Workspace State:** Only the evaluation outputs, audit reports, and executed Colab notebook (`notebooks/02_transformers_colab_executed_record.ipynb`) are stored locally; the binary weight directories (`models/` and `checkpoints/`) reside on Google Drive.

## Expected Checkpoint Layout (Google Drive)
- `models/MARBERT/A_offensive/` (`UBC-NLP/MARBERT`, Best Epoch: `1`)
- `models/MARBERT/B_hate/` (`UBC-NLP/MARBERT`, Best Epoch: `3`)
- `models/AraBERTv02-twitter/A_offensive/` (`aubmindlab/bert-base-arabertv02-twitter`)
- `models/AraBERTv02-twitter/B_hate/` (`aubmindlab/bert-base-arabertv02-twitter`)
- `models/mBERT/A_offensive/` (`bert-base-multilingual-cased`, Stopped Epoch `3`, Best Epoch: `1`)
- `models/mBERT/B_hate/` (`bert-base-multilingual-cased`, `0` warmup steps)

## Separate Submission Strategy
1. Share the Google Drive folder `/content/drive/MyDrive/arabic_hate_speech_runs/models/` (or upload the exported `arabic_hate_speech_transformer_outputs.zip` from Colab) as a companion link alongside this submission ZIP.
2. Alternatively, any model can be deterministically re-trained on Colab T4 GPU using `notebooks/02_transformers_colab.ipynb` (`SEED = 42`).
