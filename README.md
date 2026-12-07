# SMS Spam Detection

Replicable comparison of three model families on the UCI SMS Spam Collection, with imbalanced-class evaluation, threshold analysis, and a small Flask + Vue3 demo API.

> 747 spam / 4825 ham in the raw corpus. Predicting "ham" for everything already gives **87.33% accuracy**, so recall and PR-AUC are the primary metrics.

## Results (test set: 1034 messages, 131 spam, threshold 0.5)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Missed spam |
|---|---|---|---|---|---|---|---|
| TF-IDF + Naive Bayes | 0.9855 | 0.9833 | 0.9008 | 0.9402 | 0.9931 | 0.9798 | 13 / 131 |
| TextCNN (regularized) | 0.9700 | 0.8846 | 0.8779 | 0.8812 | 0.9860 | 0.9510 | 16 / 131 |
| **BERT (fine-tuned)** | **0.9942** | 0.9699 | **0.9847** | **0.9773** | **0.9995** | **0.9969** | **2 / 131** |

BERT was selected for the demo because missing a spam message is more costly than a false positive. A Naive Bayes fallback is kept behind `MODEL_MODE=nb` for high-QPS scenarios: measured single-message latency was **94 ms (BERT)** vs **0.037 ms (NB)** on a 4-core CPU.

## Pipeline

```
spam.csv -> clean.py -> stratified 8:2 split
          -> TF-IDF + NB  (baseline)
          -> TextCNN      (Conv1d, kernel sizes 2/3/4)
          -> BERT         (bert-base-uncased fine-tuning)
          -> compare.py   (unified metrics + PR curve)
          -> threshold.py (threshold sweep)
          -> Flask /predict -> Vue3 demo page
```

Two implementation notes:

- **Dynamic padding**: SMS tokens average 25 (P95 54), so padding every sample to 128 wasted ~81% of the compute. `DataCollatorWithPadding` cuts BERT training from ~3 h to ~70 min on CPU with no metric loss.
- **Class weighting**: `weight = neg/pos ≈ 6.92` is applied to `CrossEntropyLoss` to make the model attend to the minority spam class.

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

1. Download the [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (or the Kaggle mirror) and save it as `data/spam.csv` with columns `v1` (label) and `v2` (text). The CSV is not committed to this repo.
2. Clean and split-ready the data:

   ```bash
   python data/clean.py
   ```

   Expected: 5572 rows -> 5169 after removing 403 duplicates; 4825 ham / 747 spam before dedup.

3. Train (run from the project root):

   ```bash
   python train_nb.py
   python train_textcnn.py
   python train_bert.py
   ```

   `train_bert.py` downloads `bert-base-uncased` automatically through `hf-mirror.com`. Model weights (~418 MB) are **not** committed; they are saved locally to `models/bert_model/`.

4. Evaluate:

   ```bash
   python compare.py
   python threshold.py
   ```

5. Run the demo:

   ```bash
   python api/app.py
   ```

   Open <http://127.0.0.1:5000/>. Health check: <http://127.0.0.1:5000/health>.

   ```powershell
   Invoke-RestMethod -Uri http://127.0.0.1:5000/predict -Method Post -ContentType "application/json" -Body '{"text":"FREE entry to win a prize! Call now"}'
   ```

   Expected: `label = spam`, `spam_probability ≈ 0.9995`.

## Layout

| Path | Purpose |
|---|---|
| `data/clean.py` | label encoding, empty-text / duplicate / conflict checks |
| `evaluate.py` | shared metrics and confusion-matrix plotting |
| `train_nb.py`, `train_textcnn.py`, `train_bert.py` | three model trainers; each saves test probabilities |
| `compare.py` | unified comparison table and PR curve |
| `threshold.py` | threshold sweep for all three models |
| `api/app.py`, `api/index.html` | Flask API and Vue3 single-file demo page |

## Notes

- Data, model weights, checkpoints, generated figures and personal notes are intentionally excluded via `.gitignore`.
- Tested with Python 3.11, transformers 5.20.2, torch 2.14.1 (CPU), scikit-learn 1.7.2.
