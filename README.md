# Hybrid phishing detection (prototype)

Two channels classify a message, then their probabilities are fused.

| Part | Function | Method |
|---|---|---|
| Text | `preprocess()`, `vectorize()`, `train_text_model()` | stop words, lemmas, TF-IDF, Logistic Regression (Naive Bayes as baseline) |
| URL | `extract_url_features()`, `train_url_model()` | 12 lexical features, Random Forest |
| Fusion | `fuse()`, `choose_weight()` | `p = w * p_text + (1 - w) * p_url`; text only when there is no URL |

## Run

```bash
pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet omw-1.4
python pipeline.py --demo          # synthetic toy data, no download
python -m pytest -q
```

On real data: put `CEAS_08.csv` and `SpamAssasin.csv` into `data/` and run

```bash
python pipeline.py --data data/CEAS_08.csv --external data/SpamAssasin.csv
```

The files used for the first run came from https://github.com/rokibulroni/Phishing-Email-Dataset.
Curated versions by Champa, Rabbi and Zibran (2024): https://zenodo.org/records/8339691

## First run

Stratified 80/20 split, 32,686 unique messages from CEAS-08. The fusion weight
(0.65 for text) is chosen on out-of-fold training predictions.

| Model | F1, CEAS-08 test | F1, SpamAssassin (unseen) |
|---|---|---|
| Text: Naive Bayes | 0.990 | 0.286 |
| Text: LogReg | 0.995 | 0.414 |
| URL: Random Forest | 0.844 | 0.505 |
| Hybrid (fusion) | 0.995 | 0.355 |

## Limits

- In both datasets label 1 means spam, not only phishing. The final dataset is not chosen yet.
- The models do not transfer to another dataset, and fusion does not beat text-only yet.
- 18% of test messages have a very similar message in the training part (TF-IDF cosine above 0.9).
- A message without URLs gets a constant URL score, so the URL model alone is weak on such messages.
