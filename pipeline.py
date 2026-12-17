"""Hybrid phishing detection: first working prototype.

Text channel : preprocess -> TF-IDF -> Logistic Regression (Naive Bayes as baseline)
URL channel  : lexical URL features -> Random Forest
Fusion       : weighted average of the two probabilities (late fusion)

Usage:
    python pipeline.py --data data/CEAS_08.csv --external data/SpamAssasin.csv
    python pipeline.py --demo          # synthetic toy messages, no dataset needed
"""
import argparse
import json
import math
import re
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_val_score, train_test_split)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

SEED = 42
URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"')\]]+", re.I)
TOKENIZER = RegexpTokenizer(r"[a-z]{2,}")
STOP = set(stopwords.words("english"))
LEMMA = WordNetLemmatizer()
SUSPICIOUS = ("login", "verify", "account", "secure", "update", "bank", "confirm")
URL_FEATURES = ["n_urls", "max_len", "max_dots", "max_digits", "max_hyphens",
                "has_ip", "has_at", "max_entropy", "max_path_depth",
                "https_share", "suspicious_words", "n_domains"]


# ---------------------------------------------------------------- text channel
@lru_cache(maxsize=200_000)
def _lemma(token):
    return LEMMA.lemmatize(token)


def preprocess(text):
    """Lowercase, mask URLs, tokenize, drop stop words, lemmatize."""
    text = URL_RE.sub(" urltoken ", str(text)).lower()
    tokens = TOKENIZER.tokenize(text)
    return " ".join(_lemma(t) for t in tokens if t not in STOP)


def vectorize():
    """TF-IDF on unigrams and bigrams. Fitted on training folds only."""
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50_000,
                           sublinear_tf=True)


def train_text_model(kind="logreg"):
    """Return an unfitted TF-IDF + classifier pipeline."""
    clf = (LogisticRegression(max_iter=1000, class_weight="balanced")
           if kind == "logreg" else MultinomialNB(alpha=0.1))
    return make_pipeline(vectorize(), clf)


# ----------------------------------------------------------------- URL channel
def _entropy(s):
    if not s:
        return 0.0
    p = [s.count(c) / len(s) for c in set(s)]
    return -sum(x * math.log2(x) for x in p)


def normalize_url(url):
    """Lowercase, add a scheme, strip trailing punctuation."""
    url = url.strip().rstrip(".,;:!?").lower()
    return url if url.startswith("http") else "http://" + url


def extract_url_features(text):
    """Lexical features of all raw URLs in one message (zeros if there are none)."""
    urls = [normalize_url(u) for u in URL_RE.findall(str(text))]
    if not urls:
        return [0.0] * len(URL_FEATURES)
    hosts, paths = [], []
    for u in urls:
        try:
            parts = urlsplit(u)
            hosts.append(parts.netloc)
            paths.append(parts.path)
        except ValueError:          # malformed URL, e.g. broken IPv6 brackets
            hosts.append("")
            paths.append("")
    return [float(v) for v in (
        len(urls),
        max(map(len, urls)),
        max(h.count(".") for h in hosts),
        max(sum(c.isdigit() for c in u) for u in urls),
        max(h.count("-") for h in hosts),
        any(re.fullmatch(r"\d+(\.\d+){3}(:\d+)?", h) for h in hosts),
        any("@" in u for u in urls),
        max(_entropy(u) for u in urls),
        max(p.count("/") for p in paths),
        sum(u.startswith("https") for u in urls) / len(urls),
        sum(any(w in u for w in SUSPICIOUS) for u in urls),
        len(set(hosts)),
    )]


def train_url_model():
    return RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                  class_weight="balanced", n_jobs=-1,
                                  random_state=SEED)


# ---------------------------------------------------------------------- fusion
def fuse(p_text, p_url, has_url, w):
    """Weighted probability; text model only if there is no URL."""
    return np.where(has_url, w * p_text + (1 - w) * p_url, p_text)


def choose_weight(y, p_text, p_url, has_url):
    """Pick w on out-of-fold TRAINING predictions; the test set is never used."""
    grid = np.round(np.arange(0.0, 1.01, 0.05), 2)
    scores = [f1_score(y, fuse(p_text, p_url, has_url, w) >= 0.5) for w in grid]
    return float(grid[int(np.argmax(scores))])


# ------------------------------------------------------------------ experiment
def load(path):
    df = pd.read_csv(path, encoding_errors="replace")
    df["raw"] = df["subject"].fillna("") + " " + df["body"].fillna("")
    df = df[["raw", "label"]]
    df["clean"] = df["raw"].map(preprocess)
    n = len(df)
    df = df[df["clean"].str.len() > 0].drop_duplicates("clean")
    print(f"{Path(path).name}: {n} rows, {len(df)} after removing duplicates")
    return df.reset_index(drop=True)


def demo_data():
    """Synthetic toy messages: proves that the code runs, not that it is accurate."""
    bad = ["Verify your account {i} now http://secure-login{i}.example/verify",
           "Your bank card {i} is blocked, confirm at http://192.0.2.{i}/update",
           "Final notice {i}: password expires, sign in www.mail-update{i}.example"]
    good = ["Meeting notes {i} are ready, see https://wiki.example/notes/{i}",
            "Lunch on Friday with team {i}?",
            "Report {i} attached, please send your comments by Monday"]
    words = "alpha beta gamma delta river stone cloud paper green table".split()
    rows = [(t.format(i=i) + f" {words[i % 10]} {words[i // 10]}", y)
            for y, group in ((1, bad), (0, good)) for t in group for i in range(50)]
    df = pd.DataFrame(rows, columns=["raw", "label"])
    df["clean"] = df["raw"].map(preprocess)
    return df


def scores(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel().tolist()
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred),
                recall=recall_score(y, pred), f1=f1_score(y, pred),
                tp=tp, fp=fp, fn=fn, tn=tn)


def run(df, external=None):
    X_url = np.array([extract_url_features(t) for t in df["raw"]])
    y = df["label"].to_numpy()
    tr, te = train_test_split(np.arange(len(df)), test_size=0.2, stratify=y,
                              random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    text, url, has = df["clean"].to_numpy(), X_url, X_url[:, 0] > 0

    # Out-of-fold probabilities on the training part choose the fusion weight
    oof_t = cross_val_predict(train_text_model(), text[tr], y[tr], cv=cv,
                              method="predict_proba")[:, 1]
    oof_u = cross_val_predict(train_url_model(), url[tr], y[tr], cv=cv,
                              method="predict_proba")[:, 1]
    w = choose_weight(y[tr], oof_t, oof_u, has[tr])
    cv_f1 = cross_val_score(train_text_model(), text[tr], y[tr], cv=cv, scoring="f1")

    nb = train_text_model("nb").fit(text[tr], y[tr])
    lr = train_text_model().fit(text[tr], y[tr])
    rf = train_url_model().fit(url[tr], y[tr])

    def evaluate(t, u, h, labels):
        pt, pu = lr.predict_proba(t)[:, 1], rf.predict_proba(u)[:, 1]
        fused = fuse(pt, pu, h, w)
        out = {"Text: Naive Bayes": scores(labels, nb.predict(t)),
               "Text: LogReg": scores(labels, pt >= 0.5),
               "URL: Random Forest": scores(labels, pu >= 0.5),
               "Hybrid (fusion)": scores(labels, fused >= 0.5)}
        return out

    res = {"n_total": len(df), "n_train": len(tr), "n_test": len(te),
           "phishing_share": float(y.mean()), "url_share": float(has.mean()),
           "fusion_weight_text": w, "cv_f1_mean": float(cv_f1.mean()),
           "cv_f1_std": float(cv_f1.std()),
           "test": evaluate(text[te], url[te], has[te], y[te]),
           "test_with_url_only": evaluate(text[te][has[te]], url[te][has[te]],
                                          has[te][has[te]], y[te][has[te]])}
    if external is not None:
        ext_u = np.array([extract_url_features(t) for t in external["raw"]])
        res["external"] = evaluate(external["clean"].to_numpy(), ext_u,
                                   ext_u[:, 0] > 0, external["label"].to_numpy())
        res["n_external"] = len(external)
    return res


def show(res):
    print(f"messages: {res['n_total']}  train: {res['n_train']}  test: {res['n_test']}")
    print(f"5-fold CV F1 (LogReg, train): {res['cv_f1_mean']:.4f} "
          f"+/- {res['cv_f1_std']:.4f}")
    print(f"fusion weight w (text): {res['fusion_weight_text']:.2f}")
    for part in ("test", "test_with_url_only", "external"):
        if part not in res:
            continue
        print(f"\n[{part}]\n{'model':<20}{'acc':>7}{'prec':>7}{'rec':>7}{'F1':>7}"
              f"{'TP':>6}{'FP':>6}{'FN':>6}{'TN':>6}")
        for name, m in res[part].items():
            print(f"{name:<20}{m['accuracy']:>7.3f}{m['precision']:>7.3f}"
                  f"{m['recall']:>7.3f}{m['f1']:>7.3f}"
                  f"{m['tp']:>6}{m['fp']:>6}{m['fn']:>6}{m['tn']:>6}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--external")
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    if not (args.demo or args.data):
        ap.error("pass --data FILE.csv or --demo")
    data = demo_data() if args.demo else load(args.data)
    result = run(data, load(args.external) if args.external else None)
    show(result)
    if not args.demo:
        Path("results").mkdir(exist_ok=True)
        Path("results/metrics.json").write_text(json.dumps(result, indent=2))
