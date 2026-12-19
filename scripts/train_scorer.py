"""Train the tiny "sounds like Suhaan vs sounds like an AI" scorer used for best-of-N selection.

Positives: the owner's real (clean) text from the TRAIN split only.
Negatives: the teacher's AI drafts of the same content, so the classifier keys on
style, not topic. Character + word n-gram TF-IDF with logistic regression: a few MB,
scores in microseconds, no GPU.
"""
import json
import os
import random

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = os.path.join(os.path.dirname(__file__), "..")
random.seed(0)


def load_pairs():
    test_ids = {json.loads(l)["id"] for l in open(os.path.join(ROOT, "data/sft/test_meta.jsonl"))}
    samples = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(ROOT, "data/processed/samples.jsonl"))}
    pos, neg, tpos, tneg = [], [], [], []
    for l in open(os.path.join(ROOT, "data/processed/teacher_raw.jsonl")):
        r = json.loads(l)
        if not r["ok"] or r["id"] not in samples:
            continue
        s = samples[r["id"]]
        P, N = (tpos, tneg) if r["id"] in test_ids else (pos, neg)
        P.append(s["text"])
        N.append(r["out"]["ai"])
        if s["register"] != "text" or random.random() < 0.3:
            N.append(r["out"]["formal"])
    return pos, neg, tpos, tneg


def main():
    pos, neg, tpos, tneg = load_pairs()
    X, y = pos + neg, [1] * len(pos) + [0] * len(neg)
    feats = FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=200000)),
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=False,
                                 token_pattern=r"(?u)\b\w+\b|[^\w\s]")),
    ])
    pipe = Pipeline([("f", feats), ("lr", LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced"))])
    pipe.fit(X, y)
    if tpos:
        p = pipe.predict_proba(tpos + tneg)[:, 1]
        auc = roc_auc_score([1] * len(tpos) + [0] * len(tneg), p)
        print(f"held-out AUC real-vs-AI: {auc:.3f}  (n={len(tpos)}+{len(tneg)})")
    out = os.path.join(ROOT, "artifacts", "style_scorer.joblib")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    joblib.dump(pipe, out, compress=3)
    print("saved", out, os.path.getsize(out) // 1024, "KB")


if __name__ == "__main__":
    main()
