"""Leakage checks between training data and evaluation sets.

Run from the project root:  python src/check_leakage.py
1. Sentiment: exact and near-duplicate reviews between the train and test parts of the split used by
   src/train.py and src/train_transformer.py (random_state=42, neutral removed).
   Near-duplicate = cosine similarity of character 3–5-gram TF-IDF vectors >= 0.9.
2. Search: hand-written evaluation queries (data/search_queries_v3.csv) vs the automatically paraphrased
   training queries (data/v3_queries.jsonl), same similarity measure.
Writes reports/leakage_check.json.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["NEGATIVE", "POSITIVE"]
THRESHOLD = 0.9


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(t).lower().replace("ё", "е"))).strip()


def max_sim(queries: list[str], corpus: list[str], chunk: int = 2000) -> np.ndarray:
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True).fit(corpus + queries)
    c = vec.transform(corpus)
    out = []
    for s in range(0, len(queries), chunk):
        out.append((vec.transform(queries[s:s + chunk]) @ c.T).max(1).toarray().ravel())
    return np.concatenate(out)


def main():
    res = {"near_duplicate_threshold": THRESHOLD, "similarity": "cosine, char_wb 3-5-gram TF-IDF"}

    df = pd.read_parquet(ROOT / "data.parquet", columns=["review_text", "review_sentiment"])
    df = df.dropna(subset=["review_text", "review_sentiment"])
    res["sentiment_total_reviews"] = len(df)
    res["sentiment_exact_duplicate_texts_in_dataset"] = int(df["review_text"].map(norm).duplicated().sum())
    train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["review_sentiment"])
    train, test = (d[d["review_sentiment"].isin(LABELS)] for d in (train, test))
    tr, te = train["review_text"].map(norm).tolist(), test["review_text"].map(norm).tolist()
    exact = pd.Series(te).isin(set(tr))
    sim = max_sim(te, tr)
    res["sentiment"] = {"train": len(tr), "test": len(te), "test_exact_in_train": int(exact.sum()),
                        "test_near_duplicate_in_train": int((sim >= THRESHOLD).sum()),
                        "share_near_duplicate": round(float((sim >= THRESHOLD).mean()), 5)}
    print("sentiment:", res["sentiment"])

    q = pd.read_csv(ROOT / "data" / "search_queries_v3.csv", dtype=str)
    tq = pd.read_json(ROOT / "data" / "v3_queries.jsonl", lines=True)["query"].map(norm).tolist()
    for sp in ("dev", "test"):
        qs = q.loc[q["split"] == sp, "query"].map(norm).tolist()
        s = max_sim(qs, tq)
        res[f"search_{sp}"] = {"queries": len(qs), "training_queries": len(tq),
                               "exact_in_training": int(pd.Series(qs).isin(set(tq)).sum()),
                               "near_duplicate_in_training": int((s >= THRESHOLD).sum()),
                               "max_similarity": round(float(s.max()), 3),
                               "median_max_similarity": round(float(np.median(s)), 3)}
        print(f"search {sp}:", res[f"search_{sp}"])
    res["search_note"] = ("training queries are paraphrases of catalogue plot sentences for all films, "
                          "including the evaluation targets (retrieval over a fixed catalogue); "
                          "evaluation queries are hand-written and are checked here for textual overlap")
    (ROOT / "reports" / "leakage_check.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
