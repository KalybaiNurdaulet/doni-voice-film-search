"""Run-to-run variability of the TF-IDF + LogReg baseline over different random train/test splits.

Run from the project root:  python src/seed_variability.py
The main split (random_state=42) is the one reported everywhere; seeds 0, 1, 2 re-split the data with
the same 80/20 stratified protocol and retrain from scratch. Writes reports/seed_variability.json.
(XLM-R was trained once — one GPU run — so its variability is not measured.)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from train import LABELS, build_model, clean_text  # noqa: E402

df = pd.read_parquet(ROOT / "data.parquet", columns=["review_text", "review_sentiment"])
df = df.dropna(subset=["review_text", "review_sentiment"])
df["text"] = df["review_text"].map(clean_text)
runs = []
for seed in (42, 0, 1, 2):
    train, test = train_test_split(df, test_size=0.2, random_state=seed, stratify=df["review_sentiment"])
    train, test = (d[d["review_sentiment"].isin(LABELS)] for d in (train, test))
    pred = build_model().fit(train["text"], train["review_sentiment"]).predict(test["text"])
    runs.append({"split_seed": seed, "test_n": len(test), "accuracy": round(accuracy_score(test["review_sentiment"], pred), 4),
                 "macro_f1": round(f1_score(test["review_sentiment"], pred, average="macro"), 4)})
    print(runs[-1], flush=True)
f1 = np.array([r["macro_f1"] for r in runs])
res = {"model": "TF-IDF + LogReg", "runs": runs, "macro_f1_mean": round(float(f1.mean()), 4),
       "macro_f1_std": round(float(f1.std(ddof=1)), 4)}
(ROOT / "reports" / "seed_variability.json").write_text(json.dumps(res, indent=2))
print(res)
