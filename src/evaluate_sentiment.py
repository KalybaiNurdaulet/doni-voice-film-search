"""Held-out evaluation of both sentiment models on the same test split.

Run from the project root (training env):  python src/evaluate_sentiment.py
Needs data.parquet, models/sentiment.joblib (TF-IDF baseline) and models/xlmr-sentiment (XLM-R).

Test split: the 20 % stratified hold-out of src/train.py (random_state=42), neutral reviews removed.
Writes to reports/:
  sentiment_eval.json              accuracy, per-class P/R/F1, macro/weighted F1, ROC-AUC, PR-AUC,
                                   95 % bootstrap CIs, per-language scores, for both models
  sentiment_confusion_matrices.png confusion matrices (counts and row-normalised) for both models
  sentiment_pr_roc.png             precision-recall and ROC curves (NEGATIVE = positive class)
  sentiment_errors.csv             representative errors of XLM-R (most confident mistakes)
"""
import json
import re
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_recall_fscore_support, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from train import clean_text  # noqa: E402  same normalisation as training

REPORTS = ROOT / "reports"
LABELS = ["NEGATIVE", "POSITIVE"]
BOOT = 1000
COLORS = {"TF-IDF + LogReg": "#b5b5b5", "XLM-R": "#257de0"}


def test_split() -> pd.DataFrame:
    df = pd.read_parquet(ROOT / "data.parquet", columns=["review_text", "review_language", "review_sentiment"])
    df = df.dropna(subset=["review_text", "review_sentiment"])
    _, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["review_sentiment"])
    return test[test["review_sentiment"].isin(LABELS)].reset_index(drop=True)


def tfidf_proba(texts: list[str]) -> np.ndarray:
    model = joblib.load(ROOT / "models" / "sentiment.joblib")
    p = model.predict_proba([clean_text(t) for t in texts])
    return p[:, [list(model.classes_).index(c) for c in LABELS]]


def xlmr_clean(text: str) -> str:
    # as in src/train_transformer.py: keep case and punctuation, drop links and extra spaces
    return re.sub(r"\s+", " ", re.sub(r"https?://\S+", " ", text)).strip()


def xlmr_proba(texts: list[str], batch_size: int = 64) -> np.ndarray:
    texts = [xlmr_clean(t) for t in texts]
    path = ROOT / "models" / "xlmr-sentiment"
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    keep = [labels.index(c) for c in LABELS]  # the NEUTRAL logit (if any) is masked, as in the app
    bias_all = json.loads((path / "logit_bias.json").read_text())
    bias = torch.tensor([bias_all.get(c, 0.0) for c in LABELS], device=device)
    order = np.argsort([len(t) for t in texts])  # length-sorted batches: less padding
    out = np.zeros((len(texts), 2), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(texts), batch_size):
            idx = order[s:s + batch_size]
            enc = tok([texts[i] for i in idx], truncation=True, max_length=256, padding=True,
                      return_tensors="pt").to(device)
            out[idx] = (model(**enc).logits[:, keep] + bias).softmax(-1).float().cpu().numpy()
            if s % (batch_size * 50) == 0:
                print(f"  XLM-R {s}/{len(texts)}", flush=True)
    return out


def scores(y: np.ndarray, proba: np.ndarray) -> dict:
    pred = proba.argmax(1)
    p, r, f, n = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    neg_score = proba[:, 0]  # NEGATIVE (minority, 28 %) treated as the positive class for AUCs
    return {
        "n": int(len(y)),
        "accuracy": round(accuracy_score(y, pred), 4),
        "macro_f1": round(f1_score(y, pred, average="macro"), 4),
        "weighted_f1": round(f1_score(y, pred, average="weighted"), 4),
        "per_class": {c: {"precision": round(p[i], 4), "recall": round(r[i], 4), "f1": round(f[i], 4),
                          "support": int(n[i])} for i, c in enumerate(LABELS)},
        "roc_auc": round(roc_auc_score(y == 0, neg_score), 4),
        "pr_auc_negative": round(average_precision_score(y == 0, neg_score), 4),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def bootstrap(y: np.ndarray, proba: np.ndarray, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    pred = proba.argmax(1)
    acc, mf1 = [], []
    for _ in range(BOOT):
        i = rng.integers(0, len(y), len(y))
        acc.append(accuracy_score(y[i], pred[i]))
        mf1.append(f1_score(y[i], pred[i], average="macro"))
    ci = lambda a: [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]
    return {"accuracy_95ci": ci(acc), "macro_f1_95ci": ci(mf1), "resamples": BOOT}


def paired_bootstrap(y, pa, pb, seed=0) -> dict:
    """How often model B beats model A in macro-F1 over resamples of the same test set."""
    rng = np.random.default_rng(seed)
    a, b = pa.argmax(1), pb.argmax(1)
    diff = []
    for _ in range(BOOT):
        i = rng.integers(0, len(y), len(y))
        diff.append(f1_score(y[i], b[i], average="macro") - f1_score(y[i], a[i], average="macro"))
    diff = np.array(diff)
    return {"macro_f1_diff_mean": round(float(diff.mean()), 4),
            "macro_f1_diff_95ci": [round(float(np.percentile(diff, 2.5)), 4), round(float(np.percentile(diff, 97.5)), 4)],
            "share_of_resamples_b_better": round(float((diff > 0).mean()), 4)}


def latency(texts: list[str]) -> dict:
    """Single-utterance latency on CPU, as in the app (batch of 1)."""
    res = {}
    sample = texts[:50]
    tf = joblib.load(ROOT / "models" / "sentiment.joblib")
    t = time.perf_counter()
    for s in sample:
        tf.predict_proba([clean_text(s)])
    res["tfidf_cpu_ms_per_text"] = round((time.perf_counter() - t) / len(sample) * 1000, 1)
    path = ROOT / "models" / "xlmr-sentiment"
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).eval()
    with torch.no_grad():
        model(**tok(sample[0], return_tensors="pt"))  # warm-up
        t = time.perf_counter()
        for s in sample:
            model(**tok(s, truncation=True, max_length=256, return_tensors="pt"))
    res["xlmr_cpu_ms_per_text"] = round((time.perf_counter() - t) / len(sample) * 1000, 1)
    res["xlmr_parameters"] = int(sum(p.numel() for p in model.parameters()))
    res["sample_texts"] = len(sample)
    return res


def plot_confusion(y, probas: dict):
    fig, axes = plt.subplots(1, len(probas), figsize=(5.2 * len(probas), 4.2))
    for ax, (name, pr) in zip(axes, probas.items()):
        cm = confusion_matrix(y, pr.argmax(1), labels=[0, 1])
        norm = cm / cm.sum(1, keepdims=True)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n({norm[i, j]:.1%})", ha="center", va="center",
                        color="white" if norm[i, j] > 0.5 else "#1f2937", fontsize=11)
        ax.set_xticks([0, 1], ["NEG", "POS"]); ax.set_yticks([0, 1], ["NEG", "POS"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(name)
    fig.suptitle(f"Sentiment confusion matrices — test split, n = {len(y):,}")
    fig.tight_layout()
    fig.savefig(REPORTS / "sentiment_confusion_matrices.png", dpi=160)


def plot_curves(y, probas: dict):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for name, pr in probas.items():
        p, r, _ = precision_recall_curve(y == 0, pr[:, 0])
        a.plot(r, p, lw=2, color=COLORS[name], label=f"{name} (AP {average_precision_score(y == 0, pr[:, 0]):.3f})")
        fpr, tpr, _ = roc_curve(y == 0, pr[:, 0])
        b.plot(fpr, tpr, lw=2, color=COLORS[name], label=f"{name} (AUC {roc_auc_score(y == 0, pr[:, 0]):.3f})")
    a.axhline((y == 0).mean(), color="#9ca3af", ls="--", lw=1, label="chance")
    b.plot([0, 1], [0, 1], color="#9ca3af", ls="--", lw=1)
    a.set(xlabel="Recall (NEGATIVE)", ylabel="Precision (NEGATIVE)", title="Precision–recall")
    b.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    for ax in (a, b):
        ax.grid(alpha=0.25); ax.legend(loc="lower left" if ax is a else "lower right", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORTS / "sentiment_pr_roc.png", dpi=160)


def main():
    test = test_split()
    texts = test["review_text"].tolist()
    y = test["review_sentiment"].map(LABELS.index).to_numpy()
    print(f"Test reviews: {len(test)} · NEG {int((y == 0).sum())} · POS {int((y == 1).sum())}")

    probas = {"TF-IDF + LogReg": tfidf_proba(texts)}
    t = time.perf_counter()
    probas["XLM-R"] = xlmr_proba(texts)
    xlmr_time = time.perf_counter() - t

    out = {"split": "20 % stratified hold-out of data.parquet (random_state=42), neutral removed",
           "positive_class_for_auc": "NEGATIVE"}
    for name, pr in probas.items():
        m = scores(y, pr)
        m.update(bootstrap(y, pr))
        m["by_language"] = {}
        for lang in sorted(test["review_language"].unique()):
            s = (test["review_language"] == lang).to_numpy()
            m["by_language"][lang] = {"n": int(s.sum()),
                                      "accuracy": round(accuracy_score(y[s], pr[s].argmax(1)), 4),
                                      "macro_f1": round(f1_score(y[s], pr[s].argmax(1), average="macro"), 4)}
        out[name] = m
    out["xlmr_vs_tfidf_paired_bootstrap"] = paired_bootstrap(y, probas["TF-IDF + LogReg"], probas["XLM-R"])
    out["xlmr_batch_inference_seconds"] = round(xlmr_time, 1)
    out["latency"] = latency(texts)
    (REPORTS / "sentiment_eval.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

    plot_confusion(y, probas)
    plot_curves(y, probas)

    px = probas["XLM-R"]
    wrong = test.assign(true=[LABELS[i] for i in y], pred=[LABELS[i] for i in px.argmax(1)],
                        confidence=px.max(1).round(3))
    wrong = wrong[wrong["true"] != wrong["pred"]].sort_values("confidence", ascending=False)
    wrong[["review_language", "true", "pred", "confidence", "review_text"]].head(40).to_csv(
        REPORTS / "sentiment_errors.csv", index=False)
    print(json.dumps({k: (v if not isinstance(v, dict) or "per_class" not in v else
                          {x: v[x] for x in ("accuracy", "macro_f1", "roc_auc", "pr_auc_negative", "macro_f1_95ci")})
                      for k, v in out.items()}, indent=2, ensure_ascii=False))
    print(f"XLM-R errors: {len(wrong)} → reports/sentiment_errors.csv")


if __name__ == "__main__":
    main()
