"""Test-set evaluation of the search system exactly as the app runs it (models/search_v3_gpu app index).

Run from the project root:  python src/evaluate_search.py [--model models/search_v3_gpu]
Queries: data/search_queries_v3.csv (hand-written, known target film). The hybrid weight in hybrid.json
was selected on the `dev` split by src/train_search.py; this script reports `dev` and `test`.

Writes to reports/:
  search_eval_app.json     Recall@1/5/9, MRR for BM25 / own encoder / hybrid with 95 % bootstrap CIs,
                           per-language results, paired bootstrap hybrid vs BM25, latency, index size
  search_failures.csv      test queries whose target film is not in the hybrid top-9
  search_by_rank.png       share of test queries solved within the top-k, k = 1..20
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import train_search as ts  # noqa: E402
from search import HybridSearch  # noqa: E402

REPORTS = ROOT / "reports"
BOOT = 2000
COLORS = {"BM25": "#b5b5b5", "Own encoder": "#f47230", "Hybrid": "#257de0"}


def metrics(r: np.ndarray) -> dict:
    return {"n": int(len(r)), "recall@1": round(float(np.mean(r < 1)), 3), "recall@5": round(float(np.mean(r < 5)), 3),
            "recall@9": round(float(np.mean(r < 9)), 3), "mrr": round(float(np.mean(1 / (r + 1))), 3)}


def ci(r: np.ndarray, rng) -> dict:
    boot = rng.integers(0, len(r), (BOOT, len(r)))
    pick = r[boot]
    pct = lambda a: [round(float(np.percentile(a, 2.5)), 3), round(float(np.percentile(a, 97.5)), 3)]
    return {"recall@9_95ci": pct((pick < 9).mean(1)), "mrr_95ci": pct((1 / (pick + 1)).mean(1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "search_v3_gpu"))
    args = ap.parse_args()
    model_dir = Path(args.model)

    t = time.perf_counter()
    hs = HybridSearch(model_dir)
    load_s = time.perf_counter() - t
    keys = list(hs.own.keys)
    pos = {k: i for i, k in enumerate(keys)}

    q = pd.read_csv(ROOT / "data" / "search_queries_v3.csv", dtype=str)
    q["gold_idx"] = [[pos[f"tmdb:{x}"] for x in g.split("|") if f"tmdb:{x}" in pos] for g in q["gold"]]
    dropped = int((q["gold_idx"].str.len() == 0).sum())
    q = q[q["gold_idx"].str.len() > 0].reset_index(drop=True)
    texts = [ts.strip_filler(x) for x in q["query"]]

    own = ts.zscore(hs.own.scores(hs.embed(texts)))
    lex = ts.zscore(hs.lex.scores(hs.lex_vec(texts)))
    systems = {"BM25": lex, "Own encoder": own, "Hybrid": hs.w * own + (1 - hs.w) * lex}

    def ranks(s):
        return np.array([min((s[i] > s[i, j]).sum() for j in g) for i, g in enumerate(q["gold_idx"])])

    rng = np.random.default_rng(0)
    rk = {name: ranks(s) for name, s in systems.items()}
    out = {"model": model_dir.name, "hybrid_weight_own": hs.w, "films_in_index": len(keys),
           "queries_without_target_in_index": dropped,
           "note": "hybrid weight selected on dev by train_search.py; test never used for selection"}
    for name, r in rk.items():
        out[name] = {}
        for sp in ("dev", "test"):
            sel = (q["split"] == sp).to_numpy()
            m = metrics(r[sel]) | (ci(r[sel], rng) if sp == "test" else {})
            m["by_language"] = {lang: metrics(r[sel & (q["lang"] == lang).to_numpy()])
                                for lang in sorted(q.loc[sel, "lang"].unique())}
            out[name][sp] = m

    test = (q["split"] == "test").to_numpy()
    a, b = rk["BM25"][test], rk["Hybrid"][test]
    boot = rng.integers(0, len(a), (BOOT, len(a)))
    diff = (b[boot] < 9).mean(1) - (a[boot] < 9).mean(1)
    out["hybrid_vs_bm25_test_recall@9"] = {
        "diff": round(float((b < 9).mean() - (a < 9).mean()), 3),
        "diff_95ci": [round(float(np.percentile(diff, 2.5)), 3), round(float(np.percentile(diff, 97.5)), 3)],
        "share_of_resamples_hybrid_better": round(float((diff > 0).mean()), 3),
        "queries_hybrid_wins": int(((b < 9) & (a >= 9)).sum()), "queries_bm25_wins": int(((a < 9) & (b >= 9)).sum())}

    # latency: one query at a time, as in the app (CPU/MPS of the machine that runs this script)
    lat = []
    for x in q["query"].head(50):
        t = time.perf_counter()
        hs.search(x)
        lat.append(time.perf_counter() - t)
    out["latency"] = {"index_load_seconds": round(load_s, 2), "query_ms_median": round(float(np.median(lat)) * 1000, 1),
                      "query_ms_p95": round(float(np.percentile(lat, 95)) * 1000, 1), "queries": len(lat)}
    out["model_parameters"] = int(sum(p.numel() for p in hs.embed.model.parameters())) \
        if hasattr(hs.embed, "model") else "see config.json"
    (REPORTS / "search_eval_app.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

    hyb = systems["Hybrid"]
    fails = []
    for i in np.where(test & (rk["Hybrid"] >= 9))[0]:
        top = np.argsort(-hyb[i])[:3]
        fails.append({"lang": q.at[i, "lang"], "query": q.at[i, "query"],
                      "target": hs.films.iloc[q.at[i, "gold_idx"][0]]["title"], "hybrid_rank": int(rk["Hybrid"][i]) + 1,
                      "bm25_rank": int(rk["BM25"][i]) + 1, "own_rank": int(rk["Own encoder"][i]) + 1,
                      "top3": " | ".join(hs.films.iloc[j]["title"] for j in top)})
    pd.DataFrame(fails).sort_values("hybrid_rank").to_csv(REPORTS / "search_failures.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ks = np.arange(1, 21)
    for name, r in rk.items():
        ax.plot(ks, [(r[test] < k).mean() for k in ks], lw=2, color=COLORS[name], label=name, marker="o", ms=3)
    ax.set_xticks([1, 3, 5, 7, 9, 11, 13, 15, 17, 19])
    ax.axvline(9, color="#9ca3af", ls="--", lw=1)
    ax.text(9.2, 0.05, "app shows top-9", color="#6b7280", fontsize=9)
    ax.set(xlabel="k", ylabel="Recall@k", ylim=(0, 1), title=f"Search: Recall@k on the test queries (n = {int(test.sum())})")
    ax.grid(alpha=0.25); ax.legend(); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORTS / "search_by_rank.png", dpi=160)

    for name in rk:
        m = out[name]["test"]
        print(f"{name:12s} test R@1 {m['recall@1']:.3f} R@9 {m['recall@9']:.3f} {m['recall@9_95ci']} MRR {m['mrr']:.3f}")
    print(json.dumps(out["hybrid_vs_bm25_test_recall@9"]), json.dumps(out["latency"]))
    print(f"test failures (not in top-9): {len(fails)} → reports/search_failures.csv")


if __name__ == "__main__":
    main()
