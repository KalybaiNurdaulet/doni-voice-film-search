"""Learning curves for the report.

Run from the project root:  python src/plot_learning_curves.py
Sources (whatever exists):
  reports/training_logs/laptop_*.log                   laptop runs of the search encoder (train loss only,
                                                        printed every 200 steps; reported as such)
  reports/training_logs/colab_search_train_log.txt              the deployed GPU run of the search encoder (train loss)
  reports/training_logs/colab_xlmr_train_log.txt              the deployed XLM-R run (train loss every 50 steps,
                                                        validation macro-F1 after every epoch)
  reports/search_history_<model>.json                   train loss + validation loss + dev Recall@9
  reports/transformer_history.json                      XLM-R: train loss + val loss + val macro-F1
Writes reports/curves_*.png and reports/search_train_loss_laptop.json (parsed log values).
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
LOGS = ROOT / "reports" / "training_logs"
STEP = re.compile(r"шаг (\d+)/(\d+) · loss ([\d.]+)")
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9ca3af"


def style(ax, title, xlabel, ylabel):
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def laptop_runs():
    runs = {}
    for name, label in (("overnight_v1", "v1 (laptop)"), ("overnight", "v2 (laptop)"), ("v3", "v3 (laptop)")):
        f = LOGS / f"laptop_{name}.log"
        if f.exists():
            pts = [(int(m[1]), float(m[3])) for m in STEP.finditer(f.read_text(errors="ignore"))]
            if pts:
                runs[label] = pts
    if not runs:
        return
    (REPORTS / "search_train_loss_laptop.json").write_text(json.dumps(
        {k: [{"step": s, "train_loss_ema": l} for s, l in v] for k, v in runs.items()}, indent=1))
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for (label, pts), c in zip(runs.items(), (GRAY, ORANGE, BLUE)):
        ax.plot([s for s, _ in pts], [l for _, l in pts], lw=2, color=c, label=label)
    style(ax, "Search encoder: training InfoNCE loss (EMA), laptop runs", "step", "loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "curves_search_laptop.png", dpi=160)


def colab_runs():
    """Curves of the two deployed GPU runs, parsed from their Colab logs (no validation loss was logged)."""
    out = {}
    f = LOGS / "colab_search_train_log.txt"
    if f.exists():
        pts = [(int(m[1]), float(m[3])) for m in STEP.finditer(f.read_text(errors="ignore"))]
        out["search_v3_gpu"] = [{"step": s, "train_loss_ema": l} for s, l in pts]
        fig, ax = plt.subplots(figsize=(7.5, 4))
        ax.plot([s for s, _ in pts], [l for _, l in pts], lw=2, color=BLUE, label="train loss (EMA, batch 512)")
        style(ax, "Search encoder (deployed, Colab T4): training InfoNCE loss", "step", "loss")
        ax.legend()
        fig.tight_layout()
        fig.savefig(REPORTS / "curves_search_gpu.png", dpi=160)
    f = LOGS / "colab_xlmr_train_log.txt"
    if f.exists():
        text = f.read_text(errors="ignore")
        raw = [(int(m[1]), int(m[2]), int(m[3]), float(m[4]))
               for m in re.finditer(r"эпоха (\d+) · шаг (\d+)/(\d+) · loss ([\d.]+)", text)]
        per = raw[0][2]
        pts, prev = [], {}
        for ep, st, _, cum in raw:  # the log prints the running mean since the epoch start → recover window means
            ps, pc = prev.get(ep, (0, 0.0))
            if st > ps:
                pts.append(((ep - 1) + st / per, (cum * st - pc * ps) / (st - ps)))
            prev[ep] = (st, cum)
        val = [(int(m[1]), float(m[2])) for m in re.finditer(r"Эпоха (\d+): val macro-F1 = ([\d.]+)", text)]
        out["xlmr_3class"] = {"steps_per_epoch": per, "train_loss": [{"epoch": round(e, 4), "loss": round(l, 4)} for e, l in pts],
                              "val_macro_f1_per_epoch": [{"epoch": e, "macro_f1": v} for e, v in val]}
        fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
        a.plot([e for e, _ in pts], [l for _, l in pts], lw=1, color=BLUE, alpha=0.35, label="train loss, 50-step windows")
        k = 10
        sm = [sum(l for _, l in pts[max(0, i - k + 1):i + 1]) / len(pts[max(0, i - k + 1):i + 1]) for i in range(len(pts))]
        a.plot([e for e, _ in pts], sm, lw=2, color=BLUE, label="moving average (500 steps)")
        style(a, "Weighted cross-entropy (train)", "epoch", "loss"); a.legend()
        b.plot([e for e, _ in val], [v for _, v in val], lw=2, color=AQUA, marker="o", ms=6)
        for e, v in val:
            b.annotate(f"{v:.3f}", (e, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
        b.set_xticks([e for e, _ in val])
        style(b, "Validation macro-F1 (3 classes, full val)", "epoch", "macro-F1")
        fig.suptitle("XLM-R (deployed run, Colab T4)")
        fig.tight_layout()
        fig.savefig(REPORTS / "curves_xlmr_deployed.png", dpi=160)
    if out:
        (REPORTS / "training_logs_parsed.json").write_text(json.dumps(out, indent=1))


def search_history():
    for f in sorted(REPORTS.glob("search_history_*.json")):
        h = json.loads(f.read_text())["history"]
        steps = [r["step"] for r in h]
        fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
        a.plot(steps, [r["train_loss"] for r in h], lw=2, color=BLUE, marker="o", ms=3, label="train")
        a.plot(steps, [r["val_loss"] for r in h], lw=2, color=ORANGE, marker="o", ms=3, label="validation (held-out reviews)")
        style(a, "InfoNCE loss", "step", "loss"); a.legend()
        if "dev_recall9_own" in h[0]:
            b.plot(steps, [r["dev_recall9_own"] for r in h], lw=2, color=AQUA, marker="o", ms=3)
            style(b, "Dev Recall@9 (own encoder alone)", "step", "Recall@9")
        fig.suptitle(f.stem.replace("search_history_", "Search encoder — "))
        fig.tight_layout()
        fig.savefig(REPORTS / f"curves_{f.stem}.png", dpi=160)


def transformer_history():
    f = REPORTS / "transformer_history.json"
    if not f.exists():
        return
    h = json.loads(f.read_text())["history"]
    ep = [r["epoch"] for r in h]
    full = [r for r in h if float(r["epoch"]).is_integer()]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    a.plot(ep, [r["train_loss"] for r in h], lw=2, color=BLUE, marker="o", ms=3, label="train")
    a.plot(ep, [r["val_loss"] for r in h], lw=2, color=ORANGE, marker="o", ms=3, label="validation")
    style(a, "Weighted cross-entropy", "epoch", "loss"); a.legend()
    b.plot(ep, [r["val_macro_f1"] for r in h], lw=2, color=AQUA, marker="o", ms=3, label="val subset")
    b.scatter([r["epoch"] for r in full], [r["val_macro_f1"] for r in full], color="#111827", zorder=3,
              label="full val (checkpoint rule)")
    style(b, "Validation macro-F1", "epoch", "macro-F1"); b.legend()
    fig.suptitle("XLM-R sentiment fine-tuning")
    fig.tight_layout()
    fig.savefig(REPORTS / "curves_xlmr.png", dpi=160)


if __name__ == "__main__":
    laptop_runs()
    colab_runs()
    search_history()
    transformer_history()
    print(sorted(p.name for p in REPORTS.glob("curves_*.png")))
