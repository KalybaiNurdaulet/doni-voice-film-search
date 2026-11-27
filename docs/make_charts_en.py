import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from pathlib import Path
OUT = Path(__file__).resolve().parent / "report_assets_en"
OUT.mkdir(exist_ok=True)
for f in ["Arial.ttf", "Arial Bold.ttf"]:
    fm.fontManager.addfont(f"/System/Library/Fonts/Supplemental/{f}")
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.edgecolor": "#cccccc",
                     "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True})
TXT, SUB = "#191919", "#666666"
S1, S2, S3, GRAY = "#257de0", "#f47230", "#00b894", "#b5b5b5"

def save(fig, name):
    fig.tight_layout(); fig.savefig(OUT / name, dpi=200); plt.close(fig)

# 1. прогресс поиска
labels = ["v2: own model + TF-IDF\nfrom the sentiment model", "v2 + catalogue BM25", "v3, trained on laptop", "v3, trained on GPU (Colab)"]
vals = [0.412, 0.555, 0.621, 0.670]
fig, ax = plt.subplots(figsize=(7.2, 2.9))
bars = ax.barh(labels[::-1], vals[::-1], color=[S1, GRAY, GRAY, GRAY], height=0.55)
for b, v in zip(bars, vals[::-1]):
    ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", color=TXT, fontsize=10)
ax.set_xlim(0, 0.8); ax.grid(axis="y", visible=False)
ax.set_xlabel("Recall@9 on test queries (182 queries)")
save(fig, "search_progress.png")

# 2. поиск по языкам: своя / BM25 / гибрид
import numpy as np
groups = ["Kazakh queries", "Russian queries", "All (test)"]
own = [0.333, 0.411, 0.363]; lex = [0.493, 0.758, 0.604]; hyb = [0.560, 0.811, 0.670]
x = np.arange(3); w = 0.25
fig, ax = plt.subplots(figsize=(7.2, 3.0))
for i, (vals_, c, n) in enumerate([(own, S1, "Own model"), (lex, S2, "BM25"), (hyb, S3, "Hybrid (0.4·own + 0.6·BM25)")]):
    bs = ax.bar(x + (i - 1) * w, vals_, w - 0.03, color=c, label=n)
    for b, v in zip(bs, vals_):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=8.5, color=TXT)
ax.set_xticks(x, groups); ax.set_ylim(0, 1.1); ax.set_yticks([0, .2, .4, .6, .8, 1.0]); ax.grid(axis="x", visible=False)
ax.set_ylabel("Recall@9"); ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=9)
save(fig, "search_by_lang.png")

# 3. своя модель: ноутбук vs GPU
fig, ax = plt.subplots(figsize=(7.2, 2.6))
m = ["Recall@1", "Recall@9", "MRR", "Recall@9 (kk)"]
a = [0.060, 0.165, 0.099, 0.147]; g = [0.143, 0.363, 0.230, 0.333]
x = np.arange(4); w = 0.36
for off, vv, c, n in [(-w / 2, a, GRAY, "Laptop (Apple MPS): batch 192, 8,000 steps"), (w / 2, g, S1, "Colab T4: batch 512, 20,442 steps")]:
    bs = ax.bar(x + off, vv, w - 0.04, color=c, label=n)
    for b, v in zip(bs, vv):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8.5, color=TXT)
ax.set_xticks(x, m); ax.set_ylim(0, 0.45); ax.grid(axis="x", visible=False)
ax.legend(frameon=False, loc="upper left", fontsize=9)
save(fig, "own_model_gpu.png")

# 4. тональность
fig, ax = plt.subplots(figsize=(7.2, 2.8))
grp = ["3 classes\nmacro-F1", "3 classes\nneutral F1", "2 classes\nmacro-F1", "2 classes\nKazakh reviews"]
tf = [0.740, 0.380, 0.943, 0.906]; xl = [0.788, 0.463, 0.970, 0.974]
x = np.arange(4)
for off, vv, c, n in [(-w / 2, tf, GRAY, "TF-IDF + LogReg"), (w / 2, xl, S1, "XLM-RoBERTa (fine-tuned)")]:
    bs = ax.bar(x + off, vv, w - 0.04, color=c, label=n)
    for b, v in zip(bs, vv):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=8.5, color=TXT)
ax.set_xticks(x, grp); ax.set_ylim(0, 1.25); ax.set_yticks([0, .2, .4, .6, .8, 1.0]); ax.grid(axis="x", visible=False)
ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=9)
save(fig, "sentiment.png")

# 5. ASR
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.3))
names = ["Whisper + KRASR", "NeMo FastConformer"]
for ax_, vv, t, fmt in [(a1, [0.63, 0.14], "WER (lower is better)", "{:.2f}"), (a2, [4.9, 0.3], "Time per recording, s", "{:.1f} s")]:
    bs = ax_.barh(names[::-1], vv[::-1], color=[S1, GRAY], height=0.5)
    for b, v in zip(bs, vv[::-1]):
        ax_.text(v * 1.02 + max(vv) * 0.01, b.get_y() + b.get_height() / 2, fmt.format(v), va="center", fontsize=9, color=TXT)
    ax_.set_title(t, fontsize=10, color=SUB, loc="left"); ax_.set_xlim(0, max(vv) * 1.3); ax_.grid(axis="y", visible=False)
a2.set_yticklabels([])
save(fig, "asr.png")
print("ok")
