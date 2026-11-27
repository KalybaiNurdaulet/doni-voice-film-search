"""Гибридный поиск фильмов для приложения: своя модель (src/train_search.py) + лексический BM25 (src/lexical.py).

Оценка фильма = w·z(своя модель) + (1−w)·z(BM25); w лежит в hybrid.json папки модели (подобран на dev-части
data/search_queries_v3.csv). BM25 обучен на текстах каталога, казахские буквы сведены к русским (қ→к …).
Если lexical.joblib нет (старая сборка) — используется прежний символьный TF-IDF из модели тональности.

Сборка индекса для приложения (один раз после обучения, ~3 мин):
    python src/search.py --build [--model models/search_v2]
Пишет в папку модели app_index.npz (векторы описаний и отзывов), lexical.joblib + app_lex.npz (BM25),
app_films.parquet. Вес гибрида: --weight, иначе из hybrid.json (его пишет train_search.py), иначе 0.5.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sparse
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_search as ts  # noqa: E402
from lexical import Lexical  # noqa: E402

DEFAULT_MODEL = ts.ROOT / "models" / "search_v2"


def load_encoder(model_dir: Path, device="cpu"):
    import sentencepiece as spm
    cfg = json.loads((model_dir / "config.json").read_text())
    sp = spm.SentencePieceProcessor(model_file=str(model_dir / "spm.model"))
    model = ts.Encoder(cfg["vocab"], cfg["dim"], cfg["layers"], cfg["heads"], cfg["max_len"]).to(device)
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location=device))
    return ts.Embedder(sp, model.eval(), torch.device(device), cfg["max_len"])


def describe(r) -> str:
    """Короткое описание для карточки: русское описание, иначе казахское, иначе английское или сюжет."""
    for col in ("overview_ru", "text_kk", "overview_en", "plot_ru", "plot_kk", "plot_en"):
        v = r.get(col)
        if isinstance(v, str) and v.strip():
            return " ".join(v.split())
    return ""


def build(model_dir: Path, weight: float | None = None):
    cfg = json.loads((model_dir / "config.json").read_text())
    ts.DATA_V3 = cfg.get("data_v3", False)  # v3: пересказы, весь сюжет, чистка текста
    if weight is None:
        hy = model_dir / "hybrid.json"
        weight = json.loads(hy.read_text())["weight_own"] if hy.exists() else 0.5
    args = argparse.Namespace(eval_size=0, parallel=0)
    films, docs, reviews, _, _, _ = ts.build_data(args, random.Random(0))  # все отзывы, без отложенных
    embed = load_encoder(model_dir, "mps" if torch.backends.mps.is_available() else "cpu")
    index = ts.FilmIndex(embed, docs, reviews)
    np.savez_compressed(model_dir / "app_index.npz", vectors=index.vectors.astype(np.float16),
                        dpad=index.dpad, rpad=index.rpad, keys=np.array(index.keys))
    lex = Lexical()
    sparse.save_npz(model_dir / "app_lex.npz", lex.fit_transform(index.texts))
    lex.save(model_dir / "lexical.joblib")
    (model_dir / "hybrid.json").write_text(json.dumps({"weight_own": weight}))
    f = films.drop_duplicates("film_key").set_index("film_key").loc[index.keys]
    title = f["title_ru"].fillna(f["title_kk"]).fillna(f["title_en"]).fillna(f.get("original_title"))
    out = pd.DataFrame({
        "film_key": index.keys, "title": title.values, "year": f["year"].values,
        "genres": f["genres"].fillna("").values, "description": [describe(r) for _, r in f.iterrows()],
        "vote_average": pd.to_numeric(f.get("vote_average"), errors="coerce").values,
        "vote_count": pd.to_numeric(f.get("vote_count"), errors="coerce").values,
        "n_reviews": [len(reviews.get(k, [])) for k in index.keys],
    })
    out.to_parquet(model_dir / "app_films.parquet", index=False)
    print(f"Индекс приложения: {len(out)} фильмов, {len(index.texts)} текстов → {model_dir}")


class HybridSearch:
    def __init__(self, model_dir: Path = DEFAULT_MODEL):
        self.embed = load_encoder(model_dir)
        idx = np.load(model_dir / "app_index.npz")
        self.own = ts.FilmIndex.from_arrays(idx["keys"], idx["dpad"], idx["rpad"], idx["vectors"].astype(np.float32))
        if (model_dir / "lexical.joblib").exists():
            lex_matrix, self.lex_vec = sparse.load_npz(model_dir / "app_lex.npz").tocsr(), Lexical.load(model_dir / "lexical.joblib")
        else:  # старая сборка: TF-IDF из модели тональности
            lex_matrix, self.lex_vec = sparse.load_npz(model_dir / "app_tfidf.npz").tocsr(), ts.tfidf_embedder()
        self.lex = ts.FilmIndex.from_arrays(idx["keys"], idx["dpad"], idx["rpad"], lex_matrix)
        hy = model_dir / "hybrid.json"
        self.w = json.loads(hy.read_text())["weight_own"] if hy.exists() else 0.5
        self.films = pd.read_parquet(model_dir / "app_films.parquet")

    def search(self, query: str, top: int = 9) -> list[tuple[int, float]]:
        """[(строка в self.films, оценка)] — лучшие фильмы; оценка в z-единицах (насколько выше среднего)."""
        q = ts.strip_filler(query)
        own = ts.zscore(self.own.scores(self.embed([q])))
        lex = ts.zscore(self.lex.scores(self.lex_vec([q])))
        sc = (self.w * own + (1 - self.w) * lex)[0]
        best = np.argsort(-sc)[:top]
        return [(int(i), float(sc[i])) for i in best]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--weight", type=float, default=None, help="вес своей модели в гибриде (по умолчанию из hybrid.json)")
    ap.add_argument("query", nargs="*")
    a = ap.parse_args()
    if a.build:
        build(Path(a.model), a.weight)
    if a.query:
        s = HybridSearch(Path(a.model))
        for i, score in s.search(" ".join(a.query)):
            print(f"{score:5.2f}  {s.films.title[i]} ({s.films.year[i]})")
