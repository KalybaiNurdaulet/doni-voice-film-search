"""Своя модель поиска фильмов, обученная с нуля: токенизатор SentencePiece + маленький трансформер-энкодер.

Модель превращает текст (запрос, описание, отзыв) в вектор; похожие по смыслу тексты — близкие векторы,
на любом из языков kk / ru / en. Обучение контрастивное (как у e5): пары «должны быть рядом»,
остальные примеры в батче — «должны быть далеко».

Пары для обучения:
  - два отзыва на один фильм (kino.kz, TMDB);
  - отзыв ↔ описание фильма;
  - описание на одном языке ↔ на другом (ru / en / kk, казахское — перевод Tilmash или оригинал);
  - казахское предложение ↔ его перевод (KazParC, если скачан в data/external/kazparc);
  - запрос по жанру на kk / ru / en / вперемешку ↔ описание фильма этого жанра.

Версия 2: чистка каталога (концерты, короткие ролики без описания), полные сюжеты Википедии нарезаны на куски,
очистка разметки в отзывах TMDB, казахский «русскими буквами» (қ→к, ұ→у …) как аугментация,
проверка на запросах с известным ответом (data/search_test_queries.csv) и гибрид «своя модель + TF-IDF».

Версия 3 (--data-v3, данные готовит src/prepare_v3.py): весь сюжет куски с перекрытием (до 12), краткий
пересказ сюжета на ru/kk, полный казахский перевод описаний, чистка текста; обучающие пары «перефразированный
запрос (kk / ru) ↔ описание»; оценка на data/search_queries_v3.csv (dev / test) с лексическим BM25
(src/lexical.py), вес гибрида подбирается на dev и пишется в hybrid.json.

Запуск из корня проекта: python src/train_search.py   (быстрая проверка: --steps 300)
Только проверка готовой модели: python src/train_search.py --eval-only --out models/search_v1
Результат: models/search/ (токенизатор, веса, индекс фильмов) и reports/search_metrics.json.
"""
import argparse
import json
import math
import random
import re
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "models" / "search"
REPORTS = ROOT / "reports"
MAX_CHARS = 600
CHUNK_CHARS = 500   # длинный сюжет режем на куски такой длины
MAX_CHUNKS = 4      # и берём не больше стольких кусков из одного сюжета
MAX_CHUNKS_V3 = 12  # v3: почти весь сюжет
DATA_V3 = False     # включается флагом --data-v3 (или "data_v3" в config.json модели)

# казахский, набранный русскими буквами (так часто пишут в отзывах и чатах)
KK_TO_RU = str.maketrans("әғқңөұүһіӘҒҚҢӨҰҮҺІ", "агкноуухиАГКНОУУХИ")
KK_LETTERS = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")

# вводные фразы запроса — смысла о фильме не несут, убираем перед поиском
FILLER = re.compile(
    r"\b(я\s+)?(очень\s+)?(хочу|хотел[аи]?\s+бы|хотелось\s+бы)\s+(посмотреть|глянуть)|"
    r"\b(найди|подскажи|посоветуй|покажи|включи)(\s+мне)?(\s+пожалуйста)?|\bпожалуйста\b|"
    r"\b(есть\s+)?такой\s+фильм|\bкөргім\s+келеді|\bтауып\s+бер(ші)?|\bұсынып\s+жібер|\bұсын(ыңыз|шы)?\b|"
    r"\bмаған\b|\bкерек\b|\bайтшы\b|\bI\s+want\s+to\s+watch|\bfind\s+(me\s+)?", re.I)

# запросы по жанру/настроению для проверки: доля фильмов нужного жанра в топ-9
GENRE_TESTS = [
    ("Қорқынышты бірдеңе көргім келеді, түнде", "ужасы"), ("Хочу страшный фильм, чтобы было жутко", "ужасы"),
    ("Күлкілі кино керек, достармен көреміз", "комедия"), ("Что-нибудь смешное, чтобы поржать", "комедия"),
    ("Балаларға арналған мультик қосып берші", "мультфильм"), ("мультик для ребёнка пять лет", "мультфильм"),
    ("Соғыс туралы фильм, окоп, солдаттар", "военный"), ("фильм про войну и солдат", "военный"),
    ("Махаббат туралы романтикалық кино", "мелодрама"), ("романтика, про любовь, чтобы поплакать", "мелодрама"),
    ("Ғарыш, планеталар, болашақ туралы", "фантастика"), ("про космос, роботов и будущее", "фантастика"),
    ("атыс-шабыс, қуғын, жарылыс көп болсын", "боевик"), ("погони, перестрелки, взрывы", "боевик"),
    ("Кім өлтірді деген жұмбақ, тергеу", "детектив"), ("расследование убийства, загадка", "детектив"),
    ("Отбасымен бірге көретін жылы фильм", "семейный"), ("тёплый фильм всей семьёй", "семейный"),
    ("Тарихи кино, хандар мен батырлар", "история"), ("исторический фильм про древние времена", "история"),
]

GENRE_KK = {
    "комедия": "комедия", "драма": "драма", "ужасы": "қорқынышты", "мультфильм": "мультфильм",
    "мелодрама": "мелодрама", "боевик": "экшн", "фантастика": "фантастика", "триллер": "триллер",
    "приключения": "шытырман оқиғалы", "семейный": "отбасылық", "криминал": "қылмыстық",
    "история": "тарихи", "военный": "соғыс туралы", "документальный": "деректі", "фэнтези": "фэнтези",
    "детектив": "детектив", "музыка": "музыкалық", "вестерн": "вестерн", "телевизионный фильм": "телефильм",
}
GENRE_EN = {
    "комедия": "comedy", "драма": "drama", "ужасы": "horror", "мультфильм": "animated", "мелодрама": "romance",
    "боевик": "action", "фантастика": "sci-fi", "триллер": "thriller", "приключения": "adventure",
    "семейный": "family", "криминал": "crime", "история": "historical", "военный": "war",
    "документальный": "documentary", "фэнтези": "fantasy", "детектив": "mystery", "музыка": "music",
    "вестерн": "western", "телевизионный фильм": "TV",
}
QUERY_TEMPLATES = {
    "ru": ["хочу посмотреть фильм: {ru}", "посоветуй {ru}", "найди мне {ru} на вечер", "{ru}, что-нибудь интересное"],
    "kk": ["{kk} фильм көргім келеді", "маған {kk} фильм керек", "бір жақсы {kk} фильм ұсын", "{kk} кино тауып бер"],
    "en": ["{en} movie", "recommend a good {en} film", "I want to watch a {en} movie tonight"],
    "mix": ["маған {ru} керек", "хочу {kk} фильм", "{kk} фильм керек, желательно новый", "посоветуй {kk} кино"],
}

# Запросы по сюжету: человек говорит вводную фразу, а смысл — в описании событий
PLOT_TEMPLATES = {
    "ru": ["хочу посмотреть фильм, где {s}", "я хочу посмотреть кино, в котором {s}", "найди фильм, где {s}",
           "есть такой фильм, там {s}", "{s}"],
    "kk": ["{s} туралы фильм көргім келеді", "маған мынадай фильм керек: {s}", "{s}, сондай фильм тауып берші",
           "бір фильм бар еді, онда {s}", "{s}"],
    "en": ["I want to watch a movie where {s}", "find the film where {s}", "{s}"],
    "mix": ["маған фильм керек, где {s}", "хочу посмотреть фильм, {s}", "сондай фильм керек: {s}"],
}
SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+")


LANG_NOTE = re.compile(r"\s*\((?:англ|рус|каз|фр|нем|итал|исп|яп|кит|кор|лат|тур|монг)\.[^()]*\)")


def clean_text(text) -> str:
    """Unicode NFC, без пометок вида «(англ. The Matrix)», лишних пробелов; латинская i → і в казахских словах."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = LANG_NOTE.sub("", text)
    text = re.sub(r"(?<=[а-яәғқңөұүһі])i|i(?=[а-яәғқңөұүһі])", "і", text)
    return re.sub(r"\s+", " ", text).strip()


def short(text) -> str:
    if DATA_V3:
        return clean_text(text)[:MAX_CHARS]
    text = re.sub(r"\s+", " ", str(text)).strip() if isinstance(text, str) else ""
    return text[:MAX_CHARS]


def chunks(text) -> list[str]:
    """Длинный текст → куски по ~CHUNK_CHARS по границам предложений (сцена из середины сюжета не теряется).
    v3: соседние куски перекрываются на одно предложение, кусков до MAX_CHUNKS_V3."""
    text = (clean_text(text) if DATA_V3 else re.sub(r"\s+", " ", text).strip()) if isinstance(text, str) else ""
    out, cur = [], ""
    for sent in SENT_SPLIT.split(text):
        if cur and len(cur) + len(sent) > CHUNK_CHARS:
            out.append(cur)
            last = SENT_SPLIT.split(cur)[-1] if DATA_V3 else ""
            cur = last if len(last) < CHUNK_CHARS // 2 else ""
        cur = f"{cur} {sent}".strip()
    if cur:
        out.append(cur)
    return [c[:MAX_CHARS] for c in out if len(c) >= 40][:MAX_CHUNKS_V3 if DATA_V3 else MAX_CHUNKS]


def clean_review(text) -> str:
    """Убираем разметку TMDB-отзывов: ссылки, HTML, **жирный**, _курсив_, заголовки."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[*_#>`~]+", " ", text)
    return short(text)


def strip_filler(q: str) -> str:
    cleaned = re.sub(r"\s+", " ", FILLER.sub(" ", q)).strip(" ,.-")
    return cleaned if len(cleaned) >= 3 else q


def kk_to_ru(text: str) -> str:
    return text.translate(KK_TO_RU)


# ---------- данные ----------

def norm_title(t):
    if not isinstance(t, str):
        return None
    t = t.lower().replace("ё", "е").strip()
    m = re.match(r"^(.*),\s*(the|a|an)$", t)
    if m:
        t = f"{m.group(2)} {m.group(1)}"
    t = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", t)).strip()
    return t or None


def match_kino(films: pd.DataFrame, kino: pd.DataFrame) -> dict:
    """{kino movie_id: film_key} по названию (ru / en / оригинальное) и году (перевыпуски в kino.kz позже)."""
    km = kino.drop_duplicates("movie_id")
    index = defaultdict(list)
    for mid, ru, en, y in zip(km.movie_id, km.movie_title_ru, km.movie_title_en, km.movie_theatrical_release_year):
        year = pd.to_numeric(str(y)[:4], errors="coerce")
        for t in {norm_title(ru), norm_title(en)} - {None}:
            index[t].append((mid, year))
    out = {}
    for _, r in films.iterrows():
        best = None
        for t in {norm_title(r.get("title_ru")), norm_title(r.get("title_en")), norm_title(r.get("original_title"))} - {None}:
            for mid, ky in index.get(t, []):
                if pd.isna(ky) or pd.isna(r.get("year")):
                    continue
                d = ky - r["year"]
                if -1 <= d <= 15 and (best is None or abs(d) < best[1]):
                    best = (mid, abs(d))
        if best and best[0] not in out:
            out[best[0]] = r["film_key"]
    return out


def load_catalogue() -> pd.DataFrame:
    """Фильмы казахстанского проката (TMDB) + казахские фильмы из Wikidata, с казахским текстом, если он готов."""
    cis_path = DATA / ("cis_films_kk.parquet" if (DATA / "cis_films_kk.parquet").exists() else "cis_films.parquet")
    kz_path = DATA / ("kz_films_kk.parquet" if (DATA / "kz_films_kk.parquet").exists() else "kz_films.parquet")
    cis, kz = pd.read_parquet(cis_path), pd.read_parquet(kz_path)
    print(f"Каталог: {cis_path.name} ({len(cis)}), {kz_path.name} ({len(kz)})")
    cis["film_key"] = "tmdb:" + cis["tmdb_id"].astype(str)
    kz["tmdb_id"] = pd.to_numeric(kz["tmdb_id"], errors="coerce").astype("Int64")
    kz["film_key"] = np.where(kz["tmdb_id"].notna(), "tmdb:" + kz["tmdb_id"].astype(str), "wd:" + kz["wikidata_id"])
    extra = kz[~kz["film_key"].isin(cis["film_key"])].copy()
    # у фильмов, которые есть в обоих списках, добавляем сюжеты из Википедии
    wiki = kz.set_index("film_key")[[c for c in ("plot_ru", "plot_en") if c in kz]]
    cis = cis.join(wiki, on="film_key", rsuffix="_wd")
    for c in ("plot_ru", "plot_en"):
        if c not in cis:
            cis[c] = cis.get(f"{c}_wd")
    # полные русские сюжеты из Википедии (докачаны после перевода, поэтому лежат в cis_films.parquet)
    raw = pd.read_parquet(DATA / "cis_films.parquet", columns=["tmdb_id", "plot_ru", "genres", "runtime_min"])
    raw = raw[raw["plot_ru"].fillna("").str.len() > 50].set_index("tmdb_id")["plot_ru"]
    cis["plot_ru"] = cis["tmdb_id"].map(raw).fillna(cis["plot_ru"]) if "plot_ru" in cis else cis["tmdb_id"].map(raw)
    # чистка: концерты и короткие ролики без описания — не фильмы для рекомендаций
    g = cis["genres"].fillna("")
    no_text = cis["overview_ru"].isna() & cis["overview_en"].isna() & cis["plot_ru"].isna() & cis["plot_kk"].isna()
    concert = (g.str.contains("музыка") & g.str.contains("документальный")) | (g.str.strip() == "музыка")
    tiny = cis["runtime_min"].between(1, 39) & no_text
    drop = concert | tiny | (no_text & (cis["vote_count"] == 0))
    print(f"Убрано из каталога: {int(drop.sum())} (концерты {int(concert.sum())}, короткие/пустые {int((drop & ~concert).sum())})")
    cis = cis[~drop]
    films = pd.concat([cis, extra], ignore_index=True)
    films["year"] = pd.to_numeric(films["year"], errors="coerce")
    print(f"Русских сюжетов Википедии: {int(films['plot_ru'].fillna('').str.len().gt(50).sum())}")
    extras_path = DATA / "v3_extras.parquet"
    if DATA_V3 and extras_path.exists():
        ex = pd.read_parquet(extras_path).set_index("film_key")
        full = films["film_key"].map(ex["text_kk_full"])
        films["text_kk"] = full.where(full.notna() & (full.fillna("") != ""), films["text_kk"])
        films["summary_ru"] = films["film_key"].map(ex["summary_ru"])
        films["summary_kk"] = films["film_key"].map(ex["summary_kk"])
        print(f"v3: новый казахский текст у {int(full.notna().sum())} фильмов, пересказов {int(films['summary_ru'].notna().sum())}")
    return films


def film_docs(r) -> list[tuple[str, str]]:
    docs = []
    cols = (("overview_ru", "ru"), ("plot_ru", "ru"), ("overview_en", "en"), ("plot_en", "en"),
            ("text_kk", "kk"), ("plot_kk", "kk"))
    if DATA_V3:
        cols = (("summary_ru", "ru"), ("summary_kk", "kk")) + cols
    for col, lang in cols:
        parts = chunks(r.get(col)) if col.startswith("plot") else [short(r.get(col))]
        for text in parts:
            if text and all(text != d for _, d in docs):
                docs.append((lang, text))
    titles = " / ".join(dict.fromkeys(t for t in (r.get("title_kk"), r.get("title_ru"), r.get("title_en"))
                                      if isinstance(t, str) and t.strip()))
    meta = ". ".join(x for x in (titles, short(r.get("genres")), short(r.get("keywords"))) if x)
    if meta:
        docs.append(("meta", meta))
    return docs


def load_parallel(limit: int, rng: random.Random):
    pairs = []
    if limit <= 0:
        return pairs
    for name in ("03_kazparc_train_kk_ru.csv", "02_kazparc_train_kk_en.csv"):
        path = DATA / "external" / "kazparc" / "kazparc" / name
        if not path.exists():
            continue
        d = pd.read_csv(path)
        text_cols = sorted(d.select_dtypes(object).columns,
                           key=lambda c: d[c].head(500).astype(str).str.len().mean(), reverse=True)[:2]
        print(f"  {name}: колонки {list(d.columns)} → беру {text_cols}")
        d = d[text_cols].dropna().astype(str)
        rows = list(zip(d[text_cols[0]], d[text_cols[1]]))
        rng.shuffle(rows)
        pairs += rows[:limit]
    print(f"Параллельные пары KazParC: {len(pairs)}" + ("" if pairs else " (не скачан — казахский учится только из переводов описаний)"))
    return pairs


def load_train_queries(docs) -> list[tuple[str, str, str]]:
    """Перефразированные запросы из src/prepare_v3.py: (запрос, язык, film_key)."""
    path = DATA / "v3_queries.jsonl"
    if not (DATA_V3 and path.exists()):
        return []
    q = pd.read_json(path, lines=True)
    q = q[q["film_key"].isin(docs.keys()) & (q["query"].str.len() >= 15)]
    print(f"Перефразированных запросов для обучения: {len(q)} ({q['lang'].value_counts().to_dict()})")
    return list(zip(q["query"], q["lang"], q["film_key"]))


def build_data(args, rng: random.Random):
    films = load_catalogue()
    kino = pd.read_parquet(ROOT / "data.parquet", columns=["review_text", "review_language", "movie_id",
                                                             "movie_title_ru", "movie_title_en",
                                                             "movie_theatrical_release_year"])
    kino_map = match_kino(films, kino)
    print(f"Сопоставлено с kino.kz: {len(kino_map)} фильмов")

    reviews = defaultdict(list)  # film_key -> отзывы
    for text, mid in zip(kino.review_text, kino.movie_id):
        t = short(text)
        if len(t) >= 30:
            reviews[kino_map.get(mid, f"kino:{mid}")].append(t)
    tmdb_rev = pd.read_parquet(DATA / "cis_reviews.parquet")
    for tid, text in zip(tmdb_rev.tmdb_id, tmdb_rev.content):
        t = clean_review(text)
        if len(t) >= 30:
            reviews[f"tmdb:{tid}"].append(t)

    docs = {r.film_key: film_docs(r) for _, r in films.iterrows()}
    genres = {r.film_key: [g.strip().lower() for g in str(r.get("genres") or "").split(",") if g.strip().lower() in GENRE_KK]
              for _, r in films.iterrows()}

    # Отложенная проверка: у фильмов каталога с 3+ отзывами один отзыв прячем от обучения
    cands = [k for k in docs if len(reviews.get(k, [])) >= 3]
    rng.shuffle(cands)
    heldout = [(reviews[k].pop(rng.randrange(len(reviews[k]))), k) for k in cands[:args.eval_size]]

    parallel = load_parallel(args.parallel, rng)
    return films, docs, reviews, genres, parallel, heldout


def drop_names(text: str, rng: random.Random) -> str:
    """Убирает имена (слова с заглавной не в начале фразы): люди не помнят имён героев, описывают события."""
    words = text.split()
    out = [w for i, w in enumerate(words) if i == 0 or not w[:1].isupper() or rng.random() < 0.2]
    return " ".join(out) if len(out) >= 3 else text


class PairSampler:
    """Случайные обучающие пары; group — чтобы не считать «чужими» тексты одного фильма в батче."""

    def __init__(self, docs, reviews, genres, parallel, rng, queries=()):
        self.rng, self.docs, self.reviews, self.parallel, self.queries = rng, docs, reviews, parallel, list(queries)
        self.rr = [k for k, v in reviews.items() if len(v) >= 2]
        self.rr_w = np.sqrt([len(reviews[k]) for k in self.rr])
        self.rd = [k for k in docs if docs[k] and reviews.get(k)]
        self.dd = [k for k in docs if len(docs[k]) >= 2]
        self.gq = [k for k in docs if docs[k] and genres.get(k)]
        self.pq = [k for k in docs if any(lang in ("ru", "kk", "en") for lang, _ in docs[k])]
        self.genres = genres
        kinds = {"rr": 0.25, "rd": 0.17, "dd": 0.12, "par": 0.18, "gq": 0.12, "pq": 0.16}
        if self.queries:  # v3: меньше отзыв↔отзыв и дословных кусков, больше перефразированных запросов
            kinds = {"rr": 0.15, "rd": 0.13, "dd": 0.12, "par": 0.15, "gq": 0.10, "pq": 0.13, "para": 0.22}
        if not parallel:
            kinds.pop("par")
        self.kinds, self.p = list(kinds), np.array(list(kinds.values())) / sum(kinds.values())

    def pair(self):
        r = self.rng
        kind = self.kinds[np.searchsorted(np.cumsum(self.p), r.random())]
        if kind == "rr":
            k = self.rr[np.searchsorted(np.cumsum(self.rr_w), r.random() * self.rr_w.sum())]
            a, b = r.sample(self.reviews[k], 2)
            return a, b, k
        if kind == "rd":
            k = r.choice(self.rd)
            return r.choice(self.reviews[k]), r.choice(self.docs[k])[1], k
        if kind == "dd":
            k = r.choice(self.dd)
            (_, a), (_, b) = r.sample(self.docs[k], 2)
            return a, b, k
        if kind == "par":
            i = r.randrange(len(self.parallel))
            a, b = self.parallel[i]
            return (a, b, f"par:{i}") if r.random() < 0.5 else (b, a, f"par:{i}")
        if kind == "para":
            q, lang, k = r.choice(self.queries)
            q = drop_names(q, r) if r.random() < 0.5 else q
            if lang in ("ru", "kk") and r.random() < 0.3:
                q = r.choice(PLOT_TEMPLATES[lang]).format(s=q[:1].lower() + q[1:].rstrip(".!?… "))
            return q, r.choice([d for _, d in self.docs[k]]), k
        if kind == "pq":
            k = r.choice(self.pq)
            lang, text = r.choice([d for d in self.docs[k] if d[0] in ("ru", "kk", "en")])
            sents = [x for x in SENT_SPLIT.split(text) if len(x) > 25] or [text]
            frag = r.choice(sents)[:160].rstrip(".!?… ")
            if self.queries and r.random() < 0.5:
                frag = drop_names(frag, r)
            frag = frag[:1].lower() + frag[1:]
            style = r.choice([lang, "mix"] if lang in ("ru", "kk") else [lang])
            query = r.choice(PLOT_TEMPLATES[style]).format(s=frag)
            others = [d for _, d in self.docs[k] if d != text]
            return query, r.choice(others) if others else text, k
        k = r.choice(self.gq)
        g = r.choice(self.genres[k])
        style = r.choice(list(QUERY_TEMPLATES))
        q = r.choice(QUERY_TEMPLATES[style]).format(ru=g, kk=GENRE_KK[g], en=GENRE_EN[g])
        return q, r.choice(self.docs[k])[1], f"genre:{g}"

    def batch(self, n, translit=0.15):
        out = []
        for a, b, k in (self.pair() for _ in range(n)):
            # иногда пишем казахский русскими буквами — модель должна считать «унады» и «ұнады» одним словом
            if self.rng.random() < translit:
                if KK_LETTERS & set(a):
                    a = kk_to_ru(a)
                elif KK_LETTERS & set(b):
                    b = kk_to_ru(b)
            out.append((a, b, k))
        return out


# ---------- модель ----------

class Encoder(nn.Module):
    def __init__(self, vocab, dim=256, layers=4, heads=4, max_len=128):
        super().__init__()
        self.tok = nn.Embedding(vocab, dim, padding_idx=0)
        self.pos = nn.Embedding(max_len, dim)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, ids, mask):
        pos = torch.arange(ids.shape[1], device=ids.device)
        h = self.enc(self.tok(ids) + self.pos(pos), src_key_padding_mask=~mask)
        h = self.norm(h)
        m = mask.unsqueeze(-1).float()
        return F.normalize((h * m).sum(1) / m.sum(1).clamp(min=1), dim=-1)


class Embedder:
    def __init__(self, sp, model, device, max_len):
        self.sp, self.model, self.device, self.max_len = sp, model, device, max_len

    def tensors(self, texts):
        ids = [self.sp.encode(t.lower())[: self.max_len] or [1] for t in texts]
        width = max(map(len, ids))
        arr = torch.zeros(len(ids), width, dtype=torch.long)
        for i, x in enumerate(ids):
            arr[i, : len(x)] = torch.tensor(x)
        arr = arr.to(self.device)
        return arr, arr != 0

    @torch.no_grad()
    def __call__(self, texts, batch=256):
        self.model.eval()
        out = []
        order = np.argsort([len(t) for t in texts])
        for i in range(0, len(texts), batch):
            part = [texts[j] for j in order[i:i + batch]]
            out.append(self.model(*self.tensors(part)).float().cpu().numpy())
        emb = np.concatenate(out) if out else np.zeros((0, 1), np.float32)
        res = np.empty_like(emb)
        res[order] = emb
        return res


def train_tokenizer(docs, reviews, parallel, vocab, rng):
    import sentencepiece as spm
    lines = []
    for v in reviews.values():
        lines += v
    for d in docs.values():
        for lang, t in d:
            lines += [t] * (4 if lang == "kk" else 1)  # казахского мало — повторяем, чтобы токенизатор его не дробил
            if lang == "kk":
                lines.append(kk_to_ru(t))  # и в написании русскими буквами
    for a, b in parallel:
        lines += [a, a, b]
    rng.shuffle(lines)
    path = OUT / "tokenizer_corpus.txt"
    path.write_text("\n".join(t.lower().replace("\n", " ") for t in lines[:1_500_000]), encoding="utf-8")
    spm.SentencePieceTrainer.train(input=str(path), model_prefix=str(OUT / "spm"), vocab_size=vocab,
                                   model_type="unigram", character_coverage=0.9999, pad_id=0, unk_id=1,
                                   bos_id=-1, eos_id=-1, input_sentence_size=1_500_000, shuffle_input_sentence=True,
                                   num_threads=8, minloglevel=2)
    path.unlink()
    return spm.SentencePieceProcessor(model_file=str(OUT / "spm.model"))


# ---------- поиск и оценка ----------

class FilmIndex:
    """Векторы описаний и отзывов фильма; оценка фильма = 0.6·лучшее описание + 0.4·среднее двух лучших отзывов."""

    def __init__(self, embed, docs, reviews, max_docs=32, max_reviews=20):
        self.keys = list(docs)
        texts = []
        self.dpad = np.full((len(self.keys), max_docs), -1)
        self.rpad = np.full((len(self.keys), max_reviews), -1)
        for i, k in enumerate(self.keys):
            for j, (_, t) in enumerate(docs[k][:max_docs]):
                self.dpad[i, j] = len(texts); texts.append(t)
            for j, t in enumerate(reviews.get(k, [])[:max_reviews]):
                self.rpad[i, j] = len(texts); texts.append(t)
        self.texts = texts
        self.vectors = embed(texts) if embed else None

    @classmethod
    def from_arrays(cls, keys, dpad, rpad, vectors):
        index = cls.__new__(cls)
        index.keys, index.dpad, index.rpad, index.vectors = list(keys), dpad, rpad, vectors
        return index

    def scores(self, qv, chunk=128):
        out = []
        for s in range(0, qv.shape[0], chunk):
            sims = self.vectors @ qv[s:s + chunk].T
            sims = np.asarray(sims.toarray() if hasattr(sims, "toarray") else sims, np.float32)
            sims = np.vstack([sims, np.full((1, sims.shape[1]), -np.inf, np.float32)])  # индекс -1 = «пусто»
            desc = sims[self.dpad].max(1)                      # (фильмы, запросы)
            top = np.sort(sims[self.rpad], axis=1)[:, -2:, :]  # два лучших отзыва
            rev = np.where(np.isfinite(top[:, 0]), (top[:, 0] + top[:, 1]) / 2, top[:, 1])
            sc = np.where(np.isfinite(desc) & np.isfinite(rev), 0.6 * desc + 0.4 * rev,
                          np.where(np.isfinite(desc), desc, rev))
            out.append(np.where(np.isfinite(sc), sc, -1.0).T)
        return np.vstack(out)


class Monitor:
    """Validation during training, written to history.json every --eval-every steps.

    val_loss    — the same symmetric InfoNCE loss on held-out pairs (hidden review ↔ film description)
                  that never enter training;
    dev_recall9 — Recall@9 of the own encoder alone on the dev search queries (v3 data only).
    The test queries are never touched here.
    """

    def __init__(self, embed, docs, reviews, heldout, n_val=768):
        self.embed = embed
        self.pairs = [(rev, docs[k][0][1]) for rev, k in heldout if docs.get(k)][:n_val]
        self.dev = None
        if DATA_V3 and (DATA / "search_queries_v3.csv").exists():
            index = FilmIndex(None, docs, reviews)
            pos = {k: i for i, k in enumerate(index.keys)}
            q = pd.read_csv(DATA / "search_queries_v3.csv", dtype=str)
            q = q[q["split"] == "dev"]
            gold = [[pos[f"tmdb:{x}"] for x in g.split("|") if f"tmdb:{x}" in pos] for g in q["gold"]]
            keep = [i for i, g in enumerate(gold) if g]
            self.dev = (index, [strip_filler(q["query"].iloc[i]) for i in keep], [gold[i] for i in keep])

    @torch.no_grad()
    def __call__(self, batch):
        model = self.embed.model
        model.eval()
        losses = []
        for s in range(0, len(self.pairs) - batch + 1, batch):
            part = self.pairs[s:s + batch]
            a = model(*self.embed.tensors([p[0] for p in part])).float()
            b = model(*self.embed.tensors([p[1] for p in part])).float()
            logits = a @ b.T / 0.05
            target = torch.arange(len(part), device=logits.device)
            losses.append(((F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2).item())
        out = {"val_loss": round(float(np.mean(losses)), 4) if losses else None}
        if self.dev:
            index, queries, gold = self.dev
            own = FilmIndex.from_arrays(index.keys, index.dpad, index.rpad, self.embed(index.texts))
            sc = own.scores(self.embed(queries))
            ranks = [min((sc[i] > sc[i, j]).sum() for j in g) for i, g in enumerate(gold)]
            out["dev_recall9_own"] = round(float(np.mean([r < 9 for r in ranks])), 4)
        model.train()
        return out


def recall_at(scores, gold, ks=(1, 9)):
    ranks = [(scores[i] > scores[i, g]).sum() for i, g in enumerate(gold)]
    return {f"recall@{k}": round(float(np.mean([r < k for r in ranks])), 3) for k in ks} | \
           {"mrr": round(float(np.mean([1 / (r + 1) for r in ranks])), 3)}


def tfidf_embedder():
    """Базовая линия: символьный TF-IDF из модели тональности — им сейчас ищет app.py."""
    import joblib
    tfidf = joblib.load(ROOT / "models" / "sentiment.joblib").named_steps["tfidf"]
    vec = dict(tfidf.transformer_list)["char"]
    return lambda texts: vec.transform([t.lower().replace("ё", "е") for t in texts]).astype(np.float32).tocsr()


def zscore(sc):
    return (sc - sc.mean(1, keepdims=True)) / (sc.std(1, keepdims=True) + 1e-6)


def load_queries(films):
    """Запросы с известным ответом: сюжетные (data/search_test_queries.csv) и жанровые (GENRE_TESTS)."""
    keys = set(films["film_key"])
    q = pd.read_csv(DATA / "search_test_queries.csv", dtype=str)
    plot = []
    for text, lang, gold in zip(q["query"], q["lang"], q["gold"]):
        g = [f"tmdb:{x}" for x in gold.split("|") if f"tmdb:{x}" in keys]
        if g:
            plot.append((text, lang, g))
    genre_of = {r.film_key: {x.strip().lower() for x in str(r.genres or "").split(",")} for r in films.itertuples()}
    return plot, genre_of


def evaluate_all(embedders, docs, reviews, heldout, films):
    """Оценка каждого способа и гибрида (сумма z-оценок своей модели и TF-IDF)."""
    plot, genre_of = load_queries(films)
    tasks = {"heldout": [t for t, _ in heldout], "plot": [strip_filler(t) for t, _, _ in plot],
             "genre": [strip_filler(t) for t, _ in GENRE_TESTS]}
    scores, keys = {}, None
    for name, embed in embedders.items():
        index = FilmIndex(embed, docs, reviews)
        keys = index.keys
        scores[name] = {t: zscore(index.scores(embed(texts))) for t, texts in tasks.items()}
    if {"own", "tfidf"} <= set(scores):
        scores["hybrid"] = {t: (scores["own"][t] + scores["tfidf"][t]) / 2 for t in tasks}
    pos = {k: i for i, k in enumerate(keys)}
    out = {}
    for name, sc in scores.items():
        m = {"heldout_review": recall_at(sc["heldout"], [pos[k] for _, k in heldout])}
        ranks = [min((sc["plot"][i] > sc["plot"][i, pos[g]]).sum() for g in gold) for i, (_, _, gold) in enumerate(plot)]
        m["plot_queries"] = {"n": len(plot), "recall@1": round(float(np.mean([r < 1 for r in ranks])), 3),
                             "recall@9": round(float(np.mean([r < 9 for r in ranks])), 3),
                             "mrr": round(float(np.mean([1 / (r + 1) for r in ranks])), 3)}
        for lang in ("ru", "kk", "mix"):
            sel = [r for r, (_, l, _) in zip(ranks, plot) if l == lang]
            if sel:
                m["plot_queries"][f"recall@9_{lang}"] = round(float(np.mean([r < 9 for r in sel])), 3)
        prec = [np.mean([g in genre_of.get(keys[j], ()) for j in np.argsort(-sc["genre"][i])[:9]])
                for i, (_, g) in enumerate(GENRE_TESTS)]
        m["genre_precision@9"] = round(float(np.mean(prec)), 3)
        out[name] = m
        print(f"  {name:7s} спрятанный отзыв в топ-9: {m['heldout_review']['recall@9']:.3f} · "
              f"сюжетный запрос в топ-9: {m['plot_queries']['recall@9']:.3f} · "
              f"жанр в топ-9: {m['genre_precision@9']:.3f}", flush=True)
    return out


def evaluate_v3(embed, docs, reviews, heldout, films, out_dir=None):
    """Оценка v3: своя модель, BM25 по каталогу и гибрид; вес гибрида подбирается на dev, отчёт по dev и test."""
    from lexical import Lexical
    q = pd.read_csv(DATA / "search_queries_v3.csv", dtype=str)
    index = FilmIndex(None, docs, reviews)
    keys, texts = index.keys, index.texts
    pos = {k: i for i, k in enumerate(keys)}
    keep = [i for i, g in enumerate(q["gold"]) if any(f"tmdb:{x}" in pos for x in g.split("|"))]
    q = q.iloc[keep].reset_index(drop=True)
    gold = [[pos[f"tmdb:{x}"] for x in g.split("|") if f"tmdb:{x}" in pos] for g in q["gold"]]
    plot_q = [strip_filler(t) for t in q["query"]]
    genre_q = [strip_filler(t) for t, _ in GENRE_TESTS]
    held_q = [t for t, _ in heldout]
    genre_of = {r.film_key: {x.strip().lower() for x in str(r.genres or "").split(",")} for r in films.itertuples()}

    own_index = FilmIndex.from_arrays(keys, index.dpad, index.rpad, embed(texts))
    lex = Lexical()
    lex_index = FilmIndex.from_arrays(keys, index.dpad, index.rpad, lex.fit_transform(texts))
    sc = {}
    for name, idx, fn in (("own", own_index, embed), ("lex", lex_index, lex)):
        sc[name] = {t: zscore(idx.scores(fn(x))) if x else None
                    for t, x in (("plot", plot_q), ("genre", genre_q), ("heldout", held_q))}

    def ranks(s):
        return np.array([min((s[i] > s[i, j]).sum() for j in g) for i, g in enumerate(gold)])

    def plot_metrics(s):
        r = ranks(s)
        m = {}
        for sp in ("dev", "test"):
            sel = (q["split"] == sp).values
            m[sp] = {"n": int(sel.sum()), "recall@1": round(float(np.mean(r[sel] < 1)), 3),
                     "recall@9": round(float(np.mean(r[sel] < 9)), 3),
                     "mrr": round(float(np.mean(1 / (r[sel] + 1))), 3)}
            for lang in sorted(q["lang"].unique()):
                ls = sel & (q["lang"] == lang).values
                if ls.any():
                    m[sp][f"recall@9_{lang}"] = round(float(np.mean(r[ls] < 9)), 3)
        return m

    dev = (q["split"] == "dev").values
    best_w, best = 0.0, -1
    for w in np.round(np.arange(0, 1.01, 0.1), 1):
        r = ranks(w * sc["own"]["plot"] + (1 - w) * sc["lex"]["plot"])
        val = np.mean(r[dev] < 9) + 0.1 * np.mean(1 / (r[dev] + 1))
        if val > best + 1e-9:
            best_w, best = float(w), val
    print(f"  вес своей модели в гибриде (подобран на dev): {best_w}")
    sc["hybrid"] = {t: (best_w * sc["own"][t] + (1 - best_w) * sc["lex"][t]) if sc["own"][t] is not None else None
                    for t in sc["own"]}
    out = {"hybrid_weight_own": best_w}
    for name, s in sc.items():
        m = {"plot_queries": plot_metrics(s["plot"])}
        if s["heldout"] is not None:
            m["heldout_review"] = recall_at(s["heldout"], [pos[k] for _, k in heldout])
        prec = [np.mean([g in genre_of.get(keys[j], ()) for j in np.argsort(-s["genre"][i])[:9]])
                for i, (_, g) in enumerate(GENRE_TESTS)]
        m["genre_precision@9"] = round(float(np.mean(prec)), 3)
        out[name] = m
        pm = m["plot_queries"]
        print(f"  {name:7s} сюжетный запрос в топ-9: dev {pm['dev']['recall@9']:.3f} · test {pm['test']['recall@9']:.3f} "
              f"(kk {pm['test'].get('recall@9_kk', 0):.3f}, ru {pm['test'].get('recall@9_ru', 0):.3f}) · "
              f"жанр в топ-9: {m['genre_precision@9']:.3f}", flush=True)
    if out_dir:
        (Path(out_dir) / "hybrid.json").write_text(json.dumps({"weight_own": best_w}))
    return out


def main():
    global OUT, DATA_V3
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=192)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--vocab", type=int, default=16000)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--parallel", type=int, default=120_000, help="сколько пар KazParC брать на каждую пару языков")
    ap.add_argument("--eval-size", type=int, default=800)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-minutes", type=float, default=0, help="уложить обучение в столько минут")
    ap.add_argument("--out", default=str(OUT), help="папка модели")
    ap.add_argument("--eval-only", action="store_true", help="не обучать, только проверить модель из --out")
    ap.add_argument("--data-v3", action="store_true", help="данные и оценка версии 3 (см. src/prepare_v3.py)")
    ap.add_argument("--amp", action="store_true", help="смешанная точность fp16 (только CUDA/Colab) — быстрее")
    ap.add_argument("--resume", action="store_true", help="продолжить с промежуточного сохранения в --out (обрыв Colab)")
    ap.add_argument("--eval-every", type=int, default=1000, help="validation loss + dev Recall@9 every N steps (0 = off)")
    args = ap.parse_args()
    OUT = Path(args.out)
    if args.eval_only and (OUT / "config.json").exists():
        DATA_V3 = args.data_v3 or json.loads((OUT / "config.json").read_text()).get("data_v3", False)
    else:
        DATA_V3 = args.data_v3

    rng = random.Random(args.seed)
    np.random.seed(args.seed); torch.manual_seed(args.seed)
    OUT.mkdir(parents=True, exist_ok=True); REPORTS.mkdir(exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

    films, docs, reviews, genres, parallel, heldout = build_data(args, rng)
    print(f"Фильмов в каталоге: {len(docs)} · с отзывами: {sum(bool(reviews.get(k)) for k in docs)} · "
          f"групп отзывов всего: {len(reviews)} · отложено для проверки: {len(heldout)}")

    if args.eval_only:
        import sentencepiece as spm
        cfg = json.loads((OUT / "config.json").read_text())
        sp = spm.SentencePieceProcessor(model_file=str(OUT / "spm.model"))
        model = Encoder(cfg["vocab"], cfg["dim"], cfg["layers"], cfg["heads"], cfg["max_len"]).to(device)
        model.load_state_dict(torch.load(OUT / "model.pt", map_location=device))
        embed = Embedder(sp, model, device, cfg["max_len"])
        print(f"\nПроверка модели {OUT}")
        res = evaluate_v3(embed, docs, reviews, heldout, films, OUT)
        (REPORTS / f"search_eval_{OUT.name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
        return

    t0 = time.time()
    progress_path = OUT / "progress.json"
    start_step, resumed_total = 0, None
    if args.resume and progress_path.exists() and (OUT / "spm.model").exists():
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=str(OUT / "spm.model"))
        prog = json.loads(progress_path.read_text())
        start_step, resumed_total = prog["step"], prog["total"]
        print(f"Продолжаю с шага {start_step} из {resumed_total} (токенизатор и веса из {OUT})")
    else:
        if args.resume:
            print("Промежуточного сохранения нет — начинаю с начала")
        sp = train_tokenizer(docs, reviews, parallel, args.vocab, rng)
    print(f"Токенизатор: {sp.get_piece_size()} токенов, {time.time() - t0:.0f} с. Пример: "
          f"{sp.encode('қайғылы фильм көргім келеді', out_type=str)}")
    (OUT / "config.json").write_text(json.dumps({"vocab": sp.get_piece_size(), "dim": args.dim, "layers": args.layers,
                                                 "heads": max(4, args.dim // 64), "max_len": args.max_len,
                                                 "data_v3": DATA_V3}))

    model = Encoder(sp.get_piece_size(), args.dim, args.layers, max(4, args.dim // 64), args.max_len).to(device)
    if start_step:
        model.load_state_dict(torch.load(OUT / "model.pt", map_location=device))
    print(f"Модель: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M параметров, устройство {device}")
    embed = Embedder(sp, model, device, args.max_len)
    sampler = PairSampler(docs, reviews, genres, parallel, rng, load_train_queries(docs))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warm = min(500, args.steps // 10)
    total = {"n": resumed_total or args.steps}
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total["n"]))))
    for _ in range(start_step):  # расписание lr — с места обрыва
        sched.step()
    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    monitor = Monitor(embed, docs, reviews, heldout) if args.eval_every else None
    hist_path = OUT / "history.json"
    history = json.loads(hist_path.read_text()) if start_step and hist_path.exists() else []
    history = [h for h in history if h["step"] <= start_step]
    best_dev = max([h.get("dev_recall9_own", -1) for h in history], default=-1)
    window = []

    t0, running = time.time(), 0.0
    for step in range(start_step + 1, args.steps + 1):
        if step > total["n"]:
            break
        model.train()
        pairs = sampler.batch(args.batch)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            a = model(*embed.tensors([p[0] for p in pairs]))
            b = model(*embed.tensors([p[1] for p in pairs]))
        logits = a.float() @ b.float().T / 0.05
        gid = {}
        groups = torch.tensor([gid.setdefault(p[2], len(gid)) for p in pairs], device=device)
        same = (groups[:, None] == groups[None, :]) & ~torch.eye(len(pairs), dtype=torch.bool, device=device)
        logits = logits.masked_fill(same, -1e4)  # тексты того же фильма — не «чужие»
        target = torch.arange(len(pairs), device=device)
        loss = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        running = 0.98 * running + 0.02 * loss.item() if step > start_step + 1 else loss.item()
        window.append(loss.item())
        if step == start_step + 100 and args.max_minutes and not resumed_total:
            per = (time.time() - t0) / 100
            total["n"] = min(args.steps, max(200, int(args.max_minutes * 60 / per)))
            print(f"  {per:.2f} с на шаг → за {args.max_minutes:.0f} мин успеем {total['n']} шагов", flush=True)
        if step % 200 == 0 or step == total["n"]:
            el, done = time.time() - t0, step - start_step
            print(f"  шаг {step}/{total['n']} · loss {running:.3f} · {el / 60:.1f} мин, "
                  f"осталось ~{el / done * (total['n'] - step) / 60:.0f} мин", flush=True)
        if monitor and (step % args.eval_every == 0 or step == total["n"]):
            rec = {"step": step, "train_loss": round(float(np.mean(window)), 4), "lr": sched.get_last_lr()[0],
                   "minutes": round((time.time() - t0) / 60, 1)} | monitor(args.batch)
            window = []
            history.append(rec)
            hist_path.write_text(json.dumps(history, indent=1))
            print(f"  [val] шаг {step} · train {rec['train_loss']:.3f} · val {rec['val_loss']} · "
                  f"dev R@9 own {rec.get('dev_recall9_own')}", flush=True)
            if rec.get("dev_recall9_own", -1) > best_dev:  # лучший по dev — для справки, итоговая модель = последний шаг
                best_dev = rec["dev_recall9_own"]
                torch.save(model.state_dict(), OUT / "model_best_dev.pt")
        if step % 1000 == 0:
            torch.save(model.state_dict(), OUT / "model.pt")  # промежуточное сохранение
            progress_path.write_text(json.dumps({"step": step, "total": total["n"]}))

    torch.save(model.state_dict(), OUT / "model.pt")
    progress_path.write_text(json.dumps({"step": total["n"], "total": total["n"]}))
    if history:
        (REPORTS / f"search_history_{OUT.name}.json").write_text(json.dumps(
            {"config": vars(args), "device": str(device), "history": history}, indent=1, default=str))

    print("\nПроверка качества (own — своя модель, lex — BM25 по каталогу, hybrid — вместе)")
    metrics = {"heldout_reviews": len(heldout), "films": len(docs)}
    metrics |= evaluate_v3(embed, docs, reviews, heldout, films, OUT)

    # Индекс для приложения: векторы описаний и отзывов всех фильмов каталога
    index = FilmIndex(embed, docs, reviews)
    np.savez_compressed(OUT / "index.npz", vectors=index.vectors.astype(np.float16), dpad=index.dpad,
                        rpad=index.rpad, keys=np.array(index.keys))
    films.drop_duplicates("film_key").to_parquet(OUT / "films.parquet", index=False)

    print("\nКазахские и смешанные запросы (data/asr_test_phrases.txt) — топ-3:")
    title = films.drop_duplicates("film_key").set_index("film_key")
    phrases = [p for p in (DATA / "asr_test_phrases.txt").read_text(encoding="utf-8").splitlines() if p.strip()]
    phrases += ["Я хочу посмотреть фильм, где человек спрыгнул с моста в океан",
                "Хочу посмотреть фильм про космос и чёрные дыры",
                "Маған соғыс туралы қайғылы фильм керек"]
    sc = index.scores(embed([strip_filler(p) for p in phrases]))
    examples = {}
    for p, s in zip(phrases, sc):
        top = [index.keys[i] for i in np.argsort(-s)[:3]]
        names = [next((str(title.loc[k, c]) for c in ("title_ru", "title_kk", "title_en")
                       if k in title.index and isinstance(title.loc[k, c], str)), k) for k in top]
        examples[p] = names
        print(f"  {p} → {', '.join(names)}")
    metrics["examples"] = examples
    (REPORTS / f"search_metrics_{OUT.name}.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2),
                                                             encoding="utf-8")
    print(f"\nГотово: {OUT}, метрики — reports/search_metrics_{OUT.name}.json")


if __name__ == "__main__":
    main()
