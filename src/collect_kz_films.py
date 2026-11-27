"""Казахские фильмы из Wikidata + описания сюжета из Википедии (kk / ru / en).

Запуск из корня проекта: python src/collect_kz_films.py
Результат: data/kz_films.parquet и data/kz_films.csv (CSV удобно открыть в Excel).

Что собирается по каждому фильму:
- названия на kk / ru / en, год, IMDb ID, TMDB ID (по ним потом подтягиваем TMDB и отзывы);
- короткое описание из Wikidata («казахстанский фильм 2019 года»);
- сюжет из статьи Википедии: раздел «Сюжет / Сюжеті / Plot», а если его нет — вступление статьи;
- если задан TMDB_API_KEY — описание (overview) из TMDB на kk / ru / en.

Фильм попадает в список, если страна производства — Казахстан или студия — «Казахфильм»
(у советских фильмов студии в поле «страна» стоит СССР).
"""
import os
import re
import time
from pathlib import Path
from urllib.parse import unquote, urlparse

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "kz_films"
HEADERS = {"User-Agent": "nlp-film-search-student-project/0.1 (educational)"}
LANGS = ["kk", "ru", "en"]

SPARQL = """
SELECT ?film (MIN(?y) AS ?year)
       (SAMPLE(?imdb) AS ?imdb_id) (SAMPLE(?tmdb) AS ?tmdb_id)
       (SAMPLE(?t_kk) AS ?title_kk) (SAMPLE(?t_ru) AS ?title_ru) (SAMPLE(?t_en) AS ?title_en)
       (SAMPLE(?d_kk) AS ?wd_desc_kk) (SAMPLE(?d_ru) AS ?wd_desc_ru) (SAMPLE(?d_en) AS ?wd_desc_en)
       (SAMPLE(?w_kk) AS ?wiki_kk) (SAMPLE(?w_ru) AS ?wiki_ru) (SAMPLE(?w_en) AS ?wiki_en)
WHERE {
  ?film wdt:P31/wdt:P279* wd:Q11424 .
  { ?film wdt:P495 wd:Q232 } UNION { ?film wdt:P272 wd:Q2381773 }
  OPTIONAL { ?film wdt:P577 ?date . BIND(YEAR(?date) AS ?y) }
  OPTIONAL { ?film wdt:P345 ?imdb }
  OPTIONAL { ?film wdt:P4947 ?tmdb }
  OPTIONAL { ?film rdfs:label ?t_kk FILTER(LANG(?t_kk) = "kk") }
  OPTIONAL { ?film rdfs:label ?t_ru FILTER(LANG(?t_ru) = "ru") }
  OPTIONAL { ?film rdfs:label ?t_en FILTER(LANG(?t_en) = "en") }
  OPTIONAL { ?film schema:description ?d_kk FILTER(LANG(?d_kk) = "kk") }
  OPTIONAL { ?film schema:description ?d_ru FILTER(LANG(?d_ru) = "ru") }
  OPTIONAL { ?film schema:description ?d_en FILTER(LANG(?d_en) = "en") }
  OPTIONAL { ?w_kk schema:about ?film ; schema:isPartOf <https://kk.wikipedia.org/> }
  OPTIONAL { ?w_ru schema:about ?film ; schema:isPartOf <https://ru.wikipedia.org/> }
  OPTIONAL { ?w_en schema:about ?film ; schema:isPartOf <https://en.wikipedia.org/> }
}
GROUP BY ?film
"""

# Как называется раздел с сюжетом в разных Википедиях
PLOT_HEADINGS = {
    "kk": ["сюжеті", "сюжет", "қысқаша мазмұны", "мазмұны", "желісі", "оқиға желісі"],
    "ru": ["сюжет", "синопсис", "содержание", "краткое содержание"],
    "en": ["plot", "synopsis", "plot summary", "premise", "summary"],
}


def get(url: str, **params) -> requests.Response:
    for attempt in range(12):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=90)
        except requests.RequestException:  # обрыв сети — ждём и пробуем снова
            time.sleep(min(60, 5 * (attempt + 1)))
            continue
        if r.status_code in (429, 500, 502, 503, 504):  # перегрузка или просят подождать (Википедия: 429)
            time.sleep(max(int(r.headers.get("Retry-After", 0) or 0), min(60, 3 * 2 ** min(attempt, 4))))
            continue
        r.raise_for_status()
        return r
    r.raise_for_status()
    return r


def load_films() -> pd.DataFrame:
    r = get("https://query.wikidata.org/sparql", query=SPARQL, format="json")
    rows = [{k: v["value"] for k, v in b.items()} for b in r.json()["results"]["bindings"]]
    df = pd.DataFrame(rows)
    df["wikidata_id"] = df.pop("film").str.rsplit("/", n=1).str[-1]
    df["year"] = pd.to_numeric(df.get("year"), errors="coerce").astype("Int64")
    return df


def split_sections(text: str) -> tuple[str, dict[str, str]]:
    """Вступление статьи и разделы верхнего уровня {заголовок: текст}."""
    parts = re.split(r"^==\s*([^=].*?)\s*==\s*$", text, flags=re.M)
    intro, sections = parts[0].strip(), {}
    for heading, body in zip(parts[1::2], parts[2::2]):
        sections[heading.strip().lower()] = body.strip()
    return intro, sections


def clean(text: str) -> str:
    text = re.sub(r"^=+.*?=+\s*$", " ", text, flags=re.M)  # подзаголовки внутри раздела
    return re.sub(r"\s+", " ", text).strip()


def wiki_plot(url: str, lang: str) -> tuple[str, str]:
    """(текст сюжета, откуда взят: 'plot' или 'intro')."""
    title = unquote(urlparse(url).path.split("/wiki/", 1)[1])
    r = get(f"https://{lang}.wikipedia.org/w/api.php", action="query", prop="extracts", titles=title,
            explaintext=1, exsectionformat="wiki", redirects=1, format="json", formatversion=2)
    pages = r.json()["query"]["pages"]
    text = pages[0].get("extract", "") if pages else ""
    intro, sections = split_sections(text)
    for heading in PLOT_HEADINGS[lang]:
        if sections.get(heading):
            return clean(sections[heading]), "plot"
    return clean(intro), "intro"


def tmdb_overviews(tmdb_id: str, key: str) -> dict[str, str]:
    r = get(f"https://api.themoviedb.org/3/movie/{tmdb_id}/translations", api_key=key)
    out = {}
    for t in r.json().get("translations", []):
        lang, overview = t["iso_639_1"], t["data"].get("overview", "").strip()
        if lang in LANGS and overview and f"tmdb_overview_{lang}" not in out:
            out[f"tmdb_overview_{lang}"] = overview
    return out


def main():
    print("Wikidata: запрашиваю список фильмов...")
    df = load_films()
    print(f"  фильмов: {len(df)}")

    for lang in LANGS:
        col = f"wiki_{lang}"
        if col not in df:
            continue
        texts, sources = [], []
        links = df[col].fillna("")
        print(f"Википедия ({lang}): статей {int((links != '').sum())}")
        for i, url in enumerate(links, 1):
            plot, src = wiki_plot(url, lang) if url else ("", "")
            texts.append(plot)
            sources.append(src)
            if url:
                time.sleep(0.5)  # не больше 2 запросов в секунду
            if i % 50 == 0:
                print(f"  {i}/{len(df)}", flush=True)
        df[f"plot_{lang}"], df[f"plot_{lang}_source"] = texts, sources

    key = os.environ.get("TMDB_API_KEY")
    if key and "tmdb_id" in df:
        print("TMDB: описания...")
        extra = []
        for tmdb_id in df["tmdb_id"].fillna(""):
            extra.append(tmdb_overviews(tmdb_id, key) if tmdb_id else {})
            time.sleep(0.05)
        df = pd.concat([df, pd.DataFrame(extra, index=df.index)], axis=1)
    else:
        print("TMDB_API_KEY не задан — описания из TMDB пропускаю")

    df = df.sort_values("year", ascending=False, na_position="last")
    OUT.parent.mkdir(exist_ok=True)
    df.to_parquet(OUT.with_suffix(".parquet"), index=False)
    df.to_csv(OUT.with_suffix(".csv"), index=False)

    print(f"\nГотово: {OUT.with_suffix('.parquet')} ({len(df)} фильмов)")
    for col in [c for c in df.columns if c.startswith(("plot_", "tmdb_overview_")) and not c.endswith("_source")]:
        filled = df[col].fillna("").str.len() > 0
        extra = ""
        if f"{col}_source" in df:
            extra = f", из них раздел «Сюжет»: {(df[f'{col}_source'] == 'plot').sum()}"
        print(f"  {col}: {filled.sum()} описаний{extra}")


if __name__ == "__main__":
    main()
