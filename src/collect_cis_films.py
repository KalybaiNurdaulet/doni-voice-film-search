"""Фильмы, выходившие в кинопрокат в Казахстане и странах СНГ (TMDB) + описания из Википедии.

Запуск из корня проекта: python src/collect_cis_films.py
Токен TMDB берётся из файла .env (строка TMDB_TOKEN=...). Файл .env никому не отправляйте.

Этапы (каждый кэшируется в data/cache/ — после обрыва скрипт продолжит с того же места):
1. TMDB discover: фильмы с кинотеатральным релизом в регионах СНГ, по годам.
   Казахстан заполнен в TMDB скупо (~100 фильмов в год), поэтому берём объединение стран.
2. TMDB по каждому фильму: описание (ru / en / kk), жанры, ключевые слова, IMDb ID, до 10 отзывов.
3. Wikidata: по TMDB ID находим статьи в Википедии.
4. Википедия: сюжет (раздел «Сюжет / Сюжеті / Plot» или вступление).

Результат: data/cis_films.parquet (+ .csv) и data/cis_reviews.parquet. Данные о казахских фильмах
(data/kz_films.*) не трогаются.
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from collect_kz_films import get, wiki_plot

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "cache"
TMDB = "https://api.themoviedb.org/3"
REGIONS = ["KZ", "RU", "BY", "UZ", "KG", "AM", "AZ", "TJ"]
MAX_REVIEWS = 10


def tmdb_token() -> str:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("TMDB_TOKEN="):
                return line.split("=", 1)[1].strip()
    token = os.environ.get("TMDB_TOKEN")
    if not token:
        raise SystemExit("Нет TMDB_TOKEN: добавьте строку TMDB_TOKEN=... в файл .env")
    return token


def tmdb(path: str, token: str, **params) -> dict:
    import requests
    for attempt in range(5):
        r = requests.get(TMDB + path, params=params, timeout=30,
                         headers={"Authorization": f"Bearer {token}", "accept": "application/json"})
        if r.status_code == 429:
            time.sleep(int(r.headers.get("Retry-After", 2 * (attempt + 1))))
            continue
        if r.status_code == 404:
            return {}
        r.raise_for_status()
        return r.json()
    r.raise_for_status()
    return {}


def cached(path: Path, fetch):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    data = fetch()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


# ---------- 1. список фильмов ----------

def discover(token: str, regions, years) -> pd.DataFrame:
    rows = []
    for region in regions:
        for year in years:
            def fetch(region=region, year=year):
                found, page, pages = [], 1, 1
                while page <= min(pages, 500):
                    d = tmdb("/discover/movie", token, region=region, with_release_type="2|3",
                             **{"release_date.gte": f"{year}-01-01", "release_date.lte": f"{year}-12-31"},
                             sort_by="popularity.desc", include_adult="false", page=page)
                    pages = d.get("total_pages", 0)
                    found += [m["id"] for m in d.get("results", [])]
                    page += 1
                return found
            ids = cached(CACHE / "discover" / f"{region}_{year}.json", fetch)
            rows += [{"tmdb_id": i, "region": region, "region_year": year} for i in ids]
        print(f"  {region}: всего {sum(r['region'] == region for r in rows)}", flush=True)
    df = pd.DataFrame(rows)
    return (df.groupby("tmdb_id")
              .agg(regions=("region", lambda s: ",".join(sorted(set(s)))),
                   first_cis_release=("region_year", "min"))
              .reset_index())


# ---------- 2. детали фильма ----------

def details(tmdb_id: int, token: str) -> dict:
    def fetch():
        d = tmdb(f"/movie/{tmdb_id}", token, language="ru-RU",
                 append_to_response="keywords,translations,external_ids")
        if d:
            d["reviews_en"] = tmdb(f"/movie/{tmdb_id}/reviews", token, language="en-US").get("results", [])
        return d
    return cached(CACHE / "tmdb" / f"{tmdb_id}.json", fetch)


def film_row(d: dict) -> dict:
    tr = {t["iso_639_1"]: t["data"] for t in d.get("translations", {}).get("translations", [])}
    return {
        "tmdb_id": d["id"],
        "imdb_id": d.get("external_ids", {}).get("imdb_id") or d.get("imdb_id"),
        "title_ru": d.get("title"),
        "title_en": tr.get("en", {}).get("title") or None,
        "title_kk": tr.get("kk", {}).get("title") or None,
        "original_title": d.get("original_title"),
        "original_language": d.get("original_language"),
        "year": int(d["release_date"][:4]) if d.get("release_date") else None,
        "genres": ", ".join(g["name"] for g in d.get("genres", [])),
        "keywords": ", ".join(k["name"] for k in d.get("keywords", {}).get("keywords", [])),
        "countries": ", ".join(c["iso_3166_1"] for c in d.get("production_countries", [])),
        "runtime_min": d.get("runtime"),
        "popularity": d.get("popularity"),
        "vote_count": d.get("vote_count"),
        "vote_average": d.get("vote_average"),
        "overview_ru": d.get("overview") or None,
        "overview_en": tr.get("en", {}).get("overview") or None,
        "overview_kk": tr.get("kk", {}).get("overview") or None,
        "n_reviews": len(d.get("reviews_en", [])),
    }


# ---------- 3. Wikidata: TMDB ID → статьи Википедии ----------

def wikidata_links(tmdb_ids) -> pd.DataFrame:
    rows, ids = [], [str(i) for i in tmdb_ids]
    for start in range(0, len(ids), 100):
        batch = ids[start:start + 100]
        def fetch(batch=batch):
            values = " ".join(f'"{i}"' for i in batch)
            q = f"""SELECT ?tmdb ?film (SAMPLE(?k) AS ?wiki_kk) (SAMPLE(?r) AS ?wiki_ru) (SAMPLE(?e) AS ?wiki_en) WHERE {{
              VALUES ?tmdb {{ {values} }}
              ?film wdt:P4947 ?tmdb .
              OPTIONAL {{ ?k schema:about ?film ; schema:isPartOf <https://kk.wikipedia.org/> }}
              OPTIONAL {{ ?r schema:about ?film ; schema:isPartOf <https://ru.wikipedia.org/> }}
              OPTIONAL {{ ?e schema:about ?film ; schema:isPartOf <https://en.wikipedia.org/> }}
            }} GROUP BY ?tmdb ?film"""
            r = get("https://query.wikidata.org/sparql", query=q, format="json")
            return [{k: v["value"] for k, v in b.items()} for b in r.json()["results"]["bindings"]]
        rows += cached(CACHE / "wikidata" / f"batch_{start:06d}_{len(batch)}.json", fetch)
        time.sleep(1)
    df = pd.DataFrame(rows, columns=["tmdb", "film", "wiki_kk", "wiki_ru", "wiki_en"])
    df["tmdb_id"] = pd.to_numeric(df.pop("tmdb"), errors="coerce").astype("Int64")
    df["wikidata_id"] = df.pop("film").str.rsplit("/", n=1).str[-1]
    return df.drop_duplicates("tmdb_id")


def polite_plot(url: str, lang: str) -> list:
    time.sleep(1.0)  # Википедия ограничивает частые запросы (ответ 429) — лучше реже, но без отказов
    return list(wiki_plot(url, lang))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-year", type=int, default=2000)
    ap.add_argument("--to-year", type=int, default=2026)
    ap.add_argument("--regions", default=",".join(REGIONS))
    ap.add_argument("--wiki-langs", default="kk,ru", help="из каких Википедий брать сюжет (en — дольше)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    token = tmdb_token()

    print("1/4 TMDB: фильмы в прокате СНГ по годам...")
    films = discover(token, args.regions.split(","), range(args.from_year, args.to_year + 1))
    print(f"  уникальных фильмов: {len(films)}")

    print("2/4 TMDB: описания, жанры, ключевые слова, отзывы...")
    with ThreadPoolExecutor(args.workers) as pool:
        raw = []
        for i, d in enumerate(pool.map(lambda t: details(t, token), films["tmdb_id"]), 1):
            raw.append(d)
            if i % 500 == 0:
                print(f"  {i}/{len(films)}", flush=True)
    raw = [d for d in raw if d]
    films = films.merge(pd.DataFrame([film_row(d) for d in raw]), on="tmdb_id")
    reviews = pd.DataFrame([
        {"tmdb_id": d["id"], "author": r.get("author"), "rating": (r.get("author_details") or {}).get("rating"),
         "content": r.get("content"), "lang": "en"}
        for d in raw for r in d.get("reviews_en", [])[:MAX_REVIEWS]
    ])

    print("3/4 Wikidata: ищу статьи Википедии по TMDB ID...")
    films = films.merge(wikidata_links(films["tmdb_id"]), on="tmdb_id", how="left")

    for lang in args.wiki_langs.split(","):
        col = f"wiki_{lang}"
        links = films[col].fillna("")
        print(f"4/4 Википедия ({lang}): статей {int((links != '').sum())}")
        texts, sources = [], []
        for i, (qid, url) in enumerate(zip(films["wikidata_id"].fillna(""), links), 1):
            if url:
                res = cached(CACHE / "wiki" / lang / f"{qid}.json", lambda url=url: polite_plot(url, lang))
            else:
                res = ["", ""]
            texts.append(res[0])
            sources.append(res[1])
            if i % 500 == 0:
                print(f"  {i}/{len(films)}", flush=True)
        films[f"plot_{lang}"], films[f"plot_{lang}_source"] = texts, sources

    films = films.sort_values("popularity", ascending=False)
    films.to_parquet(ROOT / "data" / "cis_films.parquet", index=False)
    films.to_csv(ROOT / "data" / "cis_films.csv", index=False)
    reviews.to_parquet(ROOT / "data" / "cis_reviews.parquet", index=False)

    print(f"\nГотово: data/cis_films.parquet — {len(films)} фильмов, data/cis_reviews.parquet — {len(reviews)} отзывов")
    print(f"  с релизом в Казахстане: {films['regions'].str.contains('KZ').sum()}")
    for col in ["overview_ru", "overview_en", "overview_kk", "keywords"] + \
               [f"plot_{l}" for l in args.wiki_langs.split(",")]:
        print(f"  {col}: {(films[col].fillna('').str.len() > 0).sum()}")


if __name__ == "__main__":
    main()
