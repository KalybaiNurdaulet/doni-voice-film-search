"""Подготовка данных для модели поиска v3 (запускать перед train_search.py --data-v3).

Что делает:
  1. Казахский текст описаний: раньше переводились только первые 6 предложений — допереводим хвосты;
     мусорные «оригинальные» казахские описания (одно название вроде «Шешес») и пустые — переводим заново.
  2. Краткий пересказ длинных сюжетов Википедии (экстрактивно: первое предложение + самые «центральные»,
     до ~450 символов, в исходном порядке) и его перевод на казахский.
  3. Перефразированные запросы для обучения: предложение из середины/конца сюжета → kk (Tilmash) → обратно ru.
     Получаются казахские запросы к русскому сюжету и русские запросы другими словами — то, чего не хватало
     модели (раньше обучающие запросы были дословными кусками описаний).

Результат: data/v3_extras.parquet (film_key, text_kk_full, summary_ru, summary_kk) и data/v3_queries.jsonl.
Переводы кэшируются в data/cache/translate/ — после обрыва скрипт продолжит с того же места.

Запуск: python src/prepare_v3.py            (проба: --limit 20)
"""
import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_search as ts  # noqa: E402

ROOT = ts.ROOT
CACHE = ROOT / "data" / "cache" / "translate"
CODES = {"ru": "rus_Cyrl", "en": "eng_Latn", "kk": "kaz_Cyrl"}
SENT_END = re.compile(r"(?<=[.!?…])\s+(?=[«\"(A-ZА-ЯЁӘІҢҒҮҰҚӨҺ0-9])")
SUMMARY_CHARS = 450


def sentences(text) -> list[str]:
    text = ts.clean_text(text) if isinstance(text, str) else ""
    return [s.strip() for s in SENT_END.split(text) if s.strip()]


class Tilmash:
    def __init__(self, batch_size=24, beams=2):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device != "cpu" else torch.float32
        print(f"Загружаю issai/tilmash на {self.device}...", flush=True)
        self.tok = AutoTokenizer.from_pretrained("issai/tilmash")
        self.model = AutoModelForSeq2SeqLM.from_pretrained("issai/tilmash", torch_dtype=dtype).to(self.device).eval()
        self.batch_size, self.beams = batch_size, beams
        CACHE.mkdir(parents=True, exist_ok=True)
        self.cache = {}

    def _path(self, src, tgt):
        return CACHE / f"tilmash_{src}_{tgt}.json"

    def _load(self, src, tgt):
        if (src, tgt) not in self.cache:
            p = self._path(src, tgt)
            self.cache[(src, tgt)] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        return self.cache[(src, tgt)]

    def _save(self, src, tgt):
        self._path(src, tgt).write_text(json.dumps(self.cache[(src, tgt)], ensure_ascii=False), encoding="utf-8")

    @torch.no_grad()
    def translate(self, sents, src, tgt) -> dict:
        cache = self._load(src, tgt)
        todo = sorted({s for s in sents if s and s not in cache}, key=len)
        if todo:
            print(f"  {src}→{tgt}: переводить {len(todo)} предложений", flush=True)
        self.tok.src_lang = CODES[src]
        tgt_id = self.tok.convert_tokens_to_ids(CODES[tgt])
        t0 = time.time()
        for i in range(0, len(todo), self.batch_size):
            batch = todo[i:i + self.batch_size]
            enc = self.tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=200).to(self.device)
            out = self.model.generate(**enc, forced_bos_token_id=tgt_id, num_beams=self.beams, max_new_tokens=200)
            for s, t in zip(batch, self.tok.batch_decode(out, skip_special_tokens=True)):
                cache[s] = t.strip()
            done = i + len(batch)
            if done % (self.batch_size * 20) < self.batch_size or done == len(todo):
                el = time.time() - t0
                print(f"  {src}→{tgt}: {done}/{len(todo)} · {el / 60:.1f} мин, осталось ~"
                      f"{el / done * (len(todo) - done) / 60:.0f} мин", flush=True)
                self._save(src, tgt)
        self._save(src, tgt)
        return cache


def summarize(text: str) -> str:
    """Первое предложение + самые «центральные» (похожие на весь текст), до SUMMARY_CHARS, в исходном порядке."""
    sents = [s for s in sentences(text) if len(s) >= 25]
    if len(" ".join(sents)) <= SUMMARY_CHARS or len(sents) < 3:
        return " ".join(sents)[:SUMMARY_CHARS + 150]
    m = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit_transform(sents)
    centre = np.asarray(m.mean(0))
    score = (m @ centre.T).ravel()
    score[0] = np.inf  # завязка сюжета нужна всегда
    chosen, total = [], 0
    for i in np.argsort(-score):
        if total + len(sents[i]) > SUMMARY_CHARS and chosen:
            continue
        chosen.append(i); total += len(sents[i]) + 1
    return " ".join(sents[i] for i in sorted(chosen))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="только N фильмов (проба)")
    ap.add_argument("--queries-per-film", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    films = ts.load_catalogue().drop_duplicates("film_key")
    if args.limit:
        films = films.sample(args.limit, random_state=args.seed)
    tr = Tilmash(args.batch_size)

    # 1. казахский текст описаний: полный перевод вместо первых 6 предложений
    jobs = {}  # film_key -> (язык, предложения)
    for r in films.itertuples():
        src = getattr(r, "text_kk_source", "") or ""
        kk = getattr(r, "text_kk", "") or ""
        en, ru = getattr(r, "overview_en", None), getattr(r, "overview_ru", None)
        bad_original = src == "original" and (len(kk) < 60 or len(sentences(kk)) < 2) and isinstance(en, str)
        if src == "mt_en" and isinstance(en, str) and len(sentences(en)) > 6 or bad_original or (not kk and isinstance(en, str)):
            jobs[r.film_key] = ("en", sentences(en))
        elif not kk and isinstance(ru, str):
            jobs[r.film_key] = ("ru", sentences(ru))
    print(f"1/3 казахский текст: перевести заново {len(jobs)} описаний", flush=True)
    for lang in ("en", "ru"):
        tr.translate([s for l, ss in jobs.values() if l == lang for s in ss], lang, "kk")
    text_kk_full = {k: " ".join(tr._load(l, "kk")[s] for s in ss) for k, (l, ss) in jobs.items()}

    # 2. краткий пересказ длинных сюжетов
    long_plots = {r.film_key: r.plot_ru for r in films.itertuples()
                  if isinstance(r.plot_ru, str) and len(r.plot_ru) > 800}
    summary_ru = {k: summarize(v) for k, v in long_plots.items()}
    print(f"2/3 пересказ: {len(summary_ru)} длинных сюжетов → ~{SUMMARY_CHARS} символов, перевод на казахский", flush=True)
    sum_sents = {k: sentences(v) for k, v in summary_ru.items()}
    ru_kk = tr.translate([s for ss in sum_sents.values() for s in ss], "ru", "kk")
    summary_kk = {k: " ".join(ru_kk[s] for s in ss) for k, ss in sum_sents.items()}

    # 3. перефразированные запросы: предложения сюжета вне пересказа → kk → обратно ru
    picks = []  # (film_key, предложение-источник ru)
    for r in films.itertuples():
        if not isinstance(r.plot_ru, str):
            continue
        used = set(sum_sents.get(r.film_key, []))
        cand = [s for s in sentences(r.plot_ru) if 40 <= len(s) <= 220 and s not in used]
        for s in rng.sample(cand, min(args.queries_per_film, len(cand))):
            picks.append((r.film_key, s))
    # фильмы без сюжета: одно предложение казахского описания → обратно на русский (пересказ описания)
    kk_picks = []
    for r in films.itertuples():
        if isinstance(r.plot_ru, str):
            continue
        kk = text_kk_full.get(r.film_key) or getattr(r, "text_kk", "") or ""
        cand = [s for s in sentences(kk) if 40 <= len(s) <= 220]
        if cand:
            kk_picks.append((r.film_key, rng.choice(cand)))
    print(f"3/3 запросы: {len(picks)} предложений сюжетов (ru→kk→ru) + {len(kk_picks)} из описаний (kk→ru)", flush=True)
    ru_kk = tr.translate([s for _, s in picks], "ru", "kk")
    kk_ru = tr.translate([ru_kk[s] for _, s in picks] + [s for _, s in kk_picks], "kk", "ru")

    queries = []
    for k, s in picks:
        kk = ru_kk[s]
        queries.append({"film_key": k, "lang": "kk", "query": kk, "source": s})
        back = kk_ru.get(kk, "")
        if back and back.lower() != s.lower():
            queries.append({"film_key": k, "lang": "ru", "query": back, "source": s})
    for k, s in kk_picks:
        queries.append({"film_key": k, "lang": "ru", "query": kk_ru[s], "source": s})

    keys = sorted(set(text_kk_full) | set(summary_ru))
    extras = pd.DataFrame({"film_key": keys,
                           "text_kk_full": [text_kk_full.get(k) for k in keys],
                           "summary_ru": [summary_ru.get(k) for k in keys],
                           "summary_kk": [summary_kk.get(k) for k in keys]})
    suffix = "_sample" if args.limit else ""
    extras.to_parquet(ROOT / "data" / f"v3_extras{suffix}.parquet", index=False)
    with open(ROOT / "data" / f"v3_queries{suffix}.jsonl", "w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"Готово: {len(extras)} фильмов с новым текстом, {len(queries)} запросов → data/v3_*{suffix}", flush=True)
    for q in queries[:6]:
        print(f"  [{q['lang']}] {q['query']}\n       ← {q['source']}")


if __name__ == "__main__":
    main()
