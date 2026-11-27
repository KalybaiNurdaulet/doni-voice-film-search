"""Перевод описаний фильмов на казахский моделью Tilmash (ISSAI, дообученный NLLB-1.3B).

Правило: настоящий казахский текст (статья kk-Википедии, казахское описание TMDB) оставляем как есть,
переводим только фильмы, у которых его нет. Переводы помечаются: text_kk_source = mt_ru / mt_en.

Запуск из корня проекта:
  # проба: 20 фильмов, перевод и с русского, и с английского — чтобы сравнить качество глазами
  python src/translate_kk.py data/kz_films.parquet --sample 20
  # полный перевод (результат: data/kz_films_kk.parquet и .csv, исходный файл не меняется)
  python src/translate_kk.py data/kz_films.parquet
  python src/translate_kk.py data/cis_films.parquet

Переводы кэшируются в data/cache/translate/ — после обрыва скрипт продолжит с того же места.
"""
import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "cache" / "translate"
MODEL = "issai/tilmash"
CODES = {"ru": "rus_Cyrl", "en": "eng_Latn", "kk": "kaz_Cyrl"}

# Где искать готовый казахский текст и откуда переводить (порядок = приоритет)
KK_COLS = ["plot_kk", "overview_kk", "tmdb_overview_kk"]
SRC_COLS = {"en": ["overview_en", "tmdb_overview_en", "plot_en"],
            "ru": ["plot_ru", "overview_ru", "tmdb_overview_ru"]}

SENT_END = re.compile(r"(?<=[.!?…])\s+(?=[«\"(A-ZА-ЯЁӘІҢҒҮҰҚӨҺ0-9])")


def sentences(text: str, limit: int) -> list[str]:
    parts = [s.strip() for s in SENT_END.split(re.sub(r"\s+", " ", text).strip()) if s.strip()]
    return parts[:limit]


def first_text(row: pd.Series, cols: list[str]) -> str:
    for c in cols:
        v = row.get(c)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


class Translator:
    def __init__(self, batch_size: int):
        self.device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device != "cpu" else torch.float32
        print(f"Загружаю {MODEL} на {self.device}...")
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, torch_dtype=dtype).to(self.device).eval()
        self.batch_size = batch_size
        CACHE.mkdir(parents=True, exist_ok=True)
        self.cache_path = {lang: CACHE / f"tilmash_{lang}_kk.json" for lang in ("ru", "en")}
        self.cache = {lang: json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
                      for lang, p in self.cache_path.items()}

    def save(self):
        for lang, p in self.cache_path.items():
            p.write_text(json.dumps(self.cache[lang], ensure_ascii=False), encoding="utf-8")

    @torch.no_grad()
    def translate(self, sents: list[str], src: str) -> None:
        """Переводит предложения и кладёт результат в кэш."""
        todo = sorted({s for s in sents if s not in self.cache[src]}, key=len)
        if not todo:
            return
        self.tok.src_lang = CODES[src]
        kk_id = self.tok.convert_tokens_to_ids(CODES["kk"])
        t0 = time.time()
        for i in range(0, len(todo), self.batch_size):
            batch = todo[i:i + self.batch_size]
            enc = self.tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(self.device)
            out = self.model.generate(**enc, forced_bos_token_id=kk_id, num_beams=4, max_new_tokens=256)
            for s, t in zip(batch, self.tok.batch_decode(out, skip_special_tokens=True)):
                self.cache[src][s] = t.strip()
            done = i + len(batch)
            if done % (self.batch_size * 20) < self.batch_size or done == len(todo):
                el = time.time() - t0
                print(f"  {src}→kk: {done}/{len(todo)} предложений · {el / 60:.1f} мин, "
                      f"осталось ~{el / done * (len(todo) - done) / 60:.0f} мин", flush=True)
                self.save()
        self.save()

    def join(self, sents: list[str], src: str) -> str:
        return " ".join(self.cache[src][s] for s in sents)


def run_sample(df: pd.DataFrame, tr: Translator, n: int, max_sent: int, path: Path):
    both = df[[bool(first_text(r, SRC_COLS["ru"])) and bool(first_text(r, SRC_COLS["en"])) for _, r in df.iterrows()]]
    part = both.sample(min(n, len(both)), random_state=0)
    rows = []
    for _, r in part.iterrows():
        rows.append({"title": r.get("title_ru") or r.get("title_en"),
                     "ru": " ".join(sentences(first_text(r, SRC_COLS["ru"]), max_sent)),
                     "en": " ".join(sentences(first_text(r, SRC_COLS["en"]), max_sent))})
    for src in ("ru", "en"):
        sents = [sentences(x[src], max_sent) for x in rows]
        tr.translate([s for ss in sents for s in ss], src)
        for x, ss in zip(rows, sents):
            x[f"kk_from_{src}"] = tr.join(ss, src)
    out = pd.DataFrame(rows)[["title", "ru", "kk_from_ru", "en", "kk_from_en"]]
    out.to_csv(path, index=False)
    print(f"\nПроба сохранена: {path} — откройте и сравните колонки kk_from_ru и kk_from_en")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="data/kz_films.parquet или data/cis_films.parquet")
    ap.add_argument("--prefer", default="en,ru", help="порядок языков-источников (у Tilmash en→kk точнее ru→kk)")
    ap.add_argument("--max-sentences", type=int, default=6, help="сколько первых предложений переводить")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--sample", type=int, default=0, help="только проба на N фильмах")
    args = ap.parse_args()

    src_path = ROOT / args.input if not Path(args.input).is_absolute() else Path(args.input)
    df = pd.read_parquet(src_path)
    tr = Translator(args.batch_size)

    if args.sample:
        run_sample(df, tr, args.sample, args.max_sentences, ROOT / "data" / "translation_sample.csv")
        return

    order = args.prefer.split(",")
    plan = []  # (индекс строки, язык, предложения) или готовый казахский
    for idx, r in df.iterrows():
        kk = first_text(r, [c for c in KK_COLS if c in df])
        if kk:
            plan.append((idx, "original", kk))
            continue
        for lang in order:
            text = first_text(r, [c for c in SRC_COLS[lang] if c in df])
            if text:
                plan.append((idx, lang, sentences(text, args.max_sentences)))
                break
        else:
            plan.append((idx, "", ""))

    counts = pd.Series([p[1] for p in plan]).value_counts().to_dict()
    print(f"Фильмов: {len(df)} · уже на казахском: {counts.get('original', 0)} · "
          f"перевод с en: {counts.get('en', 0)} · с ru: {counts.get('ru', 0)} · без текста: {counts.get('', 0)}")

    for lang in order:
        tr.translate([s for _, l, ss in plan if l == lang for s in ss], lang)

    df["text_kk"], df["text_kk_source"] = "", ""
    for idx, kind, payload in plan:
        if kind == "original":
            df.at[idx, "text_kk"], df.at[idx, "text_kk_source"] = payload, "original"
        elif kind:
            df.at[idx, "text_kk"], df.at[idx, "text_kk_source"] = tr.join(payload, kind), f"mt_{kind}"

    out = src_path.with_name(src_path.stem + "_kk")
    df.to_parquet(out.with_suffix(".parquet"), index=False)
    df.to_csv(out.with_suffix(".csv"), index=False)
    print(f"\nГотово: {out.with_suffix('.parquet')}")
    print(df["text_kk_source"].replace("", "без текста").value_counts().to_string())


if __name__ == "__main__":
    main()
