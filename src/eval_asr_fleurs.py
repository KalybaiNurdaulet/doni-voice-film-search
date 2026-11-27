"""ASR evaluation on a public held-out set: FLEURS test (Kazakh kk_kz and Russian ru_ru).

The ASR model (model_50000.nemo) was trained by fellow students of our course and is used as is; this script only measures it.
Baseline: Whisper-small KRASR (kk/ru fine-tune), int8, faster-whisper — the model the app used before.

Data: download the two test parquet files once (≈1.4 GB, not in git):
  https://huggingface.co/api/datasets/google/fleurs/parquet/kk_kz/test/0.parquet → data/external/fleurs/kk_kz_test.parquet
  https://huggingface.co/api/datasets/google/fleurs/parquet/ru_ru/test/0.parquet → data/external/fleurs/ru_ru_test.parquet

Run from the project root:
  python src/eval_asr_fleurs.py nemo      [--limit N]   # env "nemo"
  python src/eval_asr_fleurs.py whisper   [--limit N]   # env "p312" (faster-whisper)
  python src/eval_asr_fleurs.py report                  # → reports/asr_fleurs.json
Metric: corpus WER = (substitutions + deletions + insertions) / reference words, after lower-casing,
ё→е and removing punctuation; CER is the same on characters. 95 % CI by bootstrap over utterances.
"""
import argparse
import io
import json
import re
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "external" / "fleurs"
CACHE = ROOT / "data" / "cache" / "asr_fleurs"
LANGS = {"kk_kz": "kk", "ru_ru": "ru"}


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(t).lower().replace("ё", "е"))).strip()


def edits(ref: list, hyp: list) -> int:
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def load(lang: str, limit: int) -> pd.DataFrame:
    df = pd.read_parquet(DATA / f"{lang}_test.parquet", columns=["id", "num_samples", "audio", "transcription"])
    df = df.drop_duplicates("id")  # FLEURS repeats a sentence for several speakers; keep one recording per id
    return df.head(limit) if limit else df


def run(engine: str, limit: int):
    CACHE.mkdir(parents=True, exist_ok=True)
    if engine == "nemo":
        import logging
        import torch
        from nemo.collections.asr.models import ASRModel
        from nemo.utils import logging as nemo_logging
        nemo_logging.setLevel(logging.ERROR)
        model = ASRModel.restore_from(str(ROOT / "model_50000.nemo"), map_location="cpu").eval()

        def transcribe(wav: bytes, lang: str) -> str:
            with tempfile.NamedTemporaryFile(suffix=".wav") as f:
                f.write(wav); f.flush()
                with torch.no_grad():
                    hyp = model.transcribe([f.name], batch_size=1, verbose=False)
            hyp = hyp[0] if isinstance(hyp, (list, tuple)) else hyp
            hyp = hyp[0] if isinstance(hyp, (list, tuple)) else hyp
            return str(getattr(hyp, "text", hyp))
    else:
        from faster_whisper import WhisperModel
        model = WhisperModel(str(ROOT / "models" / "whisper-kk-ru-small"), device="cpu", compute_type="int8")

        def transcribe(wav: bytes, lang: str) -> str:
            segments, _ = model.transcribe(io.BytesIO(wav), language=lang, vad_filter=True)
            return " ".join(s.text for s in segments)

    for lang, code in LANGS.items():
        df = load(lang, limit)
        out_path = CACHE / f"{engine}_{lang}.jsonl"
        done = {json.loads(l)["id"] for l in out_path.read_text().splitlines()} if out_path.exists() else set()
        with out_path.open("a") as fh:
            for k, r in enumerate(df.itertuples()):
                if int(r.id) in done:
                    continue
                t = time.perf_counter()
                text = transcribe(r.audio["bytes"], code)
                sec = time.perf_counter() - t
                fh.write(json.dumps({"id": int(r.id), "ref": r.transcription, "hyp": text, "seconds": round(sec, 3),
                                     "audio_seconds": round(r.num_samples / 16000, 2)}, ensure_ascii=False) + "\n")
                fh.flush()
                if k % 50 == 0:
                    print(f"  {engine} {lang} {k}/{len(df)}: {text[:70]}", flush=True)


def report():
    res = {"dataset": "google/fleurs test (one recording per sentence id)",
           "normalisation": "lower-case, ё→е, punctuation removed",
           "asr_model_note": "model_50000.nemo was trained by fellow students of the course, used as is (not trained in this project)"}
    rng = np.random.default_rng(0)
    for f in sorted(CACHE.glob("*.jsonl")):
        rows = [json.loads(l) for l in f.read_text().splitlines()]
        w = np.array([(edits(norm(r["ref"]).split(), norm(r["hyp"]).split()), len(norm(r["ref"]).split())) for r in rows])
        c = np.array([(edits(list(norm(r["ref"])), list(norm(r["hyp"]))), len(norm(r["ref"]))) for r in rows])
        boot = rng.integers(0, len(w), (1000, len(w)))
        wb = w[boot, 0].sum(1) / w[boot, 1].sum(1)
        res[f.stem] = {"utterances": len(rows), "wer": round(float(w[:, 0].sum() / w[:, 1].sum()), 4),
                       "wer_95ci": [round(float(np.percentile(wb, 2.5)), 4), round(float(np.percentile(wb, 97.5)), 4)],
                       "cer": round(float(c[:, 0].sum() / c[:, 1].sum()), 4),
                       "real_time_factor_cpu": round(sum(r["seconds"] for r in rows) / sum(r["audio_seconds"] for r in rows), 3),
                       "median_seconds_per_utterance": round(float(np.median([r["seconds"] for r in rows])), 2)}
        print(f.stem, res[f.stem])
    (ROOT / "reports" / "asr_fleurs.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["nemo", "whisper", "report"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    report() if a.mode == "report" else run(a.mode, a.limit)
