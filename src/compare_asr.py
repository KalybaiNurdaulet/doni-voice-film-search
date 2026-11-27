"""Сравнение распознавания речи на записях из recordings/: текущий помощник (Whisper + KRASR) против model_50000.nemo.

Модели живут в разных окружениях, поэтому три шага (из корня проекта):
  1. /opt/anaconda3/envs/p312/bin/python src/compare_asr.py current   # Whisper + KRASR, как в app.py
  2. /opt/anaconda3/envs/nemo/bin/python src/compare_asr.py nemo      # NeMo FastConformer (ru + kk)
  3. /opt/anaconda3/envs/p312/bin/python src/compare_asr.py report    # таблица и WER

Расшифровки сохраняются в data/cache/asr/<движок>.json.
Эталоны для WER — data/asr_references.csv (file, reference): пустой эталон = запись только для просмотра.
"""
import csv
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECORDINGS = ROOT / "recordings"
OUT = ROOT / "data" / "cache" / "asr"
REFERENCES = ROOT / "data" / "asr_references.csv"
NEMO_MODEL = ROOT / "model_50000.nemo"


def app_functions():
    """transcribe и strip_commands из app.py без запуска интерфейса (как в src/eval_asr.py)."""
    ns = {"__name__": "compare_asr", "__file__": str(ROOT / "app.py")}
    exec((ROOT / "app.py").read_text(encoding="utf-8").split("\nst.set_page_config")[0], ns)
    return ns["transcribe"], ns["strip_commands"]


def run_current(files):
    transcribe, _ = app_functions()
    out = {}
    for f in files:
        t0 = time.time()
        out[f.name] = {"text": transcribe(f.read_bytes()), "seconds": round(time.time() - t0, 2)}
        print(f"  {f.name}: {out[f.name]['text'][:80]}", flush=True)
    return out


def run_nemo(files):
    import torch
    from nemo.collections.asr.models import ASRModel
    model = ASRModel.restore_from(str(NEMO_MODEL), map_location="cpu").eval()
    out = {}
    for f in files:
        t0 = time.time()
        with torch.no_grad():
            hyp = model.transcribe([str(f)], batch_size=1, verbose=False)
        hyp = hyp[0] if isinstance(hyp, (list, tuple)) else hyp
        hyp = hyp[0] if isinstance(hyp, (list, tuple)) else hyp  # RNNT иногда возвращает (best, all)
        text = getattr(hyp, "text", hyp)
        out[f.name] = {"text": str(text), "seconds": round(time.time() - t0, 2)}
        print(f"  {f.name}: {out[f.name]['text'][:80]}", flush=True)
    return out


def words(text: str) -> list[str]:
    return re.sub(r"[^\w\s]", " ", text.lower().replace("ё", "е")).split()


def wer(reference: str, hypothesis: str) -> float:
    ref, hyp = words(reference), words(hypothesis)
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1] / max(len(ref), 1)


def report():
    _, strip_commands = app_functions()
    engines = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("*.json"))}
    refs = {}
    if REFERENCES.exists():
        with REFERENCES.open(encoding="utf-8") as fh:
            refs = {r["file"]: r["reference"].strip() for r in csv.DictReader(fh)}
    totals = {e: [] for e in engines}
    for name in sorted({n for e in engines.values() for n in e}):
        ref = refs.get(name, "")
        print(f"\n{name}" + (f"\n  эталон : {ref}" if ref else "  (эталона нет)"))
        for e, res in engines.items():
            if name not in res:
                continue
            text = strip_commands(res[name]["text"])
            score = ""
            if ref:
                totals[e].append(wer(ref, text))
                score = f"  WER {totals[e][-1]:.2f}"
            print(f"  {e:8s}: {text[:150]}{score}  ({res[name]['seconds']} с)")
    print("\nИтог (средний WER по записям с эталоном, меньше — лучше):")
    for e, vals in totals.items():
        secs = [r["seconds"] for r in engines[e].values()]
        mean = f"{sum(vals) / len(vals):.2f} на {len(vals)} записях" if vals else "нет эталонов"
        print(f"  {e:8s}: WER {mean} · среднее время {sum(secs) / len(secs):.1f} с на запись")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "report"
    if mode == "report":
        report()
        return
    files = sorted(RECORDINGS.glob("*.wav"))
    print(f"{mode}: {len(files)} записей")
    out = run_current(files) if mode == "current" else run_nemo(files)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{mode}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
