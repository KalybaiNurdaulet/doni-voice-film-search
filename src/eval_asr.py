"""Точность распознавания речи на своих записях.

1. Запустите приложение с сохранением записей: DONI_SAVE_AUDIO=1 streamlit run app.py
2. Произнесите фразы из data/asr_test_phrases.txt по порядку, каждую так:
   «Привет, Дони» → фраза → «На этом всё».
3. Запустите из корня проекта: python src/eval_asr.py

Записи из recordings/ сопоставляются с фразами по порядку, поэтому неудачную запись лучше удалить
(оба файла: .wav и .txt) и произнести фразу заново.
Скрипт сравнивает обычный Whisper small (если установлен faster-whisper) и текущий помощник (NeMo).
Запуск в окружении NeMo: /opt/anaconda3/envs/nemo/bin/python src/eval_asr.py
WER — доля слов с ошибкой: 0 — идеально, 0.3 — ошибка в каждом третьем слове.
"""
import io
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PHRASES = ROOT / "data" / "asr_test_phrases.txt"
RECORDINGS = ROOT / "recordings"

# Берём функции распознавания из app.py без запуска интерфейса: всё до st.set_page_config
namespace = {"__name__": "eval_asr", "__file__": str(ROOT / "app.py")}
exec((ROOT / "app.py").read_text(encoding="utf-8").split("\nst.set_page_config")[0], namespace)
transcribe, strip_commands = namespace["transcribe"], namespace["strip_commands"]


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


_whisper = None


def old_whisper(audio: bytes) -> str:
    global _whisper
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return ""  # для сравнения поставьте faster-whisper в это окружение
    _whisper = _whisper or WhisperModel("small", device="cpu", compute_type="int8")
    segments, _ = _whisper.transcribe(io.BytesIO(audio), vad_filter=True)
    return " ".join(s.text.strip() for s in segments)


def main():
    phrases = [p for p in PHRASES.read_text(encoding="utf-8").splitlines() if p.strip()]
    files = sorted(RECORDINGS.glob("*.wav"))
    if len(files) != len(phrases):
        print(f"Внимание: записей {len(files)}, фраз {len(phrases)}. Сравниваю первые {min(len(files), len(phrases))}.")
    totals = {"old": [], "new": []}
    for phrase, file in zip(phrases, files):
        audio = file.read_bytes()
        old, new = strip_commands(old_whisper(audio)), strip_commands(transcribe(audio))
        totals["old"].append(wer(phrase, old))
        totals["new"].append(wer(phrase, new))
        print(f"\n{file.name}\n  эталон: {phrase}\n  было  : {old}  (WER {totals['old'][-1]:.2f})"
              f"\n  стало : {new}  (WER {totals['new'][-1]:.2f})")
    if totals["new"]:
        print(f"\nСредний WER: было {sum(totals['old']) / len(totals['old']):.2f}, "
              f"стало {sum(totals['new']) / len(totals['new']):.2f}")


if __name__ == "__main__":
    main()
