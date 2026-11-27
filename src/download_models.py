"""Скачивает модель распознавания казахской речи в папку models/.

Запуск из корня проекта: python src/download_models.py
- models/whisper-kk-ru-small — казахско-русский Whisper (KRASR), сконвертированный для faster-whisper, ~250 МБ
"""
from pathlib import Path

from ctranslate2.converters import TransformersConverter
from huggingface_hub import snapshot_download
from transformers import WhisperTokenizerFast

MODELS = Path(__file__).resolve().parent.parent / "models"

# Распознавание речи
whisper_src = snapshot_download("KRASR/kazakh-russian-asr-whisper-small-full-ft")
whisper_out = MODELS / "whisper-kk-ru-small"
TransformersConverter(whisper_src, copy_files=["preprocessor_config.json"]).convert(
    str(whisper_out), quantization="int8", force=True)
# В репозитории нет tokenizer.json, а faster-whisper читает токенизатор именно из него
WhisperTokenizerFast.from_pretrained(whisper_src).backend_tokenizer.save(str(whisper_out / "tokenizer.json"))

print("Готово:", whisper_out)
