import base64
import hashlib
import html
import io
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v2 as components

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
# Нейтральный класс убран: показываем только положительный / отрицательный
SENTIMENTS = {"POSITIVE": ("Положительный", "pos"), "NEGATIVE": ("Отрицательный", "neg")}
MATCH_TIERS = ["Подходит максимально", "Чуть меньше", "Ещё чуть меньше"]
FILMS_PER_TIER = 3
# Поиск: гибрид своей модели (src/train_search.py) и TF-IDF по описаниям, сюжетам и отзывам (src/search.py)
SEARCH_MODEL = ROOT / "models" / "search_v3_gpu"
# В запись попадают голосовые команды, из запроса их нужно убрать
# Модели пишут команды по-разному: «Дони», «Донни», «Тони», «прибет», «наэтом всё»
DONI = r"[дт][оаә]н+[иыяеуі]\w{0,2}"
WAKE_PHRASE = re.compile(rf"^.*?\bпр[иеы][вб][еэи]т[\s,.!?-]*{DONI}\b[\s,.!?-]*", re.I | re.S)
# После «На этом всё» всё отбрасываем: там может быть обрывок речи или выдуманный моделью текст
STOP_PHRASE = re.compile(r"[\s,.!?-]*\bна\s?э?том[\s,.!?-]*вс[её]\w*.*$", re.I | re.S)
# «всё» обрезалось или записано криво («на этом сеу»): короткое слово после «на этом» в самом конце
STOP_WORD = re.compile(r"[\s,.!?-]*\bна\s?э?т?[ое]м(?:[\s,.!?-]+\w{1,4})?[\s,.!?-]*$", re.I)
# Обрезанное приветствие: имя помощника среди первых трёх слов («рет тони маған...»)
WAKE_NAME = re.compile(r"^\W*(?:\w+\W+){0,2}?[дт]?[оаә]н+[иыяеуі]\b[\s,.!?-]*", re.I)
# Распознавание речи: NeMo FastConformer (гибрид RNN-T/CTC), обучен на русской и казахской речи.
# На записях пользователя WER 0.14 против 0.63 у связки Whisper + KRASR и в ~16 раз быстрее (src/compare_asr.py)
ASR_MODEL = ROOT / "model_50000.nemo"
# DONI_SAVE_AUDIO=1 сохраняет каждую запись и её расшифровку: для поиска ошибок и будущего дообучения
RECORDINGS = ROOT / "recordings" if os.environ.get("DONI_SAVE_AUDIO") == "1" else None


def clean_text(text: str) -> str:
    # Та же очистка, что и при обучении (src/train.py)
    text = text.lower().replace("ё", "е")
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


TRANSFORMER_DIR = ROOT / "models" / "xlmr-sentiment"


class TransformerModel:
    """Дообученный xlm-roberta (src/train_transformer.py) с тем же интерфейсом, что у sklearn."""

    def __init__(self, path: Path):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()
        labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        # Если модель обучена на трёх классах, логит NEUTRAL просто не используем
        self.keep = [i for i, c in enumerate(labels) if c in SENTIMENTS]
        self.classes_ = [labels[i] for i in self.keep]
        bias = json.loads((path / "logit_bias.json").read_text()) if (path / "logit_bias.json").exists() else {}
        self.bias = torch.tensor([bias.get(c, 0.0) for c in self.classes_])

    def predict_proba(self, texts):
        enc = self.tok(list(texts), truncation=True, max_length=256, padding=True, return_tensors="pt")
        with self.torch.no_grad():
            logits = self.model(**enc).logits[:, self.keep] + self.bias
        return logits.softmax(-1).numpy()


class DropNeutral:
    """Обёртка для sklearn-модели: если в ней есть NEUTRAL, убирает его и перенормирует вероятности."""

    def __init__(self, model):
        self.model = model
        self.keep = [i for i, c in enumerate(model.classes_) if c in SENTIMENTS]
        self.classes_ = [model.classes_[i] for i in self.keep]

    def predict_proba(self, texts):
        p = self.model.predict_proba(texts)[:, self.keep]
        return p / p.sum(1, keepdims=True)


@st.cache_resource
def load_model():
    if (TRANSFORMER_DIR / "config.json").exists():
        return TransformerModel(TRANSFORMER_DIR), "xlm-roberta (дообученный)"
    return DropNeutral(joblib.load(ROOT / "models" / "sentiment.joblib")), "TF-IDF + LogReg"


@st.cache_resource(show_spinner="Загружаю модель распознавания речи...")
def load_asr():
    import logging
    from nemo.collections.asr.models import ASRModel
    from nemo.utils import logging as nemo_logging
    nemo_logging.setLevel(logging.ERROR)
    return ASRModel.restore_from(str(ASR_MODEL), map_location="cpu").eval()


def transcribe(audio: bytes) -> str:
    import tempfile
    import torch
    # Браузер присылает WAV 16 кГц моно — тот формат, на котором обучена модель
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        f.write(audio)
        f.flush()
        with torch.no_grad():
            hyp = load_asr().transcribe([f.name], batch_size=1, verbose=False)
    hyp = hyp[0] if isinstance(hyp, (list, tuple)) else hyp
    hyp = hyp[0] if isinstance(hyp, (list, tuple)) else hyp  # RNN-T иногда возвращает (лучшие, все варианты)
    return str(getattr(hyp, "text", hyp)).strip()


def strip_commands(text: str) -> str:
    cleaned = WAKE_PHRASE.sub("", text, count=1)
    if cleaned == text:
        cleaned = WAKE_NAME.sub("", text, count=1)
    return STOP_WORD.sub("", STOP_PHRASE.sub("", cleaned, count=1)).strip()


@st.cache_resource(show_spinner="Загружаю модель поиска фильмов...")
def load_search():
    from search import HybridSearch
    return HybridSearch(SEARCH_MODEL)


def find_movies(query: str) -> list[int]:
    """Строки каталога (load_search().films) с самыми подходящими фильмами, лучшие первыми."""
    if len(re.findall(r"\w", query)) < 3:
        return []
    return [i for i, _ in load_search().search(query, top=FILMS_PER_TIER * len(MATCH_TIERS))]


def esc(value) -> str:
    return html.escape(str(value))


def known(value) -> bool:
    return isinstance(value, str) and value.strip() not in ("", "nan")


def shorten(text: str, limit: int) -> str:
    return text[:limit] + ("…" if len(text) > limit else "")


def poster(key, title: str) -> str:
    # Постеров в данных нет: плитка с первой буквой, цвет постоянный для каждого фильма
    hue = int(hashlib.md5(str(key).encode()).hexdigest()[:4], 16) % 360
    return f'<div class="poster" style="--hue:{hue}">{esc(title.strip()[:1].upper())}</div>'


def verdict_html(pred: str, proba: np.ndarray, classes, name: str) -> str:
    probs = dict(zip(classes, proba))
    rows = "".join(
        f'<div class="prob"><span>{word}</span><div class="track"><i class="{css}" style="width:{probs[label]:.0%}">'
        f'</i></div><span class="prob-num">{probs[label]:.0%}</span></div>'
        for label, (word, css) in SENTIMENTS.items()
    )
    word, css = SENTIMENTS[pred]
    return (f'<div class="verdict"><div><div class="eyebrow">Тональность отзыва</div>'
            f'<div class="verdict-word"><i class="dot {css}"></i>{word}</div>'
            f'<div class="verdict-sub">Уверенность модели: <b>{probs[pred]:.0%}</b> · {esc(name)}</div></div>'
            f'<div>{rows}</div></div>')


def ticket_html(row: int, featured: bool) -> str:
    film = load_search().films.iloc[row]
    title = str(film["title"])
    year = str(int(film["year"])) if pd.notna(film["year"]) else ""
    meta = " · ".join(filter(None, [year, esc(film["genres"])]))
    foot = []
    if film["n_reviews"]:
        foot.append(f'<span>отзывов: {int(film["n_reviews"])}</span>')
    if pd.notna(film["vote_average"]) and film["vote_count"] >= 20:
        foot.append(f'<span>TMDB: {film["vote_average"]:.1f}</span>')
    return (f'<article class="ticket{" featured" if featured else ""}">{poster(film["film_key"], title)}'
            f'<div class="ticket-body"><div class="ticket-title">{esc(title)}</div>'
            f'<div class="ticket-meta">{meta}</div>'
            f'<div class="ticket-quote">{esc(shorten(film["description"], 220))}</div>'
            f'<div class="ticket-foot">{"".join(foot)}</div></div></article>')


def tier_html(index: int) -> str:
    pips = "".join(f'<i class="{"on" if n < len(MATCH_TIERS) - index else ""}"></i>' for n in range(len(MATCH_TIERS)))
    return f'<div class="tier"><span class="pips">{pips}</span>{MATCH_TIERS[index]}</div>'


def save_recording(wav: bytes, text: str) -> None:
    RECORDINGS.mkdir(exist_ok=True)
    name = datetime.now().strftime("%Y%m%d-%H%M%S")
    (RECORDINGS / f"{name}.wav").write_bytes(wav)
    (RECORDINGS / f"{name}.txt").write_text(text, encoding="utf-8")


def answer_voice(wav: bytes) -> dict:
    t = time.perf_counter()
    text = transcribe(wav)
    asr_ms = (time.perf_counter() - t) * 1000
    if RECORDINGS:
        save_recording(wav, text)
    return answer_text(strip_commands(text), raw=text, asr_ms=asr_ms)


def answer_text(heard: str, raw: str | None = None, asr_ms: float | None = None) -> dict:
    if not heard:
        return {"heard": ""}
    # TF-IDF обучался на очищенном тексте в нижнем регистре, трансформеру нужен исходный
    inp = heard if hasattr(model, "tok") else clean_text(heard)
    t = time.perf_counter()
    proba = model.predict_proba([inp])[0]
    sent_ms = (time.perf_counter() - t) * 1000
    pred = model.classes_[proba.argmax()]
    t = time.perf_counter()
    matches = find_movies(heard)
    search_ms = (time.perf_counter() - t) * 1000
    timings = {"ASR": asr_ms, "Sentiment": sent_ms, "Search": search_ms}
    return {"heard": heard, "raw": raw, "proba": proba, "pred": pred, "matches": matches,
            "timings": {k: v for k, v in timings.items() if v is not None}}


def pipeline_trace(answer: dict) -> None:
    """Pipeline trace for the defense: text → normalisation → tokens / ids → scores → output."""
    import train_search as ts
    hs = load_search()
    heard = answer["heard"]
    with st.expander("Pipeline trace (preprocessing, tokenization, scores)"):
        if answer.get("raw") is not None:
            st.markdown(f"**1. ASR output (raw):** `{answer['raw']}`")
            st.markdown(f"**2. After removing voice commands:** `{heard}`")
        else:
            st.markdown(f"**1–2. Typed input:** `{heard}`")
        q = ts.strip_filler(heard)
        st.markdown(f"**3. Search normalisation** (filler words removed, lower-case for the tokenizer): `{q.lower()}`")
        ids = hs.embed.sp.encode(q.lower())[: hs.embed.max_len]
        pieces = [hs.embed.sp.id_to_piece(i) for i in ids]
        st.markdown(f"**4a. Own encoder — SentencePiece unigram, 16k vocab** · {len(ids)} tokens "
                    f"(max {hs.embed.max_len}, longer is truncated; padding id 0 is masked)")
        st.code(" ".join(pieces) + "\nids: " + str(ids) + "\nattention mask: " + str([1] * len(ids)), language=None)
        if hasattr(model, "tok"):
            enc = model.tok(heard, truncation=True, max_length=256)
            st.markdown(f"**4b. Sentiment — XLM-R SentencePiece (250k vocab)** · {len(enc['input_ids'])} tokens "
                        "incl. `<s>` … `</s>` (max 256)")
            st.code(" ".join(model.tok.convert_ids_to_tokens(enc["input_ids"])) + "\nids: " + str(enc["input_ids"]),
                    language=None)
        probs = ", ".join(f"{c}: {p:.3f}" for c, p in zip(model.classes_, answer["proba"]))
        st.markdown(f"**5. Sentiment output** (softmax over NEGATIVE / POSITIVE logits): {probs} → **{answer['pred']}**")
        own = ts.zscore(hs.own.scores(hs.embed([q])))[0]
        lex = ts.zscore(hs.lex.scores(hs.lex_vec([q])))[0]
        hyb = hs.w * own + (1 - hs.w) * lex
        rows = [{"rank": r + 1, "film": hs.films.iloc[i]["title"], "hybrid": round(float(hyb[i]), 2),
                 "own z": round(float(own[i]), 2), "BM25 z": round(float(lex[i]), 2)}
                for r, i in enumerate(answer["matches"])]
        st.markdown(f"**6. Search scores** — hybrid = {hs.w:.1f}·z(own) + {1 - hs.w:.1f}·z(BM25), "
                    f"z = standardised over all {len(hs.films)} films")
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.markdown("**Latency on this machine:** " + " · ".join(f"{k} {v:.0f} ms" for k, v in answer["timings"].items()))


def show_answer(answer: dict) -> None:
    if not answer["heard"]:
        st.warning("Не удалось разобрать запрос. Скажите «Привет, Дони» и повторите.")
        return
    st.html(f'<div class="heard"><span>Вы сказали</span>«{esc(answer["heard"])}»</div>')
    st.html(verdict_html(answer["pred"], answer["proba"], model.classes_, model_name))
    st.html('<div class="section-title">Фильмы под ваш запрос</div>'
            '<div class="section-note">Подобраны по описаниям, сюжетам и отзывам зрителей — на казахском, русском и английском</div>')
    matches = answer["matches"]
    if not matches:
        st.info("Подходящих фильмов не нашлось. Попробуйте описать фильм подробнее.")
    for i in range(len(MATCH_TIERS)):
        part = matches[i * FILMS_PER_TIER:(i + 1) * FILMS_PER_TIER]
        if part:
            cards = "".join(ticket_html(row, featured=i == 0) for row in part)
            st.html(f'{tier_html(i)}<div class="tickets">{cards}</div>')
    pipeline_trace(answer)


def asset(name: str) -> str:
    return (ROOT / "assets" / name).read_text(encoding="utf-8")


st.set_page_config(page_title="Дони: голосовой поиск фильмов", page_icon="🎙️", layout="wide")
st.html(f"<style>{asset('style.css')}</style>")

model, model_name = load_model()
# Загружаем заранее, чтобы первый голосовой запрос не ждал
load_asr()
load_search()

voice_recorder = components.component("maga_voice", html=asset("voice.html"), css=asset("voice.css"), js=asset("voice.js"))
state = st.session_state


def update_caption():
    """Живые надписи во время записи: браузер каждые 1,5 с присылает запись, NeMo её распознаёт."""
    part = (state.get("voice") or {}).get("partial")
    if not part or (part["rec"] == state.get("caption_rec") and part["seq"] <= state.get("caption_seq", 0)):
        return
    state.caption = strip_commands(transcribe(base64.b64decode(part["wav"])))
    state.caption_rec, state.caption_seq = part["rec"], part["seq"]


recording = voice_recorder(key="voice", data={"handled": state.get("handled"), "compact": "answer" in state,
                                              "caption": state.get("caption"), "captionRec": state.get("caption_rec")},
                           on_audio_change=lambda: None, on_partial_change=update_caption).audio

# Streamlit перезапускает скрипт, поэтому каждую запись обрабатываем один раз
if recording and recording["id"] != state.get("handled"):
    state.answer = answer_voice(base64.b64decode(recording["wav"]))
    state.handled = recording["id"]
    st.rerun()

# Typed input: for examples given by the instructor (same pipeline without ASR)
with st.form("typed", clear_on_submit=False, border=False):
    c1, c2 = st.columns([5, 1])
    typed = c1.text_input("Или введите запрос текстом", label_visibility="collapsed",
                          placeholder="Или введите запрос текстом (kk / ru)…")
    if c2.form_submit_button("Найти") and typed.strip():
        state.answer = answer_text(typed.strip())
        st.rerun()

if "answer" in state:
    show_answer(state.answer)
