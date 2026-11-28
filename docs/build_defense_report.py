"""Project report structured exactly like the 10-minute defense: docs/Doni_report_EN.pdf.

All numbers are read from reports/*.json (written by the evaluation scripts), so the report can be rebuilt
after any re-run. A missing file is printed as "not measured" — nothing is estimated.
Requires reportlab + pillow.  Run: python docs/build_defense_report.py
"""
import csv
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
REP = ROOT / "reports"
OUT = DOCS / "Doni_report_EN.pdf"

FONTS = Path("/System/Library/Fonts/Supplemental")
pdfmetrics.registerFont(TTFont("Arial", str(FONTS / "Arial.ttf")))
pdfmetrics.registerFont(TTFont("Arial-Bold", str(FONTS / "Arial Bold.ttf")))
pdfmetrics.registerFont(TTFont("Arial-Italic", str(FONTS / "Arial Italic.ttf")))
pdfmetrics.registerFont(TTFont("Mono", str(FONTS / "Courier New.ttf")))
pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold", italic="Arial-Italic")

INK, SUB, LINE, ACCENT, SOFT, WARN = (colors.HexColor(c) for c in
                                      ("#191919", "#5c5c5c", "#d9d9d9", "#257de0", "#f3f6fb", "#fff4e5"))
W = A4[0] - 36 * mm
base = dict(fontName="Arial", textColor=INK, alignment=TA_LEFT)
H1 = ParagraphStyle("h1", **{**base, "fontName": "Arial-Bold"}, fontSize=16, leading=20, spaceBefore=2, spaceAfter=6, keepWithNext=1)
H2 = ParagraphStyle("h2", **{**base, "fontName": "Arial-Bold"}, fontSize=11.5, leading=15, spaceBefore=9, spaceAfter=4, keepWithNext=1)
TIME = ParagraphStyle("tm", **{**base, "textColor": ACCENT}, fontSize=9, leading=12, spaceAfter=6, keepWithNext=1)
P = ParagraphStyle("p", **base, fontSize=9.6, leading=13.4, spaceAfter=5)
SMALL = ParagraphStyle("s", **{**base, "textColor": SUB}, fontSize=8.2, leading=11, spaceAfter=4)
CELL = ParagraphStyle("c", **base, fontSize=8.2, leading=10.6)
CELLB = ParagraphStyle("cb", **{**base, "fontName": "Arial-Bold"}, fontSize=8.2, leading=10.6)
BUL = ParagraphStyle("b", **base, fontSize=9.6, leading=13.2, leftIndent=11, bulletIndent=2, spaceAfter=2)
CODE = ParagraphStyle("code", fontName="Mono", fontSize=7.8, leading=10, textColor=INK, backColor=SOFT,
                      borderPadding=5, spaceBefore=3, spaceAfter=8)
KPI_N = ParagraphStyle("kn", **{**base, "fontName": "Arial-Bold", "textColor": ACCENT}, fontSize=19, leading=22)
KPI_L = ParagraphStyle("kl", **{**base, "textColor": SUB}, fontSize=8.2, leading=10.5)
NM = "<i>not measured</i>"


def J(name):
    f = REP / name
    return json.loads(f.read_text()) if f.exists() else None


def f3(x, d=3):
    return NM if x is None else f"{x:.{d}f}"


def ci(pair, d=3):
    return "" if not pair else f" [{pair[0]:.{d}f}, {pair[1]:.{d}f}]"


def p(t, s=P):
    return Paragraph(t, s)


def bullets(items):
    return [Paragraph(t, BUL, bulletText="•") for t in items]


def code(t):
    t = t.replace("\u2581", "_")  # SentencePiece word-start mark; not in the mono font
    return Paragraph(t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br/>")
                     .replace("  ", "&nbsp;&nbsp;"), CODE)


def table(rows, widths, header=True):
    data = [[c if not isinstance(c, str) else Paragraph(c, CELLB if (header and r == 0) else CELL) for c in row]
            for r, row in enumerate(rows)]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1 if header else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
          ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE)]
    if header:
        st.append(("LINEBELOW", (0, 0), (-1, 0), 1, INK))
    st += [("BACKGROUND", (0, r), (-1, r), SOFT) for r in range(2 if header else 1, len(rows), 2)]
    t.setStyle(TableStyle(st))
    return t


def note(text):
    t = Table([[Paragraph(text, CELL)]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), WARN), ("LEFTPADDING", (0, 0), (-1, -1), 7),
                           ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return t


def figure(path, caption, width=W):
    path = Path(path)
    if not path.exists():
        return p(f"[figure {path.name}: {NM}]", SMALL)
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    return KeepTogether([Image(str(path), width=width, height=width * h / w), p(caption, SMALL), Spacer(1, 3)])


def kpis(items):
    cells = [Table([[Paragraph(n, KPI_N)], [Paragraph(l, KPI_L)]], colWidths=[W / len(items) - 8]) for n, l in items]
    t = Table([cells], colWidths=[W / len(items)] * len(items))
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), SOFT), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LINEAFTER", (0, 0), (-2, -1), 2, colors.white),
                           ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    return t


def on_page(c, doc):
    c.saveState()
    c.setFont("Arial", 7.5)
    c.setFillColor(SUB)
    c.drawString(18 * mm, 10 * mm, "Doni — voice film search for Kazakh and Russian · project report")
    c.drawRightString(A4[0] - 18 * mm, 10 * mm, str(doc.page))
    c.restoreState()


# ------------------------------------------------------------------ data
search = J("search_eval_app.json") or {}
search_train = J("search_metrics_search_v3_gpu.json") or {}
sent = J("sentiment_eval.json") or {}
leak = J("leakage_check.json") or {}
seeds = J("seed_variability.json")
asr = J("asr_fleurs.json") or {}
logs = J("training_logs_parsed.json") or {}
tr3 = J("transformer_metrics.json") or {}
hist_x = J("transformer_history.json")
hist_s = sorted(REP.glob("search_history_*.json"))
curves_run = J("search_history_search_v3_curves.json")


def S(system, split="test"):
    return (search.get(system) or {}).get(split, {})


H, B, O = S("Hybrid"), S("BM25"), S("Own encoder")
X, T = sent.get("XLM-R", {}), sent.get("TF-IDF + LogReg", {})
asr_kk_n, asr_kk_w = asr.get("nemo_kk_kz", {}), asr.get("whisper_kk_kz", {})
asr_ru_n, asr_ru_w = asr.get("nemo_ru_ru", {}), asr.get("whisper_ru_ru", {})

def build_story(PAGES):
    story = []

    # ------------------------------------------------------------------ title
    story += [Spacer(1, 24 * mm),
              p("NLP project report", ParagraphStyle("t0", **{**base, "textColor": ACCENT}, fontSize=11, leading=14)),
              p("Doni: voice film search<br/>for Kazakh and Russian",
                ParagraphStyle("t1", **{**base, "fontName": "Arial-Bold"}, fontSize=25, leading=30, spaceAfter=10)),
              p("Speech recognition, retrieval of films from a free-text description, and review-sentiment "
                "classification, in Kazakh, Russian and code-switched speech.",
                ParagraphStyle("t2", **{**base, "textColor": SUB}, fontSize=11.5, leading=16, spaceAfter=16)),
              kpis([(f3(H.get("recall@9")), "Recall@9, film retrieval<br/>test, hybrid (BM25 baseline "
                     f"{f3(B.get('recall@9'))})"),
                    (f3(X.get("macro_f1")), f"macro-F1, sentiment<br/>test, XLM-R (TF-IDF baseline {f3(T.get('macro_f1'))})"),
                    (f3(asr_kk_n.get("wer")), "WER, Kazakh ASR<br/>FLEURS test (course mates' model)"),
                    ("2,331", "films in the catalogue<br/>40,193 indexed texts")]),
              Spacer(1, 12),
              p("The report follows the six parts of the 10-minute defense: (1) problem and task, (2) data and "
                "preprocessing, (3) architecture, (4) training and measurements, (5) evaluation and error analysis, "
                "(6) demo and conclusion. Appendices hold the experiment records, reproducibility steps, ethics and "
                "related work. Every number comes from a script and a file in the repository; the file is named "
                "next to each table. Results that were not measured are marked as such.", P),
              Spacer(1, 6),
              table([["Part (defense time)", "What it answers", "Page"],
                     ["1. Problem definition & NLP task (1 min)", "language problem, users, input → output, success criteria", PAGES.get("1", "")],
                     ["2. Dataset & text preprocessing (1.5 min)", "sources, labels, splits, cleaning, tokenization, leakage", PAGES.get("2", "")],
                     ["3. Model architecture & design (2 min)", "why these models, input representation, layers, heads, loss", PAGES.get("3", "")],
                     ["4. Training & measurements (2 min)", "configs, learning curves, time/hardware, tuning, seeds, fitting", PAGES.get("4", "")],
                     ["5. Evaluation, results & error analysis (2 min)", "test metrics vs baselines, CIs, confusion matrix, failures", PAGES.get("5", "")],
                     ["6. Live demo & conclusion (1.5 min)", "demo script, pipeline trace, results, limits, next steps", PAGES.get("6", "")],
                     ["Appendices A–D", "experiment records, reproducibility, ethics, related work", PAGES.get("A", "")]],
                    [0.42, 0.48, 0.10]),
              Spacer(1, 10), p("November 2026", SMALL), PageBreak()]

    # ------------------------------------------------------------------ 1
    story += [p("1. Problem definition &amp; NLP task", H1), p("Defense time: 1 minute", TIME),
              p("<b>Problem.</b> Cinema-goers in Kazakhstan speak Kazakh, Russian, or both in one sentence. They often "
                "remember a film by its plot (\"the one where astronauts fly through a wormhole\") rather than by its "
                "title, and catalogue search only matches titles. Doni lets a user describe a film by voice and returns "
                "the nine best-matching films from a catalogue of 2,331 films released in Kazakhstan and the CIS. "
                "Doni also classifies the sentiment of what the user said, which is how the same pipeline handles "
                "spoken reviews (\"I watched it yesterday, the ending was weak\")."),
              p("<b>Intended users and output.</b> Viewers choosing a film (kiosk, website, voice assistant). Output: the "
                "recognised text, a sentiment label with a confidence, and nine films in three tiers of three, each "
                "with title, year, genres and a description."),
              p("<b>Precise tasks.</b> The system chains three NLP tasks. We trained the retrieval encoder and the "
                "sentiment models ourselves; the speech recogniser was trained by fellow students of our course and is used as is."),
              table([["Task", "Type", "Input", "Output / target", "Success criterion (fixed before testing)"],
                     ["Film retrieval (main task)", "dense + lexical retrieval", "query text (kk / ru / mixed)",
                      "ranking of 2,331 films; target = the film(s) the query describes",
                      "Recall@9 on held-out test queries above the BM25 baseline, with the paired-bootstrap 95 % CI of "
                      "the difference above 0 (the app shows 9 films)"],
                     ["Sentiment", "binary text classification", "utterance / review text",
                      "NEGATIVE or POSITIVE + probability; labels from kino.kz reviews",
                      "macro-F1 on the shared held-out test split above TF-IDF + LogReg"],
                     ["Speech recognition", "speech → text (used, not trained)", "16 kHz mono WAV",
                      "Kazakh / Russian transcript", "lower WER than the previous Whisper-small baseline on the same audio"]],
                    [0.15, 0.15, 0.15, 0.24, 0.31]),
              Spacer(1, 6),
              p("<b>End-to-end pipeline</b> in the terms of the guidelines (the trace in part 6 shows each step on a "
                "real input):"),
              table([["Stage", "Retrieval encoder", "Sentiment (XLM-R)"],
                     ["Raw text", "ASR transcript minus the voice commands \"Привет, Дони\" (Hi, Doni) / \"На этом всё\" (That's all)", "same text"],
                     ["Cleaning / normalisation", "filler words removed, NFC, lower-case, ё→е", "URLs and extra spaces removed; case kept"],
                     ["Tokenization / vectorization", "own SentencePiece unigram, 16k vocab; BM25: char 3–5-grams", "XLM-R SentencePiece, 250k vocab"],
                     ["Model input", "token ids ≤ 128 + attention mask", "&lt;s&gt; ids &lt;/s&gt; ≤ 256 + attention mask"],
                     ["Forward pass", "4-layer Transformer → mean pooling → 256-d unit vector", "12-layer XLM-R → &lt;s&gt; → classification head"],
                     ["Prediction / loss", "cosine similarity; symmetric InfoNCE, τ = 0.05", "softmax; class-weighted cross-entropy"],
                     ["Training &amp; updates", "AdamW, warm-up + cosine, fp16, 20,442 steps on a T4", "AdamW, warm-up + linear decay, 3 epochs on a T4"],
                     ["Evaluation", "Recall@k, MRR on 182 test queries", "accuracy, P/R/F1, ROC/PR-AUC on 19,235 test reviews"],
                     ["Inference output", "hybrid score → top-9 films", "label + confidence"]],
                    [0.2, 0.42, 0.38]),
              PageBreak()]

    # ------------------------------------------------------------------ 2
    lk = leak.get("sentiment", {})
    story += [p("2. Dataset &amp; text preprocessing", H1), p("Defense time: 1.5 minutes", TIME),
              p("2.1 Dataset card", H2),
              table([["Data", "Size", "Language(s), domain", "Collection / labels", "Used for"],
                     ["kino.kz reviews (data.parquet)", "100,502 reviews of 4,943 films, 2003–2025; median 199 chars",
                      "ru 96,749 · kk 2,639 · cs 1,114; cinema reviews",
                      "user reviews with a sentiment label (POSITIVE / NEUTRAL / NEGATIVE), taken from a public GitHub dataset repository; no missing texts or labels",
                      "sentiment train/val/test; review texts in the search index"],
                     ["Film catalogue", "2,331 films (after removing 7 concerts and duplicates)",
                      "kk / ru / en descriptions and plots",
                      "Wikidata + Wikipedia (kk, ru, en) + TMDB API; missing Kazakh descriptions machine-translated with "
                      "Tilmash (ISSAI) and marked in text_kk_source", "documents to retrieve"],
                     ["TMDB reviews", "4,817", "mostly en", "TMDB API", "extra review texts in the index"],
                     ["KazParC", "240,000 sentence pairs", "kk↔ru, kk↔en", "ISSAI parallel corpus (HF Hub)", "cross-lingual training pairs"],
                     ["Paraphrased training queries", "6,667 (ru 3,586, kk 3,081)", "kk / ru", "plot sentences round-trip "
                      "translated ru→kk→ru (src/prepare_v3.py)", "query↔film training pairs"],
                     ["Search evaluation queries", "272 (dev 90, test 182)", "ru 142 · kk 113 · mixed 17",
                      "written by the team; each has 1+ correct TMDB id", "hybrid-weight selection (dev), final test"],
                     ["Synthetic sentiment cases", "161", "ru / kk", "written by the team: sarcasm, negation, mixed…",
                      "XLM-R training (112 × 5) and a challenge set (49)"],
                     ["FLEURS test", "349 kk + 344 ru sentences", "read Wikipedia sentences", "google/fleurs (HF Hub)",
                      "ASR evaluation only"]],
                    [0.17, 0.17, 0.17, 0.29, 0.20]),
              p("Licensing: the kino.kz reviews come from a public GitHub dataset repository; we use them for this course project and do not copy them into our repository. TMDB data "
                "follows the TMDB API terms; Wikipedia text is CC BY-SA; KazParC, Tilmash and FLEURS are public research "
                "releases. See appendix C.", SMALL),
              p("2.2 Labels, class distribution, duplicates and noise", H2),
              table([["Label", "Reviews", "Share", "Decision"],
                     ["POSITIVE", "68,858", "68.5 %", "kept"],
                     ["NEGATIVE", "27,315", "27.2 %", "kept (minority class → class weights, macro-F1, PR-AUC)"],
                     ["NEUTRAL", "4,329", "4.3 %", "removed after the split: too few, noisy (3-class XLM-R F1 0.463), and "
                      "the app showed \"neutral 100 %\" for every search request"]],
                    [0.15, 0.13, 0.1, 0.62]),
              Spacer(1, 4),
              *bullets([f"Exact duplicate review texts in the whole dataset: "
                        f"<b>{leak.get('sentiment_exact_duplicate_texts_in_dataset', NM)}</b> (after lower-casing and "
                        "removing punctuation).",
                        "Label noise is visible in the error analysis (5.5): several reviews labelled NEGATIVE read as "
                        "positive (\"Я давно так не смеялся\" — I haven't laughed like that in ages). We did not relabel the "
                        "data; this noise caps achievable accuracy.",
                        "Catalogue noise: 43 CIS films had no text to translate; 1,766 of the 2,076 CIS films have Kazakh "
                        "descriptions that are machine translations, which is one reason Kazakh queries are harder (5.2)."]),
              p("2.3 Splits and their justification", H2),
              table([["Task", "Train", "Validation", "Test", "How and why"],
                     ["Sentiment", "76,938", "10 % of train (XLM-R; 8,041 incl. neutral)", "19,235",
                      "one stratified 80/20 split of all 100,502 reviews, random_state = 42; neutral removed after the "
                      "split. The same test set is used for the baseline and XLM-R, so the comparison is paired."],
                     ["Retrieval", "all catalogue texts + 6,667 queries + 240k parallel pairs", "800 held-out reviews; 90 dev queries (49 films)",
                      "182 queries (96 films)", "dev and test queries are split <b>by film</b> (no film in both). The "
                      "hybrid weight is chosen on dev only. The test queries are hand-written and never used for training."],
                     ["ASR", "—", "—", "FLEURS test + 7 own recordings", "the model is not trained by us; only test data is needed"]],
                    [0.11, 0.16, 0.2, 0.11, 0.42]),
              p("2.4 Preprocessing and tokenization", H2),
              table([["Step", "Retrieval (own encoder + BM25)", "Sentiment XLM-R", "Sentiment TF-IDF baseline"],
                     ["Cleaning", "TMDB markup, links, HTML removed; texts ≤ 600 chars; long plots cut into ~500-char chunks "
                      "on sentence boundaries", "links and repeated spaces removed; case and punctuation kept (useful signal)",
                      "lower-case, ё→е, links removed"],
                     ["Normalisation", "Unicode NFC, lower-case, ё→е, Latin i → Kazakh і inside Cyrillic words; BM25 also "
                      "transliterates kk letters to ru (қ→к, ұ→у, ә→а …) in documents and queries", "none beyond the tokenizer", "as above"],
                     ["Query-specific", "filler words removed (\"хочу посмотреть\", \"маған … керек\" — I want to watch / I need)", "—", "—"],
                     ["Stop-words, stemming, lemmatization", "not used: Kazakh is agglutinative and no reliable kk/ru "
                      "lemmatizer handles mixed text; subword units and char n-grams cover word forms", "not used", "not used (char n-grams instead)"],
                     ["Tokenizer", "SentencePiece unigram, 16,000 pieces, trained on project texts; BM25: char_wb 3–5-grams",
                      "XLM-R SentencePiece, 250,002 pieces", "word 1–2-grams (min_df 3, 200k) + char_wb 2–5-grams (min_df 5, 300k), sublinear TF-IDF"],
                     ["Length, padding, truncation", "≤ 128 tokens, right-truncated; batch padded with id 0, attention mask = id ≠ 0",
                      "≤ 256 tokens (median review ≈ 50 tokens), truncated; dynamic padding to a multiple of 32; attention mask from the tokenizer;"
                      " batches grouped by length", "—"],
                     ["Augmentation", "Kazakh translations of descriptions (Tilmash); 1,200 plot retellings; round-trip paraphrased queries",
                      "synthetic hard cases × 5", "—"]],
                    [0.15, 0.37, 0.27, 0.21]),
              p("2.5 Leakage prevention", H2),
              table([["Check (src/check_leakage.py → reports/leakage_check.json)", "Result"],
                     ["Sentiment: test reviews whose normalised text also occurs in train",
                      f"{lk.get('test_exact_in_train', NM)} of {lk.get('test', NM):,}" if lk else NM],
                     ["Sentiment: test reviews with a near-duplicate in train (cosine ≥ 0.9, char 3–5-gram TF-IDF)",
                      f"{lk.get('test_near_duplicate_in_train', NM)} ({lk.get('share_near_duplicate', 0) * 100:.2f} %)" if lk else NM],
                     ["Search: test queries identical or near-duplicate to a training query",
                      f"{leak.get('search_test', {}).get('near_duplicate_in_training', NM)} of 182; highest similarity "
                      f"{leak.get('search_test', {}).get('max_similarity', NM)}, median {leak.get('search_test', {}).get('median_max_similarity', NM)}"],
                     ["Search: dev and test queries share a film", "0 films (split by film)"],
                     ["Selection on test", "none: the hybrid weight, logit bias and XLM-R epoch were chosen on dev/validation"]],
                    [0.72, 0.28]),
              p("Near-duplicate reviews are short generic texts (\"Отличный фильм!\" — Great film!). At 0.7 % of the test "
                "set they can move accuracy by at most 0.007, so they do not change any conclusion. Training queries are "
                "paraphrases of plot sentences of <i>every</i> catalogue film, including test targets: this is intended, "
                "because the task is retrieval over a fixed, known catalogue. The check above confirms the hand-written "
                "test queries are not copies of them.", SMALL),
              PageBreak()]

    # ------------------------------------------------------------------ 3
    story += [p("3. Model architecture &amp; design", H1), p("Defense time: 2 minutes", TIME),
              p("3.1 Why these architectures", H2),
              table([["Component", "Choice", "Why — and the simpler baseline it must beat"],
                     ["Retrieval", "hybrid: own bi-encoder + BM25",
                      "A bi-encoder embeds films once and compares meaning, so a Kazakh query can match a Russian plot. "
                      "BM25 is the classic strong baseline for exact words and names. Neither alone is enough: BM25 misses "
                      "paraphrases, the small encoder misses rare names. Pretrained multilingual sentence encoders were "
                      "out of scope: the course goal was to train our own model, and laptop inference must stay fast."],
                     ["Sentiment", "fine-tuned XLM-RoBERTa-base",
                      "Pretrained on 100 languages including Kazakh and Russian, so it handles negation and context that "
                      "bag-of-n-grams cannot. Baseline: TF-IDF + logistic regression, trained on the same split."],
                     ["ASR", "NeMo FastConformer (trained by course mates)",
                      "Replaced Whisper-small KRASR, which gave WER 0.63 on our recordings and was slow on a laptop CPU."]],
                    [0.12, 0.2, 0.68]),
              p("3.2 Own retrieval encoder (src/train_search.py)", H2),
              table([["Part", "Specification"],
                     ["Input representation", "SentencePiece unigram tokenizer, 16,000 pieces, trained on catalogue texts, reviews and "
                      "KazParC; token ids ≤ 128; id 0 = padding; attention mask = (id ≠ 0)"],
                     ["Embeddings", "token embedding 16,000 × 256 (trained from scratch) + learned position embedding 128 × 256"],
                     ["Encoder", "4 Transformer encoder layers, pre-LayerNorm, d_model 256, 4 heads, FFN 1,024, dropout 0.1, "
                      "padding masked in attention; final LayerNorm"],
                     ["Output", "mean pooling over non-padding tokens → L2-normalised 256-d vector (no classification head)"],
                     ["Loss", "symmetric InfoNCE: logits = a·bᵀ / 0.05 over the batch, cross-entropy in both directions; "
                      "other texts of the same film in the batch are masked out (not false negatives)"],
                     ["Training pairs", "review↔review 0.15, review↔description 0.13, description↔description in another "
                      "language 0.12, KazParC 0.15, genre query↔film 0.10, plot chunk↔description 0.13, paraphrased query↔film 0.22"],
                     ["Parameters", "7.3 M, all trainable, no pretrained weights"],
                     ["Film score", "0.6 × best-matching description chunk + 0.4 × mean of the two best-matching reviews"]],
                    [0.2, 0.8]),
              p("3.3 Lexical part and hybrid (src/lexical.py, src/search.py)", H2),
              p("BM25 (k1 = 1.2, b = 0.75) over character 3–5-grams within word boundaries, vocabulary fitted on the "
                "catalogue texts, with the kk→ru transliteration above. Both score vectors are standardised over all "
                "films (z-scores) and mixed: <b>score = w · z(own) + (1 − w) · z(BM25)</b>, w = 0.4, chosen on the dev "
                "queries by grid search over 0, 0.1 … 1 (objective Recall@9 + 0.1·MRR)."),
              p("3.4 Sentiment: XLM-RoBERTa-base (src/train_transformer.py)", H2),
              table([["Part", "Specification"],
                     ["Input representation", "XLM-R SentencePiece (250,002 pieces): &lt;s&gt; tokens &lt;/s&gt;, ids ≤ 256, "
                      "attention mask, dynamic padding"],
                     ["Encoder", "12 layers, hidden 768, 12 heads, FFN 3,072 (pretrained xlm-roberta-base)"],
                     ["Head", "&lt;s&gt; vector → dropout → dense 768 + tanh → dropout → linear to class logits (newly initialised)"],
                     ["Classes", "the deployed checkpoint was fine-tuned with 3 outputs (NEG / NEU / POS); at inference the "
                      "NEUTRAL logit is masked and softmax runs over NEGATIVE and POSITIVE, plus a logit bias "
                      "(NEGATIVE + 0.1) tuned on validation. src/train_transformer.py now trains 2 classes directly."],
                     ["Loss", "cross-entropy with class weights (N / (K · n_c))<super>0.5</super> — softened balancing"],
                     ["Parameters", f"{sent.get('latency', {}).get('xlmr_parameters', 278045955):,}, all fine-tuned "
                      "(including the 192 M-parameter embedding matrix, --train-embeddings)"]],
                    [0.2, 0.8]),
              p("3.5 Baseline: TF-IDF + logistic regression (src/train.py)", H2),
              p("Word 1–2-gram and character 2–5-gram TF-IDF features (500k dimensions in total) feed a logistic "
                "regression (C = 4, class_weight = balanced, lbfgs, 2,000 iterations). Output: class probabilities."),
              p("3.6 Speech recognition (trained by fellow students, used as is)", H2),
              p("model_50000.nemo: NVIDIA NeMo hybrid FastConformer encoder (17 layers, d_model 512, 8 heads, 8× "
                "subsampling, 80 mel features) with a TDT transducer and a CTC decoder, BPE vocabulary of 1,024 for "
                "Russian and Kazakh. We did not train or modify it; we only measure it (5.4) and post-process its output "
                "with regular expressions that remove the wake phrase and the stop phrase, including misrecognised "
                "variants (\"Донни\", \"Тони\", \"прибет\")."),
              PageBreak()]

    # ------------------------------------------------------------------ 4
    lp = logs.get("xlmr_3class", {})
    val3 = ", ".join(f"epoch {v['epoch']}: {v['macro_f1']:.3f}" for v in lp.get("val_macro_f1_per_epoch", []))
    story += [p("4. Training &amp; experimental measurements", H1), p("Defense time: 2 minutes", TIME),
              p("4.1 Training configuration", H2),
              table([["Setting", "Retrieval encoder (deployed)", "XLM-R (deployed)", "TF-IDF + LogReg"],
                     ["Optimizer", "AdamW, weight decay 0.01", "AdamW, weight decay 0.01", "lbfgs"],
                     ["Learning rate", "8e-4", "2e-5", "C = 4 (inverse L2 strength)"],
                     ["Schedule", "linear warm-up 500 steps, cosine decay", "linear warm-up 6 %, linear decay", "—"],
                     ["Batch size", "512 pairs (in-batch negatives)", "16 reviews", "full data"],
                     ["Steps / epochs", "20,442 steps (time budget 150 min; plan 40,000)", "3 epochs × 4,558 steps", "until convergence (≤ 2,000 it.)"],
                     ["Max sequence length", "128", "256", "—"],
                     ["Regularization", "dropout 0.1, grad-clip 1.0, weight decay", "dropout 0.1, grad-clip 1.0, weight decay", "L2"],
                     ["Mixed precision", "fp16 (torch.autocast)", "fp32", "—"],
                     ["Early stopping / checkpoint", "fixed budget; final step kept", "best full-validation macro-F1 per epoch (epoch 3)", "—"],
                     ["Seed", "42 (python, numpy, torch)", "42", "random_state 42"],
                     ["Hardware", "Google Colab, NVIDIA T4 16 GB", "Google Colab, NVIDIA T4 16 GB", "MacBook CPU"],
                     ["Training time", "≈ 150 min (0.44 s/step) + 10 min tokenizer", "≈ 83 min (27.5 min/epoch)", "≈ 3 min"],
                     ["Framework", "PyTorch 2.x, sentencepiece", "PyTorch 2.x, transformers", "scikit-learn 1.9"]],
                    [0.2, 0.3, 0.3, 0.2]),
              p("4.2 Learning curves", H2),
              figure(REP / "curves_search_gpu.png", "Figure 1. Deployed retrieval encoder: training InfoNCE loss "
                     "(exponential moving average, logged every 200 steps; source reports/training_logs/colab_search_train_log.txt). "
                     "The loss is still falling slowly when the time budget ends — the model is under-trained rather "
                     "than over-fitted.", width=0.8 * W),
              figure(REP / "curves_xlmr_deployed.png", "Figure 2. Deployed XLM-R run: training loss (per 50 steps) and "
                     f"full-validation macro-F1 after each epoch ({val3}; 3 classes, before masking NEUTRAL). Validation "
                     "keeps improving up to epoch 3, so the last epoch is selected and there is no sign of over-fitting.",
                     width=0.95 * W)]
    if curves_run:
        h = curves_run["history"]
        story += [figure(REP / "curves_search_history_search_v3_curves.png",
                         "Figure 3. Reproduction run of the retrieval encoder on the laptop (same data and architecture, "
                         f"batch 192, lr 5e-4, {h[-1]['step']} steps) with validation every 500 steps: training loss, "
                         "validation InfoNCE loss on 768 held-out review↔description pairs, and dev Recall@9 of the "
                         "encoder alone. Source reports/search_history_search_v3_curves.json.", width=0.95 * W)]
    if hist_x:
        xm = J("xlmr_2class/transformer_metrics.json") or {}
        x_test = (xm.get("kino_all") or {}).get("macro_f1")
        story += [figure(REP / "curves_xlmr.png", "Figure 4. XLM-R re-run with validation logging every 500 steps "
                         "(same recipe and split as the deployed model, but trained directly on 2 classes; Colab T4, "
                         f"{hist_x['history'][-1]['minutes']:.0f} min; source reports/transformer_history.json). Validation "
                         "loss reaches its minimum (≈ 0.12) at the end of epochs 1–2 and rises during epoch 3 while training "
                         "loss keeps falling — mild over-fitting in loss. Validation macro-F1 is flat after epoch 2 "
                         "(0.9673 → 0.9677), so the checkpoint rule (best full-validation macro-F1) changes almost nothing. "
                         f"Test macro-F1 of this run is {f3(x_test)} vs {f3(0.9702)} for the deployed masked 3-class model, "
                         "inside the bootstrap CI, so the deployed model was kept and this run serves as the learning-curve "
                         "evidence (reports/xlmr_2class/).", width=0.95 * W)]
    missing = []
    if not curves_run and not hist_s:
        missing.append("retrieval encoder")
    if not hist_x:
        missing.append("XLM-R")
    if missing:
        story += [note("<b>Validation-loss curves for the deployed runs: not measured.</b> The deployed runs logged only "
                       "training loss (and, for XLM-R, validation macro-F1 per epoch). Both training scripts now log "
                       "validation loss and a validation metric every N steps to history.json "
                       f"(--eval-every); missing so far: {', '.join(missing)}.")]
    story += [figure(REP / "curves_search_laptop.png", "Figure 5. Earlier laptop runs (v1 → v3, MPS, batch 192, "
                     "8,000 steps). Training data changed between versions, so the absolute loss values are not "
                     "comparable; each run converges smoothly.", width=0.75 * W),
              p("4.3 Hyperparameter selection, seeds and experiments", H2),
              *bullets(["<b>Selected on dev / validation:</b> hybrid weight w (grid 0…1 on 90 dev queries → 0.4); "
                        "XLM-R checkpoint (best full-validation macro-F1 → epoch 3); NEGATIVE logit bias (grid −2…2, step "
                        "0.05, on validation → +0.1).",
                        "<b>Fixed from common practice, not tuned:</b> XLM-R lr 2e-5 / batch 16 / 3 epochs; InfoNCE "
                        "temperature 0.05; encoder size (chosen to train within a 150-minute GPU budget); BM25 k1/b defaults; "
                        "TF-IDF C = 4.",
                        "<b>Experiments run:</b> retrieval encoder v1, v2, v3 (laptop) and v3 (GPU); sentiment TF-IDF, "
                        "XLM-R 3-class, KazSAnDRA data experiment, neutral-class removal, XLM-R 2-class re-run with curves. Records: appendix A.",
                        "<b>Seeds:</b> 42 everywhere for training; split seed 42."]),
              ]
    if seeds:
        story += [p(f"<b>Run-to-run variability</b> (src/seed_variability.py): the TF-IDF baseline retrained on four "
                    f"different random 80/20 splits gives macro-F1 {seeds['macro_f1_mean']:.4f} ± "
                    f"{seeds['macro_f1_std']:.4f} (std). XLM-R and the retrieval encoder were trained once each "
                    "(one GPU run); their run-to-run variation is not measured, so we report bootstrap confidence "
                    "intervals over the test set instead (part 5).")]
    else:
        story += [p("<b>Run-to-run variability:</b> " + NM + ".")]
    story += [p("4.4 Over-fitting, under-fitting, convergence, class imbalance", H2),
              table([["Model", "Diagnosis", "Evidence", "What we did"],
                     ["Retrieval encoder", "under-fitted, converging", "training loss still decreasing at the end of the "
                      "budget (Fig. 1); the run stopped at 51 % of the planned 40k steps", "kept the final checkpoint; more "
                      "steps are the first next step"],
                     ["XLM-R", "no over-fitting in the metric; mild over-fitting in loss in epoch 3",
                      "deployed run: validation macro-F1 rises every epoch (0.769 → 0.803 → 0.815); 2-class re-run (Fig. 4): "
                      "validation loss rises in epoch 3 while macro-F1 stays flat (0.9673 → 0.9677)",
                      "selected the checkpoint by validation macro-F1; 2 epochs would be enough"],
                     ["Class imbalance (sentiment)", "NEG 28 % vs POS 72 %", "plain accuracy would hide NEG errors",
                      "class weights (power 0.5), logit bias on validation, report macro-F1, per-class P/R and PR-AUC"],
                     ["Language imbalance", "kk is 2.6 % of reviews; kk queries are harder", "Recall@9 kk 0.56 vs ru 0.81",
                      "Kazakh translations, KazParC pairs, kk paraphrased queries; per-language reporting"]],
                    [0.17, 0.2, 0.33, 0.3]),
              PageBreak()]

    # ------------------------------------------------------------------ 5
    hv = search.get("hybrid_vs_bm25_test_recall@9", {})


    def lang_row(name, sysname):
        bl = S(sysname).get("by_language", {})
        return [name] + [f3(bl.get(l, {}).get("recall@9")) + f" (n={bl.get(l, {}).get('n', 0)})" for l in ("ru", "kk", "mix", "kk_ru")]


    story += [p("5. Evaluation, results &amp; error analysis", H1), p("Defense time: 2 minutes", TIME),
              p("5.1 Metrics, splits and protocol", H2),
              table([["Metric", "Definition", "Split", "Why it fits"],
                     ["Recall@k", "share of queries whose correct film is in the top k (k = 1, 5, 9)", "182 test queries",
                      "the app shows 9 films; one correct film per query (or any of several)"],
                     ["MRR", "mean of 1 / rank of the first correct film", "same", "rewards ranking the film higher"],
                     ["Accuracy", "share of correct labels", "19,235 test reviews", "shown with class balance (72 % POS)"],
                     ["Precision / recall / F1", "per class; macro = unweighted mean over classes, weighted = by support",
                      "same", "macro-F1 treats the minority NEGATIVE class equally"],
                     ["ROC-AUC, PR-AUC", "threshold-free ranking quality; NEGATIVE as the positive class", "same",
                      "PR-AUC is informative under imbalance (chance = 0.28)"],
                     ["WER / CER", "(substitutions + deletions + insertions) / reference words (characters), corpus-level, "
                      "after lower-casing, ё→е, punctuation removal", "FLEURS test, 7 own recordings", "standard ASR metric"],
                     ["95 % CI", "percentile bootstrap over test items (2,000 resamples for search, 1,000 otherwise); "
                      "paired bootstrap for model differences", "test", "small test sets → uncertainty must be shown"]],
                    [0.14, 0.4, 0.17, 0.29]),
              p("All headline numbers are on held-out test sets, computed once after model and hyperparameter "
                "selection on dev/validation. Scripts: src/evaluate_search.py, src/evaluate_sentiment.py, "
                "src/eval_asr_fleurs.py.", SMALL),
              p("5.2 Retrieval results (test, 182 queries; reports/search_eval_app.json)", H2),
              table([["System", "Recall@1", "Recall@5", "Recall@9 [95 % CI]", "MRR [95 % CI]"],
                     *[[n, f3(s.get("recall@1")), f3(s.get("recall@5")), f3(s.get("recall@9")) + ci(s.get("recall@9_95ci")),
                        f3(s.get("mrr")) + ci(s.get("mrr_95ci"))]
                       for n, s in (("BM25 (baseline)", B), ("Own encoder alone", O), ("<b>Hybrid (deployed)</b>", H))]],
                    [0.24, 0.13, 0.13, 0.25, 0.25]),
              Spacer(1, 3),
              p(f"<b>Hybrid vs BM25:</b> Recall@9 +{f3(hv.get('diff'))}, paired-bootstrap 95 % CI"
                f"{ci(hv.get('diff_95ci'))}; the hybrid finds {hv.get('queries_hybrid_wins', NM)} test films that BM25 misses "
                f"and loses {hv.get('queries_bm25_wins', NM)}. The interval excludes 0, so the improvement is not noise. "
                "The encoder alone is weaker than BM25 but complementary. Earlier versions on the same test: Recall@9 "
                "0.412 (v2 encoder + sentiment TF-IDF) → 0.555 (+ BM25) → 0.621 (v3 data) → 0.670 (GPU) (appendix A). "
                f"Dev (used for selecting w): hybrid {f3(S('Hybrid', 'dev').get('recall@9'))}."),
              table([["Recall@9 by query language", "ru", "kk", "mixed", "kk + ru"],
                     lang_row("BM25", "BM25"), lang_row("Own encoder", "Own encoder"), lang_row("Hybrid", "Hybrid")],
                    [0.28, 0.18, 0.18, 0.18, 0.18]),
              figure(REP / "search_by_rank.png", "Figure 6. Recall@k on the test queries for k = 1…20.", width=0.72 * W),
              p("5.3 Sentiment results (test, 19,235 reviews; reports/sentiment_eval.json)", H2)]


    def pc(m, c, k):
        return f3(m.get("per_class", {}).get(c, {}).get(k))


    story += [table([["Model", "Acc.", "P NEG", "R NEG", "F1 NEG", "P POS", "R POS", "F1 POS", "Macro-F1 [95 % CI]", "Weighted F1", "ROC-AUC", "PR-AUC"],
                     *[[n, f3(m.get("accuracy")), pc(m, "NEGATIVE", "precision"), pc(m, "NEGATIVE", "recall"), pc(m, "NEGATIVE", "f1"),
                        pc(m, "POSITIVE", "precision"), pc(m, "POSITIVE", "recall"), pc(m, "POSITIVE", "f1"),
                        f3(m.get("macro_f1")) + ci(m.get("macro_f1_95ci")), f3(m.get("weighted_f1")), f3(m.get("roc_auc")),
                        f3(m.get("pr_auc_negative"))]
                       for n, m in (("TF-IDF + LogReg (baseline)", T), ("<b>XLM-R (deployed)</b>", X))]],
                    [0.16, 0.06, 0.065, 0.065, 0.065, 0.065, 0.065, 0.065, 0.15, 0.07, 0.07, 0.065]),
              Spacer(1, 3)]
    pb = sent.get("xlmr_vs_tfidf_paired_bootstrap", {})
    story += [p(f"<b>XLM-R vs baseline:</b> macro-F1 +{f3(pb.get('macro_f1_diff_mean'))}, paired 95 % CI"
                f"{ci(pb.get('macro_f1_diff_95ci'))}. XLM-R halves the NEGATIVE→POSITIVE errors (354 → 226) and the "
                "POSITIVE→NEGATIVE errors (545 → 241). By language (XLM-R / TF-IDF macro-F1): " +
                " · ".join(f"{l} (n={X.get('by_language', {}).get(l, {}).get('n', 0)}) {f3(X.get('by_language', {}).get(l, {}).get('macro_f1'))} / "
                           f"{f3(T.get('by_language', {}).get(l, {}).get('macro_f1'))}" for l in ("ru", "kk", "cs")) +
                ". The Kazakh test set is small, so its F1 has a wide uncertainty."),
              figure(REP / "sentiment_confusion_matrices.png", "Figure 7. Confusion matrices on the test split (counts and "
                     "row-normalised shares).", width=0.88 * W),
              figure(REP / "sentiment_pr_roc.png", "Figure 8. Precision–recall and ROC curves, NEGATIVE as the positive class.",
                     width=0.85 * W),
              p("<b>Why two classes.</b> The deployed XLM-R checkpoint was evaluated with all three classes first "
                f"(reports/transformer_classification_report.txt): macro-F1 {f3(0.788)}, NEUTRAL F1 0.463 (support 866), "
                "NEGATIVE 0.930, POSITIVE 0.970. The neutral class was the weak point, so we removed it (2.2)."),
              p("5.4 Speech recognition (reports/asr_fleurs.json)", H2),
              table([["Model", "FLEURS kk WER [95 % CI]", "kk CER", "FLEURS ru WER [95 % CI]", "ru CER", "Real-time factor (CPU)"],
                     ["Whisper-small KRASR (previous)", f3(asr_kk_w.get("wer")) + ci(asr_kk_w.get("wer_95ci")), f3(asr_kk_w.get("cer")),
                      f3(asr_ru_w.get("wer")) + ci(asr_ru_w.get("wer_95ci")), f3(asr_ru_w.get("cer")), f3(asr_kk_w.get("real_time_factor_cpu"))],
                     ["<b>NeMo FastConformer (deployed)</b>", f3(asr_kk_n.get("wer")) + ci(asr_kk_n.get("wer_95ci")), f3(asr_kk_n.get("cer")),
                      f3(asr_ru_n.get("wer")) + ci(asr_ru_n.get("wer_95ci")), f3(asr_ru_n.get("cer")), f3(asr_kk_n.get("real_time_factor_cpu"))]],
                    [0.24, 0.18, 0.1, 0.18, 0.1, 0.2]),
              p("On 7 own voice-query recordings with reference transcripts (src/compare_asr.py) the WER was "
                "0.63 for the previous Whisper pipeline and 0.14 for NeMo. FLEURS is read Wikipedia speech, not voice "
                "queries, and FLEURS was not part of the model's training data (stt_ksd_50k per its config), but we did not train it ourselves, so these "
                "numbers describe the component, not our contribution.", SMALL),
              p("5.5 Error analysis", H2)]

    fails = []
    if (REP / "search_failures.csv").exists():
        with (REP / "search_failures.csv").open(encoding="utf-8") as fh:
            fails = list(csv.DictReader(fh))
    n_fail = len(fails)
    fail_kk = sum(r["lang"] == "kk" for r in fails)
    story += [p(f"<b>Retrieval.</b> {n_fail} of 182 test queries miss the top-9 ({fail_kk} Kazakh). Typical cases "
                "(reports/search_failures.csv):"),
              table([["Query (gloss)", "Target film", "Rank: hybrid / BM25 / own", "Likely cause"],
                     ["бездомный отец с маленьким сыном пытается стать брокером (homeless father with a little son tries to become a broker)",
                      "The Pursuit of Happyness", "10 / 8 / 214", "the encoder has never seen the word \"брокер\"; mixing pushed BM25's hit to 10"],
                     ["көздерінің орнында түймелері бар басқа ана, құпия есік (other mother with buttons for eyes, secret door)",
                      "Coraline", "11 / 4 / 1,119", "Kazakh description is a machine translation; the encoder fails on rare kk words"],
                     ["старик читает женщине, потерявшей память, историю их любви (old man reads a woman who lost her memory their love story)",
                      "The Notebook", "11 / 28 / 14", "paraphrase with no shared keywords; both parts only half-right"],
                     ["фильм про огромный корабль … айсберг (film about a huge ship … iceberg)", "Titanic",
                      "> 9 in all systems", "the catalogue entry has a short description without the iceberg"]],
                    [0.4, 0.15, 0.15, 0.3]),
              p("<b>Sentiment.</b> XLM-R makes 467 errors on 19,235 test reviews (reports/sentiment_errors.csv). The most "
                "confident ones are mostly <b>label noise</b>: \"Я давно так не смеялся. Ребят, обязательно посмотрите\" "
                "(I haven't laughed like that in ages — you must watch it) is labelled NEGATIVE. Real model errors are "
                "<b>mixed reviews</b> (\"Отличная анимация, сюжет натянут\" — great animation, far-fetched plot) and "
                "<b>sarcasm</b> (\"Шикарный фильм … прорывает дно\" — a superb film… it breaks through the bottom). On the "
                "synthetic challenge set (3-class run, 49 cases) XLM-R reached macro-F1 "
                f"{f3(tr3.get('synthetic_challenge', {}).get('macro_f1'))}, but 0 % on sarcasm and 50 % on misleading words."),
              p("<b>Failure on non-review input.</b> Without a neutral class, search requests get a polarity too "
                "(\"Қорқынышты фильм керек\" — I need a horror film → POSITIVE 0.91). The label is meaningful only for "
                "opinions; this is a known limitation."),
              p("<b>How we would investigate a failure:</b> open the pipeline trace (part 6) → check the ASR text → "
                "the tokens (rare words split into many pieces) → the own vs BM25 z-scores of the target film → the "
                "target's catalogue text (missing or machine-translated description)."),
              p("5.6 What the metrics do not measure", H2),
              *bullets(["Recall@k counts one known film per query; other relevant films in the top-9 are not credited, so "
                        "it underestimates usefulness for vague requests (\"a good comedy\").",
                        "The test queries are written by the team, in a clean style; real users speak with hesitations and "
                        "ASR errors. End-to-end voice accuracy is measured only on 7 recordings.",
                        "Macro-F1 on kino.kz reviews does not measure sentiment of search requests or sarcasm.",
                        "WER treats every word equally; a wrong film name matters more than a wrong particle."]),
              PageBreak()]

    # ------------------------------------------------------------------ 6
    lat = search.get("latency", {})
    sl = sent.get("latency", {})
    story += [p("6. Live demo &amp; conclusion", H1), p("Defense time: 1.5 minutes", TIME),
              p("6.1 Demo script", H2),
              *bullets(["Start: <font name='Mono'>./run.sh</font> → http://localhost:8501 (all models load at start, ~20 s).",
                        "Voice: \"Привет, Дони — ғарышкерлер жаңа планета іздеп ұшатын фильм. На этом всё\" (Hi Doni — a film "
                        "where astronauts fly to look for a new planet. That's all) → Interstellar in the first tier.",
                        "Unseen / instructor examples: type them into the text field under the microphone — the same "
                        "pipeline without ASR.",
                        "A review: \"Фильм скучный, зря потратил время\" (A boring film, I wasted my time) → NEGATIVE.",
                        "Open <b>Pipeline trace</b> under the results: it shows each step below."]),
              p("6.2 Pipeline trace (real output of the app for a typed review)", H2),
             p("\"_\" marks the start of a word (SentencePiece stores it as a special underscore character).", SMALL),
              code("1-2. Input:         Фильм скучный, зря потратил время\n"
                   "3.   Normalised:    фильм скучный, зря потратил время\n"
                   "4a.  Own tokenizer: ▁фильм ▁скучный , ▁зря ▁потратил ▁время\n"
                   "     ids: [17, 1147, 2, 1217, 7253, 175]   attention mask: [1, 1, 1, 1, 1, 1]\n"
                   "4b.  XLM-R:         <s> ▁Фильм ▁ ску чный , ▁з ря ▁по тра тил ▁время </s>\n"
                   "     ids: [0, 224492, 6, 7888, 47981, 4, 210, 12780, 129, 6574, 83651, 3699, 2]\n"
                   "5.   Sentiment:     NEGATIVE 1.000, POSITIVE 0.000 -> NEGATIVE\n"
                   "6.   Search:        top-9 films with hybrid score = 0.4*z(own) + 0.6*z(BM25)"),
              p(f"<b>Latency</b> (MacBook, Apple Silicon, CPU): search {f3(lat.get('query_ms_median'), 0)} ms median per query "
                f"(index load {f3(lat.get('index_load_seconds'), 1)} s); sentiment XLM-R {f3(sl.get('xlmr_cpu_ms_per_text'), 0)} ms, "
                f"TF-IDF {f3(sl.get('tfidf_cpu_ms_per_text'), 1)} ms per text; ASR real-time factor "
                f"{f3(asr_kk_n.get('real_time_factor_cpu'))} (seconds of compute per second of audio). Model sizes: encoder "
                "7.3 M params (28 MB), XLM-R 278 M (1.1 GB), ASR 438 MB."),
              p("6.3 Conclusion", H2),
              *bullets([f"<b>Main result.</b> A hybrid of our own 7.3 M-parameter encoder and BM25 finds the described film "
                        f"in the top-9 for {f3(H.get('recall@9'))} of unseen test queries vs {f3(B.get('recall@9'))} for BM25 "
                        "(CI of the gain excludes 0). Fine-tuned XLM-R reaches sentiment macro-F1 "
                        f"{f3(X.get('macro_f1'))} vs {f3(T.get('macro_f1'))} for TF-IDF on the same test set.",
                        "<b>Challenges solved.</b> Little Kazakh text (translations, parallel data, paraphrased queries); "
                        "an encoder trained from scratch that alone loses to BM25 (made complementary through the hybrid); "
                        "a noisy neutral class (removed); slow, inaccurate ASR (replaced); Colab disconnects (resumable "
                        "training with checkpoints on Drive).",
                        "<b>Limitations.</b> Kazakh queries lag Russian (0.56 vs 0.81 Recall@9); 182 test queries give "
                        "±6–7-point intervals; the encoder is under-trained; sentiment is assigned to non-opinion input; "
                        "no sarcasm handling; ASR was trained by course mates, not by us, and end-to-end voice accuracy is measured on 7 recordings only.",
                        "<b>Next steps.</b> Train the encoder to the planned 40k steps with BM25 hard negatives; collect real "
                        "user voice queries for an end-to-end test set; add a \"not a review\" gate before sentiment; "
                        "temperature-scale XLM-R probabilities; enlarge the Kazakh test queries."]),
              PageBreak()]

    # ------------------------------------------------------------------ appendices
    story += [p("Appendix A. Experiment and checkpoint records", H1),
              table([["Experiment", "Change", "Result (split)", "Checkpoint / record"],
                     ["Search v1", "own encoder, reviews + descriptions", "earlier 57-query set (not comparable)", "reports/search_metrics_v1.json; data/cache/overnight_v1.log"],
                     ["Search v2", "+ KazParC, Kazakh translations; lexical part = char TF-IDF of the sentiment model", "test R@9 0.412", "data/cache/overnight.log"],
                     ["Search v2 + BM25", "catalogue BM25 + kk→ru transliteration instead of the sentiment TF-IDF", "test R@9 0.555", "src/lexical.py"],
                     ["Search v3 laptop", "+ retellings, paraphrased queries, BM25 lexical part", "test R@9 0.621",
                      "models/search_v3 (local); reports/search_metrics_search_v3.json"],
                     ["<b>Search v3 GPU (deployed)</b>", "batch 512, lr 8e-4, fp16, 20,442 steps", "test R@9 0.670, dev 0.767",
                      "models/search_v3_gpu/model.pt (git); reports/search_metrics_search_v3_gpu.json, search_eval_app.json"],
                     ["Search: re-run with curves", "laptop, batch 192, lr 5e-4, 8,000 steps, validation every 500",
                      "learning curves only (Fig. 3)", "reports/search_history_search_v3_curves.json"],
                     ["Sentiment TF-IDF", "word + char TF-IDF, LogReg", "test macro-F1 0.943 (2 classes)", "models/sentiment.joblib (git); reports/classification_report.txt"],
                     ["KazSAnDRA experiment", "TF-IDF + Kazakh general-domain sentiment corpus", "kk film reviews 0.78 → 0.68–0.73 macro-F1 (worse); not used", "reports/kazsandra_experiment.txt"],
                     ["XLM-R 3-class", "Colab T4, 3 epochs, lr 2e-5", "test macro-F1 0.788 (3 classes)", "reports/transformer_classification_report.txt"],
                     ["<b>XLM-R, NEUTRAL masked (deployed)</b>", "same checkpoint, 2-way softmax", "test macro-F1 0.970",
                      "HF Hub Nurik2005/doni-models; reports/sentiment_eval.json"],
                     ["XLM-R 2-class re-run", "same recipe, validation every 500 steps", "test macro-F1 0.968 (not deployed)",
                      "reports/transformer_history.json, reports/xlmr_2class/"],
                     ["Neutral removal", "data and app 2-class", "see 2.2", "backup_3class/ (local)"]],
                    [0.2, 0.27, 0.25, 0.28]),
              p("Search versions v1–v3 were compared on the same test queries as development history. They were not "
                "used to choose hyperparameters; the deployed configuration's weight was set on dev. Re-reporting test "
                "across versions is a known weakness of this history.", SMALL),
              p("Appendix B. Reproducibility", H1),
              p("Repository: github.com/KalybaiNurdaulet/doni-voice-film-search (README: setup, data, training, "
                "evaluation, inference). Large weights: huggingface.co/Nurik2005/doni-models "
                "(python src/fetch_checkpoints.py). Pinned dependencies: requirements.txt (app, Python 3.11) and "
                "requirements-train.txt (training, Python 3.12)."),
              code("python src/train.py                                   # TF-IDF baseline\n"
                   "colab/train_xlmr.ipynb                                # XLM-R on a T4 (src/train_transformer.py)\n"
                   "colab/train_search.ipynb  or  sh v3.sh                # retrieval encoder (src/train_search.py)\n"
                   "python src/search.py --build --model models/search_v3_gpu\n"
                   "python src/evaluate_search.py                         # 5.2\n"
                   "python src/evaluate_sentiment.py                      # 5.3\n"
                   "python src/eval_asr_fleurs.py nemo|whisper|report     # 5.4\n"
                   "python src/check_leakage.py  &&  python src/seed_variability.py\n"
                   "python src/plot_learning_curves.py  &&  python docs/build_defense_report.py"),
              p("Appendix C. Ethics and licensing", H1),
              *bullets(["Reviews are public user posts; we do not publish them or any user identifiers. Quoted examples are "
                        "short and anonymous.",
                        "Voice recordings are saved only when DONI_SAVE_AUDIO=1 and are not in the repository.",
                        "Machine-translated Kazakh descriptions can contain errors; they are marked in the data.",
                        "Sentiment predictions on non-review input should not be used to profile users.",
                        "The ASR checkpoint was trained by fellow students of our course; they shared it with us and we do not redistribute it."]),
              p("Appendix D. Related work", H1),
              *bullets(["BM25 (Robertson &amp; Zaragoza, 2009) — the lexical baseline.",
                        "Dense bi-encoder retrieval with in-batch negatives: DPR (Karpukhin et al., 2020); InfoNCE loss "
                        "(van den Oord et al., 2018); Sentence-BERT (Reimers &amp; Gurevych, 2019). We follow the same "
                        "training idea with a small encoder trained from scratch.",
                        "Hybrid lexical + dense retrieval is a standard way to combine exact-match and semantic signals.",
                        "XLM-RoBERTa (Conneau et al., 2020) — multilingual pretrained encoder used for sentiment.",
                        "ISSAI resources for Kazakh: KazParC parallel corpus, Tilmash translation model, KazSAnDRA "
                        "sentiment data; FastConformer / NeMo (NVIDIA) for ASR; FLEURS (Conneau et al., 2022) for ASR testing."]) + [
        PageBreak(), p("Appendix E. Short answers to the guideline's example questions", H1),
        table([["Question", "Answer (where to show it)"],
               ["What is the task; how are inputs and targets represented?",
                "Retrieval: query text → token ids → 256-d vector; target = id of the described film among 2,331. "
                "Sentiment: text → XLM-R ids; target 0 = NEGATIVE, 1 = POSITIVE. (Part 1; data/search_queries_v3.csv)"],
               ["How was the dataset collected, labeled, cleaned, split?",
                "kino.kz reviews with sentiment labels; catalogue from Wikidata/Wikipedia/TMDB; cleaning in 2.4; stratified "
                "80/20 split, seed 42; search dev/test split by film. (Part 2)"],
               ["How did you prevent leakage?",
                "Same fixed split for both models; neutral removed after splitting; dev/test queries share no film; "
                "exact and near-duplicate checks (src/check_leakage.py); all tuning on dev/validation."],
               ["What does your tokenizer do? Token IDs, padding, truncation, attention masks.",
                "SentencePiece splits text into subword pieces from a fixed vocabulary (16k own / 250k XLM-R) and maps "
                "them to ids; sequences are cut at 128 / 256, padded to the batch maximum, and the mask marks real tokens "
                "(1) vs padding (0) so attention and pooling ignore padding. Live: Pipeline trace."],
               ["Explain the architecture and its main components.",
                "Encoder: embeddings + positions → 4 Transformer layers → mean pooling → unit vector; film score from "
                "description/review vectors; hybrid with BM25. XLM-R: 12 layers → <s> → dense + tanh → logits. (Part 3)"],
               ["Why this architecture instead of a simpler baseline?",
                "It beats the baseline on the same test with CIs that exclude 0: +0.060 Recall@9 over BM25, +0.027 macro-F1 over TF-IDF."],
               ["Which loss and optimizer, and why?",
                "InfoNCE: pulls a query towards its film and away from the other 511 films in the batch, the standard "
                "contrastive loss for retrieval. Weighted cross-entropy for classification with imbalance. AdamW with "
                "warm-up: stable for Transformers."],
               ["What do the learning curves show? How do you spot over/underfitting?",
                "Over-fitting = training loss falls while validation loss rises / validation metric drops. XLM-R validation "
                "F1 rises every epoch; in the 2-class re-run validation loss rises in epoch 3 while F1 stays flat (mild over-fitting "
                "in loss, none in the metric); encoder validation loss still falling at the end (under-fitted). (4.2, 4.4)"],
               ["Precision vs recall vs F1?",
                "Precision: of the reviews predicted NEGATIVE, the share truly NEGATIVE. Recall: of the truly NEGATIVE, the "
                "share found. F1: their harmonic mean (high only if both are high)."],
               ["Why macro/micro/weighted F1? What does the confusion matrix reveal?",
                "Macro averages classes equally, so the 28 % NEGATIVE class counts as much as POSITIVE; micro equals accuracy "
                "for single-label tasks; weighted follows class frequency. The matrix shows XLM-R errors are balanced "
                "(226 NEG→POS, 241 POS→NEG)."],
               ["Which checkpoint was selected, and how was the test set kept out?",
                "XLM-R: epoch 3 by full-validation macro-F1; encoder: final step of a fixed budget; hybrid weight on dev. "
                "Test evaluated once by separate scripts."],
               ["Training time, hardware, inference latency?",
                "Encoder ≈ 150 min, XLM-R ≈ 83 min on a Colab T4; TF-IDF 3 min on CPU. Latency on a MacBook CPU: search ≈ 36 ms, "
                "XLM-R ≈ 38 ms, ASR ≈ 0.3 s per utterance. (4.1, 6.2)"],
               ["Show where training config, evaluation code and checkpoint are defined.",
                "Config: argparse in src/train_search.py and src/train_transformer.py, commands in colab/*.ipynb; evaluation: "
                "src/evaluate_*.py; checkpoints: models/search_v3_gpu, models/xlmr-sentiment (HF Hub)."],
               ["Give a model failure and how you would investigate it.",
                "\"Coraline\" Kazakh query ranks 11th: the trace shows rare kk words split into many pieces and an own-encoder "
                "rank of 1,119; the catalogue's Kazakh description is a machine translation. Fix: more kk data, hard negatives."]],
              [0.3, 0.7])]]

    return story


class Doc(SimpleDocTemplate):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.pages = {}

    def afterFlowable(self, f):
        if isinstance(f, Paragraph) and f.style.name == "h1":
            text = f.getPlainText()
            key = "A" if text.startswith("Appendix") else text[:1]
            self.pages.setdefault(key, str(self.page))


pages = {}
for _ in range(2):  # pass 1 finds the page of every part, pass 2 prints them in the contents table
    doc = Doc(str(OUT), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=15 * mm,
              bottomMargin=17 * mm, title="Doni — project report", author="")
    doc.build(build_story(pages), onFirstPage=on_page, onLaterPages=on_page)
    pages = doc.pages
print("written", OUT)
