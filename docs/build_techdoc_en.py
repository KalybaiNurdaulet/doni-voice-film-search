"""Detailed technical documentation for "Doni" (English): docs/Doni_technical_documentation_EN.pdf.

Requires reportlab (pip install reportlab). Charts: docs/make_charts_en.py → docs/report_assets_en/.
Run: python docs/build_techdoc_en.py
"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

DOCS = Path(__file__).resolve().parent
ASSETS = DOCS / "report_assets_en"
FONTS = Path("/System/Library/Fonts/Supplemental")
for name, file in [("Arial", "Arial.ttf"), ("Arial-Bold", "Arial Bold.ttf"), ("Arial-Italic", "Arial Italic.ttf"),
                   ("Mono", "Courier New.ttf"), ("Mono-Bold", "Courier New Bold.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(FONTS / file)))
pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold", italic="Arial-Italic")
pdfmetrics.registerFontFamily("Mono", normal="Mono", bold="Mono-Bold")

INK, SUB, LINE, ACCENT, SOFT, CODEBG = (colors.HexColor(c) for c in
                                         ("#191919", "#5c5c5c", "#d9d9d9", "#257de0", "#f3f6fb", "#f5f5f5"))
W = A4[0] - 40 * mm
base = dict(fontName="Arial", textColor=INK, alignment=TA_LEFT)
B = {**base, "fontName": "Arial-Bold"}
H1 = ParagraphStyle("h1", **B, fontSize=17, leading=21, spaceBefore=2, spaceAfter=8, keepWithNext=1)
H2 = ParagraphStyle("h2", **B, fontSize=12.5, leading=16, spaceBefore=10, spaceAfter=4, keepWithNext=1)
H3 = ParagraphStyle("h3", **{**B, "textColor": ACCENT}, fontSize=10.5, leading=14, spaceBefore=6, spaceAfter=3,
                    keepWithNext=1)
P = ParagraphStyle("p", **base, fontSize=9.8, leading=13.8, spaceAfter=5)
SMALL = ParagraphStyle("s", **{**base, "textColor": SUB}, fontSize=8.5, leading=11.3, spaceAfter=4)
CELL = ParagraphStyle("c", **base, fontSize=8.5, leading=11.2)
CELLB = ParagraphStyle("cb", **B, fontSize=8.5, leading=11.2)
BUL = ParagraphStyle("b", **base, fontSize=9.8, leading=13.6, leftIndent=12, bulletIndent=2, spaceAfter=2)
CODE = ParagraphStyle("code", fontName="Mono", fontSize=8, leading=10.4, textColor=INK)
TOC = ParagraphStyle("toc", **base, fontSize=10.5, leading=17)


def p(text, style=P):
    return Paragraph(text, style)


def bullets(items):
    return [Paragraph(t, BUL, bulletText="•") for t in items]


def code(text):
    t = Table([[Preformatted(text.strip("\n"), CODE)]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), CODEBG), ("LEFTPADDING", (0, 0), (-1, -1), 7),
                           ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return KeepTogether([t, Spacer(1, 5)])


def table(rows, widths, header=True):
    data = [[Paragraph(c, CELLB if (header and r == 0) else CELL) if isinstance(c, str) else c for c in row]
            for r, row in enumerate(rows)]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1 if header else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 3.5),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5), ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
          ("RIGHTPADDING", (0, 0), (-1, -1), 4.5), ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE)]
    if header:
        st.append(("LINEBELOW", (0, 0), (-1, 0), 1, INK))
    st += [("BACKGROUND", (0, r), (-1, r), SOFT) for r in range(2 if header else 1, len(rows), 2)]
    t.setStyle(TableStyle(st))
    return [t, Spacer(1, 6)]


def params(rows):
    """Parameter / value / comment table."""
    return table([["Parameter", "Value", "Comment"]] + rows, [0.30, 0.22, 0.48])


def figure(name, caption):
    from PIL import Image as PILImage
    w, h = PILImage.open(ASSETS / name).size
    return KeepTogether([Image(str(ASSETS / name), width=W, height=W * h / w), p(caption, SMALL), Spacer(1, 4)])


def note(text):
    t = Table([[Paragraph(text, CELL)]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), SOFT), ("LINEBEFORE", (0, 0), (0, -1), 2.5, ACCENT),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 6),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return [t, Spacer(1, 6)]


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Arial", 8)
    canvas.setFillColor(SUB)
    canvas.drawString(20 * mm, 12 * mm, "Doni · technical documentation")
    canvas.drawRightString(A4[0] - 20 * mm, 12 * mm, str(doc.page))
    canvas.restoreState()


S = []

# =====================================================================================================
# Title and contents
# =====================================================================================================
S += [Spacer(1, 32 * mm),
      p("Technical documentation", ParagraphStyle("t0", **{**base, "textColor": ACCENT}, fontSize=11, leading=14)),
      p("Doni: voice film search<br/>in Kazakh and Russian", ParagraphStyle("t1", **B, fontSize=24, leading=30, spaceAfter=10)),
      p("A complete description of the system: data collection and preparation, speech recognition, sentiment "
        "analysis, our own search model, hybrid search and the application. For every stage: how it works, which "
        "options were considered, what was chosen and why, with hyperparameters and metrics.",
        ParagraphStyle("t2", **{**base, "textColor": SUB}, fontSize=11.5, leading=16, spaceAfter=16)),
      p("As of 27 November 2026.", SMALL),
      Spacer(1, 14),
      p("Contents", H2)]
toc = ["1. System overview", "2. Stage 1. Data collection", "3. Stage 2. Translation into Kazakh",
       "4. Stage 3. Text normalisation and preparation", "5. Stage 4. Speech recognition",
       "6. Stage 5. Sentiment analysis", "7. Stage 6. Film search", "8. Application",
       "9. Hyperparameter tuning", "10. Problems and solutions", "11. Limitations and future work",
       "12. Reproduction", "Appendix A. Model, data and report files"]
S += [p(t, TOC) for t in toc]
S.append(PageBreak())

# =====================================================================================================
# 1. Overview
# =====================================================================================================
S += [p("1. System overview", H1),
      p("Doni is a voice assistant for choosing a film. How it works:"),
      *bullets([
          "the user presses the record button and says «Привет, Дони» (“Hi, Doni”) → a request or a review → "
          "«На этом всё» (“That’s all”);",
          "the browser sends the recording (WAV, 16 kHz, mono) to the Streamlit app;",
          "the speech recognition model turns audio into text (Kazakh, Russian or mixed speech);",
          "the wake and stop phrases are removed from the text;",
          "the sentiment model decides whether the phrase is positive or negative;",
          "hybrid search finds the 9 best-matching films and shows them in three tiers of 3: "
          "“best match”, “slightly less”, “a bit less again”.",
      ]),
      p("1.1 Components", H2),
      *table([
          ["Component", "Model / method", "Training", "Metric (test)"],
          ["Speech recognition", "FastConformer + TDT decoder (NeMo), 17 layers, d_model 512, BPE 1024 (ru+kk)",
           "trained by fellow students of our course; used as is", "WER 0.112 kk / 0.137 ru (FLEURS); 0.14 on own recordings"],
          ["Sentiment (main)", "XLM-RoBERTa base, 278M parameters", "fine-tuned on GPU (Colab T4), 3 epochs",
           "macro-F1 0.970 (2 classes)"],
          ["Sentiment (fallback)", "TF-IDF (words + characters) + logistic regression", "locally, ~3 min",
           "macro-F1 0.943 (2 classes)"],
          ["Own search model", "SentencePiece 16k + 4×256 transformer encoder, 7.3M parameters",
           "from scratch, contrastive, GPU, 20,442 steps", "Recall@9 0.363"],
          ["Lexical search", "BM25 over character 3–5-grams with kk→ru transliteration", "catalogue statistics",
           "Recall@9 0.604"],
          ["Hybrid search", "0.4·z(own) + 0.6·z(BM25)", "weight tuned on dev", "<b>Recall@9 0.670</b>"],
      ], [0.19, 0.37, 0.24, 0.20]),
      p("1.2 Technology stack", H2),
      *table([
          ["Area", "Tools"],
          ["Language, data", "Python 3.12, pandas, pyarrow, NumPy, SciPy"],
          ["Classical ML", "scikit-learn (TfidfVectorizer, CountVectorizer, LogisticRegression, metrics)"],
          ["Deep learning", "PyTorch (MPS on Mac, CUDA in Colab, fp16 mixed precision), Hugging Face transformers"],
          ["Tokenization", "SentencePiece (unigram)"],
          ["Speech recognition", "NVIDIA NeMo (ASRModel), previously faster-whisper"],
          ["Translation", "issai/tilmash (NLLB-1.3B fine-tuned by ISSAI for Kazakh)"],
          ["Data sources", "TMDB API, Wikidata SPARQL, MediaWiki API (kk/ru/en Wikipedia), KazParC"],
          ["Interface", "Streamlit ≥ 1.51, custom voice recording component (HTML/JS/CSS)"],
          ["GPU training", "Google Colab (NVIDIA T4), checkpoints on Google Drive"],
      ], [0.25, 0.75]),
      p("1.3 Environments", H2),
      p("NeMo and the training stack have conflicting dependency versions, so two conda environments are used:"),
      *table([
          ["Environment", "Purpose", "Key packages"],
          ["nemo", "running the app", "nemo_toolkit[asr], torch, transformers 5.x, streamlit"],
          ["p312", "data collection, translation, training, evaluation", "torch, transformers, sentencepiece, scikit-learn, matplotlib"],
      ], [0.15, 0.35, 0.50]),
      ]

# =====================================================================================================
# 2. Data collection
# =====================================================================================================
S += [p("2. Stage 1. Data collection", H1),
      p("No ready-made film catalogue with Kazakh descriptions exists, so the catalogue was built from open sources. "
        "Sentiment uses the existing labelled kino.kz review dataset."),
      p("2.1 Films released in CIS cinemas (src/collect_cis_films.py)", H2),
      p("Each step is cached in data/cache/, so collection resumes from where it stopped:"),
      *bullets([
          "<b>TMDB discover</b>: films with a theatrical release in the chosen regions, year by year, sorted by "
          "popularity, up to 500 pages per region and year;",
          "<b>TMDB per film</b>: ru/en/kk overviews, genres, keywords, IMDb ID, runtime, ratings and up to 10 reviews;",
          "<b>Wikidata</b>: finds Wikipedia articles by TMDB ID (property P4947), in batches of 100 IDs;",
          "<b>Wikipedia</b>: the «Сюжет / Сюжеті / Plot» section, or the article introduction if there is none.",
      ]),
      *params([
          ["Regions", "KZ, RU, BY, UZ, KG, AM, AZ, TJ", "Kazakhstan is sparse in TMDB (~100 films a year), so the union of CIS countries is used"],
          ["Years", "2000–2026", "--from-year / --to-year"],
          ["Release type", "2|3", "limited and wide theatrical release"],
          ["TMDB reviews", "up to 10 per film", "MAX_REVIEWS"],
          ["Parallel requests", "8 workers", "--workers; 5 retries on network errors"],
          ["Wikipedias for plots", "kk, ru (en optional)", "--wiki-langs"],
      ]),
      p("The “Kazakhstan only” option was rejected: TMDB has too few Kazakh releases. The union of regions gives "
        "the films actually shown in Kazakhstan, plus Russian and regional releases.", SMALL),
      p("2.2 Kazakh films (src/collect_kz_films.py)", H2),
      p("Films are selected with a SPARQL query to Wikidata: an instance of “film” (P31/P279* Q11424) whose "
        "country of origin is Kazakhstan (P495 = Q232) <b>or</b> whose studio is Kazakhfilm (P272 = Q2381773). The "
        "second condition catches Soviet films, whose country field says USSR. For each film we collect kk/ru/en "
        "titles, year, IMDb and TMDB IDs, short Wikidata descriptions, links to kk/ru/en Wikipedia articles and "
        "the plot from those articles."),
      p("2.3 kino.kz reviews (data.parquet)", H2),
      *table([
          ["Property", "Value"],
          ["Reviews", "100,502"],
          ["Films", "4,943"],
          ["Period", "September 2003 – July 2025"],
          ["Languages", "Russian 96,749 · Kazakh 2,639 · Czech 1,114"],
          ["Labels", "POSITIVE 68,858 (68.5%) · NEGATIVE 27,315 (27.2%) · NEUTRAL 4,329 (4.3%)"],
          ["Columns", "text, date, user, language, user score (x/10), label, film data "
                      "(titles, year, genre, director, runtime, age rating, country), annotator note"],
          ["Annotator notes", "“unmet expectation” 2,457, “one-timer or watchable” 2,220, “anticipation” 536, etc."],
      ], [0.25, 0.75]),
      p("Labels are strongly tied to the user score: 10/10 is almost always POSITIVE, 0–2/10 NEGATIVE.", SMALL),
      p("2.4 Additional data", H2),
      *table([
          ["Dataset", "Size", "Purpose"],
          ["KazParC (ISSAI)", "240,000 pairs (120,000 kk↔ru + 120,000 kk↔en)", "teaching our search model to link languages"],
          ["KazSAnDRA (ISSAI)", "180,000 Kazakh reviews of products and apps", "sentiment experiment (not used)"],
          ["data/synthetic.jsonl", "161 examples, 15 types of hard cases", "hard sentiment examples: sarcasm, negation, “watchable once”…"],
          ["data/search_queries_v3.csv", "272 queries with correct films", "search evaluation (dev 90 / test 182)"],
          ["data/asr_test_phrases.txt, asr_references.csv", "16 phrases, 13 reference recordings", "speech recognition evaluation"],
      ], [0.27, 0.33, 0.40]),
      p("2.5 Final catalogue", H2),
      *table([
          ["Measure", "Value"],
          ["Collected", "2,076 CIS-release films + 318 Kazakh films (partly overlapping)"],
          ["Removed during cleaning", "7 (concerts; short clips without a description; entries with no text and no ratings)"],
          ["<b>In the catalogue</b>", "<b>2,331 films</b>"],
          ["Russian Wikipedia plots", "1,572"],
          ["Matched to kino.kz reviews", "924 films"],
          ["TMDB reviews", "4,817"],
          ["Films with reviews (kino.kz + TMDB)", "1,398"],
          ["Kazakh text: original", "388 (kk Wikipedia, Kazakh TMDB overview)"],
          ["Kazakh text: translated from English / Russian", "1,795 / 75"],
          ["No Kazakh text", "136"],
          ["Texts in the app index", "40,193 (overviews, plot chunks, summaries, reviews)"],
      ], [0.42, 0.58]),
      ]

# =====================================================================================================
# 3. Translation
# =====================================================================================================
S += [PageBreak(), p("3. Stage 2. Translation into Kazakh", H1),
      p("Only 388 of 2,331 films have genuine Kazakh text. For Kazakh queries to find films, the overviews of the "
        "remaining films were translated into Kazakh."),
      p("3.1 Choosing a translator", H2),
      *table([
          ["Option", "Pros", "Cons", "Decision"],
          ["Online translators (Google etc.)", "quality", "paid or rate-limited; not reproducible locally", "no"],
          ["NLLB-200 (base)", "open, many languages", "noticeably weaker on Kazakh", "no"],
          ["<b>issai/tilmash</b>", "NLLB-1.3B fine-tuned by ISSAI specifically for Kazakh; runs locally on MPS",
           "slower on CPU", "<b>yes</b>"],
      ], [0.22, 0.28, 0.32, 0.18]),
      p("3.2 Rules (src/translate_kk.py)", H2),
      *bullets([
          "Genuine Kazakh text (kk Wikipedia article, Kazakh TMDB overview) is kept as is; only films without it are translated.",
          "The source language is chosen by priority <b>en → ru</b>: on a 20-film trial Tilmash translated en→kk "
          "more accurately than ru→kk.",
          "Text is split into sentences, each translated separately; translations are cached in data/cache/translate/.",
          "The origin of the text is stored in the text_kk_source column: original / mt_en / mt_ru.",
      ]),
      *params([
          ["Beam size (num_beams)", "4", "2 in prepare_v3 (faster, for summaries and queries)"],
          ["Max length", "256 tokens", "input and output; 200 in prepare_v3"],
          ["Batch size", "16", "24 in prepare_v3"],
          ["Sentences per overview", "6 (default)", "<b>this limit later turned out to be a problem</b>, see 3.3"],
          ["Device, precision", "MPS / CUDA, float16", "float32 on CPU"],
      ]),
      p("3.3 Problem and fix (src/prepare_v3.py, step 1)", H2),
      p("Data analysis showed that only the first 6 sentences of long overviews had been translated, and 4 “original” "
        "Kazakh overviews were garbage (a single word, e.g. «Шешес»). We retranslated overviews whose English "
        "original was longer than 6 sentences, the garbage originals (under 60 characters or fewer than 2 sentences) "
        "and empty ones. In total <b>62 films</b>, 121 sentences en→kk."),
      ]

# =====================================================================================================
# 4. Normalisation
# =====================================================================================================
S += [p("4. Stage 3. Text normalisation and preparation", H1),
      p("4.1 The problem of different overview lengths", H2),
      p("Wikipedia overviews are long: a full plot runs to thousands of characters. TMDB overviews are short: 1–3 "
        "sentences. Fed whole, long text is truncated at max_len (128 tokens) and scenes from the middle of the plot "
        "are lost, while short overviews carry little signal. Options considered:"),
      *table([
          ["Option", "Idea", "Decision"],
          ["Truncate everything to N characters", "simple, but most of the plot is lost", "no"],
          ["One vector for the whole text", "long text does not fit into 128 tokens", "no"],
          ["<b>Split into chunks</b>", "the plot is split into ~500-character chunks at sentence boundaries; a film has several "
                                       "vectors and is scored by its best chunk", "<b>yes</b>"],
          ["<b>Short summary</b>", "for long plots, a separate “short” document in the same format as TMDB overviews", "<b>yes</b> (v3)"],
          ["Weight by length", "an artificial correction without a clear rationale", "no"],
      ], [0.24, 0.58, 0.18]),
      p("We checked separately whether films with many chunks are favoured (they have more chances of a random "
        "match). The measurement showed no noticeable bias.", SMALL),
      p("4.2 Chunking and summaries", H2),
      *params([
          ["CHUNK_CHARS", "500", "target length of a plot chunk"],
          ["MAX_CHARS", "600", "hard limit on any document's length"],
          ["MAX_CHUNKS", "4 (v2) → 12 (v3)", "how many chunks to take from one plot"],
          ["Chunk overlap", "1 sentence (v3)", "an event on a chunk boundary is not lost"],
          ["Min chunk length", "40 characters", "shorter chunks are dropped"],
          ["Summary: which plots", "longer than 800 characters", "1,200 films"],
          ["Summary: length", "≈ 450 characters", "SUMMARY_CHARS"],
      ]),
      p("The summary is extractive: text is split into sentences of at least 25 characters, and a character TF-IDF "
        "(char_wb, 3–5) is built over them. Each sentence is scored by its closeness to the text's “centre” (the mean "
        "vector). The first sentence (the setup) is always kept, then the most central ones are added while they fit "
        "into 450 characters. Sentences are output in their original order. The summary is translated into Kazakh "
        "with Tilmash (4,171 sentences ru→kk, ~27 minutes on MPS)."),
      p("4.3 Film documents", H2),
      p("Each film has a set of documents, each encoded separately:"),
      *bullets(["ru and kk summary (v3);", "TMDB ru / en overviews and the Kazakh text;",
                "ru / en / kk Wikipedia plot chunks;",
                "a meta document: kk/ru/en titles + genres + keywords;",
                "kino.kz and TMDB reviews (at least 30 characters, truncated to 600)."]),
      p("4.4 Text cleaning", H2),
      *table([
          ["Operation", "Where", "Why"],
          ["Unicode NFC", "all texts", "identical letters with different encodings become one"],
          ["Removing «(англ. …)», «(каз. …)» etc.", "Wikipedia", "language notes in plots are noise"],
          ["Latin i → Kazakh і inside Cyrillic words", "all texts, queries", "a frequent substitution when typing"],
          ["Removing links, HTML, Markdown", "TMDB reviews", "markup confuses the model"],
          ["Lowercase, ё→е", "tokenizer, BM25", "smaller vocabulary"],
          ["kk→ru transliteration (ә→а, ғ→г, қ→к, ң→н, ө→о, ұ→у, ү→у, һ→х, і→и)", "BM25; 15% of training pairs", "Kazakh is often typed with Russian letters"],
          ["Removing filler phrases from queries", "the query before search", "«хочу посмотреть» (“I want to watch”), «найди мне» (“find me”), «көргім келеді», «маған … керек» say nothing about the film"],
      ], [0.36, 0.22, 0.42]),
      p("4.5 Matching to kino.kz", H2),
      p("kino.kz reviews are tied to their own film IDs. Matching uses the normalised title (ru, en or original; "
        "“Matrix, The” → “the matrix”) and the year: the kino.kz year may be 0–15 years later (re-releases) or 1 year "
        "earlier. The candidate closest in year is chosen. 924 films were matched."),
      ]

# =====================================================================================================
# 5. ASR
# =====================================================================================================
S += [PageBreak(), p("5. Stage 4. Speech recognition", H1),
      p("5.1 Options considered", H2),
      *table([
          ["Option", "Description", "Result"],
          ["Whisper small", "OpenAI multilingual model via faster-whisper", "not fine-tuned for Kazakh; replaced by a fine-tuned version"],
          ["Whisper + KRASR", "Whisper small fine-tuned on Kazakh and Russian (models/whisper-kk-ru-small)",
           "WER 0.63, 4.9 s per recording; sometimes “makes up” text after the speech ends"],
          ["<b>NeMo FastConformer-TDT</b>", "a model for Russian and Kazakh (model_50000.nemo)",
           "<b>WER 0.14, 0.3 s per recording</b>: in use"],
      ], [0.22, 0.45, 0.33]),
      p("5.2 The NeMo model (trained by fellow students of our course; values below are read from its config)", H2),
      *params([
          ["Encoder", "FastConformer", "ConformerEncoder, dw_striding subsampling ×8"],
          ["Layers / d_model / heads", "17 / 512 / 8", "ff_expansion 4, convolution kernel 9"],
          ["Decoder", "TDT (Token-and-Duration Transducer)", "RNN-T predictor (1 layer) + joint 640; auxiliary CTC"],
          ["Tokenizer", "SentencePiece unigram, 1,024", "shared for Russian and Kazakh"],
          ["Features", "80 mel filters", "25 ms window (hann), 10 ms stride, n_fft 512, 16 kHz"],
          ["Augmentation", "SpecAugment", "2 frequency masks, 10 time masks"],
          ["Dropout", "0.1", "pre-encoder, attention, layers"],
          ["Optimizer (their run)", "AdamW, lr 3e-5", "betas (0.9, 0.98), weight_decay 0.001"],
          ["Schedule (their run)", "CosineAnnealing", "300 warmup steps, min_lr 1.5e-6, 50,000 steps"],
          ["Training data (their run)", "stt_ksd_50k", "recordings of 0.8–10 s"],
          ["Loss", "TDT, fastemit λ = 0.001", ""],
      ]),
      p("5.3 Integration into the app", H2),
      *bullets([
          "The model is loaded once (st.cache_resource) on CPU; recognition is model.transcribe() on a temporary WAV file.",
          "The browser recording component outputs WAV 16 kHz mono directly, the format the model was trained on.",
          "Wake and stop phrases are removed with regular expressions that account for typical recognition errors: "
          "the name «Дони» comes out as «Донни» or «Тони»; «привет» as «прибет» or «превет». "
          "Name pattern: <font face='Mono'>[дт][оаә]н+[иыяеуі]\\w{0,2}</font>.",
          "Everything after «На этом всё» (including «наэтом всё», «на том всё») is discarded: it may contain "
          "fragments of other speech or text “made up” by the model.",
          "With DONI_SAVE_AUDIO=1, recordings and transcripts are saved to recordings/ for evaluation.",
      ]),
      p("5.4 Evaluation", H2),
      p("The phrases from data/asr_test_phrases.txt were spoken through the app itself; references are in "
        "data/asr_references.csv. Both models are run on the same recordings (src/compare_asr.py, each in its own environment)."),
      figure("asr.png", "Fig. 1. WER and recognition time on 7 recordings with a reference."),
      *table([
          ["Reference", "Whisper + KRASR", "NeMo"],
          ["Найди мне, пожалуйста, грустный фильм на вечер<br/>(Please find me a sad film for tonight)",
           "Найди мне пожалуйста курустный фильм на весь Делай Тони (WER 0.57)",
           "а найди мне пожалуйста грустный фильм на вечер делай тони (WER 0.43)"],
          ["Найди мне, пожалуйста, грустный фильм на вечер",
           "Нади мне, пожалуйста, грустный фильм на вечер (0.14)", "найди мне пожалуйста грустн на вечер (0.29)"],
          ["(no reference, Kazakh)", "маған желайтын фильм толып берші", "маған жылайтын фильм тауып берші"],
      ], [0.30, 0.35, 0.35]),
      *note("WER = (substitutions + insertions + deletions) / number of reference words. The evaluation uses only "
            "7 recordings, so it is a rough indication, not a statistically reliable figure. A reliable estimate needs "
            "50–100 recordings."),
      p("<b>Public benchmark (FLEURS test, src/eval_asr_fleurs.py → reports/asr_fleurs.json).</b> 349 Kazakh and 344 "
        "Russian utterances, corpus WER after lower-casing and removing punctuation: NeMo 0.112 kk / 0.137 ru "
        "(95 % CI 0.099–0.128 / 0.125–0.151), previous Whisper-small KRASR 0.297 kk / 0.162 ru. On CPU NeMo needs "
        "≈ 0.3 s per utterance, Whisper ≈ 8 s. The NeMo model was trained by fellow students; we only measure it."),
      ]

# =====================================================================================================
# 6. Sentiment
# =====================================================================================================
S += [PageBreak(), p("6. Stage 5. Sentiment analysis", H1),
      p("6.1 Task and data split", H2),
      *bullets([
          "Input: a text (review or phrase); output: a sentiment class and probabilities.",
          "Originally 3 classes: NEGATIVE / NEUTRAL / POSITIVE. Since 26.11.2026: <b>2 classes</b> (see 6.6).",
          "Test: 20% of reviews, stratified by label, random_state = 42. The split is shared by TF-IDF and XLM-R, "
          "so the models are compared on the same reviews.",
          "For XLM-R, a further 10% of the training part is held out for validation.",
          "With two classes, neutral reviews are removed <b>after</b> the split, so the test set stays the same "
          "(20,101 reviews → 19,235 without neutral).",
      ]),
      p("6.2 Baseline: TF-IDF + logistic regression (src/train.py)", H2),
      *params([
          ["Preprocessing", "lowercase, ё→е, links removed", "clean_text"],
          ["Word features", "TF-IDF, 1–2-grams", "min_df 3, up to 200,000 features, sublinear_tf"],
          ["Character features", "TF-IDF char_wb, 2–5", "min_df 5, up to 300,000 features, sublinear_tf; robust to typos and Kazakh morphology"],
          ["Combination", "FeatureUnion", "words + characters"],
          ["Classifier", "LogisticRegression", "C = 4.0, class_weight = balanced, max_iter 2000"],
          ["Training time", "~3 min", "on a laptop, 76,938 reviews (2 classes)"],
      ]),
      p("6.3 Experiment: KazSAnDRA", H2),
      p("Kazakh reviews are scarce in the data (2.6%). We checked whether adding 180k Kazakh product and app reviews "
        "(KazSAnDRA) helps. macro-F1 on the same test sets:"),
      *table([
          ["Variant", "All", "ru", "kk (film)", "cs", "KazSAnDRA test", "Time"],
          ["<b>Baseline (kino.kz only)</b>", "<b>0.740</b>", "0.738", "<b>0.780</b>", "0.745", "0.417", "165 s"],
          ["+ KazSAnDRA 30k", "0.733", "0.734", "0.692", "0.692", "0.528", "203 s"],
          ["+ KazSAnDRA all", "0.727", "0.728", "0.684", "0.696", "0.529", "306 s"],
          ["+ all, weight 0.3", "0.735", "0.736", "0.708", "0.706", "0.546", "256 s"],
          ["+ all, kino-kk ×4", "0.730", "0.730", "0.729", "0.701", "0.528", "341 s"],
      ], [0.27, 0.09, 0.09, 0.12, 0.09, 0.16, 0.10]),
      p("<b>Conclusion:</b> KazSAnDRA improves “general” Kazakh (0.42 → 0.55) but <b>hurts Kazakh film reviews</b> "
        "(0.78 → 0.68–0.73): a different domain with different vocabulary. Not used in the final models."),
      p("6.4 XLM-RoBERTa (src/train_transformer.py)", H2),
      p("Options considered: TF-IDF (baseline), multilingual BERT, <b>XLM-RoBERTa base</b> (pre-trained on 100 "
        "languages including Kazakh, CommonCrawl), XLM-R large (too heavy for a T4 and for running the app on CPU). "
        "XLM-R base was chosen."),
      *params([
          ["Model", "xlm-roberta-base", "12 layers, hidden 768, 12 heads, vocabulary 250,002, ≈278M parameters"],
          ["Training data", "≈72,400 kino.kz reviews + synthetic ×5", "112 synthetic examples repeated 5 times; no English data"],
          ["Validation", "10% of the training part", "≈8,040 reviews"],
          ["Epochs", "3", "--epochs 3"],
          ["Learning rate", "2e-5", "AdamW, weight_decay 0.01"],
          ["Schedule", "linear warmup 6% → linear decay", "get_linear_schedule_with_warmup"],
          ["Batch size", "16", "batches grouped by text length (less padding)"],
          ["max_len", "256 tokens", "reviews are long; 128 would truncate a noticeable share"],
          ["Embeddings", "trained (--train-embeddings)", "frozen on Mac for speed; not on GPU"],
          ["Class weights", "(N / (K·n_k))<super>0.5</super>", "softened balancing, --weight-power 0.5"],
          ["Gradient clipping", "1.0", ""],
          ["Checkpoint selection", "best val macro-F1", "saved to Google Drive after every epoch"],
          ["Logit offsets", "tuned on validation", "grid: NEUTRAL −1…3, NEGATIVE −1…1, step 0.1 (3 classes); found NEG +0.1, NEU +0.6"],
          ["Hardware", "Google Colab, NVIDIA T4", "~1–1.5 h; resumed after disconnects via --resume"],
      ]),
      p("<b>Learning curves.</b> The deployed run logged only training loss. To show validation loss we re-ran the same "
        "recipe in Colab as a 2-class model with validation every 500 steps (src/train_transformer.py --eval-every 500 → "
        "reports/transformer_history.json). Validation loss is lowest (≈ 0.12) after epochs 1–2 and rises in epoch 3 while "
        "training loss keeps falling (mild over-fitting in loss); validation macro-F1 stays flat (0.9673 → 0.9677). Test "
        "macro-F1 of the re-run is 0.968, inside the CI of the deployed model (0.970), so the deployed model was kept.", P),
      figure("curves_xlmr.png", "Fig. XLM-R 2-class re-run: training / validation loss and validation macro-F1."),
      p("6.5 Results: 3 classes (test, 20,101 reviews)", H2),
      *table([
          ["Class", "TF-IDF: P / R / F1", "XLM-R: P / R / F1", "Support"],
          ["NEGATIVE", "0.878 / 0.901 / 0.889", "0.931 / 0.930 / <b>0.930</b>", "5,463"],
          ["NEUTRAL", "0.359 / 0.404 / 0.380", "0.451 / 0.476 / <b>0.463</b>", "866"],
          ["POSITIVE", "0.959 / 0.941 / 0.950", "0.971 / 0.968 / <b>0.970</b>", "13,772"],
          ["<b>macro-F1</b>", "0.740", "<b>0.788</b>", ""],
          ["Accuracy", "0.907", "<b>0.937</b>", ""],
          ["macro-F1: ru / kk / cs", "0.738 / 0.780 / 0.745", "0.786 / 0.819 / 0.811", "19,308 / 558 / 235"],
      ], [0.22, 0.28, 0.30, 0.20]),
      p("Synthetic set of hard cases (49 examples held out from training): share of correct XLM-R answers:", P),
      *table([
          ["Type", "XLM-R", "Type", "XLM-R"],
          ["plain review", "1.00", "negation", "0.80"],
          ["anticipation (“can’t wait”)", "1.00", "balanced", "0.67"],
          ["informational", "1.00", "niche", "0.50"],
          ["“watchable once”", "1.00", "misleading words", "0.50"],
          ["unmet expectations", "1.00", "<b>sarcasm</b>", "<b>0.00</b>"],
          ["mixed, overall + / −", "1.00 / 1.00", "<b>overall (macro-F1)</b>", "<b>0.85</b>"],
      ], [0.32, 0.18, 0.32, 0.18]),
      p("6.6 Removing the neutral class", H2),
      p("Reasons:"),
      *bullets([
          "neutral reviews are 4.3% and their labels are noisy: similar phrases (“okay, watchable once”) appear both "
          "as neutral and as positive;",
          "even the best model finds them poorly (F1 0.46), and this class drags macro-F1 down the most;",
          "in the app, search queries (“I want to watch a sad film”) were labelled “neutral 100%”: formally correct, but useless.",
      ]),
      p("What changed: neutral reviews are excluded from training and test (train.py, train_transformer.py); the "
        "“neutral” row and colour were removed from the interface. TF-IDF was retrained as a two-class model. XLM-R "
        "still uses its three-class weights: the app drops the NEUTRAL logit and computes softmax over the remaining "
        "two (class TransformerModel, field keep). For sklearn models the DropNeutral wrapper does the same. The old "
        "three-class version is saved in backup_3class/."),
      p("6.7 Results: 2 classes (test, 19,235 reviews)", H2),
      *table([
          ["Metric", "TF-IDF + LogReg", "XLM-R"],
          ["NEGATIVE: P / R / F1", "0.904 / 0.935 / 0.919", "0.956 / 0.959 / <b>0.957</b>"],
          ["POSITIVE: P / R / F1", "0.974 / 0.960 / 0.967", "0.984 / 0.983 / <b>0.983</b>"],
          ["<b>macro-F1</b>", "0.943", "<b>0.970</b>"],
          ["Accuracy", "0.953", "<b>0.976</b>"],
          ["macro-F1 ru (18,473)", "0.943", "0.970"],
          ["macro-F1 kk (534)", "0.906", "<b>0.974</b>"],
          ["macro-F1 cs (228)", "0.949", "1.000"],
      ], [0.40, 0.30, 0.30]),
      figure("sentiment.png", "Fig. 2. TF-IDF and XLM-R: three and two classes."),
      *note("The rise in macro-F1 from 0.79 to 0.97 comes mostly from removing the hardest class, not from a better "
            "model. The cost: phrases without an opinion (search queries) now get “positive” or “negative” with moderate confidence."),
      ]

# =====================================================================================================
# 7. Search
# =====================================================================================================
S += [PageBreak(), p("7. Stage 6. Film search", H1),
      p("Task: from a free-form description in Kazakh, Russian or a mix (“a film where a boy finds a dragon”, "
        "«Ғарыш туралы фильм керек», “I need a film about space”), find the right film among 2,331. The assignment "
        "requires training the search model ourselves, without ready-made pre-trained encoders."),
      p("7.1 Evaluation", H2),
      *bullets([
          "<b>Plot queries</b>: data/search_queries_v3.csv, 272 queries (ru 142, kk 113, mixed 13, kk typed in "
          "Russian letters 4), about 30 of them about Kazakh films. The dev/test split uses an md5 hash of the "
          "correct film's ID, so a film never appears in both parts. dev 90 / test 182.",
          "<b>Held-out reviews</b>: for 800 films with 3+ reviews, one review is hidden from training; the task is "
          "to find the film from the review.",
          "<b>Genre queries</b>: 20 queries («Қорқынышты бірдеңе көргім келеді», “chases, shoot-outs”); metric: "
          "share of films of the right genre in the top 9.",
          "<b>Metrics</b>: Recall@k is the share of queries whose correct film is in the top k (k = 1, 9); "
          "MRR is the mean of 1 / rank of the correct film.",
          "All parameters are tuned on dev only; reports show test.",
      ]),
      p("Versions v1–v2 were evaluated on an older set of 57 queries (data/search_test_queries.csv), on which their "
        "parameters were also tuned. Their numbers are therefore not directly comparable with the final ones.", SMALL),
      p("7.2 Own model: tokenizer", H2),
      *params([
          ["Type", "SentencePiece unigram", "trained on the project's texts"],
          ["Vocabulary size", "16,000", "--vocab"],
          ["Corpus", "up to 1.5M lines", "reviews, overviews, KazParC; Kazakh overviews ×4 plus their transliteration"],
          ["character_coverage", "0.9999", "so that Kazakh letters are not lost"],
          ["Special tokens", "pad = 0, unk = 1, no bos/eos", ""],
          ["Example", "қайғылы фильм көргім келеді", "→ ▁қайғылы ▁фильм ▁көр гі м ▁келеді"],
      ]),
      p("7.3 Own model: architecture", H2),
      *params([
          ["Embeddings", "tokens + learned positions", "dim 256, max_len 128"],
          ["Encoder", "TransformerEncoder, pre-norm", "4 layers, 4 heads, FFN 1024, dropout 0.1"],
          ["Pooling", "mean over non-padding tokens", "+ LayerNorm, L2-normalised vector"],
          ["Parameters", "7.3M", "of which ≈4.1M are vocabulary embeddings"],
          ["Similarity", "cosine (dot product)", "vectors are normalised"],
      ]),
      p("7.4 Own model: training", H2),
      p("Training is contrastive (like E5 / SimCSE): a batch holds N pairs (a<sub>i</sub>, b<sub>i</sub>), and the "
        "model must tell the “own” pair from the other N−1. The loss is symmetric InfoNCE:"),
      code("logits = (A · Bᵀ) / τ,   τ = 0.05\n"
           "loss   = ½ · [ CE(logits, diag) + CE(logitsᵀ, diag) ]\n"
           "pairs of the same film within a batch are masked (−1e4): they are not negatives"),
      p("Training pair types and their shares:"),
      *table([
          ["Code", "Pair", "v2", "v3"],
          ["rr", "review ↔ another review of the same film (films with more reviews sampled more often, weight √n)", "0.25", "0.15"],
          ["rd", "review ↔ film document", "0.17", "0.13"],
          ["dd", "document ↔ another document of the same film (other language, chunk, summary)", "0.12", "0.12"],
          ["par", "Kazakh sentence ↔ its translation (KazParC, random direction)", "0.18", "0.15"],
          ["gq", "templated genre query (ru / kk / en / mixed) ↔ document of a film of that genre", "0.12", "0.10"],
          ["pq", "plot fragment in a template like “I want to watch a film where …” ↔ another document of the same film", "0.16", "0.13"],
          ["para", "paraphrased query (back-translation ru→kk→ru) ↔ film document", "—", "0.22"],
      ], [0.08, 0.68, 0.12, 0.12]),
      p("Augmentations:"),
      *bullets([
          "15% of pairs: the Kazakh side is written in Russian letters (қ→к, ұ→у …);",
          "v3: in 50% of paraphrased queries and plot fragments, names are removed (capitalised words not at the start "
          "of the phrase, each kept with probability 20%): people rarely remember character names;",
          "v3: 30% of paraphrased queries are wrapped in a conversational template («бір фильм бар еді, онда …», “there was a film where …”).",
      ]),
      *params([
          ["Optimizer", "AdamW", "weight_decay 0.01, gradient clipping 1.0"],
          ["LR schedule", "linear warmup → cosine", "warmup = min(500, steps/10)"],
          ["Laptop (v3)", "batch 192, lr 5e-4, 8,000 steps", "Apple MPS, 0.92 s/step, 162 min"],
          ["Colab (v3 GPU)", "batch 512, lr 8e-4, fp16", "40,000 steps planned, stopped by the 150-min limit at step 20,442"],
          ["Time limit", "--max-minutes", "speed is measured over the first 100 steps to set how many steps fit"],
          ["Checkpointing", "every 1,000 steps", "model.pt + progress.json; resume with --resume"],
          ["KazParC pairs", "120,000 per language pair", "--parallel"],
          ["Paraphrased queries", "6,667 (ru 3,586, kk 3,081)", "data/v3_queries.jsonl"],
      ]),
      p("7.5 Paraphrased queries (src/prepare_v3.py, step 3)", H2),
      p("The main weakness of v2: the model was trained on verbatim overview chunks, while people describe films in "
        "their own words. The fix is back-translation. From each film's plot, 2 sentences of 40–220 characters that "
        "are not in the summary are taken. They are translated ru→kk (a Kazakh query for a Russian plot) and back "
        "kk→ru (the same meaning in different words). For films without a plot, one sentence of the Kazakh overview "
        "is translated into Russian. Example:"),
      code("source: Он пытается вспомнить, что произошло после Трои и почему он не может вернуться домой.\n"
           "        (He tries to remember what happened after Troy and why he cannot return home.)\n"
           "[kk]    Ол Троядан кейін не болғанын және неге үйге орала алмайтынын есіне түсіруге тырысады.\n"
           "[ru]    Она пытается вспомнить, что произошло после Трои и почему она не может вернуться домой."),
      p("7.6 Scoring a film by its documents (FilmIndex)", H2),
      code("score(film) = 0.6 · max(similarity to documents) + 0.4 · mean(two best reviews)\n"
           "up to 32 documents and 20 reviews per film; if one part is missing, the other is used"),
      p("7.7 Lexical part: BM25 (src/lexical.py)", H2),
      p("In v2 the lexical part used the character TF-IDF from the sentiment model. Its vocabulary and IDF were "
        "computed on Russian reviews, so Kazakh words were barely represented. From v2+ it is replaced by a separate "
        "BM25 over the catalogue texts."),
      *params([
          ["Analyzer", "char_wb, 3–5-grams", "robust to morphology and recognition errors"],
          ["k1 / b", "1.2 / 0.75", "standard BM25 values"],
          ["min_df", "2", ""],
          ["IDF", "log(1 + (N − df + 0.5) / (df + 0.5))", ""],
          ["Normalisation", "NFC, lowercase, ё→е, i→і, kk→ru transliteration", "identical for documents and queries"],
          ["Query", "binary n-gram vector", "dot product with the matrix = BM25 score"],
      ]),
      p("The Lexical class supports TF-IDF and BM25, word and character analysis, and transliteration on/off. "
        "<b>BM25 over character n-grams with transliteration</b> was chosen: character n-grams carry Kazakh "
        "morphology (suffixes) and recognition errors, and transliteration links «ұнады» and «унады». Replacing the "
        "sentiment TF-IDF with this BM25 raised hybrid Recall@9 from 0.412 to 0.555."),
      p("7.8 Hybrid", H2),
      code("score = w · z(own model) + (1 − w) · z(BM25)\n"
           "z(x)  = (x − mean) / std  over all films for the given query\n"
           "w tuned on dev: grid 0.0 … 1.0, step 0.1, criterion Recall@9 + 0.1 · MRR  →  w = 0.4"),
      p("7.9 Version history", H2),
      *table([
          ["Version", "What changed", "Recall@9 test"],
          ["v1", "first own model + TF-IDF; evaluated on held-out reviews: own 0.114, TF-IDF 0.194", "—"],
          ["v2", "catalogue cleaning, plot chunking, transliteration, KazParC, genre and plot queries", "0.412 (hybrid); own 0.049"],
          ["v2 + BM25", "catalogue BM25 instead of the sentiment TF-IDF", "0.555 (BM25 alone 0.566)"],
          ["v3, laptop", "full kk translation, summaries, paraphrased queries, chunk overlap, 12 chunks", "0.621"],
          ["<b>v3, GPU</b>", "batch 512, fp16, 20,442 steps; w = 0.4", "<b>0.670</b>"],
      ], [0.15, 0.62, 0.23]),
      figure("search_progress.png", "Fig. 3. Recall@9 on test queries by version."),
      p("7.10 Final metrics (models/search_v3_gpu)", H2),
      *table([
          ["Slice", "Own model", "BM25", "Hybrid"],
          ["dev: Recall@1 / @9 / MRR", "0.222 / 0.433 / 0.300", "0.456 / 0.711 / 0.544", "0.467 / <b>0.767</b> / 0.568"],
          ["test: Recall@1", "0.143", "0.385", "<b>0.429</b>"],
          ["test: Recall@9", "0.363", "0.604", "<b>0.670</b>"],
          ["test: MRR", "0.230", "0.465", "<b>0.518</b>"],
          ["test: Recall@9, Kazakh", "0.333", "0.493", "<b>0.560</b>"],
          ["test: Recall@9, Russian", "0.411", "0.758", "<b>0.811</b>"],
          ["Held-out reviews: Recall@9", "0.228", "0.269", "<b>0.366</b>"],
          ["Genre queries: precision@9", "0.528", "0.439", "<b>0.561</b>"],
      ], [0.34, 0.22, 0.22, 0.22]),
      figure("search_by_lang.png", "Fig. 4. Final model by query language."),
      p("7.11 Laptop vs GPU", H2),
      *table([
          ["", "Laptop (MPS)", "Colab T4"],
          ["Batch / lr", "192 / 5e-4", "512 / 8e-4"],
          ["Precision", "float32", "float16 (autocast + GradScaler)"],
          ["Steps", "8,000", "20,442"],
          ["Pairs seen in training", "1.5M", "10.5M"],
          ["Final loss", "2.29", "—"],
          ["Own model: Recall@9 test", "0.165", "<b>0.363</b>"],
          ["Hybrid: Recall@9 test", "0.621", "<b>0.670</b>"],
      ], [0.38, 0.31, 0.31]),
      figure("own_model_gpu.png", "Fig. 5. Own model without BM25: laptop vs GPU. A larger batch gives 511 "
                                  "negatives per example instead of 191, so the model learns to tell films apart better."),
      p("7.12 Examples", H2),
      *table([
          ["Query", "Top 3"],
          ["фильм где мальчик находит дракона<br/>(a film where a boy finds a dragon)", "Timur and the Dragon · How to Train Your Dragon · How to Train Your Dragon"],
          ["фильм про космос и чёрные дыры<br/>(a film about space and black holes)", "Space Dogs · <b>Interstellar</b> · The Martian"],
          ["Тарихи қазақ фильмі керек<br/>(I need a Kazakh historical film)", "Рассвет великой степи (no English title) · Makhambet · The Gift to Stalin"],
          ["Қорқынышты фильм керек<br/>(I need a horror film)", "Devil's Due · The Inhabitant · The Cycle"],
          ["Я хочу посмотреть фильм, где человек спрыгнул с моста в океан<br/>(a film where a man jumps off a bridge into the ocean)", "Captain Phillips · Life of Pi · 2012"],
          ["фильм где корабль тонет после столкновения с айсбергом<br/>(a film where a ship sinks after hitting an iceberg)", "<b>miss</b>: Titanic is in the catalogue but not in the top 3"],
      ], [0.50, 0.50]),
      ]

# =====================================================================================================
# 8. Application
# =====================================================================================================
S += [PageBreak(), p("8. Application (app.py)", H1),
      *table([
          ["Step", "Implementation"],
          ["Voice recording", "component assets/voice.html / voice.js (Streamlit components v2), WAV 16 kHz mono"],
          ["Recognition", "transcribe(): NeMo ASRModel.transcribe on a temporary file"],
          ["Command removal", "strip_commands(): WAKE_PHRASE / WAKE_NAME / STOP_PHRASE / STOP_WORD"],
          ["Empty request", "if nothing is left, a hint asks the user to say «Привет, Дони» and try again"],
          ["Sentiment", "XLM-R gets the original text, TF-IDF the cleaned (lowercased) text; "
                        "output: class, confidence, probability bars, model name"],
          ["Search", "find_movies(): at least 3 letters required; HybridSearch.search(top = 9)"],
          ["Results", "3 tiers × 3 cards: title, year, genres, overview (220 characters), number of reviews, "
                      "TMDB rating (if ≥ 20 votes); instead of a poster, a tile with the first letter in a fixed colour"],
          ["Caching", "models are loaded once (st.cache_resource)"],
          ["Model selection", "models/xlmr-sentiment/config.json exists → XLM-R, otherwise models/sentiment.joblib; "
                              "SEARCH_MODEL = models/search_v3_gpu"],
      ], [0.20, 0.80]),
      p("Run: <font face='Mono'>./run.sh</font> (Streamlit in the nemo environment, http://localhost:8501).", P),
      ]

# =====================================================================================================
# 9. Hyperparameters
# =====================================================================================================
S += [p("9. Hyperparameter tuning", H1),
      p("A full hyperparameter search was deliberately not performed. The bottleneck was the data (different "
        "overview lengths, incomplete translation, verbatim training queries), not model settings. Each data fix "
        "gave +5–20 points, while tuning learning rate or model size usually gives 1–2. In addition, one XLM-R run "
        "takes over an hour on a GPU. What was tuned:"),
      *table([
          ["What", "How", "On", "Result"],
          ["Hybrid weight w", "grid 0…1, step 0.1, criterion Recall@9 + 0.1·MRR", "dev (90 queries)", "0.5 (laptop), 0.4 (GPU)"],
          ["XLM-R logit offsets", "grid NEU −1…3, NEG −1…1, step 0.1 (3 cl.); NEG −2…2, step 0.05 (2 cl.)", "validation", "NEG +0.1, NEU +0.6"],
          ["XLM-R epochs", "best checkpoint by val macro-F1", "validation", "3 epochs"],
          ["Search training steps", "fit to the time limit from measured speed", "—", "8,000 / 20,442"],
          ["Search batch size", "192 → 512", "test (final comparison)", "512 better on every metric"],
          ["Lexical part", "sentiment TF-IDF → catalogue BM25", "test comparison of versions", "BM25, char 3–5, transliteration"],
          ["Translation source", "ru→kk vs en→kk on 20 films (manual)", "trial", "en→kk"],
          ["KazSAnDRA", "5 mixing variants", "test", "do not use"],
      ], [0.20, 0.38, 0.18, 0.24]),
      p("Not done: a small search over C and n-grams for TF-IDF + LogReg with cross-validation on the training part "
        "(planned). XLM-R already beats TF-IDF, so this does not affect the app.", SMALL),
      ]

# =====================================================================================================
# 10. Problems
# =====================================================================================================
S += [PageBreak(), p("10. Problems and solutions", H1),
      *table([
          ["Problem", "Cause", "Solution", "Effect"],
          ["Overviews of different length (Wikipedia / TMDB)", "different sources", "overlapping chunks, summaries, scoring by best chunk", "no length bias"],
          ["Kazakh translation was cut off", "only the first 6 sentences translated; 4 garbage “originals”", "full retranslation", "62 films fixed"],
          ["Own model useless on real queries (0.049)", "trained on verbatim chunks", "back-translation, name removal, templates", "0.049 → 0.363"],
          ["Lexical search did not understand Kazakh", "TF-IDF with a Russian review vocabulary", "catalogue BM25 + transliteration", "0.412 → 0.555"],
          ["Unfair evaluation", "57 queries, tuning on them", "272 queries, dev/test by film", "reliable numbers"],
          ["KazSAnDRA hurt film-domain Kazakh", "different domain", "not used", "0.78 kept"],
          ["Neutral class", "4%, noisy labels, useless in the interface", "removed", "macro-F1 0.970"],
          ["Laptop resources insufficient", "no CUDA", "Colab T4, checkpoints on Drive, --resume", "XLM-R and GPU search"],
          ["Colab disconnects, “silent” output", "session drops, grep buffering", "checkpoint every 1,000 steps; grep --line-buffered", "resume where it stopped"],
          ["Laptop went to sleep", "macOS sleep", "caffeinate", "overnight runs finish"],
          ["Whisper errors and “made-up” text", "mixed kk/ru speech", "NeMo + cut after the stop phrase", "WER 0.63 → 0.14"],
          ["App ran on the wrong model", "nested XLM-R folder, silent fallback to TF-IDF", "fixed path; model name shown in the interface", "error visible at once"],
          ["100% confidence on queries", "fine-tuned transformers are overconfident", "noted; plan: temperature calibration", "in progress"],
      ], [0.22, 0.24, 0.34, 0.20]),
      p("11. Limitations and future work", H1),
      *bullets([
          "Kazakh queries are found worse than Russian ones (0.56 vs 0.81): there is little genuine Kazakh text.",
          "The own model was trained for half the planned steps (20,442 of 40,000): continue with --resume.",
          "Hard negatives: add films that BM25 confuses with the correct one to training.",
          "Sentiment is computed for search queries too; it should be shown only for reviews.",
          "XLM-R: retrain as a two-class model (the script is ready), calibrate confidence, work on sarcasm.",
          "Speech recognition was evaluated on 7 recordings; 50–100 are needed.",
          "TF-IDF hyperparameter search (plan item 6).",
      ]),
      ]

# =====================================================================================================
# 12. Reproduction
# =====================================================================================================
S += [KeepTogether([p("12. Reproduction", H1),
      code("""PY=/opt/anaconda3/envs/p312/bin/python

# 1. data (TMDB_TOKEN in .env; everything is cached in data/cache/)
$PY src/collect_kz_films.py
$PY src/collect_cis_films.py
$PY src/translate_kk.py data/kz_films.parquet
$PY src/translate_kk.py data/cis_films.parquet

# 2. sentiment
$PY src/train.py                    # TF-IDF + LogReg
#    XLM-R: colab/train_xlmr.ipynb + colab/xlmr_bundle.zip -> models/xlmr-sentiment/

# 3. search
sh v3.sh                            # prepare_v3 -> train_search --data-v3 -> search --build
#    GPU: colab/train_search.ipynb + colab/search_bundle.zip -> models/search_v3_gpu/
$PY src/search.py --build --model models/search_v3_gpu

# 4. evaluation and launch
$PY src/train_search.py --eval-only --out models/search_v3_gpu
./run.sh""")]),
      p("If Colab disconnects: run cells 1–3 and the “b” cell (--resume). Training continues from the last "
        "checkpoint on Google Drive (MyDrive/doni/…)."),
      p("Appendix A. Model, data and report files", H1),
      *table([
          ["Path", "Contents"],
          ["model_50000.nemo", "speech recognition model (459 MB)"],
          ["models/xlmr-sentiment/", "XLM-R: config.json, model.safetensors (1.1 GB), tokenizer, logit_bias.json"],
          ["models/sentiment.joblib", "TF-IDF + LogReg, 2 classes"],
          ["models/search_v3_gpu/", "own model (model.pt, spm.model, config.json), hybrid.json, app index "
                                    "(app_index.npz, app_lex.npz, lexical.joblib, app_films.parquet)"],
          ["models/search_v3/, search_v2/", "previous search versions (for comparison)"],
          ["backup_3class/", "three-class sentiment: model, scripts, reports"],
          ["reports/search_metrics_search_v3_gpu.json", "all search metrics of the final model"],
          ["reports/transformer_*.{txt,json}", "XLM-R: 3 classes (Colab) and 2 classes"],
          ["reports/classification_report.txt, metrics_by_language.json", "TF-IDF, 2 classes"],
          ["reports/kazsandra_experiment.txt", "KazSAnDRA experiment"],
          ["docs/TECHNICAL.md", "short technical documentation (Russian)"],
          ["docs/Doni_report_EN.pdf", "project report (analysis, decisions, problems)"],
      ], [0.40, 0.60]),
      ]

doc = SimpleDocTemplate(str(DOCS / "Doni_technical_documentation_EN.pdf"), pagesize=A4, leftMargin=20 * mm,
                        rightMargin=20 * mm, topMargin=18 * mm, bottomMargin=20 * mm,
                        title="Doni: technical documentation", author="Doni project",
                        subject="Voice film search in Kazakh and Russian")
doc.build(S, onFirstPage=on_page, onLaterPages=on_page)
print("Done:", DOCS / "Doni_technical_documentation_EN.pdf")
