"""English project report for "Doni": docs/Doni_report_EN.pdf.

Requires reportlab (pip install reportlab). Charts: docs/make_charts_en.py (matplotlib) → docs/report_assets_en/.
Run: python docs/build_report_en.py
"""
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
ASSETS = DOCS / "report_assets_en"
FONTS = Path("/System/Library/Fonts/Supplemental")
pdfmetrics.registerFont(TTFont("Arial", str(FONTS / "Arial.ttf")))
pdfmetrics.registerFont(TTFont("Arial-Bold", str(FONTS / "Arial Bold.ttf")))
pdfmetrics.registerFont(TTFont("Arial-Italic", str(FONTS / "Arial Italic.ttf")))
pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold", italic="Arial-Italic")

INK, SUB, LINE, ACCENT, SOFT = (colors.HexColor(c) for c in ("#191919", "#5c5c5c", "#d9d9d9", "#257de0", "#f3f6fb"))
W = A4[0] - 40 * mm

base = dict(fontName="Arial", textColor=INK, alignment=TA_LEFT)
H1 = ParagraphStyle("h1", **{**base, "fontName": "Arial-Bold"}, fontSize=17, leading=21, spaceBefore=4, spaceAfter=8, keepWithNext=1)
H2 = ParagraphStyle("h2", **{**base, "fontName": "Arial-Bold"}, fontSize=12.5, leading=16, spaceBefore=10, spaceAfter=5, keepWithNext=1)
P = ParagraphStyle("p", **base, fontSize=10, leading=14.2, spaceAfter=6)
SMALL = ParagraphStyle("s", **{**base, "textColor": SUB}, fontSize=8.6, leading=11.5, spaceAfter=4)
CELL = ParagraphStyle("c", **base, fontSize=8.8, leading=11.6)
CELLB = ParagraphStyle("cb", **{**base, "fontName": "Arial-Bold"}, fontSize=8.8, leading=11.6)
BUL = ParagraphStyle("b", **base, fontSize=10, leading=14, leftIndent=12, bulletIndent=2, spaceAfter=2.5)
KPI_N = ParagraphStyle("kn", **{**base, "fontName": "Arial-Bold", "textColor": ACCENT}, fontSize=20, leading=23)
KPI_L = ParagraphStyle("kl", **{**base, "textColor": SUB}, fontSize=8.6, leading=11)


def p(text, style=P):
    return Paragraph(text, style)


def bullets(items):
    return [Paragraph(t, BUL, bulletText="•") for t in items]


def table(rows, widths, header=True, zebra=True):
    data = [[c if not isinstance(c, str) else Paragraph(c, CELLB if (header and r == 0) else CELL) for c in row]
            for r, row in enumerate(rows)]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1 if header else 0)
    style = [("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
             ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
             ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE)]
    if header:
        style += [("LINEBELOW", (0, 0), (-1, 0), 1, INK)]
    if zebra:
        style += [("BACKGROUND", (0, r), (-1, r), SOFT) for r in range(2 if header else 1, len(rows), 2)]
    t.setStyle(TableStyle(style))
    return t


def figure(name, caption, width=W):
    from PIL import Image as PILImage
    w, h = PILImage.open(ASSETS / name).size
    return KeepTogether([Image(str(ASSETS / name), width=width, height=width * h / w), p(caption, SMALL), Spacer(1, 4)])


def kpis(items):
    cells = [[Paragraph(n, KPI_N), Paragraph(l, KPI_L)] for n, l in items]
    t = Table([[Table([[c[0]], [c[1]]], colWidths=[W / len(items) - 8]) for c in cells]],
              colWidths=[W / len(items)] * len(items))
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), SOFT), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LINEAFTER", (0, 0), (-2, -1), 2, colors.white),
                           ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return t


PIPE = ParagraphStyle("pipe", **base, fontSize=7.8, leading=10)


def pipeline():
    steps = [("Voice", "browser, WAV 16 kHz"), ("Recognition", "NeMo FastConformer"),
             ("Command removal", "wake / stop phrases"),
             ("Sentiment", "XLM-RoBERTa"), ("Search", "own model + BM25"), ("Results", "9 films, 3 tiers")]
    row = []
    for i, (a, b) in enumerate(steps):
        row.append(Paragraph(f"<b>{a}</b><br/><font color='#5c5c5c' size='7'>{b}</font>", PIPE))
        if i < len(steps) - 1:
            row.append(Paragraph("<font color='#257de0'>→</font>", CELL))
    cw = (W - 5 * 5 * mm) / 6
    t = Table([row], colWidths=[cw if i % 2 == 0 else 5 * mm for i in range(len(row))])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE")] +
                          [("BOX", (i, 0), (i, 0), 0.8, ACCENT) for i in range(0, len(row), 2)] +
                          [("BACKGROUND", (i, 0), (i, 0), SOFT) for i in range(0, len(row), 2)] +
                          [("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                           ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
    return t


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Arial", 8)
    canvas.setFillColor(SUB)
    canvas.drawString(20 * mm, 12 * mm, "Doni: voice film search in Kazakh and Russian · project report")
    canvas.drawRightString(A4[0] - 20 * mm, 12 * mm, str(doc.page))
    canvas.restoreState()


story = []

# ---------- title ----------
story += [Spacer(1, 30 * mm),
          p("Project report", ParagraphStyle("t0", **{**base, "textColor": ACCENT}, fontSize=11, leading=14)),
          p("Doni: voice film search<br/>in Kazakh and Russian",
            ParagraphStyle("t1", **{**base, "fontName": "Arial-Bold"}, fontSize=24, leading=30, spaceAfter=10)),
          p("Speech recognition, sentiment analysis and plot-based film search. What we built, how and why, "
            "which problems we ran into and how we solved them.",
            ParagraphStyle("t2", **{**base, "textColor": SUB}, fontSize=11.5, leading=16, spaceAfter=18)),
          kpis([("0.670", "search Recall@9 on test<br/>(was 0.412)"),
                ("0.970", "sentiment macro-F1<br/>XLM-R, 2 classes"),
                ("0.14", "speech recognition WER<br/>(was 0.63)"),
                ("2,331", "films in the catalogue,<br/>40,193 texts in the index")]),
          Spacer(1, 14),
          p("November 2026", SMALL),
          PageBreak()]

# ---------- 1. Summary ----------
story += [p("1. Summary", H1),
          p("Doni is a voice assistant. The user says «Привет, Дони» (“Hi, Doni”), describes the film they want to "
            "watch (or shares a review) and finishes with «На этом всё» (“That’s all”). The assistant recognises "
            "speech in Kazakh, Russian or a mix of both, determines the sentiment of the phrase and picks 9 films "
            "from a catalogue of films released in cinemas in Kazakhstan and other CIS countries."),
          p("Main results:"),
          *bullets([
              "<b>Search</b>: Recall@9 on held-out queries rose from <b>0.412</b> to <b>0.670</b>. Our own model, "
              "trained from scratch, went from 0.049 to 0.363 on its own and now clearly helps lexical search.",
              "<b>Sentiment</b>: fine-tuned XLM-RoBERTa beats TF-IDF + LogReg on every slice. After removing the "
              "noisy neutral class, macro-F1 = <b>0.970</b> (TF-IDF: 0.943), 0.974 on Kazakh reviews.",
              "<b>Speech recognition</b>: switching from Whisper + KRASR to NeMo FastConformer cut WER from 0.63 to "
              "<b>0.14</b> and recognition time from 4.9 to 0.3 s.",
          ]),
          Spacer(1, 6),
          p("How the assistant works", H2),
          pipeline(),
          Spacer(1, 6),
          p("Sentiment and search run in parallel on the same recognised text. We trained or fine-tuned every model "
            "except ASR ourselves; the search model was trained entirely from scratch, tokenizer included.", SMALL),
          ]

# ---------- 2. Data ----------
story += [p("2. Data", H1),
          p("No ready-made film catalogue with Kazakh descriptions exists, so we built one from open sources. "
            "For sentiment we used the labelled kino.kz reviews."),
          table([
              ["Source", "What we took", "Size"],
              ["kino.kz reviews (data.parquet)", "text, language, user score, sentiment label", "100,502 reviews: ru 96,749, kk 2,639, cs 1,114"],
              ["TMDB API", "films released in CIS regions, ru/en/kk overviews, genres, keywords, reviews", "2,076 films, 4,817 reviews"],
              ["Wikidata + Wikipedia", "Kazakh films (Kazakhfilm studio, country = Kazakhstan), kk/ru/en plots", "318 Kazakh films, 1,572 Russian plots"],
              ["Tilmash (ISSAI, NLLB-1.3B)", "machine translation of overviews into Kazakh; back-translation for paraphrasing", "≈1,900 overviews, 6,667 queries"],
              ["KazParC", "parallel kk↔ru and kk↔en sentences for training search", "240,000 pairs"],
              ["Our own data", "evaluation queries with correct films; voice recordings with references; hard sentiment examples", "272 queries, 13 recordings, 161 examples"],
          ], [0.24, 0.46, 0.30]),
          Spacer(1, 6),
          p("After cleaning (concerts, duplicates, empty entries) the catalogue has <b>2,331 films</b>. 388 films have "
            "genuine Kazakh text; for the rest the overview was translated from English or Russian. 924 films were "
            "matched to kino.kz reviews. The app index holds 40,193 texts: overviews in three languages, plot chunks, "
            "short summaries and reviews."),
          p("Evaluation set for search", H2),
          p("To compare search versions fairly, we wrote 272 queries the way people actually say them: “a film where a "
            "boy finds a dragon”, «Маған соғыс туралы қайғылы фильм керек» (“I need a sad film about war”). "
            "142 are in Russian, 113 in Kazakh and 17 are mixed. The set is split into dev (90) and test (182) "
            "<b>by film</b>, so the same film never appears in both parts. All parameters were tuned on dev only; "
            "the numbers in this report are on test."),
          ]

# ---------- 3. ASR ----------
story += [p("3. Speech recognition", H1),
          p("The first version used Whisper small fine-tuned on Kazakh and Russian (KRASR). On our recordings it often "
            "distorted words («курустный» instead of «грустный», “sad”), was slow (about 5 s per phrase) and sometimes "
            "“made up” text after the speech ended. We compared it with NeMo FastConformer on the same recordings, "
            "read from the test phrase list."),
          figure("asr.png", "Fig. 1. Speech recognition on our recordings: word error rate (WER) and time per recording. "
                            "7 recordings with a reference transcript."),
          p("<b>Decision:</b> we switched to NeMo: 4.5× lower WER and 16× faster. The wake and stop phrases are cut out "
            "with regular expressions that account for typical recognition errors («Донни», «Тони», «прибет», "
            "«наэтом всё»). Everything after the stop phrase is discarded."),
          p("The evaluation uses only 7 recordings with a reference, so treat it as a rough indication, not a precise figure.", SMALL),
          ]

# ---------- 4. Sentiment ----------
story += [PageBreak(), p("4. Sentiment analysis", H1),
          p("Steps in order:"),
          table([
              ["Step", "What we did", "Result (macro-F1, kino.kz test)"],
              ["Baseline", "word (1–2) and character (2–5) TF-IDF + class-balanced logistic regression", "0.740 (3 classes)"],
              ["KazSAnDRA experiment", "added 180k Kazakh reviews of apps and products", "general Kazakh: 0.42 → 0.55, but Kazakh film reviews: 0.78 → 0.68–0.73. <b>Not used</b>"],
              ["XLM-RoBERTa", "fine-tuned xlm-roberta-base on a Colab GPU: 3 epochs, max_len 256, synthetic data ×5, logit offsets tuned on validation", "0.788 (3 classes), negative F1 0.930"],
              ["Removed the neutral class", "neutral reviews excluded from training, test and the interface", "XLM-R 0.970, TF-IDF 0.943"],
          ], [0.2, 0.47, 0.33]),
          Spacer(1, 8),
          figure("sentiment.png", "Fig. 2. TF-IDF + LogReg vs XLM-RoBERTa on the same test set "
                                  "(20,101 reviews with neutral, 19,235 without)."),
          p("Why we removed the neutral class", H2),
          *bullets([
              "Neutral reviews are only 4.3% (4,329 of 100,502), and their labels are noisy: “okay, watchable once” "
              "appears in the data both as neutral and as positive.",
              "Even XLM-R found neutral reviews poorly: F1 = 0.46 (TF-IDF: 0.38). This class dragged macro-F1 down "
              "more than anything else.",
              "In the app, search queries (“I want to watch a sad film”) were labelled “neutral 100%”. Formally "
              "correct, but useless to the user.",
          ]),
          p("<b>The cost:</b> the model can no longer say “there is no opinion here”. Search queries now get "
            "“positive” or “negative” with moderate confidence (e.g. 80%). The jump in macro-F1 from 0.79 to 0.97 "
            "comes mostly from removing the hardest class, not from the model getting smarter."),
          p("On the synthetic set of hard cases XLM-R handles negation (0.8), “unmet expectations” and mixed "
            "reviews (1.0), but <b>does not recognise sarcasm</b> (0.0).", P),
          ]

# ---------- 5. Search ----------
story += [PageBreak(), p("5. Film search", H1),
          p("Search is the hardest part of the project. The assignment required training the search model ourselves. "
            "We used a small transformer encoder (4 layers, 7.3M parameters) with our own SentencePiece tokenizer and "
            "trained it contrastively: texts about the same film should get close vectors, texts about different "
            "films distant ones. The final film score combines our model's score with the BM25 score."),
          figure("search_progress.png", "Fig. 3. How search accuracy grew: share of test queries whose correct film "
                                        "appears in the top 9."),
          p("What changed from version to version", H2),
          table([
              ["Version", "Change", "Recall@9 (test)"],
              ["v2", "own model + character TF-IDF taken from the sentiment model", "0.412"],
              ["v2 + BM25", "BM25 over the catalogue's own texts instead of the sentiment TF-IDF; Kazakh letters are "
                            "mapped to Russian ones (қ→к, ұ→у…), so «унады» and «ұнады» match", "0.555"],
              ["v3 (laptop)", "new data: full Kazakh translation, short summaries of long plots, 6,667 paraphrased "
                              "queries (ru→kk→ru); 8,000 steps on Apple MPS", "0.621"],
              ["v3 (GPU)", "same data, Colab T4: batch 512 instead of 192, fp16, 20,442 steps; hybrid weight 0.4 tuned on dev", "<b>0.670</b>"],
          ], [0.15, 0.68, 0.17]),
          Spacer(1, 8),
          figure("own_model_gpu.png", "Fig. 4. Our model without BM25: laptop vs GPU training. A larger batch gives "
                                      "more negative examples per step, so the model learns to tell films apart better."),
          figure("search_by_lang.png", "Fig. 5. Final model by query language. The hybrid beats each part on its own, "
                                       "most of all on Kazakh queries (+7 points over BM25)."),
          p("How the model answers real queries", H2),
          table([
              ["Query", "Top 3 films"],
              ["фильм где мальчик находит дракона (a film where a boy finds a dragon)", "Timur and the Dragon · How to Train Your Dragon · How to Train Your Dragon"],
              ["фильм про космос и чёрные дыры (a film about space and black holes)", "Space Dogs · <b>Interstellar</b> · The Martian"],
              ["Тарихи қазақ фильмі керек (I need a Kazakh historical film)", "Рассвет великой степи (no English title) · Makhambet · The Gift to Stalin"],
              ["Қорқынышты фильм керек (I need a horror film)", "Devil's Due · The Inhabitant · The Cycle"],
              ["фильм где корабль тонет после столкновения с айсбергом (a film where a ship sinks after hitting an iceberg)",
               "Jah Territory · Arrival · Incredibles 2: a <b>miss</b>, Titanic is in the catalogue but not in the top 3"],
          ], [0.48, 0.52]),
          ]

# ---------- 6. Problems ----------
story += [PageBreak(), p("6. Problems and how we solved them", H1),
          table([
              ["Problem", "Cause", "Solution", "Effect"],
              ["Overviews of very different length: long on Wikipedia, short on TMDB",
               "different sources", "plots are split into overlapping chunks; short summaries for 1,200 long plots; "
                                    "a film is scored by its best chunk, not the whole text",
               "checked: no bias towards long overviews"],
              ["Kazakh translation was cut off", "Tilmash translated only the first 6 sentences; 4 “original” Kazakh "
                                                 "overviews were garbage (a single word)", "retranslated in full", "62 films got full text"],
              ["Our model barely worked on real queries (0.049)",
               "trained on verbatim overview chunks, while people retell plots in their own words",
               "paraphrased queries via back-translation; some queries with character names removed",
               "0.049 → 0.363"],
              ["Lexical search handled Kazakh poorly", "TF-IDF taken from the sentiment model: vocabulary built from Russian reviews",
               "separate catalogue BM25 + transliteration of Kazakh letters", "0.412 → 0.555"],
              ["No fair way to compare versions", "only 57 queries, and parameters were tuned on them",
               "272 queries, dev/test split by film, tuning on dev only", "numbers can be trusted"],
              ["External Kazakh data hurt sentiment", "KazSAnDRA is product reviews, a different domain",
               "experiment recorded, data not used", "Kazakh film reviews: 0.78 kept"],
              ["Neutral class: F1 0.38–0.46, “neutral 100%” on queries",
               "4% of data, noisy labels", "class removed from data, training and the interface", "macro-F1 0.970"],
              ["XLM-R and large batches did not fit on the laptop", "no CUDA, little memory",
               "training in Google Colab (T4), checkpoints on Google Drive, resuming via --resume", "XLM-R and v3 GPU search trained"],
              ["Colab disconnected and showed no output for a long time", "session drops; output buffering in grep",
               "checkpoint every 1,000 steps, progress.json; grep --line-buffered", "training resumes where it stopped"],
              ["The laptop went to sleep during overnight training", "macOS sleep mode", "run under caffeinate", "overnight runs finish"],
              ["Whisper made errors and “made up” text", "model not built for mixed kk/ru speech",
               "switched to NeMo FastConformer + cut text after the stop phrase", "WER 0.63 → 0.14"],
              ["The app ran on the wrong model", "the XLM-R folder was nested; a silent fallback to TF-IDF kicked in",
               "fixed the path; the model name is shown in the interface", "the error is visible at once"],
          ], [0.22, 0.24, 0.34, 0.20]),
          ]

# ---------- 7. Decisions ----------
story += [p("7. Key decisions", H1),
          table([
              ["Decision", "Why", "Alternative we rejected"],
              ["Own search model from scratch, but in a hybrid with BM25",
               "our model understands paraphrasing and links languages; BM25 reliably catches titles and rare words; "
               "together they beat either alone (0.670 vs 0.363 and 0.604)",
               "a ready-made multilingual encoder (e5, LaBSE): not allowed by the assignment"],
              ["Translate the catalogue into Kazakh instead of a separate Kazakh model",
               "only 388 films have genuine Kazakh overviews", "search Russian texts only: Kazakh queries would rarely find anything"],
              ["Tune parameters on dev only", "otherwise test numbers are inflated", "tuning on all queries"],
              ["XLM-R instead of TF-IDF for sentiment", "better on every slice, especially Kazakh reviews and hard cases",
               "TF-IDF kept as a fallback: faster and needs no GPU"],
              ["Two sentiment classes instead of three", "the neutral class is small, noisy and useless in the interface",
               "relabel neutral reviews: expensive, unclear gain"],
              ["NeMo instead of Whisper", "more accurate and 16× faster on mixed speech", "fine-tune Whisper further"],
              ["Heavy training in Colab, the app runs locally", "a GPU is needed only for training; the app is fast on CPU",
               "run everything in the cloud"],
          ], [0.27, 0.43, 0.30]),
          ]

# ---------- 8. Limitations ----------
story += [p("8. Limitations and next steps", H1),
          *bullets([
              "<b>Kazakh queries</b> are found worse than Russian ones (Recall@9 0.56 vs 0.81): there is little "
              "Kazakh text, and most of it is machine-translated.",
              "<b>Our model is under-trained</b>: Colab stopped it at the time limit, at step 20,442 of 40,000. "
              "Resuming (--resume) should bring further gains.",
              "<b>Hard negatives</b>: add films that BM25 confuses with the correct one to training. This targets "
              "misses like Titanic directly.",
              "<b>Sentiment on queries</b>: show it only for phrases that look like reviews.",
              "<b>XLM-R</b>: retrain as a true two-class model (the script is ready), calibrate confidence "
              "(often 100% now), work on sarcasm separately.",
              "<b>Speech recognition</b> was evaluated on 7 recordings; a reliable estimate needs 50–100.",
          ]),
          Spacer(1, 8),
          p("How to reproduce", H2),
          p("Code, run commands and a description of every module are in the technical documentation "
            "(Doni_technical_documentation_EN.pdf and docs/TECHNICAL.md). The metrics behind this report are in "
            "<b>reports/</b> (search_metrics_search_v3*.json, transformer_*.json, classification_report.txt). Charts "
            "are built by docs/make_charts_en.py, this PDF by docs/build_report_en.py.", P),
          ]

doc = SimpleDocTemplate(str(DOCS / "Doni_report_EN.pdf"), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                        topMargin=18 * mm, bottomMargin=20 * mm, title="Doni: project report",
                        author="Doni project", subject="Voice film search in Kazakh and Russian")
doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
print("Done:", DOCS / "Doni_report_EN.pdf")
