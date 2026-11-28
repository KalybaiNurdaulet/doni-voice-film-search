# Doni — voice film search for Kazakh and Russian

Doni is a voice assistant for a cinema catalogue. A user describes a film by voice in Kazakh, Russian or a
mix of both ("ғарышкерлер жаңа планета іздеп ұшатын фильм"), and Doni returns the nine best-matching films
from a catalogue of 2,331 films released in Kazakhstan and the CIS. It also shows the sentiment of what the
user said.

| NLP task | Input → output | Model used in the app | Baseline |
|---|---|---|---|
| Speech recognition (ASR) | 16 kHz mono WAV → text (kk / ru) | NeMo FastConformer-TDT (`model_50000.nemo`), **trained by fellow students of our course; used as is** | Whisper-small KRASR |
| Retrieval (main task) | query text → ranked list of films | Hybrid: own bi-encoder (7.3M params) + BM25 | BM25 alone |
| Sentiment classification | text → NEGATIVE / POSITIVE + confidence | XLM-RoBERTa-base, fine-tuned | TF-IDF + Logistic Regression |

We trained the retrieval encoder, the XLM-R fine-tune and the TF-IDF baseline. The ASR model was trained by fellow
students of our course; we use it as is and only evaluate it.

Full details: [project report](docs/Doni_report_EN.pdf) (structured like the defense: problem → data →
architecture → training → evaluation → demo) · [Russian translation](docs/Doni_report_RU.pdf) · [technical documentation](docs/Doni_technical_documentation_EN.pdf).

## Headline results (held-out test splits)

**Retrieval** — 182 hand-written test queries with a known target film
(`data/search_queries_v3.csv`, split = `test`). The hybrid weight (0.4) was chosen on the 90 `dev` queries.

| Model | Recall@1 | Recall@9 [95 % CI] | MRR | Recall@9 kk | Recall@9 ru |
|---|---|---|---|---|---|
| BM25 (baseline) | 0.385 | 0.610 [0.544, 0.681] | 0.465 | 0.507 | 0.758 |
| Own encoder | 0.143 | 0.363 [0.297, 0.434] | 0.230 | 0.333 | 0.411 |
| **Hybrid (app)** | **0.429** | **0.670 [0.604, 0.736]** | **0.519** | **0.560** | **0.811** |

Hybrid − BM25 Recall@9: +0.060, paired-bootstrap 95 % CI [0.016, 0.110].
Source: [reports/search_eval_app.json](reports/search_eval_app.json) (`src/evaluate_search.py`, the app's index).

**Sentiment** — 19,235 reviews (20 % stratified hold-out, `random_state=42`, neutral class removed).

| Model | Accuracy | Macro-F1 [95 % CI] | F1 NEG | F1 POS | ROC-AUC | PR-AUC (NEG) |
|---|---|---|---|---|---|---|
| TF-IDF + LogReg (baseline) | 0.953 | 0.943 [0.939, 0.947] | 0.919 | 0.967 | 0.990 | 0.978 |
| **XLM-R base (app)** | **0.976** | **0.970 [0.968, 0.973]** | **0.957** | **0.983** | **0.996** | **0.991** |

Source: [reports/sentiment_eval.json](reports/sentiment_eval.json) (`src/evaluate_sentiment.py`), confusion
matrices in [reports/sentiment_confusion_matrices.png](reports/sentiment_confusion_matrices.png).

**ASR** (model trained by fellow students, not by us) — FLEURS test, corpus WER: Kazakh 0.112, Russian 0.137
(previous Whisper-small KRASR: 0.297 / 0.162) ([reports/asr_fleurs.json](reports/asr_fleurs.json), `src/eval_asr_fleurs.py`). On 7 own voice queries:
Whisper-small KRASR 0.63 → NeMo 0.14.

## Repository layout

```
app.py                     Streamlit app: voice input → ASR → search + sentiment
assets/                    CSS and the browser voice widget (voice.js / voice.html)
src/
  collect_kz_films.py      catalogue: Kazakh films (Wikidata, Wikipedia, TMDB)
  collect_cis_films.py     catalogue: CIS theatrical releases (TMDB) + Wikipedia plots
  translate_kk.py          ru/en → kk translation of descriptions (Tilmash)
  prepare_v3.py            training pairs: retellings, paraphrased queries
  train_search.py          own bi-encoder: SentencePiece + Transformer, InfoNCE; evaluation
  lexical.py               BM25 over char n-grams with kk→ru transliteration
  search.py                builds the app index; HybridSearch used by the app
  train.py                 sentiment baseline: TF-IDF + LogReg
  train_transformer.py     sentiment: XLM-R fine-tuning
  experiment_kazsandra.py  experiment: adding KazSAnDRA (Kazakh reviews) to training
  compare_asr.py, eval_asr.py   ASR evaluation on own recordings (WER)
  eval_asr_fleurs.py       ASR evaluation on FLEURS test (WER, CER, CI, real-time factor)
  evaluate_search.py       test metrics of the app's search with bootstrap CIs, failures, latency
  evaluate_sentiment.py    test metrics of both sentiment models: P/R/F1, CM, ROC/PR-AUC, CIs, errors
  check_leakage.py         exact / near-duplicate checks between training and test data
  seed_variability.py      TF-IDF baseline over 4 random splits
  plot_learning_curves.py  learning curves from training logs and history.json files
  fetch_checkpoints.py     downloads the large weights from Hugging Face Hub
colab/                     notebooks for GPU training (search encoder, XLM-R)
data/                      evaluation sets and small samples (large data is not in git)
models/                    small checkpoints and configs (large weights are downloaded)
reports/                   metric files, classification reports, confusion matrix
docs/                      technical documentation, report, chart and PDF builders
run.sh, v3.sh              run the app / full search-training pipeline
```

## Setup

Two Python environments are used, because NeMo and the training stack have conflicting dependencies.

```sh
# app + evaluation (Python 3.11)
conda create -n nemo python=3.11 && conda activate nemo
pip install -r requirements.txt

# training + data preparation (Python 3.12)
conda create -n p312 python=3.12 && conda activate p312
pip install -r requirements-train.txt
```

Hardware used: MacBook (Apple Silicon, MPS) for the app, the TF-IDF baseline and the first search runs;
Google Colab GPU for the final search encoder and XLM-R.

## Model checkpoints

Small files are in the repository. Large weights are stored outside git:

| File | Size | In git | Where |
|---|---|---|---|
| `models/search_v3_gpu/model.pt`, `spm.model`, configs, `app_index.npz`, `lexical.joblib` | ~60 MB | yes | — |
| `models/search_v3_gpu/app_lex.npz` (BM25 matrix) | 122 MB | no | Hugging Face Hub |
| `models/xlmr-sentiment/model.safetensors` | 1.0 GB | no | Hugging Face Hub |
| `model_50000.nemo` (ASR, trained by fellow students) | 438 MB | no | shared with us by its authors (course mates); not redistributed — ask them for a copy |
| `models/sentiment.joblib` (TF-IDF baseline) | 18 MB | yes | — |

Large weights: [huggingface.co/Nurik2005/doni-models](https://huggingface.co/Nurik2005/doni-models).
Download them into place with:

```sh
python src/fetch_checkpoints.py
```

## Data

| Data | Size | In git | Source |
|---|---|---|---|
| Labelled reviews (`data.parquet`) | 100,502 reviews; ru 96,749 / kk 2,639 / cs 1,114; POS 68,858 / NEG 27,315 / NEU 4,329 | no | kino.kz user reviews from a public GitHub dataset repository; not copied into this repository |
| Film catalogue | 2,331 films with kk / ru / en descriptions | no | Wikidata, Wikipedia, TMDB API (needs `TMDB_TOKEN` in `.env`) |
| Search evaluation queries | 272 (dev 90 / test 182) | yes | written by the team, `data/search_queries_v3.csv` |
| Synthetic sentiment checks | `data/synthetic.jsonl` | yes | written by the team |
| ASR references | `data/asr_references.csv` | yes | transcripts of own recordings (audio not published) |

**Splits and leakage.** Sentiment: one stratified 80/20 split with `random_state=42`, shared by the
baseline and XLM-R; XLM-R takes a further 10 % of train as validation. 40 of 19,235 test reviews have an exact
copy and 135 (0.7 %) a near-duplicate (cosine ≥ 0.9) in train — short generic texts. Retrieval: test queries
are hand-written, split from dev by film, never used for training, and none is a near-duplicate of a training
query; the hybrid weight is selected on dev only. Details: [reports/leakage_check.json](reports/leakage_check.json).

## Reproduce

```sh
conda activate p312

# 1. Catalogue (slow, cached in data/cache/)
python src/collect_kz_films.py
python src/collect_cis_films.py
python src/translate_kk.py data/kz_films.parquet
python src/translate_kk.py data/cis_films.parquet

# 2. Sentiment
python src/train.py                       # TF-IDF baseline, ~3 min on CPU
#    XLM-R on GPU: colab/train_xlmr.ipynb → copy the output to models/xlmr-sentiment/

# 3. Search
sh v3.sh                                  # data preparation → training → app index (laptop)
#    or on GPU: colab/train_search.ipynb → copy the output to models/search_v3_gpu/,
#    then: python src/search.py --build --model models/search_v3_gpu

# 4. Evaluation (held-out test sets)
python src/evaluate_search.py
python src/evaluate_sentiment.py
python src/check_leakage.py
python src/seed_variability.py
conda activate nemo && python src/eval_asr_fleurs.py nemo      # FLEURS parquet files: see the script
conda activate p312 && python src/eval_asr_fleurs.py whisper && python src/eval_asr_fleurs.py report
python src/plot_learning_curves.py
python docs/build_defense_report.py                            # rebuild the report from reports/*.json
```

Training scripts log validation loss and a validation metric to `history.json` every `--eval-every` steps.
Checkpoint rule: XLM-R — best full-validation macro-F1 per epoch; retrieval encoder — final step of a fixed
budget (the best-dev checkpoint is also saved as `model_best_dev.pt`).
Learning curves with validation loss: [reports/curves_xlmr.png](reports/curves_xlmr.png) (XLM-R 2-class re-run,
test macro-F1 0.968, within the CI of the deployed model) and
[reports/curves_search_history_search_v3_curves.png](reports/curves_search_history_search_v3_curves.png)
(laptop reproduction run of the retrieval encoder).

Seeds: `random_state=42` for sentiment splits, `--seed 42` for search training, `--seed 0` for data
preparation.

## Run the app

```sh
conda activate nemo
python src/fetch_checkpoints.py   # once
./run.sh                  # http://localhost:8501
```

Say "Привет, Дони" (Hi, Doni), describe a film, and finish with "На этом всё" (That's all), or type a query
into the text field. "Pipeline trace" under the results shows the normalised text, tokens, token ids,
attention mask, sentiment probabilities, the own / BM25 scores of every film and the latency.

## Limitations

- Kazakh queries are retrieved worse than Russian ones (Recall@9 0.56 vs 0.81).
- The search test set has 182 queries, so differences of a few points are within noise.
- End-to-end voice accuracy is measured on only 7 own recordings; the ASR model was trained by fellow students, not by us.
- Sentiment is predicted for every utterance, including search requests that carry no opinion.
- XLM-R does not detect sarcasm and is often over-confident.
