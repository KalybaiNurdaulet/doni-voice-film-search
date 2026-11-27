# Doni — voice film search for Kazakh and Russian

Doni is a voice assistant for a cinema catalogue. A user describes a film by voice in Kazakh, Russian or a
mix of both ("ғарышкерлер жаңа планета іздеп ұшатын фильм"), and Doni returns the nine best-matching films
from a catalogue of 2,331 films released in Kazakhstan and the CIS. It also shows the sentiment of what the
user said.

| NLP task | Input → output | Model used in the app | Baseline |
|---|---|---|---|
| Speech recognition (ASR) | 16 kHz mono WAV → text (kk / ru) | NeMo FastConformer-TDT, fine-tuned (`model_50000.nemo`) | Whisper-small KRASR |
| Retrieval (main task) | query text → ranked list of films | Hybrid: own bi-encoder (7.3M params) + BM25 | BM25 alone |
| Sentiment classification | text → NEGATIVE / POSITIVE + confidence | XLM-RoBERTa-base, fine-tuned | TF-IDF + Logistic Regression |

Full details: [technical documentation](docs/Doni_technical_documentation_EN.pdf) ·
[project report](docs/Doni_report_EN.pdf).

## Headline results (held-out test splits)

**Retrieval** — 182 hand-written test queries with a known target film
(`data/search_queries_v3.csv`, split = `test`). The hybrid weight (0.4) was chosen on the 90 `dev` queries.

| Model | Recall@1 | Recall@9 | MRR | Recall@9 kk | Recall@9 ru |
|---|---|---|---|---|---|
| BM25 (baseline) | 0.385 | 0.604 | 0.465 | 0.493 | 0.758 |
| Own encoder | 0.143 | 0.363 | 0.230 | 0.333 | 0.411 |
| **Hybrid (app)** | **0.429** | **0.670** | **0.518** | **0.560** | **0.811** |

Source: [reports/search_metrics_search_v3_gpu.json](reports/search_metrics_search_v3_gpu.json).

**Sentiment** — 19,235 reviews (20 % stratified hold-out, `random_state=42`, neutral class removed).

| Model | Accuracy | Macro-P | Macro-R | Macro-F1 | F1 NEG | F1 POS |
|---|---|---|---|---|---|---|
| TF-IDF + LogReg (baseline) | 0.953 | 0.939 | 0.948 | 0.943 | 0.919 | 0.967 |
| **XLM-R base (app)** | **0.976** | **0.970** | **0.971** | **0.970** | **0.957** | **0.983** |

Sources: [reports/classification_report.txt](reports/classification_report.txt),
[reports/transformer_binary_classification_report.txt](reports/transformer_binary_classification_report.txt).

**ASR** — word error rate on 7 own recordings (kk + ru): Whisper-small KRASR 0.63 → NeMo 0.14.
This test set is small; see "Limitations".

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
  compare_asr.py, eval_asr.py   ASR evaluation (WER)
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
| `model_50000.nemo` (ASR) | 438 MB | no | Hugging Face Hub |
| `models/sentiment.joblib` (TF-IDF baseline) | 18 MB | yes | — |

Large weights: [huggingface.co/Nurik2005/doni-models](https://huggingface.co/Nurik2005/doni-models).
Download them into place with:

```sh
python src/fetch_checkpoints.py
```

## Data

| Data | Size | In git | Source |
|---|---|---|---|
| Labelled reviews (`data.parquet`) | 100,502 reviews; ru 96,749 / kk 2,639 / cs 1,114; POS 68,858 / NEG 27,315 / NEU 4,329 | no | kino.kz user reviews; not redistributed in this repository |
| Film catalogue | 2,331 films with kk / ru / en descriptions | no | Wikidata, Wikipedia, TMDB API (needs `TMDB_TOKEN` in `.env`) |
| Search evaluation queries | 272 (dev 90 / test 182) | yes | written by the team, `data/search_queries_v3.csv` |
| Synthetic sentiment checks | `data/synthetic.jsonl` | yes | written by the team |
| ASR references | `data/asr_references.csv` | yes | transcripts of own recordings (audio not published) |

**Splits and leakage.** Sentiment: one stratified 80/20 split with `random_state=42`, shared by the
baseline and XLM-R; XLM-R takes a further 10 % of train as validation. Only 7 duplicate texts exist in the
whole dataset, and 3 of 20,101 test reviews also appear in train. Retrieval: test queries are hand-written and
never used for training; the hybrid weight is selected on dev only.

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

# 4. Evaluation
python src/train_search.py --eval-only --out models/search_v3_gpu
```

Seeds: `random_state=42` for sentiment splits, `--seed 42` for search training, `--seed 0` for data
preparation.

## Run the app

```sh
conda activate nemo
python src/fetch_checkpoints.py   # once
./run.sh                  # http://localhost:8501
```

Say "Привет, Дони" (Hi, Doni), describe a film, and finish with "На этом всё" (That's all).

## Limitations

- Kazakh queries are retrieved worse than Russian ones (Recall@9 0.56 vs 0.81).
- The search test set has 182 queries, so differences of a few points are within noise.
- The ASR comparison uses only 7 recordings.
- Sentiment is predicted for every utterance, including search requests that carry no opinion.
- XLM-R does not detect sarcasm and is often over-confident.
