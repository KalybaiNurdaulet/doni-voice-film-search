"""Эксперимент: помогает ли KazSAnDRA (180 тыс. казахских отзывов о приложениях и товарах) модели тональности.

Запуск из корня проекта: python src/experiment_kazsandra.py (нужен доступ к issai/kazsandra на Hugging Face).
Тест — та же отложенная выборка отзывов о кино, что в src/train.py; отдельно считается тест KazSAnDRA.
Результаты (macro-F1) записаны в reports/kazsandra_experiment.txt.
"""
import sys, time
sys.path.insert(0, "src")
import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from train import build_model, clean_text, DATA

df = pd.read_parquet(DATA, columns=["review_text", "review_language", "review_sentiment"]).dropna()
df["text"] = df["review_text"].map(clean_text)
train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["review_sentiment"])
LABEL = {0: "NEGATIVE", 1: "NEGATIVE", 2: "NEUTRAL", 3: "POSITIVE", 4: "POSITIVE"}  # 1–2★, 3★, 4–5★
def kz(split):
    d = pd.read_csv(hf_hub_download("issai/kazsandra", f"score_classification/{split}_sc.csv", repo_type="dataset"))
    return pd.DataFrame({"text": d["text"].astype(str).map(clean_text), "review_sentiment": d["label"].map(LABEL), "review_language": "kk"})
kz_train, kz_test = kz("train"), kz("test")
kk_movie = train[train["review_language"] == "kk"]

def run(name, tr, weight=None):
    t = time.time(); m = build_model()
    m.fit(tr["text"], tr["review_sentiment"], **({"clf__sample_weight": weight} if weight is not None else {}))
    p = m.predict(test["text"]); r = {"all": f1_score(test["review_sentiment"], p, average="macro")}
    for lang in ["ru", "kk", "cs"]:
        k = (test["review_language"] == lang).to_numpy(); r[lang] = f1_score(test["review_sentiment"][k], p[k], average="macro")
    r["kazsandra"] = f1_score(kz_test["review_sentiment"], m.predict(kz_test["text"]), average="macro")
    print(f"{name:28s}", {k: round(v, 3) for k, v in r.items()}, f"{time.time()-t:.0f}s", flush=True)

run("base", train)
run("+KZ 30k", pd.concat([train, kz_train.sample(30000, random_state=0)]))
run("+KZ all", pd.concat([train, kz_train]))
both = pd.concat([train, kz_train]); w = [1.0] * len(train) + [0.3] * len(kz_train)
run("+KZ all, weight 0.3", both, w)
run("+KZ all, kino-kk x4", pd.concat([train] + [kk_movie] * 3 + [kz_train]))
