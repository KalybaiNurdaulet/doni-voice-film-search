
import json
import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data.parquet"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
# Нейтральный класс убран (4% отзывов, разметка шумная): модель различает только отрицательные и положительные
LABELS = ["NEGATIVE", "POSITIVE"]


def clean_text(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def build_model() -> Pipeline:
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200_000, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=5,
                                 max_features=300_000, sublinear_tf=True)),
    ])
    clf = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced")
    return Pipeline([("tfidf", features), ("clf", clf)])


def main():
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)

    df = pd.read_parquet(DATA, columns=["review_text", "review_language", "review_sentiment"])
    df = df.dropna(subset=["review_text", "review_sentiment"])
    df["text"] = df["review_text"].map(clean_text)
    print(f"Отзывов: {len(df)}")
    print(df["review_sentiment"].value_counts(), "\n")

    # Сплит — по всем отзывам, как раньше (тест совпадает с трансформером), нейтральные выкидываем после
    train, test = train_test_split(df, test_size=0.2, random_state=42,
                                   stratify=df["review_sentiment"])
    train, test = (d[d["review_sentiment"].isin(LABELS)] for d in (train, test))
    print(f"Без нейтральных: train {len(train)} · test {len(test)}")

    model = build_model()
    print("Обучение...")
    model.fit(train["text"], train["review_sentiment"])

    test = test.assign(pred=model.predict(test["text"]))
    report = classification_report(test["review_sentiment"], test["pred"], labels=LABELS, digits=3)
    print(report)

    per_lang = {}
    for lang, part in test.groupby("review_language"):
        per_lang[lang] = {
            "n": len(part),
            "macro_f1": round(f1_score(part["review_sentiment"], part["pred"], average="macro"), 3),
            "accuracy": round((part["review_sentiment"] == part["pred"]).mean(), 3),
        }
    print("По языкам:", json.dumps(per_lang, indent=2, ensure_ascii=False))

    (REPORTS / "classification_report.txt").write_text(report, encoding="utf-8")
    (REPORTS / "metrics_by_language.json").write_text(
        json.dumps(per_lang, indent=2, ensure_ascii=False), encoding="utf-8")

    ConfusionMatrixDisplay.from_predictions(
        test["review_sentiment"], test["pred"], labels=LABELS, normalize="true", cmap="Blues")
    plt.title("Матрица ошибок (доли по строкам)")
    plt.tight_layout()
    plt.savefig(REPORTS / "confusion_matrix.png", dpi=120)

    joblib.dump(model, MODELS / "sentiment.joblib")
    print(f"Модель сохранена: {MODELS / 'sentiment.joblib'}")


if __name__ == "__main__":
    main()
