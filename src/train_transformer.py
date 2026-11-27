
import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data.parquet"
SYNTH = ROOT / "data" / "synthetic.jsonl"
EN_DIR = ROOT / "data" / "en"
REPORTS = ROOT / "reports"
# Нейтральный класс убран: модель различает только отрицательные и положительные отзывы
LABELS = ["NEGATIVE", "POSITIVE"]
L2I = {l: i for i, l in enumerate(LABELS)}


def clean_text(text: str) -> str:
    # Трансформеру регистр и пунктуация полезны — убираем только ссылки и лишние пробелы
    text = re.sub(r"https?://\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------- данные ----------

def map_english_labels(df: pd.DataFrame) -> pd.Series:
    """Приводит метки английского датасета к NEGATIVE / NEUTRAL / POSITIVE."""
    if "label_text" in df:
        five = {"very negative": "NEGATIVE", "negative": "NEGATIVE", "neutral": "NEUTRAL",
                "positive": "POSITIVE", "very positive": "POSITIVE"}
        return df["label_text"].str.lower().map(five)
    lab = df["label"]
    if lab.dtype == object:
        return lab.str.upper().map(lambda s: s if s in L2I else None)
    n = lab.nunique()
    if n == 5:   # SST-5 / звёзды 0..4 или 1..5
        lo = lab.min()
        return (lab - lo).map({0: "NEGATIVE", 1: "NEGATIVE", 2: "NEUTRAL", 3: "POSITIVE", 4: "POSITIVE"})
    if n == 3:
        return lab.map({0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE"})
    if n == 2:   # IMDB: 0 — negative, 1 — positive
        return lab.map({0: "NEGATIVE", 1: "POSITIVE"})
    raise ValueError(f"Не понимаю метки английского датасета: {sorted(lab.unique())[:10]}")


def read_any(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix in (".jsonl", ".json"):
        return pd.read_json(path, lines=path.suffix == ".jsonl")
    return pd.read_csv(path)


def load_english(max_rows: int, seed: int) -> pd.DataFrame | None:
    files = [p for p in EN_DIR.rglob("*") if p.suffix in (".parquet", ".jsonl", ".json", ".csv")
             and "unsupervised" not in p.name]
    if not files:
        return None
    parts = []
    for f in files:
        d = read_any(f)
        text_col = next((c for c in ("text", "sentence", "review") if c in d), None)
        if text_col is None or "label" not in d:
            print(f"  пропускаю {f.name}: нет колонок text/label")
            continue
        parts.append(pd.DataFrame({"text": d[text_col].astype(str), "label": map_english_labels(d)}))
        print(f"  {f.relative_to(ROOT)}: {len(d)} строк")
    if not parts:
        return None
    en = pd.concat(parts).dropna().drop_duplicates("text")
    if len(en) > max_rows:
        en = en.sample(max_rows, random_state=seed)
    return en.assign(lang="en", source="en")


def load_all(args):
    df = pd.read_parquet(DATA, columns=["review_text", "review_language", "review_sentiment"])
    df = df.dropna(subset=["review_text", "review_sentiment"]).rename(
        columns={"review_text": "text", "review_language": "lang", "review_sentiment": "label"})
    df["source"] = "kino"
    # Тот же сплит, что в train.py — тест совпадает с бейзлайном
    train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])
    train, val = train_test_split(train, test_size=0.1, random_state=args.seed, stratify=train["label"])

    en = load_english(args.en_max, args.seed)
    if en is not None:
        en_train, en_test = train_test_split(en, test_size=0.15, random_state=args.seed, stratify=en["label"])
        en_train, en_val = train_test_split(en_train, test_size=0.1, random_state=args.seed,
                                            stratify=en_train["label"])
        train, val, test = (pd.concat([train, en_train]), pd.concat([val, en_val]),
                            pd.concat([test, en_test]))
        print(f"Английский: {len(en)} (train {len(en_train)}, test {len(en_test)})")
    else:
        print("Английский датасет не найден в data/en/ — обучаю без него")

    synth = pd.read_json(SYNTH, lines=True).assign(source="synthetic")
    s_train, s_test = train_test_split(synth, test_size=0.3, random_state=args.seed, stratify=synth["label"])
    train = pd.concat([train] + [s_train] * args.synth_repeat)
    print(f"Синтетика: {len(synth)} (train {len(s_train)} ×{args.synth_repeat}, challenge {len(s_test)})")

    if args.limit:
        train = train.sample(min(args.limit, len(train)), random_state=args.seed)
        val = val.sample(min(args.limit // 4, len(val)), random_state=args.seed)
        test = test.sample(min(args.limit // 2, len(test)), random_state=args.seed)

    # нейтральные (в т.ч. английские и синтетические) выкидываем после сплита — тест kino.kz совпадает с train.py
    train, val, test, s_test = (d[d["label"].isin(LABELS)].copy() for d in (train, val, test, s_test))
    for d in (train, val, test, s_test):
        d["text"] = d["text"].map(clean_text)
        d["y"] = d["label"].map(L2I)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True), s_test


# ---------- обучение ----------

def length_batches(lengths, batch_size, shuffle, seed=0):
    """Группирует тексты похожей длины в батчи — меньше паддинга, быстрее обучение."""
    idx = np.argsort(lengths)
    batches = [idx[i:i + batch_size] for i in range(0, len(idx), batch_size)]
    if shuffle:
        random.Random(seed).shuffle(batches)
    return batches


@torch.no_grad()
def predict_logits(model, tok, texts, device, max_len, batch_size=64):
    model.eval()
    texts = list(texts)
    lengths = [len(t) for t in texts]
    out = np.zeros((len(texts), len(LABELS)), dtype=np.float32)
    for b in length_batches(lengths, batch_size, shuffle=False):
        enc = tok([texts[i] for i in b], truncation=True, max_length=max_len, padding=True, pad_to_multiple_of=32,
                  return_tensors="pt").to(device)
        out[b] = model(**enc).logits.float().cpu().numpy()
    return out


def tune_bias(logits, y):
    """Подбирает сдвиг логита NEGATIVE на валидации под максимум macro-F1."""
    best = (f1_score(y, logits.argmax(1), average="macro"), np.zeros(len(LABELS)))
    for b_neg in np.arange(-2.0, 2.01, 0.05):
        bias = np.array([b_neg, 0.0])
        f1 = f1_score(y, (logits + bias).argmax(1), average="macro")
        if f1 > best[0] + 1e-6:
            best = (f1, bias)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="xlm-roberta-base")
    ap.add_argument("--out", default=str(ROOT / "models" / "xlmr-sentiment"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--en-max", type=int, default=25_000, help="максимум английских примеров")
    ap.add_argument("--synth-repeat", type=int, default=5, help="во сколько раз повторить синтетику")
    ap.add_argument("--weight-power", type=float, default=0.5,
                    help="веса классов = (N / (K·n_c)) ** power; 1 — balanced, 0.5 — мягче")
    ap.add_argument("--train-embeddings", action="store_true",
                    help="обучать и матрицу эмбеддингов (~190M параметров) — нужно много памяти/GPU")
    ap.add_argument("--limit", type=int, default=0, help="урезать данные для быстрой проверки")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-every", type=int, default=500,
                    help="every N steps: validation loss and macro-F1 on a fixed val subset → history.json")
    ap.add_argument("--val-subset", type=int, default=2000)
    ap.add_argument("--resume", action="store_true",
                    help="продолжить с сохранённого в --out чекпоинта (после обрыва Colab)")
    ap.add_argument("--start-epoch", type=int, default=0,
                    help="с какой эпохи продолжать, если в --out нет progress.json (= число законченных эпох)")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = Path(args.out)
    REPORTS.mkdir(exist_ok=True)

    train, val, test, s_test = load_all(args)
    print(f"train {len(train)} · val {len(val)} · test {len(test)} · device {device}")
    print(train["label"].value_counts().to_string(), "\n")

    counts = np.bincount(train["y"], minlength=len(LABELS))
    weights = (counts.sum() / (len(LABELS) * counts)) ** args.weight_power
    print("Веса классов:", dict(zip(LABELS, weights.round(2))))

    start_epoch, best_f1 = 0, -1.0
    if args.resume:
        prog = out_dir / "progress.json"
        info = json.loads(prog.read_text()) if prog.exists() else {"epoch": args.start_epoch, "best_f1": -1.0}
        if not (out_dir / "config.json").exists() or info["epoch"] <= 0:
            raise SystemExit(f"Нечего продолжать: в {out_dir} нет сохранённой эпохи — запустите без --resume")
        start_epoch, best_f1 = info["epoch"], info["best_f1"]
        print(f"Продолжаю с чекпоинта {out_dir}: законченных эпох {start_epoch}, лучший val macro-F1 {best_f1:.4f}")
        args.model = str(out_dir)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=L2I).to(device)
    if not args.train_embeddings:
        # Матрица словаря xlm-r — ~70% весов; заморозка экономит память Adam и сильно ускоряет обучение на Mac
        for p in model.base_model.embeddings.word_embeddings.parameters():
            p.requires_grad = False
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Обучаемых параметров: {n_train / 1e6:.0f}M")
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

    texts, ys = train["text"].tolist(), train["y"].to_numpy()
    lengths = [len(t) for t in texts]
    steps_per_epoch = math.ceil(len(texts) / args.batch_size)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps_per_epoch * args.epochs),
                                            steps_per_epoch * args.epochs)

    for _ in range(start_epoch * steps_per_epoch):  # расписание lr — с того места, где оборвалось
        sched.step()

    # Learning curves: train loss (mean over the last N steps) vs validation loss / macro-F1 on a fixed subset
    hist_path = out_dir / "history.json"
    history = json.loads(hist_path.read_text()) if args.resume and hist_path.exists() else []
    vsub = val.sample(min(args.val_subset, len(val)), random_state=args.seed)
    t_start = time.time()

    def validate(global_step, epoch, train_loss, full=False):
        part = val if full else vsub
        logits = predict_logits(model, tok, part["text"], device, args.max_len)
        y = torch.tensor(part["y"].to_numpy(), device=device)
        vloss = loss_fn(torch.tensor(logits, device=device), y).item()
        rec = {"step": global_step, "epoch": round(epoch, 3), "train_loss": round(train_loss, 4),
               "val_loss": round(vloss, 4), "val_macro_f1": round(f1_score(part["y"], logits.argmax(1), average="macro"), 4),
               "val_n": len(part), "lr": sched.get_last_lr()[0], "minutes": round((time.time() - t_start) / 60, 1)}
        if device.type == "cuda":
            rec["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        history.append(rec)
        out_dir.mkdir(parents=True, exist_ok=True)
        hist_path.write_text(json.dumps(history, indent=1))
        print(f"  [val] шаг {global_step} · train {rec['train_loss']:.4f} · val loss {rec['val_loss']:.4f} · "
              f"val macro-F1 {rec['val_macro_f1']:.4f} (n={len(part)})", flush=True)
        model.train()
        return rec
    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0, running, window = time.time(), 0.0, []
        for step, b in enumerate(length_batches(lengths, args.batch_size, shuffle=True, seed=args.seed + epoch), 1):
            enc = tok([texts[i] for i in b], truncation=True, max_length=args.max_len, padding=True, pad_to_multiple_of=32,
                      return_tensors="pt").to(device)
            loss = loss_fn(model(**enc).logits, torch.tensor(ys[b], device=device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            running += loss.item()
            window.append(loss.item())
            gstep = epoch * steps_per_epoch + step
            if args.eval_every and gstep % args.eval_every == 0 and step != steps_per_epoch:
                validate(gstep, gstep / steps_per_epoch, float(np.mean(window)))
                window = []
            if step % 50 == 0 or step == steps_per_epoch:
                el = time.time() - t0
                print(f"  эпоха {epoch + 1} · шаг {step}/{steps_per_epoch} · loss {running / step:.4f} · "
                      f"{el / 60:.1f} мин, осталось ~{el / step * (steps_per_epoch - step) / 60:.0f} мин", flush=True)

        rec = validate((epoch + 1) * steps_per_epoch, epoch + 1, float(np.mean(window)) if window else running / step, full=True)
        f1 = rec["val_macro_f1"]
        print(f"Эпоха {epoch + 1}: val macro-F1 (full val) = {f1:.4f} · checkpoint rule: best full-val macro-F1")
        if f1 > best_f1:
            best_f1 = f1
            model.save_pretrained(out_dir); tok.save_pretrained(out_dir)
            (out_dir / "progress.json").write_text(json.dumps({"epoch": epoch + 1, "best_f1": float(f1)}))
            print(f"  сохранено в {out_dir}")

    # Лучший чекпоинт + подбор сдвигов логитов на валидации
    model = AutoModelForSequenceClassification.from_pretrained(out_dir).to(device)
    val_logits = predict_logits(model, tok, val["text"], device, args.max_len)
    tuned_f1, bias = tune_bias(val_logits, val["y"].to_numpy())
    print(f"Сдвиги логитов {dict(zip(LABELS, bias.round(2)))}: val macro-F1 {best_f1:.4f} → {tuned_f1:.4f}")
    (out_dir / "logit_bias.json").write_text(json.dumps(dict(zip(LABELS, bias.round(3).tolist()))))

    # Итоговая оценка
    test_logits = predict_logits(model, tok, test["text"], device, args.max_len)
    test["pred"] = [LABELS[i] for i in (test_logits + bias).argmax(1)]
    kino = test[test["source"] == "kino"]
    report = classification_report(kino["label"], kino["pred"], labels=LABELS, digits=3)
    print("\nkino.kz test (сравнимо с TF-IDF):\n" + report)

    metrics = {}
    for name, part in [("kino_all", kino)] + list(kino.groupby("lang")) + [("en", test[test["source"] == "en"])]:
        if len(part):
            metrics[name] = {"n": len(part),
                             "macro_f1": round(f1_score(part["label"], part["pred"], average="macro"), 3),
                             "accuracy": round((part["label"] == part["pred"]).mean(), 3)}

    s_logits = predict_logits(model, tok, s_test["text"], device, args.max_len)
    s_test["pred"] = [LABELS[i] for i in (s_logits + bias).argmax(1)]
    metrics["synthetic_challenge"] = {
        "n": len(s_test),
        "macro_f1": round(f1_score(s_test["label"], s_test["pred"], average="macro"), 3),
        "accuracy": round((s_test["label"] == s_test["pred"]).mean(), 3),
        "by_case": s_test.assign(ok=s_test["label"] == s_test["pred"])
                         .groupby("case")["ok"].mean().round(2).to_dict(),
    }
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    (REPORTS / "transformer_history.json").write_text(json.dumps(
        {"config": vars(args), "device": str(device), "train_minutes": round((time.time() - t_start) / 60, 1),
         "trainable_parameters": n_train, "best_val_macro_f1": best_f1, "logit_bias": bias.round(3).tolist(),
         "history": history}, indent=1, default=str))
    (REPORTS / "transformer_classification_report.txt").write_text(report, encoding="utf-8")
    (REPORTS / "transformer_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False),
                                                      encoding="utf-8")
    s_test[s_test["label"] != s_test["pred"]][["text", "label", "pred", "case"]].to_csv(
        REPORTS / "synthetic_errors.csv", index=False)


if __name__ == "__main__":
    main()
