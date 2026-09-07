"""Train ABSA + risk models locally (same recipe as ft_03 / ft_04)."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed as hf_set_seed,
)

from notebooks.finetune_common import (
    ASPECTS,
    POLARITY,
    RISK_CATEGORIES,
    build_absa_corpus,
    build_risk_corpus,
    metrics_above_target,
    multilabel_oversample,
    set_seed,
    smote_text_rows,
    stratified_split,
)

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BASE = "xlm-roberta-base" if DEVICE == "cuda" else "distilbert-base-multilingual-cased"
EPOCHS = 4
BATCH = 16 if DEVICE == "cpu" else 16
LR = 2e-5
MAX_LEN = 160
TARGET = 0.80


def train_absa():
    print("=== ABSA ===", DEVICE, BASE)
    set_seed(SEED)
    hf_set_seed(SEED)
    out = ROOT / "models" / "sentiment" / "absa"
    run = ROOT / "finetune_runs" / "absa"
    out.mkdir(parents=True, exist_ok=True)
    run.mkdir(parents=True, exist_ok=True)

    rows = build_absa_corpus(n_synth=4000, seed=SEED)

    def pack(r):
        return {
            "text": f"[ASPECT={r['aspect']}] {r['text']}",
            "label": POLARITY.index(r["label"]),
        }

    packed = [pack(r) for r in rows]
    train, val, test = stratified_split(packed, [p["label"] for p in packed], seed=SEED)
    tr_text, tr_y = smote_text_rows([p["text"] for p in train], [p["label"] for p in train], seed=SEED)
    print("train after SMOTE", len(tr_text), Counter(map(int, tr_y)))

    train_ds = Dataset.from_dict({"text": tr_text, "label": [int(y) for y in tr_y]})
    val_ds = Dataset.from_dict({"text": [p["text"] for p in val], "label": [p["label"] for p in val]})
    test_ds = Dataset.from_dict({"text": [p["text"] for p in test], "label": [p["label"] for p in test]})

    tok = AutoTokenizer.from_pretrained(BASE)

    def tokenize(batch):
        return tok(batch["text"], truncation=True, max_length=MAX_LEN)

    train_t = train_ds.map(tokenize, batched=True)
    val_t = val_ds.map(tokenize, batched=True)
    test_t = test_ds.map(tokenize, batched=True)

    id2label = {i: p for i, p in enumerate(POLARITY)}
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=3, id2label=id2label, label2id={p: i for i, p in id2label.items()}
    )
    counts = Counter(train_ds["label"])
    n = sum(counts.values())
    class_w = torch.tensor([n / (3 * counts[i]) for i in range(3)], dtype=torch.float)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss = torch.nn.functional.cross_entropy(
                outputs.logits,
                labels,
                weight=class_w.to(outputs.logits.device),
                label_smoothing=0.05,
            )
            return (loss, outputs) if return_outputs else loss

    def metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": float(accuracy_score(labels, preds)),
            "macro_f1": float(f1_score(labels, preds, average="macro")),
        }

    args = TrainingArguments(
        output_dir=str(run / "ckpts"),
        per_device_train_batch_size=BATCH,
        per_device_eval_batch_size=BATCH,
        learning_rate=LR,
        num_train_epochs=EPOCHS,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        weight_decay=0.05,
        warmup_ratio=0.06,
        fp16=DEVICE == "cuda",
        report_to="none",
        save_total_limit=1,
        seed=SEED,
    )
    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=train_t,
        eval_dataset=val_t,
        processing_class=tok,
        compute_metrics=metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train()
    test_m = trainer.evaluate(test_t)
    pred = trainer.predict(test_t)
    yhat = np.argmax(pred.predictions, axis=-1)
    print(test_m)
    print(metrics_above_target("macro_f1", test_m["eval_macro_f1"], TARGET))
    print(metrics_above_target("accuracy", test_m["eval_accuracy"], TARGET))
    print(classification_report(test_ds["label"], yhat, target_names=POLARITY, digits=3))
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    (out / "aspects.json").write_text(
        json.dumps({"aspects": ASPECTS, "polarity": POLARITY}, indent=2), encoding="utf-8"
    )
    (run / "metrics.json").write_text(json.dumps(test_m, indent=2), encoding="utf-8")
    print("saved", out)


def train_risk():
    print("=== RISK ===", DEVICE, BASE)
    set_seed(SEED)
    hf_set_seed(SEED)
    out = ROOT / "models" / "risk"
    run = ROOT / "finetune_runs" / "risk"
    out.mkdir(parents=True, exist_ok=True)
    run.mkdir(parents=True, exist_ok=True)

    rows = build_risk_corpus(n_synth=4000, seed=SEED)
    rng = np.random.default_rng(SEED)
    rng.shuffle(rows)
    n = len(rows)
    n_test, n_val = int(0.1 * n), int(0.1 * n)
    test, val, train = rows[:n_test], rows[n_test : n_test + n_val], rows[n_test + n_val :]

    def xy(part):
        texts = [r["text"] for r in part]
        y = np.array([[r["labels"][c] for c in RISK_CATEGORIES] for r in part], dtype=np.float32)
        return texts, y

    tr_t, tr_y = xy(train)
    va_t, va_y = xy(val)
    te_t, te_y = xy(test)
    tr_t, tr_y = multilabel_oversample(tr_t, tr_y, seed=SEED)
    print("train", len(tr_t), "pos", tr_y.sum(0).tolist())

    train_ds = Dataset.from_dict({"text": tr_t, "labels": tr_y.tolist()})
    val_ds = Dataset.from_dict({"text": va_t, "labels": va_y.tolist()})
    test_ds = Dataset.from_dict({"text": te_t, "labels": te_y.tolist()})
    tok = AutoTokenizer.from_pretrained(BASE)

    def tokenize(batch):
        enc = tok(batch["text"], truncation=True, max_length=MAX_LEN)
        enc["labels"] = batch["labels"]
        return enc

    train_t = train_ds.map(tokenize, batched=True, remove_columns=["text"])
    val_t = val_ds.map(tokenize, batched=True, remove_columns=["text"])
    test_t = test_ds.map(tokenize, batched=True, remove_columns=["text"])

    pos = tr_y.sum(0)
    neg = len(tr_y) - pos
    pos_weight = torch.tensor(np.clip(neg / np.clip(pos, 1, None), 0.5, 8.0), dtype=torch.float)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE,
        num_labels=len(RISK_CATEGORIES),
        problem_type="multi_label_classification",
        id2label={i: c for i, c in enumerate(RISK_CATEGORIES)},
        label2id={c: i for i, c in enumerate(RISK_CATEGORIES)},
    )

    class MLTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                outputs.logits, labels.float(), pos_weight=pos_weight.to(outputs.logits.device)
            )
            return (loss, outputs) if return_outputs else loss

    def sigmoid_np(x):
        return 1 / (1 + np.exp(-x))

    def metrics(eval_pred):
        logits, labels = eval_pred
        preds = (sigmoid_np(logits) >= 0.5).astype(int)
        return {"macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0))}

    args = TrainingArguments(
        output_dir=str(run / "ckpts"),
        per_device_train_batch_size=BATCH,
        per_device_eval_batch_size=BATCH,
        learning_rate=LR,
        num_train_epochs=EPOCHS,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        weight_decay=0.05,
        warmup_ratio=0.06,
        fp16=DEVICE == "cuda",
        report_to="none",
        save_total_limit=1,
        seed=SEED,
    )
    trainer = MLTrainer(
        model=model,
        args=args,
        train_dataset=train_t,
        eval_dataset=val_t,
        processing_class=tok,
        compute_metrics=metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train()

    val_pred = trainer.predict(val_t)
    val_prob = sigmoid_np(val_pred.predictions)
    best_t = []
    for j, cat in enumerate(RISK_CATEGORIES):
        best, best_f = 0.5, -1.0
        for t in np.linspace(0.2, 0.8, 13):
            f = f1_score(va_y[:, j], (val_prob[:, j] >= t).astype(int), zero_division=0)
            if f > best_f:
                best, best_f = float(t), float(f)
        best_t.append(best)
        print(cat, "thr", best, "val_f1", best_f)

    test_pred = trainer.predict(test_t)
    test_prob = sigmoid_np(test_pred.predictions)
    test_hat = np.zeros_like(test_prob, dtype=int)
    for j, t in enumerate(best_t):
        test_hat[:, j] = (test_prob[:, j] >= t).astype(int)
    macro = float(f1_score(te_y, test_hat, average="macro", zero_division=0))
    print("test macro-F1", macro, metrics_above_target("macro_f1", macro, TARGET))
    print(classification_report(te_y, test_hat, target_names=RISK_CATEGORIES, zero_division=0, digits=3))
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    (out / "risk_categories.json").write_text(json.dumps(RISK_CATEGORIES), encoding="utf-8")
    (out / "thresholds.json").write_text(
        json.dumps({c: t for c, t in zip(RISK_CATEGORIES, best_t)}, indent=2), encoding="utf-8"
    )
    (run / "metrics.json").write_text(json.dumps({"test_macro_f1": macro, "thresholds": best_t}, indent=2), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    train_absa()
    train_risk()
