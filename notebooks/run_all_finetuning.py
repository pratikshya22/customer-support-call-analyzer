#!/usr/bin/env python3
"""
Run all pipeline fine-tuning stages and update config/models.yaml.

Usage:  python notebooks/run_all_finetuning.py
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("finetune")

MODELS_YAML = ROOT / "config" / "models.yaml"


def update_models_yaml(paths: dict[str, str]) -> None:
    import yaml

    raw = yaml.safe_load(MODELS_YAML.read_text(encoding="utf-8"))
    for slot, rel_path in paths.items():
        if slot in raw.get("models", {}):
            raw["models"][slot]["finetuned_path"] = rel_path
    MODELS_YAML.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    logger.info("Updated %s", MODELS_YAML)


def finetune_diarization() -> str | None:
    """Use existing checkpoint or skip if already present."""
    from call_analyzer.config import PipelineConfig
    from call_analyzer.diarization_config import ensure_diarization_config

    target = ROOT / "models" / "diarization"
    ckpt = target / "segmentation-finetuned.ckpt"
    if not ckpt.is_file():
        logger.warning("No diarization ckpt at %s — run pyannote_community1_finetune.ipynb", ckpt)
        return None

    cfg = PipelineConfig()
    ensure_diarization_config(target, cfg.hf_token)
    logger.info("Diarization ready: %s (%.1f MB)", ckpt, ckpt.stat().st_size / 1e6)
    return "./models/diarization"


def finetune_whisper() -> str | None:
    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import Dataset
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    from notebooks._finetune_utils import extract_clip, iter_labeled_segments, project_paths, split_by_uri

    WHISPER_MODEL = "openai/whisper-tiny"  # CPU-friendly for local run
    OUTPUT_DIR = ROOT / "models" / "transcription" / "whisper-finetuned"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    paths = project_paths()
    records = iter_labeled_segments(paths["audio_dir"], paths["json_dir"])
    train_recs, val_recs, _ = split_by_uri(records)

    class WhisperSegmentDataset(Dataset):
        def __init__(self, recs, processor, max_dur=15.0):
            self.recs = [r for r in recs if (r.end - r.start) <= max_dur]
            self.processor = processor

        def __len__(self):
            return len(self.recs)

        def __getitem__(self, idx):
            r = self.recs[idx]
            audio, _ = extract_clip(r.audio_path, r.start, r.end, 16000)
            inputs = self.processor(audio, sampling_rate=16000, return_tensors="pt")
            labels = self.processor.tokenizer(r.text, return_tensors="pt").input_ids.squeeze(0)
            return {"input_features": inputs.input_features.squeeze(0), "labels": labels}

    processor = WhisperProcessor.from_pretrained(WHISPER_MODEL)
    train_ds = WhisperSegmentDataset(train_recs, processor)
    val_ds = WhisperSegmentDataset(val_recs, processor)
    if len(train_ds) == 0:
        logger.error("No training segments for Whisper")
        return None

    model = WhisperForConditionalGeneration.from_pretrained(WHISPER_MODEL)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model = get_peft_model(
        model,
        LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"], lora_dropout=0.05, bias="none"),
    )

    from dataclasses import dataclass
    from typing import Any

    @dataclass
    class Collator:
        processor: Any

        def __call__(self, features):
            batch = self.processor.feature_extractor.pad(
                [{"input_features": f["input_features"]} for f in features], return_tensors="pt"
            )
            labels = self.processor.tokenizer.pad(
                [{"input_ids": f["labels"]} for f in features], return_tensors="pt"
            )
            batch["labels"] = labels["input_ids"].masked_fill(labels["attention_mask"].ne(1), -100)
            return batch

    args = Seq2SeqTrainingArguments(
        output_dir=str(OUTPUT_DIR / "checkpoints"),
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
        num_train_epochs=2,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=5,
        predict_with_generate=False,
        report_to="none",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        save_total_limit=1,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds if len(val_ds) else None,
        data_collator=Collator(processor),
        processing_class=processor,
    )
    logger.info("Whisper fine-tuning: %d train / %d val segments", len(train_ds), len(val_ds))
    trainer.train()

    merged = model.merge_and_unload()
    merged.save_pretrained(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)
    logger.info("Whisper saved -> %s", OUTPUT_DIR)
    return "./models/transcription/whisper-finetuned"


def finetune_indicconformer() -> str | None:
    try:
        import nemo.collections.asr  # noqa: F401
    except ImportError:
        logger.warning("IndicConformer skipped — AI4Bharat NeMo not installed (use Colab/Kaggle for notebook 03)")
        return None
    logger.warning("IndicConformer training not run locally — NeMo required. Use notebook 03 on GPU.")
    return None


def finetune_sentiment() -> str | None:
    import numpy as np
    from datasets import Dataset
    from sklearn.metrics import f1_score, accuracy_score
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

    from notebooks._finetune_utils import iter_labeled_segments, project_paths, pseudo_sentiment_label, split_by_uri

    BASE_MODEL = "distilbert-base-multilingual-cased"  # lighter for CPU
    OUTPUT_DIR = ROOT / "models" / "sentiment"
    LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}

    paths = project_paths()
    records = iter_labeled_segments(paths["audio_dir"], paths["json_dir"])
    train_recs, val_recs, _ = split_by_uri(records)

    def to_rows(recs):
        return {
            "text": [r.text for r in recs],
            "label": [LABEL2ID[pseudo_sentiment_label(r.text)] for r in recs],
        }

    train_ds = Dataset.from_dict(to_rows(train_recs))
    val_ds = Dataset.from_dict(to_rows(val_recs))

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=3)

    def tok(batch):
        return tokenizer(batch["text"], truncation=True, max_length=256)

    train_t = train_ds.map(tok, batched=True)
    val_t = val_ds.map(tok, batched=True)

    def metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
        }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    args = TrainingArguments(
        output_dir=str(OUTPUT_DIR / "checkpoints"),
        per_device_train_batch_size=16,
        learning_rate=2e-5,
        num_train_epochs=3,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        report_to="none",
        save_total_limit=1,
    )
    trainer = Trainer(
        model=model, args=args, train_dataset=train_t, eval_dataset=val_t,
        processing_class=tokenizer, compute_metrics=metrics,
    )
    logger.info("Sentiment fine-tuning: %d train / %d val", len(train_t), len(val_t))
    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    logger.info("Sentiment saved -> %s", OUTPUT_DIR)
    return "./models/sentiment"


def finetune_risk() -> str | None:
    import numpy as np
    import yaml
    from datasets import Dataset
    from sklearn.metrics import f1_score
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

    from notebooks._finetune_utils import iter_labeled_segments, project_paths, risk_multihot, split_by_uri

    BASE_MODEL = "distilbert-base-multilingual-cased"
    OUTPUT_DIR = ROOT / "models" / "risk"

    rules = yaml.safe_load((ROOT / "config" / "risk_rules.yaml").read_text(encoding="utf-8"))
    categories = sorted(rules.get("categories", {}).keys())

    paths = project_paths()
    records = iter_labeled_segments(paths["audio_dir"], paths["json_dir"])
    train_recs, val_recs, _ = split_by_uri(records)

    def to_multihot(recs):
        labels = []
        for r in recs:
            hot = risk_multihot(r.text, rules["categories"])
            labels.append([hot.get(c, 0) for c in categories])
        return {"text": [r.text for r in recs], "labels": labels}

    train_ds = Dataset.from_dict(to_multihot(train_recs))
    val_ds = Dataset.from_dict(to_multihot(val_recs))

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=len(categories), problem_type="multi_label_classification",
    )

    def tok(batch):
        enc = tokenizer(batch["text"], truncation=True, max_length=256)
        enc["labels"] = [[float(x) for x in row] for row in batch["labels"]]
        return enc

    train_t = train_ds.map(tok, batched=True, remove_columns=["text"])
    val_t = val_ds.map(tok, batched=True, remove_columns=["text"])

    import torch

    class MultiLabelCollator:
        def __call__(self, features):
            labels = torch.tensor([f["labels"] for f in features], dtype=torch.float32)
            max_len = max(len(f["input_ids"]) for f in features)
            input_ids, attention_mask = [], []
            for f in features:
                pad = max_len - len(f["input_ids"])
                input_ids.append(f["input_ids"] + [tokenizer.pad_token_id] * pad)
                attention_mask.append(f["attention_mask"] + [0] * pad)
            return {
                "input_ids": torch.tensor(input_ids),
                "attention_mask": torch.tensor(attention_mask),
                "labels": labels,
            }

    collator = MultiLabelCollator()

    def metrics(eval_pred):
        logits, labels = eval_pred
        preds = (1 / (1 + np.exp(-logits)) >= 0.5).astype(int)
        return {"macro_f1": f1_score(labels, preds, average="macro", zero_division=0)}

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    args = TrainingArguments(
        output_dir=str(OUTPUT_DIR / "checkpoints"),
        per_device_train_batch_size=8,
        learning_rate=2e-5,
        num_train_epochs=3,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        report_to="none",
        save_total_limit=1,
    )
    trainer = Trainer(
        model=model, args=args, train_dataset=train_t, eval_dataset=val_t,
        processing_class=tokenizer, compute_metrics=metrics, data_collator=collator,
    )
    logger.info("Risk fine-tuning: %d categories, %d train / %d val", len(categories), len(train_t), len(val_t))
    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    (OUTPUT_DIR / "risk_categories.json").write_text(json.dumps(categories), encoding="utf-8")
    logger.info("Risk saved -> %s", OUTPUT_DIR)
    return "./models/risk"


def finetune_summarization() -> str | None:
    import random
    from datasets import Dataset
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
    )

    from notebooks._finetune_utils import extractive_summary, load_full_transcripts, project_paths

    BASE_MODEL = "google/mt5-small"
    OUTPUT_DIR = ROOT / "models" / "summarization"

    paths = project_paths()
    transcripts = load_full_transcripts(paths["json_dir"])
    items = [{"uri": k, "document": v, "summary": extractive_summary(v)} for k, v in transcripts.items()]
    uris = sorted({x["uri"] for x in items})
    random.seed(0)
    random.shuffle(uris)
    n = len(uris)
    train_u = set(uris[: max(1, int(0.75 * n))])
    val_u = set(uris[max(1, int(0.75 * n)) :]) or {uris[-1]}

    train_ds = Dataset.from_list([x for x in items if x["uri"] in train_u])
    val_ds = Dataset.from_list([x for x in items if x["uri"] in val_u])

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)

    def preprocess(batch):
        inputs = ["summarize: " + t for t in batch["document"]]
        model_inputs = tokenizer(inputs, max_length=512, truncation=True)
        labels = tokenizer(text_target=batch["summary"], max_length=128, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    train_t = train_ds.map(preprocess, batched=True, remove_columns=train_ds.column_names)
    val_t = val_ds.map(preprocess, batched=True, remove_columns=val_ds.column_names)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    args = Seq2SeqTrainingArguments(
        output_dir=str(OUTPUT_DIR / "checkpoints"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=3e-4,
        num_train_epochs=4,
        predict_with_generate=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        report_to="none",
        save_total_limit=1,
    )
    trainer = Seq2SeqTrainer(
        model=model, args=args, train_dataset=train_t, eval_dataset=val_t,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        processing_class=tokenizer,
    )
    logger.info("Summarization fine-tuning: %d train / %d val calls", len(train_t), len(val_t))
    trainer.train()
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    logger.info("Summarization saved -> %s", OUTPUT_DIR)
    return "./models/summarization"


def main():
    results: dict[str, str | None] = {}

    stages = [
        ("diarization", finetune_diarization),
        ("transcription", finetune_whisper),
        ("indicconformer", finetune_indicconformer),
        ("sentiment", finetune_sentiment),
        ("risk", finetune_risk),
        ("summarization", finetune_summarization),
    ]

    for name, fn in stages:
        logger.info("=" * 60)
        logger.info("STAGE: %s", name)
        logger.info("=" * 60)
        try:
            results[name] = fn()
        except Exception as exc:
            logger.exception("Stage %s failed: %s", name, exc)
            results[name] = None

    # Map to models.yaml slots
    yaml_updates = {}
    if results.get("diarization"):
        yaml_updates["diarization"] = results["diarization"]
    if results.get("transcription"):
        yaml_updates["transcription"] = results["transcription"]
    if results.get("sentiment"):
        yaml_updates["sentiment"] = results["sentiment"]
    if results.get("risk"):
        yaml_updates["risk"] = results["risk"]
    if results.get("summarization"):
        yaml_updates["summarization"] = results["summarization"]

    if yaml_updates:
        update_models_yaml(yaml_updates)

    summary_path = ROOT / "models" / "finetune_summary.json"
    summary_path.write_text(json.dumps({k: v for k, v in results.items()}, indent=2), encoding="utf-8")

    logger.info("=" * 60)
    logger.info("FINETUNING COMPLETE")
    for k, v in results.items():
        logger.info("  %-18s %s", k, v or "SKIPPED")
    logger.info("Summary: %s", summary_path)
    logger.info("Pipeline config: %s", MODELS_YAML)


if __name__ == "__main__":
    main()
