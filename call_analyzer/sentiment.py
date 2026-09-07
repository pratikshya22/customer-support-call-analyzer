"""Stage 5: Turn-level sentiment analysis using a transformer classifier."""

from __future__ import annotations

import logging

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from pathlib import Path

from call_analyzer.config import PipelineConfig
from call_analyzer.models import SentimentLabel, SpeakerTurn

logger = logging.getLogger(__name__)

_sentiment_cache: dict[str, tuple] = {}
_absa_cache: dict[str, tuple] = {}


# nlptown/bert-base-multilingual-uncased-sentiment uses 1-5 stars
STAR_TO_SENTIMENT = {
    1: SentimentLabel.NEGATIVE,
    2: SentimentLabel.NEGATIVE,
    3: SentimentLabel.NEUTRAL,
    4: SentimentLabel.POSITIVE,
    5: SentimentLabel.POSITIVE,
}


def analyze_sentiment(turns: list[SpeakerTurn], config: PipelineConfig) -> list[SpeakerTurn]:
    """Classify sentiment for each speaker turn with optional context window."""
    tokenizer, model = _get_sentiment_model(config)

    for i, turn in enumerate(turns):
        if not turn.text.strip():
            continue
        context_text = _build_context(turns, i, config.sentiment_context_turns)
        label, score, scores = _classify(tokenizer, model, context_text, config)
        turn.sentiment = label
        turn.sentiment_score = score
        turn.sentiment_scores = scores
        turn.aspects = _classify_aspects(turn.text, config)

    logger.info("Sentiment analysis complete for %d turns", len(turns))
    return turns


def _get_sentiment_model(config: PipelineConfig):
    model_info = config.get_model("sentiment")
    key = model_info.path
    if key in _sentiment_cache:
        return _sentiment_cache[key]

    logger.info("Loading sentiment model [%s]: %s", model_info.source, key)
    try:
        tokenizer = AutoTokenizer.from_pretrained(key)
        model = AutoModelForSequenceClassification.from_pretrained(key)
    except Exception as exc:
        if model_info.baseline and key != model_info.baseline:
            logger.warning("Sentiment load failed (%s); falling back to baseline %s", exc, model_info.baseline)
            key = model_info.baseline
            tokenizer = AutoTokenizer.from_pretrained(key)
            model = AutoModelForSequenceClassification.from_pretrained(key)
        else:
            raise
    model.to(config.device)
    model.eval()
    _sentiment_cache[key] = (tokenizer, model)
    return tokenizer, model


def _build_context(turns: list[SpeakerTurn], index: int, window: int) -> str:
    start = max(0, index - window)
    parts = []
    for turn in turns[start : index + 1]:
        if turn.text.strip():
            parts.append(f"[{turn.speaker_id}] {turn.text.strip()}")
    return " ".join(parts)


def _classify(tokenizer, model, text: str, config: PipelineConfig):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    inputs = {k: v.to(config.device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).squeeze().cpu().tolist()

    if isinstance(probs, float):
        probs = [probs]

    # Handle star-rating models (5 classes) vs 3-class models
    if len(probs) == 5:
        star = int(torch.argmax(torch.tensor(probs)).item()) + 1
        label = STAR_TO_SENTIMENT[star]
        score = probs[star - 1]
        scores = {
            "negative": probs[0] + probs[1],
            "neutral": probs[2],
            "positive": probs[3] + probs[4],
        }
    elif len(probs) == 3:
        idx = int(torch.argmax(torch.tensor(probs)).item())
        id2label = getattr(model.config, "id2label", {}) or {}
        raw = str(id2label.get(idx) or id2label.get(str(idx)) or "").lower()
        if raw:
            label = _map_label(raw)
        else:
            label = [SentimentLabel.NEGATIVE, SentimentLabel.NEUTRAL, SentimentLabel.POSITIVE][idx]
        score = probs[idx]
        scores = {"negative": probs[0], "neutral": probs[1], "positive": probs[2]}
    else:
        idx = int(torch.argmax(torch.tensor(probs)).item())
        id2label = getattr(model.config, "id2label", {})
        raw = id2label.get(idx, str(idx)).lower()
        label = _map_label(raw)
        score = probs[idx]
        scores = {id2label.get(i, str(i)).lower(): p for i, p in enumerate(probs)}

    return label, score, scores


def _map_label(raw: str) -> SentimentLabel:
    raw = raw.lower()
    if "neg" in raw or "bad" in raw or "1" in raw:
        return SentimentLabel.NEGATIVE
    if "pos" in raw or "good" in raw or "5" in raw:
        return SentimentLabel.POSITIVE
    return SentimentLabel.NEUTRAL


def aggregate_sentiment(turns: list[SpeakerTurn]) -> SentimentLabel:
    """Compute overall call sentiment from turn-level labels."""
    if not turns:
        return SentimentLabel.NEUTRAL
    weights = {"negative": -1.0, "neutral": 0.0, "positive": 1.0}
    total = 0.0
    count = 0
    for turn in turns:
        if turn.text.strip():
            total += weights.get(turn.sentiment.value, 0.0) * turn.duration
            count += turn.duration
    if count == 0:
        return SentimentLabel.NEUTRAL
    avg = total / count
    if avg < -0.2:
        return SentimentLabel.NEGATIVE
    if avg > 0.2:
        return SentimentLabel.POSITIVE
    return SentimentLabel.NEUTRAL


def _absa_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "models" / "sentiment" / "absa"


def _get_absa_model(config: PipelineConfig):
    path = _absa_dir()
    key = str(path)
    if key in _absa_cache:
        return _absa_cache[key]
    if not (path / "config.json").is_file():
        _absa_cache[key] = None
        return None
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    model.to(config.device)
    model.eval()
    aspects_file = path / "aspects.json"
    aspects = []
    if aspects_file.is_file():
        import json

        aspects = json.loads(aspects_file.read_text(encoding="utf-8")).get("aspects") or []
    bundle = (tokenizer, model, aspects)
    _absa_cache[key] = bundle
    logger.info("Loaded aspect-based sentiment model from %s", path)
    return bundle


def _classify_aspects(text: str, config: PipelineConfig) -> dict:
    bundle = _get_absa_model(config)
    if not bundle or not text.strip():
        return {}
    tokenizer, model, aspects = bundle
    if not aspects:
        return {}
    out = {}
    id2label = getattr(model.config, "id2label", {}) or {}
    with torch.no_grad():
        for aspect in aspects:
            packed = f"[ASPECT={aspect}] {text.strip()}"
            inputs = tokenizer(packed, return_tensors="pt", truncation=True, max_length=160)
            inputs = {k: v.to(config.device) for k, v in inputs.items()}
            probs = torch.softmax(model(**inputs).logits, dim=-1).squeeze().cpu().tolist()
            if isinstance(probs, float):
                continue
            idx = int(torch.argmax(torch.tensor(probs)).item())
            label = str(id2label.get(idx) or id2label.get(str(idx)) or idx).lower()
            out[aspect] = {
                "label": label,
                "score": round(float(probs[idx]), 4),
                "scores": {
                    str(id2label.get(i) or id2label.get(str(i)) or i).lower(): round(float(p), 4)
                    for i, p in enumerate(probs)
                },
            }
    return out
