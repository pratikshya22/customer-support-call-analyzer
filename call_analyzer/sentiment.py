"""Stage 5: Aspect-Based Sentiment Analysis (ABSA) pipeline.

Two-stage DistilBERT pipeline (Sakonii/distilbert-base-nepali fine-tuned):
  1. Aspect Term Extraction — BIO token classification (B-ASP, I-ASP, O)
  2. Aspect Sentiment Classification — sentence+aspect pair → positive/negative/neutral

Model weights:
  - models/sentiment/aspect_extraction/       (DistilBertForTokenClassification)
  - models/sentiment/aspect_sentiment_classification/  (DistilBertForSequenceClassification)

Reference: notebooks/nepali-end-to-end-absa.ipynb
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

from call_analyzer.config import PipelineConfig
from call_analyzer.models import SentimentLabel, SpeakerTurn

logger = logging.getLogger(__name__)

# Model directories (relative to project root)
_ROOT = Path(__file__).resolve().parent.parent
_ASPECT_EXTRACTION_DIR = _ROOT / "models" / "sentiment" / "aspect_extraction"
_ASPECT_SENTIMENT_DIR = _ROOT / "models" / "sentiment" / "aspect_sentiment_classification"

# Caches
_extraction_cache: dict[str, tuple] = {}
_classification_cache: dict[str, tuple] = {}
_fallback_cache: dict[str, tuple] = {}


def release_sentiment_models() -> None:
    """Drop cached sentiment weights so later stages can use the memory."""
    from call_analyzer.manner import release_manner_models

    _extraction_cache.clear()
    _classification_cache.clear()
    _fallback_cache.clear()
    release_manner_models()

# ABSA constants (from notebook)
MAX_LENGTH = 128
BIO_ID2LABEL = {0: "O", 1: "B-ASP", 2: "I-ASP"}

# Greetings, backchannels, and discourse words are not service aspects.
_FILLER_ASPECTS = {
    "हेलो", "हजुर", "हजुर।", "हैन", "हैन?", "ल", "ल ल", "ल त", "अँ", "अ",
    "हो", "होइन", "सर", "म्याडम", "म्याम", "के", "त", "नि", "छ", "छैन",
    "हुन्छ", "ठिक छ", "धन्यवाद", "नमस्कार", "नमस्ते", "पर्खनुस्", "एकछिन",
    "सुन्नुस्", "भन्नुस्", "मेरो", "म", "तपाईं", "तपाईंको",
    "लेफ्ट", "राइट", "जस्ट", "साइड", "साइडै", "प्रतीक्षा", "अनि", "चाहिँ",
    "यता", "उता", "यहाँ", "त्यहाँ", "है", "होला", "just", "left", "right",
    "hello", "ok", "okay", "side",
}
# A positive or negative label this weak is a factual mention, not an opinion.
_POLARITY_MIN_CONFIDENCE = 0.55


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def analyze_sentiment(turns: list[SpeakerTurn], config: PipelineConfig) -> list[SpeakerTurn]:
    """Extract service aspects, then classify each as positive, negative, or neutral."""
    absa_available = _check_absa_models()

    if absa_available:
        logger.info("Using ABSA pipeline (aspect_extraction + aspect_sentiment_classification)")
        ext_tokenizer, ext_model = _get_extraction_model(config)
        cls_tokenizer, cls_model = _get_classification_model(config)

        for i, turn in enumerate(turns):
            if not turn.text.strip():
                continue

            # Stage 1: Extract aspects
            aspects = _extract_aspects(turn.text, ext_tokenizer, ext_model, config.device)

            # Stage 2: Classify sentiment per aspect
            aspect_sentiments: dict[str, dict] = {}
            for aspect in aspects:
                label, score, scores = _classify_aspect_sentiment(
                    turn.text, aspect, cls_tokenizer, cls_model, config.device
                )
                aspect_sentiments[aspect] = {
                    "label": label,
                    "score": round(float(score), 4),
                    "scores": {k: round(v, 4) for k, v in scores.items()},
                }

            turn.aspects = aspect_sentiments

            # Derive overall turn sentiment from aspects
            if aspect_sentiments:
                turn.sentiment, turn.sentiment_score, turn.sentiment_scores = (
                    _aggregate_aspect_sentiments(aspect_sentiments)
                )
            else:
                # No aspects extracted — use context-based fallback
                turn.sentiment = SentimentLabel.NEUTRAL
                turn.sentiment_score = 0.5
                turn.sentiment_scores = {"positive": 0.33, "neutral": 0.34, "negative": 0.33}

        logger.info(
            "ABSA complete for %d turns (%d with aspects)",
            len(turns),
            sum(1 for t in turns if t.aspects),
        )
    else:
        logger.warning(
            "ABSA models not found at %s and %s; falling back to baseline sentiment",
            _ASPECT_EXTRACTION_DIR,
            _ASPECT_SENTIMENT_DIR,
        )
        _analyze_with_fallback(turns, config)

    return turns


# ---------------------------------------------------------------------------
# ABSA model loading
# ---------------------------------------------------------------------------

def _check_absa_models() -> bool:
    """Check if both ABSA model directories contain the required files."""
    ext_ok = (
        _ASPECT_EXTRACTION_DIR.is_dir()
        and (_ASPECT_EXTRACTION_DIR / "config.json").is_file()
        and (
            (_ASPECT_EXTRACTION_DIR / "model.safetensors").is_file()
            or (_ASPECT_EXTRACTION_DIR / "pytorch_model.bin").is_file()
        )
    )
    cls_ok = (
        _ASPECT_SENTIMENT_DIR.is_dir()
        and (_ASPECT_SENTIMENT_DIR / "config.json").is_file()
        and (
            (_ASPECT_SENTIMENT_DIR / "model.safetensors").is_file()
            or (_ASPECT_SENTIMENT_DIR / "pytorch_model.bin").is_file()
        )
    )
    return ext_ok and cls_ok


def _get_extraction_model(config: PipelineConfig) -> tuple:
    """Load the aspect extraction (BIO token classification) model."""
    key = str(_ASPECT_EXTRACTION_DIR)
    if key in _extraction_cache:
        return _extraction_cache[key]

    logger.info("Loading aspect extraction model from %s", _ASPECT_EXTRACTION_DIR)
    tokenizer = AutoTokenizer.from_pretrained(str(_ASPECT_EXTRACTION_DIR))
    model = AutoModelForTokenClassification.from_pretrained(str(_ASPECT_EXTRACTION_DIR))
    model.to(config.device)
    model.eval()
    _extraction_cache[key] = (tokenizer, model)
    return tokenizer, model


def _get_classification_model(config: PipelineConfig) -> tuple:
    """Load the aspect sentiment classification model."""
    key = str(_ASPECT_SENTIMENT_DIR)
    if key in _classification_cache:
        return _classification_cache[key]

    logger.info("Loading aspect sentiment classification model from %s", _ASPECT_SENTIMENT_DIR)
    tokenizer = AutoTokenizer.from_pretrained(str(_ASPECT_SENTIMENT_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(_ASPECT_SENTIMENT_DIR))
    model.to(config.device)
    model.eval()
    _classification_cache[key] = (tokenizer, model)
    return tokenizer, model


# ---------------------------------------------------------------------------
# Stage 1: Aspect extraction
# ---------------------------------------------------------------------------

def _extract_aspects(
    text: str,
    tokenizer,
    model,
    device: str,
    max_length: int = MAX_LENGTH,
) -> list[str]:
    """Extract aspect terms from text using BIO token classification.

    Returns a deduplicated list of aspect strings.
    Matches the notebook's extract_aspects() function.
    """
    inputs = tokenizer(
        text,
        return_tensors="pt",
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_length,
    )
    offset_mapping = inputs.pop("offset_mapping").squeeze().tolist()
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits
    predictions = torch.argmax(logits, dim=-1).squeeze().tolist()

    if isinstance(predictions, int):
        predictions = [predictions]

    # Reconstruct aspect spans from BIO tags
    aspects: list[str] = []
    current_start: int | None = None
    current_end: int | None = None

    for pred, (tok_start, tok_end) in zip(predictions, offset_mapping):
        if tok_start == 0 and tok_end == 0:
            # Special token ([CLS], [SEP], [PAD])
            if current_start is not None:
                aspect = text[current_start:current_end].strip()
                if aspect:
                    aspects.append(aspect)
                current_start = None
                current_end = None
            continue

        label = BIO_ID2LABEL.get(pred, "O")

        if label == "B-ASP":
            # Save previous aspect if any
            if current_start is not None:
                aspect = text[current_start:current_end].strip()
                if aspect:
                    aspects.append(aspect)
            current_start = tok_start
            current_end = tok_end
        elif label == "I-ASP" and current_start is not None:
            # Continue current aspect
            current_end = tok_end
        else:
            # O tag — finalize current aspect
            if current_start is not None:
                aspect = text[current_start:current_end].strip()
                if aspect:
                    aspects.append(aspect)
                current_start = None
                current_end = None

    # Handle aspect at end of sequence
    if current_start is not None:
        aspect = text[current_start:current_end].strip()
        if aspect:
            aspects.append(aspect)

    # Deduplicate while preserving order. Drop greetings, fragments, and non-aspects.
    seen: set[str] = set()
    unique: list[str] = []
    for a in aspects:
        cleaned = a.strip(" ,।!?")
        if not _keep_aspect(text, cleaned):
            continue
        if cleaned not in seen:
            seen.add(cleaned)
            unique.append(cleaned)

    return unique


def _word_char(ch: str) -> bool:
    return ch.isalnum() or "\u0900" <= ch <= "\u097F"


def _keep_aspect(text: str, aspect: str) -> bool:
    """Keep a span only when it is a whole service term, not a fragment."""
    if len(aspect) < 2 or aspect.casefold() in _FILLER_ASPECTS:
        return False
    start = 0
    while True:
        index = text.find(aspect, start)
        if index < 0:
            return False
        end = index + len(aspect)
        before_ok = index == 0 or not _word_char(text[index - 1])
        after_ok = end >= len(text) or not _word_char(text[end])
        if before_ok and after_ok:
            return True
        start = index + 1


# ---------------------------------------------------------------------------
# Stage 2: Aspect sentiment classification
# ---------------------------------------------------------------------------

def _classify_aspect_sentiment(
    text: str,
    aspect: str,
    tokenizer,
    model,
    device: str,
    max_length: int = MAX_LENGTH,
) -> tuple[str, float, dict[str, float]]:
    """Classify sentiment for a (text, aspect) pair.

    Input format matches notebook: text [SEP] aspect (DistilBERT pair encoding).
    Returns (label, confidence, all_scores).
    """
    inputs = tokenizer(
        text,
        aspect,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).squeeze().cpu().tolist()

    if isinstance(probs, float):
        probs = [probs]

    idx = int(torch.argmax(torch.tensor(probs)).item())
    id2label = getattr(model.config, "id2label", {}) or {}

    # The classification model uses: {0: "positive", 1: "negative", 2: "neutral"}
    label = str(id2label.get(idx) or id2label.get(str(idx)) or "neutral").lower()
    score = float(probs[idx])

    scores: dict[str, float] = {}
    for i, p in enumerate(probs):
        lbl = str(id2label.get(i) or id2label.get(str(i)) or f"class_{i}").lower()
        scores[lbl] = float(p)

    neutral_p = float(scores.get("neutral", 0.0))
    if label in {"positive", "negative"} and score < _POLARITY_MIN_CONFIDENCE:
        label = "neutral"
        score = neutral_p

    return label, score, scores


# ---------------------------------------------------------------------------
# Aggregate aspect sentiments → turn sentiment
# ---------------------------------------------------------------------------

def _aggregate_aspect_sentiments(
    aspects: dict[str, dict],
) -> tuple[SentimentLabel, float, dict[str, float]]:
    """Derive overall turn sentiment from per-aspect classifications.

    Strategy: weighted vote by confidence. If any aspect is strongly negative,
    the turn leans negative (customer-service context).
    """
    if not aspects:
        return SentimentLabel.NEUTRAL, 0.5, {"positive": 0.33, "neutral": 0.34, "negative": 0.33}

    total_scores = {"positive": 0.0, "neutral": 0.0, "negative": 0.0}
    weight_sum = 0.0

    for aspect_name, data in aspects.items():
        conf = data.get("score", 0.5)
        aspect_scores = data.get("scores", {})

        for key in ("positive", "neutral", "negative"):
            total_scores[key] += aspect_scores.get(key, 0.0) * conf

        weight_sum += conf

    if weight_sum > 0:
        for key in total_scores:
            total_scores[key] /= weight_sum

    # Determine label
    best_label = max(total_scores, key=total_scores.get)
    best_score = total_scores[best_label]

    label_map = {
        "positive": SentimentLabel.POSITIVE,
        "negative": SentimentLabel.NEGATIVE,
        "neutral": SentimentLabel.NEUTRAL,
    }
    return label_map.get(best_label, SentimentLabel.NEUTRAL), best_score, total_scores


# ---------------------------------------------------------------------------
# Fallback: baseline sentiment model (when ABSA weights not available)
# ---------------------------------------------------------------------------

# nlptown/bert-base-multilingual-uncased-sentiment uses 1-5 stars
_STAR_TO_SENTIMENT = {
    1: SentimentLabel.NEGATIVE,
    2: SentimentLabel.NEGATIVE,
    3: SentimentLabel.NEUTRAL,
    4: SentimentLabel.POSITIVE,
    5: SentimentLabel.POSITIVE,
}


def _analyze_with_fallback(turns: list[SpeakerTurn], config: PipelineConfig) -> None:
    """Baseline sentiment analysis using the model registry (nlptown BERT etc)."""
    model_info = config.get_model("sentiment")
    tokenizer, model = _get_fallback_model(model_info.path, model_info.baseline, config)

    for i, turn in enumerate(turns):
        if not turn.text.strip():
            continue
        context_text = _build_context(turns, i, config.sentiment_context_turns)
        label, score, scores = _classify_fallback(tokenizer, model, context_text, config)
        turn.sentiment = label
        turn.sentiment_score = score
        turn.sentiment_scores = scores
        turn.aspects = {}

    logger.info("Fallback sentiment analysis complete for %d turns", len(turns))


def _get_fallback_model(key: str, baseline: str, config: PipelineConfig) -> tuple:
    if key in _fallback_cache:
        return _fallback_cache[key]

    logger.info("Loading fallback sentiment model: %s", key)
    try:
        tokenizer = AutoTokenizer.from_pretrained(key)
        model = AutoModelForSequenceClassification.from_pretrained(key)
    except Exception as exc:
        if baseline and key != baseline:
            logger.warning("Sentiment load failed (%s); falling back to %s", exc, baseline)
            key = baseline
            tokenizer = AutoTokenizer.from_pretrained(key)
            model = AutoModelForSequenceClassification.from_pretrained(key)
        else:
            raise
    model.to(config.device)
    model.eval()
    _fallback_cache[key] = (tokenizer, model)
    return tokenizer, model


def _build_context(turns: list[SpeakerTurn], index: int, window: int) -> str:
    start = max(0, index - window)
    parts = []
    for turn in turns[start : index + 1]:
        if turn.text.strip():
            parts.append(f"[{turn.speaker_id}] {turn.text.strip()}")
    return " ".join(parts)


def _classify_fallback(tokenizer, model, text: str, config: PipelineConfig):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    inputs = {k: v.to(config.device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).squeeze().cpu().tolist()

    if isinstance(probs, float):
        probs = [probs]

    if len(probs) == 5:
        star = int(torch.argmax(torch.tensor(probs)).item()) + 1
        label = _STAR_TO_SENTIMENT[star]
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
