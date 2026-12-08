"""Manner-based call ABSA: role, aspect span, speaker manner, summary.

Sentiment labels are how the person speaks:
angry, disappointed, sad, happy, neutral.
They are not a score of whether the product fault itself is bad.
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch

from call_analyzer.models import SentimentLabel, SpeakerTurn

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent / "models" / "call_manner"
LABELS = ["angry", "disappointed", "sad", "happy", "neutral"]
ROLES = ["customer", "agent"]
COARSE = {
    "happy": SentimentLabel.POSITIVE,
    "neutral": SentimentLabel.NEUTRAL,
    "angry": SentimentLabel.NEGATIVE,
    "disappointed": SentimentLabel.NEGATIVE,
    "sad": SentimentLabel.NEGATIVE,
}

_cache: dict[str, tuple] = {}
LAST_OVERVIEW: dict = {}


def release_manner_models() -> None:
    """Drop classifier weights. The aspect list is kept for the summary stage."""
    _cache.clear()


def manner_ready() -> bool:
    needed = ("role", "aspect", "sentiment", "overall", "summary")
    return all((ROOT / name / "config.json").is_file() for name in needed)


def _load(name: str, kind: str):
    cached = _cache.get(name)
    if cached is not None:
        return cached
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoModelForSequenceClassification,
        AutoModelForTokenClassification,
        AutoTokenizer,
    )

    path = ROOT / name
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if kind == "token":
        model = AutoModelForTokenClassification.from_pretrained(path, local_files_only=True)
    elif kind == "seq2seq":
        model = AutoModelForSeq2SeqLM.from_pretrained(path, local_files_only=True)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True)
    model.eval()
    _cache[name] = (tokenizer, model)
    return tokenizer, model


def _label_name(model, index: int) -> str:
    mapping = model.config.id2label
    if index in mapping:
        return str(mapping[index])
    return str(mapping[str(index)])


def _predict(tokenizer, model, text: str) -> tuple[str, float]:
    batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        logits = model(**batch).logits[0]
        probs = torch.softmax(logits, dim=-1)
        index = int(probs.argmax())
    return _label_name(model, index), float(probs[index])


def _spans(text: str) -> list[tuple[str, float]]:
    tokenizer, model = _load("aspect", "token")
    enc = tokenizer(text, return_offsets_mapping=True, truncation=True, max_length=128, return_tensors="pt")
    offsets = enc.pop("offset_mapping")[0].tolist()
    with torch.no_grad():
        logits = model(**enc).logits[0]
        probs = torch.softmax(logits, dim=-1)
        pred = probs.argmax(dim=-1).tolist()
    found: list[tuple[str, float]] = []
    current = None
    scores: list[float] = []
    for (start, end), pred_id, prob in zip(offsets, pred, probs):
        if start == end:
            continue
        tag = _label_name(model, pred_id)
        score = float(prob[pred_id])
        if tag == "B-ASP" or (tag == "I-ASP" and current is None):
            if current:
                found.append((text[current[0] : current[1]].strip(), sum(scores) / len(scores)))
            current = [start, end]
            scores = [score]
        elif tag == "I-ASP" and current:
            current[1] = end
            scores.append(score)
        else:
            if current:
                found.append((text[current[0] : current[1]].strip(), sum(scores) / len(scores)))
            current = None
            scores = []
    if current:
        found.append((text[current[0] : current[1]].strip(), sum(scores) / len(scores)))
    return [(span, score) for span, score in found if len(span) >= 2]


def annotate_turns(turns: list[SpeakerTurn]) -> list[SpeakerTurn]:
    """Fill turn aspects and store the call overview for the summary stage."""
    global LAST_OVERVIEW
    if not manner_ready() or not turns:
        return turns

    role_tok, role_model = _load("role", "cls")
    speakers = list(dict.fromkeys(turn.speaker_id for turn in turns))
    agent_prob: dict[str, float] = {}
    role_of: dict[str, str] = {}
    for speaker in speakers:
        text = " ".join(turn.text for turn in turns if turn.speaker_id == speaker and turn.text.strip())
        if not text:
            role_of[speaker] = "customer"
            agent_prob[speaker] = 0.0
            continue
        batch = role_tok(text, return_tensors="pt", truncation=True, max_length=128)
        with torch.no_grad():
            probs = torch.softmax(role_model(**batch).logits[0], dim=-1)
        agent_index = int(role_model.config.label2id.get("agent", role_model.config.label2id.get("1", 1)))
        agent_prob[speaker] = float(probs[agent_index])
        role_of[speaker] = _label_name(role_model, int(probs.argmax()))
    if len(speakers) >= 2 and len(set(role_of.values())) == 1:
        agent = max(speakers, key=lambda speaker: agent_prob[speaker])
        for speaker in speakers:
            role_of[speaker] = "agent" if speaker == agent else "customer"

    sent_tok, sent_model = _load("sentiment", "cls")
    grouped: dict[str, list[dict]] = {"customer": [], "agent": []}
    for turn in turns:
        role = role_of.get(turn.speaker_id, "customer")
        aspects: dict[str, dict] = {}
        best_label = "neutral"
        best_score = 0.0
        spans = [item for item in _spans(turn.text or "") if len(item[0]) >= 3]
        spans = sorted(spans, key=lambda item: item[1], reverse=True)[:2]
        for span, span_score in spans:
            label, score = _predict(sent_tok, sent_model, f"{role} [SEP] {span} [SEP] {turn.text}")
            key = span
            suffix = 2
            while key in aspects:
                key = f"{span} ({suffix})"
                suffix += 1
            aspects[key] = {
                "label": label,
                "score": round(score, 4),
                "span_score": round(span_score, 4),
                "role": role,
                "kind": "solution" if role == "agent" else "problem",
            }
            grouped[role].append({"aspect": key, "sentiment": label})
            if score > best_score:
                best_label = label
                best_score = score
        turn.aspects = aspects
        turn.sentiment = COARSE.get(best_label, SentimentLabel.NEUTRAL)
        turn.sentiment_score = best_score
        turn.sentiment_scores = {label: 1.0 if label == best_label else 0.0 for label in LABELS}

    overall_tok, overall_model = _load("overall", "cls")
    overall: dict[str, str] = {}
    for role, items in grouped.items():
        bits = " ; ".join(f"{item['aspect']}={item['sentiment']}" for item in items)
        label, _score = _predict(overall_tok, overall_model, f"{role} [SEP] {bits}")
        overall[role] = label

    LAST_OVERVIEW.clear()
    LAST_OVERVIEW.update(
        {
            "roles": role_of,
            "customer_overall": overall.get("customer", "neutral"),
            "agent_overall": overall.get("agent", "neutral"),
            "customer_aspects": grouped["customer"],
            "agent_aspects": grouped["agent"],
        }
    )
    logger.info(
        "Manner ABSA customer=%s agent=%s aspects=%d",
        LAST_OVERVIEW["customer_overall"],
        LAST_OVERVIEW["agent_overall"],
        sum(len(items) for items in grouped.values()),
    )
    return turns


def summarize_manner() -> str:
    """Write the call summary from the aspect-sentiment list, not the raw transcript."""
    if not LAST_OVERVIEW:
        raise RuntimeError("Manner summary needs the aspect-sentiment list from the sentiment stage.")
    tokenizer, model = _load("summary", "seq2seq")
    lines = [
        f"customer_overall: {LAST_OVERVIEW['customer_overall']}",
        f"agent_overall: {LAST_OVERVIEW['agent_overall']}",
    ]
    for role, key in (("customer", "customer_aspects"), ("agent", "agent_aspects")):
        for item in LAST_OVERVIEW[key]:
            lines.append(f"{role} | {item['aspect']} | {item['sentiment']}")
    batch = tokenizer("summarize: " + " ".join(lines), return_tensors="pt", truncation=True, max_length=160)
    with torch.no_grad():
        output = model.generate(**batch, max_new_tokens=80, num_beams=1)
    text = tokenizer.decode(output[0], skip_special_tokens=True).strip()
    if not text:
        raise RuntimeError("Manner summarizer returned an empty summary.")
    return text
