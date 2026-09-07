"""Stage 6: Hybrid risk detection — rule-based triggers + zero-shot classifier."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline as hf_pipeline

from call_analyzer.config import PipelineConfig
from call_analyzer.models import RiskFlag, RiskLevel, SpeakerTurn

logger = logging.getLogger(__name__)

_risk_model_cache: dict[str, object] = {}
_rules_cache: dict[str, dict] = {}


def detect_risks(turns: list[SpeakerTurn], config: PipelineConfig) -> tuple[list[SpeakerTurn], list[RiskFlag]]:
    """
    Apply hybrid risk detection to each turn.

    1. Rule-based keyword/phrase matching (policy, abuse, payment, escalation)
    2. Zero-shot classification for indirect wording
    """
    rules = _load_rules(config.risk_rules_path)
    classifier = _get_risk_model(config)
    all_flags: list[RiskFlag] = []

    for turn in turns:
        if not turn.text.strip():
            continue
        turn_flags: list[RiskFlag] = []
        turn_flags.extend(_apply_rules(turn.text, rules))
        turn_flags.extend(_apply_model(turn.text, classifier, rules, config))
        turn_flags = _deduplicate_flags(turn_flags)
        turn.risks = turn_flags
        all_flags.extend(turn_flags)

    call_flags = _deduplicate_flags(all_flags)
    logger.info("Risk detection: %d turn-level flags, %d unique call-level flags", len(all_flags), len(call_flags))
    return turns, call_flags


def _load_rules(path: Path | None) -> dict:
    key = str(path)
    if key in _rules_cache:
        return _rules_cache[key]
    if path is None or not path.is_file():
        logger.warning("Risk rules file not found; using empty rules")
        return {"categories": {}, "model_label_mapping": {}}
    with open(path, encoding="utf-8") as fp:
        rules = yaml.safe_load(fp)
    _rules_cache[key] = rules
    return rules


def _get_risk_model(config: PipelineConfig):
    model_info = config.get_model("risk")
    key = model_info.path
    if key in _risk_model_cache:
        return _risk_model_cache[key]

    path = Path(key)
    cats_file = path / "risk_categories.json" if path.is_dir() else None
    try:
        if path.is_dir() and (path / "config.json").is_file():
            logger.info("Loading fine-tuned risk classifier [%s]: %s", model_info.source, key)
            tokenizer = AutoTokenizer.from_pretrained(key)
            model = AutoModelForSequenceClassification.from_pretrained(key)
            model.to(config.device)
            model.eval()
            categories = json.loads(cats_file.read_text(encoding="utf-8")) if cats_file and cats_file.is_file() else []
            thr_file = path / "thresholds.json"
            thresholds = {}
            if thr_file.is_file():
                thresholds = json.loads(thr_file.read_text(encoding="utf-8"))
            bundle = {
                "type": "finetuned",
                "tokenizer": tokenizer,
                "model": model,
                "categories": categories,
                "thresholds": thresholds,
            }
        else:
            logger.info("Loading zero-shot risk model [%s]: %s", model_info.source, key)
            device = 0 if config.device == "cuda" else -1
            bundle = {
                "type": "zero_shot",
                "classifier": hf_pipeline("zero-shot-classification", model=key, device=device),
            }
    except Exception as exc:
        logger.warning("Risk model failed to load (%s); using rule-based detection only", exc)
        bundle = {"type": "rules_only"}
    _risk_model_cache[key] = bundle
    return bundle


def _apply_model(text: str, bundle, rules: dict, config: PipelineConfig) -> list[RiskFlag]:
    if bundle is None or bundle.get("type") == "rules_only":
        return []
    if bundle.get("type") == "finetuned":
        return _apply_finetuned(text, bundle, rules, config)
    classifier = bundle.get("classifier")
    if classifier is None:
        return []
    return _apply_zero_shot(text, classifier, rules, config)


def _apply_finetuned(text: str, bundle: dict, rules: dict, config: PipelineConfig) -> list[RiskFlag]:
    tokenizer = bundle["tokenizer"]
    model = bundle["model"]
    categories = bundle["categories"]
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    inputs = {k: v.to(config.device) for k, v in inputs.items()}
    with torch.no_grad():
        probs = torch.sigmoid(model(**inputs).logits).squeeze().cpu().tolist()
    if isinstance(probs, float):
        probs = [probs]

    flags: list[RiskFlag] = []
    thresholds = bundle.get("thresholds") or {}
    for cat, score in zip(categories, probs):
        thr = float(thresholds.get(cat, config.risk_model_threshold))
        if score < thr:
            continue
        spec = rules.get("categories", {}).get(cat, {})
        flags.append(
            RiskFlag(
                category=cat,
                level=RiskLevel(spec.get("level", "medium")),
                trigger=cat,
                description=spec.get("description", f"Fine-tuned risk: {cat}"),
                source="model",
                confidence=float(score),
            )
        )
    return flags


def _apply_rules(text: str, rules: dict) -> list[RiskFlag]:
    flags: list[RiskFlag] = []
    lower = text.lower()
    for category, spec in rules.get("categories", {}).items():
        level = RiskLevel(spec.get("level", "medium"))
        description = spec.get("description", category)
        for pattern in spec.get("patterns", []):
            if pattern.lower() in lower:
                flags.append(
                    RiskFlag(
                        category=category,
                        level=level,
                        trigger=pattern,
                        description=description,
                        source="rule",
                        confidence=1.0,
                    )
                )
    return flags


def _apply_zero_shot(text: str, classifier, rules: dict, config: PipelineConfig) -> list[RiskFlag]:
    if classifier is None:
        return []
    labels = config.risk_zero_shot_labels
    try:
        result = classifier(text, candidate_labels=labels, multi_label=True)
    except Exception as exc:
        logger.warning("Zero-shot risk classification failed: %s", exc)
        return []

    flags: list[RiskFlag] = []
    mapping = rules.get("model_label_mapping", {})
    for label, score in zip(result["labels"], result["scores"]):
        if label == "neutral conversation" or score < config.risk_model_threshold:
            continue
        spec = mapping.get(label, {"category": "model_detected", "level": "medium"})
        flags.append(
            RiskFlag(
                category=spec.get("category", "model_detected"),
                level=RiskLevel(spec.get("level", "medium")),
                trigger=label,
                description=f"Model detected: {label}",
                source="model",
                confidence=float(score),
            )
        )
    return flags


def _deduplicate_flags(flags: list[RiskFlag]) -> list[RiskFlag]:
    seen: set[tuple] = set()
    out: list[RiskFlag] = []
    for flag in flags:
        key = (flag.category, flag.trigger.lower())
        if key not in seen:
            seen.add(key)
            out.append(flag)
    return out


def aggregate_risk_level(flags: list[RiskFlag]) -> RiskLevel:
    """Determine overall call risk from all detected flags."""
    if not flags:
        return RiskLevel.LOW
    priority = {
        RiskLevel.LOW: 0,
        RiskLevel.MEDIUM: 1,
        RiskLevel.HIGH: 2,
        RiskLevel.CRITICAL: 3,
    }
    max_level = max(flags, key=lambda f: priority[f.level])
    return max_level.level
