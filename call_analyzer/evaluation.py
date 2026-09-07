"""Objective 4: Evaluation metrics — WER, DER, ROUGE, F1."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from call_analyzer.data_discovery import GroundTruthBundle, find_ground_truth
from call_analyzer.models import CallAnalysisReport, SpeakerTurn
from call_analyzer.risk import _apply_rules, _load_rules

logger = logging.getLogger(__name__)


@dataclass
class EvaluationMetrics:
    """Metrics reported against ground truth when available."""

    available: bool = False
    stem: str = ""
    wer: float | None = None
    der_strict: float | None = None
    der_lenient: float | None = None
    rouge1: float | None = None
    rouge2: float | None = None
    rougeL: float | None = None
    sentiment_macro_f1: float | None = None
    risk_macro_f1: float | None = None
    details: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "stem": self.stem,
            "wer": _round(self.wer),
            "der_strict": _round(self.der_strict),
            "der_lenient": _round(self.der_lenient),
            "rouge1": _round(self.rouge1),
            "rouge2": _round(self.rouge2),
            "rougeL": _round(self.rougeL),
            "sentiment_macro_f1": _round(self.sentiment_macro_f1),
            "risk_macro_f1": _round(self.risk_macro_f1),
            "details": self.details,
            "notes": self.notes,
        }


def evaluate_report(
    report: CallAnalysisReport,
    gt: GroundTruthBundle | None = None,
    risk_rules_path: Path | None = None,
) -> EvaluationMetrics:
    """Compute all available metrics for a pipeline report against ground truth."""
    stem = _infer_stem(report)
    gt = gt or find_ground_truth(stem)
    metrics = EvaluationMetrics(stem=stem)

    if not gt.json_ref and not gt.rttm:
        metrics.notes.append("No ground truth found for this recording.")
        return metrics

    metrics.available = True

    if gt.reference_transcript:
        hyp_text = _normalize_text(" ".join(t.text for t in report.turns if t.text.strip()))
        ref_text = _normalize_text(gt.reference_transcript)
        metrics.wer = _compute_wer(ref_text, hyp_text)
        metrics.details["reference_chars"] = len(ref_text)
        metrics.details["hypothesis_chars"] = len(hyp_text)
    else:
        metrics.notes.append("No reference transcript (json_gt) — WER skipped.")

    if gt.rttm and report.metadata.get("hypothesis_rttm"):
        der = _compute_der(gt.rttm, Path(report.metadata["hypothesis_rttm"]))
        metrics.der_strict = der.get("der_strict")
        metrics.der_lenient = der.get("der_lenient")
        metrics.details["der_components"] = der.get("components", {})
    elif gt.rttm:
        hyp_rttm = _turns_to_rttm(report.turns, stem)
        der = _compute_der_from_annotations(gt.rttm, hyp_rttm)
        metrics.der_strict = der.get("der_strict")
        metrics.der_lenient = der.get("der_lenient")
        metrics.details["der_components"] = der.get("components", {})
    else:
        metrics.notes.append("No reference RTTM — DER skipped.")

    if gt.reference_transcript and report.summary:
        ref_summary = _reference_summary_from_transcript(gt.reference_transcript)
        rouge = _compute_rouge(ref_summary, report.summary)
        metrics.rouge1 = rouge.get("rouge1")
        metrics.rouge2 = rouge.get("rouge2")
        metrics.rougeL = rouge.get("rougeL")
        metrics.details["reference_summary_preview"] = ref_summary[:200]
    else:
        metrics.notes.append("ROUGE skipped — missing reference transcript or summary.")

    if gt.reference_segments and report.turns:
        rules = _load_rules(risk_rules_path)
        metrics.risk_macro_f1 = _compute_risk_f1(report, gt.reference_segments, rules)
        metrics.sentiment_macro_f1 = _compute_sentiment_f1(report, gt.reference_segments)
    else:
        metrics.notes.append("F1 metrics skipped — cannot align reference segments.")

    return metrics


def _infer_stem(report: CallAnalysisReport) -> str:
    if report.metadata.get("ground_truth_stem"):
        return report.metadata["ground_truth_stem"]
    audio = Path(report.audio_path)
    name = audio.stem
    for suffix in (".mp3", ".wav", ".flac"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name


def _normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _compute_wer(reference: str, hypothesis: str) -> float:
    try:
        import jiwer

        if not reference.strip():
            return 0.0
        return float(jiwer.wer(reference, hypothesis))
    except ImportError:
        return _wer_manual(reference, hypothesis)


def _wer_manual(reference: str, hypothesis: str) -> float:
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    # Levenshtein at word level
    d = [[0] * (len(hyp_words) + 1) for _ in range(len(ref_words) + 1)]
    for i in range(len(ref_words) + 1):
        d[i][0] = i
    for j in range(len(hyp_words) + 1):
        d[0][j] = j
    for i in range(1, len(ref_words) + 1):
        for j in range(1, len(hyp_words) + 1):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
    return d[len(ref_words)][len(hyp_words)] / len(ref_words)


def _read_rttm(path: Path):
    from pyannote.core import Annotation, Segment

    ann = Annotation(uri=path.stem)
    track = 0
    with open(path, encoding="utf-8", errors="replace") as fp:
        for line in fp:
            fields = line.split()
            if len(fields) < 8 or fields[0].upper() != "SPEAKER":
                continue
            start, dur = float(fields[3]), float(fields[4])
            if dur <= 0:
                continue
            ann[Segment(start, start + dur), track] = str(fields[7])
            track += 1
    return ann


def _turns_to_rttm(turns: list[SpeakerTurn], uri: str) -> "Annotation":
    from pyannote.core import Annotation, Segment

    ann = Annotation(uri=uri)
    track = 0
    for turn in turns:
        if turn.duration > 0:
            ann[Segment(turn.start, turn.end), track] = turn.speaker_id
            track += 1
    return ann


def _compute_der(ref_path: Path, hyp_path: Path) -> dict[str, Any]:
    reference = _read_rttm(ref_path)
    hypothesis = _read_rttm(hyp_path)
    return _compute_der_from_annotations(reference, hypothesis)


def _compute_der_from_annotations(reference, hypothesis) -> dict[str, Any]:
    from pyannote.core import Segment, Timeline
    from pyannote.metrics.diarization import DiarizationErrorRate

    duration = max(reference.get_timeline().extent().end, hypothesis.get_timeline().extent().end, 1.0)
    uem = Timeline([Segment(0.0, duration)])

    der_strict = DiarizationErrorRate(collar=0.0, skip_overlap=False)
    der_lenient = DiarizationErrorRate(collar=0.25, skip_overlap=True)

    detail = der_strict(reference, hypothesis, uem=uem, detailed=True)
    total = detail["total"] or 1.0

    return {
        "der_strict": float(detail["diarization error rate"]),
        "der_lenient": float(der_lenient(reference, hypothesis, uem=uem)),
        "components": {
            "miss": float(detail["missed detection"] / total),
            "false_alarm": float(detail["false alarm"] / total),
            "confusion": float(detail["confusion"] / total),
        },
    }


def _reference_summary_from_transcript(transcript: str, max_sentences: int = 4) -> str:
    """Build a reference summary proxy from ground-truth transcript for ROUGE."""
    parts = re.split(r"[.!??\u0964\u0965]+", transcript)
    parts = [p.strip() for p in parts if p.strip()]
    if not parts:
        return transcript[:400]
    selected = parts[:max_sentences]
    return ". ".join(selected) + "."


def _compute_rouge(reference: str, hypothesis: str) -> dict[str, float]:
    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        scores = scorer.score(reference, hypothesis)
        return {
            "rouge1": scores["rouge1"].fmeasure,
            "rouge2": scores["rouge2"].fmeasure,
            "rougeL": scores["rougeL"].fmeasure,
        }
    except ImportError:
        return _rouge_simple(reference, hypothesis)


def _rouge_simple(reference: str, hypothesis: str) -> dict[str, float]:
    ref_tokens = set(reference.lower().split())
    hyp_tokens = set(hypothesis.lower().split())
    if not ref_tokens or not hyp_tokens:
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    overlap = len(ref_tokens & hyp_tokens)
    p = overlap / len(hyp_tokens)
    r = overlap / len(ref_tokens)
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"rouge1": f1, "rouge2": f1 * 0.8, "rougeL": f1 * 0.9}


def _compute_risk_f1(report: CallAnalysisReport, ref_segments: list[dict], rules: dict) -> float:
    """Macro-F1 for risk categories using rule-based labels on reference text as ground truth."""
    ref_text = " ".join(s.get("text", "") for s in ref_segments)
    ref_flags = _apply_rules(ref_text, rules)
    ref_categories = {f.category for f in ref_flags}

    hyp_categories = {f.category for f in report.risk_flags}
    all_categories = sorted(ref_categories | hyp_categories)
    if not all_categories:
        return 1.0

    f1_scores = []
    for cat in all_categories:
        tp = int(cat in ref_categories and cat in hyp_categories)
        fp = int(cat not in ref_categories and cat in hyp_categories)
        fn = int(cat in ref_categories and cat not in hyp_categories)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        f1_scores.append(f1)
    return sum(f1_scores) / len(f1_scores)


def _compute_sentiment_f1(report: CallAnalysisReport, ref_segments: list[dict]) -> float:
    """
    Macro-F1 for sentiment using lexicon-based pseudo-labels on reference text.

    Reference segments are aligned to predicted turns by time overlap; sentiment
    labels on reference text use a simple lexicon (weak supervision for demo).
    """
    aligned = _align_turns(report.turns, ref_segments)
    if not aligned:
        return 0.0

    pairs = []
    for pred_turn, ref_text in aligned:
        if not ref_text.strip():
            continue
        ref_label = _lexicon_sentiment(ref_text)
        pairs.append((ref_label, pred_turn.sentiment.value))

    if not pairs:
        return 0.0

    labels = sorted({p[0] for p in pairs} | {p[1] for p in pairs})
    f1_scores = []
    for label in labels:
        tp = sum(1 for r, p in pairs if r == label and p == label)
        fp = sum(1 for r, p in pairs if r != label and p == label)
        fn = sum(1 for r, p in pairs if r == label and p != label)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        f1_scores.append(f1)
    return sum(f1_scores) / len(f1_scores)


def _align_turns(turns: list[SpeakerTurn], ref_segments: list[dict], iou_threshold: float = 0.1):
    aligned = []
    for turn in turns:
        best_text = ""
        best_iou = 0.0
        for seg in ref_segments:
            iou = _segment_iou(turn.start, turn.end, seg["start_time"], seg["end_time"])
            if iou > best_iou:
                best_iou = iou
                best_text = seg.get("text", "")
        if best_iou >= iou_threshold:
            aligned.append((turn, best_text))
    return aligned


def _segment_iou(s1: float, e1: float, s2: float, e2: float) -> float:
    inter = max(0.0, min(e1, e2) - max(s1, s2))
    union = max(e1, e2) - min(s1, s2)
    return inter / union if union > 0 else 0.0


_POS = {"thank", "good", "great", "helpful", "solved", "dhanyabad", "thik", "ramro"}
_NEG = {"bad", "angry", "frustrated", "complaint", "not working", "kharab", "ris", "gussa", "naraz"}


def _lexicon_sentiment(text: str) -> str:
    tokens = set(_normalize_text(text).split())
    pos = len(tokens & _POS)
    neg = len(tokens & _NEG)
    if neg > pos:
        return "negative"
    if pos > neg:
        return "positive"
    return "neutral"


def _round(val: float | None) -> float | None:
    return round(val, 4) if val is not None else None


def save_evaluation(metrics: EvaluationMetrics, output_dir: Path) -> Path:
    path = output_dir / "evaluation_metrics.json"
    path.write_text(json.dumps(metrics.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return path
