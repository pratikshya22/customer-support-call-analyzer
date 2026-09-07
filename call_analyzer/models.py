"""Shared data models for the call analysis pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any


class SentimentLabel(str, Enum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def priority(self) -> str:
        return {
            RiskLevel.LOW: "P4 — Low",
            RiskLevel.MEDIUM: "P3 — Medium",
            RiskLevel.HIGH: "P2 — High",
            RiskLevel.CRITICAL: "P1 — Critical",
        }[self]


@dataclass
class RiskFlag:
    """A detected risk event on a speaker turn."""

    category: str
    level: RiskLevel
    trigger: str
    description: str
    source: str  # "rule" or "model"
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["level"] = self.level.value
        return d


@dataclass
class SpeakerTurn:
    """One diarized speaker segment with downstream annotations."""

    turn_id: int
    speaker_id: str
    start: float
    end: float
    text: str = ""
    language: str | None = None
    sentiment: SentimentLabel = SentimentLabel.NEUTRAL
    sentiment_score: float = 0.0
    sentiment_scores: dict[str, float] = field(default_factory=dict)
    risks: list[RiskFlag] = field(default_factory=list)
    aspects: dict[str, dict] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "speaker_id": self.speaker_id,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "text": self.text,
            "language": self.language,
            "sentiment": self.sentiment.value,
            "sentiment_score": round(self.sentiment_score, 4),
            "sentiment_scores": {k: round(v, 4) for k, v in self.sentiment_scores.items()},
            "risks": [r.to_dict() for r in self.risks],
            "aspects": self.aspects,
        }


@dataclass
class DiarizationSegment:
    """Raw diarization output before transcription."""

    speaker_id: str
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class PreprocessedAudio:
    """Normalized audio ready for downstream models."""

    waveform_path: str
    sample_rate: int
    duration: float
    channels: int
    vad_segments: list[tuple[float, float]] = field(default_factory=list)


@dataclass
class SpeakerStats:
    speaker_id: str
    total_duration: float
    turn_count: int
    dominant_sentiment: str
    risk_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CallAnalysisReport:
    """Unified end-to-end call analysis output."""

    call_id: str
    audio_path: str
    duration: float
    turns: list[SpeakerTurn]
    summary: str
    overall_sentiment: SentimentLabel
    overall_risk_level: RiskLevel
    risk_flags: list[RiskFlag]
    speaker_stats: list[SpeakerStats]
    call_outcome: str = "information_only"
    outcome_confidence: float = 0.0
    outcome_evidence: list[str] = field(default_factory=list)
    coaching_recommendations: list[str] = field(default_factory=list)
    evaluation: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "audio_path": self.audio_path,
            "duration": round(self.duration, 3),
            "turns": [t.to_dict() for t in self.turns],
            "summary": self.summary,
            "overall_sentiment": self.overall_sentiment.value,
            "overall_risk_level": self.overall_risk_level.value,
            "priority": self.overall_risk_level.priority,
            "call_outcome": self.call_outcome,
            "outcome_confidence": round(self.outcome_confidence, 4),
            "outcome_evidence": self.outcome_evidence,
            "coaching_recommendations": self.coaching_recommendations,
            "risk_flags": [r.to_dict() for r in self.risk_flags],
            "speaker_stats": [s.to_dict() for s in self.speaker_stats],
            "evaluation": self.evaluation,
            "metadata": self.metadata,
        }
