"""Pipeline configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from call_analyzer.model_registry import ModelRegistry, ResolvedModel, load_model_registry


@dataclass
class PipelineConfig:
    """Configuration for all pipeline stages."""

    # Paths
    output_dir: Path = field(default_factory=lambda: Path("./outputs"))
    risk_rules_path: Path | None = None
    models_config_path: Path | None = None

    # Audio preprocessing
    target_sample_rate: int = 16000
    target_channels: int = 1
    normalize_peak: float = 0.95
    vad_threshold: float = 0.5
    noise_reduction: bool = True

    # Diarization (resolved from model registry; kept for CLI overrides)
    diarization_pipeline_id: str | None = None
    num_speakers: int | None = 2
    min_speakers: int | None = None
    max_speakers: int | None = None
    hf_token: str | None = None

    # Transcription (IndicConformer — Nepali decoder only)
    whisper_model: str | None = None  # resolved ASR checkpoint / HF id
    whisper_language: str | None = "ne"  # locked to Nepali; other codes are ignored
    whisper_task: str = "transcribe"
    whisper_initial_prompt: str = (
        "Customer service call in Nepali. "
        "Agent and customer discussing billing, internet, support, payment."
    )

    # Sentiment
    sentiment_model: str | None = None
    sentiment_context_turns: int = 1

    # Risk
    risk_model: str | None = None
    risk_zero_shot_labels: list[str] = field(
        default_factory=lambda: [
            "customer complaint or escalation",
            "abusive or insulting language",
            "payment dispute or refund request",
            "policy violation or compliance issue",
            "neutral conversation",
        ]
    )
    risk_model_threshold: float = 0.55

    # Summarization
    summarization_model: str | None = None
    summary_max_length: int = 200
    summary_min_length: int = 40

    # Runtime
    device: str | None = None
    batch_size: int = 8
    keep_intermediate: bool = True

    # Loaded at init — maps slot name -> resolved checkpoint
    model_registry: ModelRegistry = field(default_factory=ModelRegistry, repr=False)

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        if self.risk_rules_path is None:
            self.risk_rules_path = Path(__file__).parent.parent / "config" / "risk_rules.yaml"
        if self.models_config_path is None:
            self.models_config_path = Path(__file__).parent.parent / "config" / "models.yaml"
        if self.hf_token is None:
            self.hf_token = _resolve_hf_token()
        if self.device is None:
            self.device = _resolve_device()

        self.model_registry = load_model_registry(self.models_config_path)
        self._apply_model_registry()
        # Baseline IndicConformer always uses the Nepali tokenizer/language mask.
        self.whisper_language = "ne"

    def _apply_model_registry(self) -> None:
        """Resolve fine-tuned placeholders; CLI overrides win when explicitly set."""
        resolved = self.model_registry.resolve("diarization")
        if self.diarization_pipeline_id is None:
            self.diarization_pipeline_id = resolved.path

        resolved = self.model_registry.resolve("transcription")
        if self.whisper_model is None:
            self.whisper_model = resolved.path

        resolved = self.model_registry.resolve("sentiment")
        if self.sentiment_model is None:
            self.sentiment_model = resolved.path

        resolved = self.model_registry.resolve("risk")
        if self.risk_model is None:
            self.risk_model = resolved.path

        resolved = self.model_registry.resolve("summarization")
        if self.summarization_model is None:
            self.summarization_model = resolved.path

    def get_model(self, slot: str) -> ResolvedModel:
        """Return resolved model info for a pipeline stage."""
        return self.model_registry.resolve(slot)

    def model_summary(self) -> dict[str, dict]:
        return self.model_registry.summary()

    def intermediate_dir(self, call_id: str) -> Path:
        path = self.output_dir / call_id / "intermediate"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def report_dir(self, call_id: str) -> Path:
        path = self.output_dir / call_id
        path.mkdir(parents=True, exist_ok=True)
        return path


def _resolve_hf_token() -> str | None:
    for name in ("HF_TOKEN", "HUGGINGFACE_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        token = os.environ.get(name)
        if token and token.strip():
            return token.strip()
    cached = Path.home() / ".cache" / "huggingface" / "token"
    if cached.is_file():
        text = cached.read_text(encoding="utf-8").strip()
        if text:
            return text
    return None


def _resolve_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
