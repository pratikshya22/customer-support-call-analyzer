"""Model registry — resolves fine-tuned vs baseline checkpoints for each pipeline stage."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml

logger = logging.getLogger(__name__)

ModelSource = Literal["finetuned", "baseline", "placeholder"]

# Minimum files expected per slot when finetuned_path is configured
_ARTIFACT_MARKERS: dict[str, tuple[str, ...]] = {
    "diarization": ("config.yaml", "segmentation-finetuned.ckpt"),
    "transcription": ("config.json",),
    "sentiment": ("config.json",),
    "risk": ("config.json",),
    "summarization": ("config.json",),
}


@dataclass
class ModelSlot:
    """One trainable component in the pipeline."""

    name: str
    description: str
    finetuned_path: str | None
    baseline: str

    def resolve(self, require_finetuned: bool = False) -> "ResolvedModel":
        return resolve_slot(self, require_finetuned)


@dataclass
class ResolvedModel:
    slot: str
    path: str
    source: ModelSource
    baseline: str
    description: str
    finetuned_path: str | None = None
    ready: bool = True
    message: str = ""

    def to_dict(self) -> dict:
        return {
            "slot": self.slot,
            "path": self.path,
            "source": self.source,
            "baseline": self.baseline,
            "description": self.description,
            "finetuned_path": self.finetuned_path,
            "ready": self.ready,
            "message": self.message,
        }


@dataclass
class ModelRegistry:
    slots: dict[str, ModelSlot] = field(default_factory=dict)
    require_finetuned: bool = False
    config_path: Path | None = None

    def resolve(self, name: str) -> ResolvedModel:
        if name not in self.slots:
            raise KeyError(f"Unknown model slot: {name}")
        return self.slots[name].resolve(self.require_finetuned)

    def summary(self) -> dict[str, dict]:
        return {name: self.resolve(name).to_dict() for name in self.slots}

    def log_status(self) -> None:
        logger.info("Model registry (%s):", self.config_path or "defaults")
        for name in self.slots:
            resolved = self.resolve(name)
            logger.info(
                "  [%s] %s -> %s (%s)",
                name,
                resolved.source,
                resolved.path,
                resolved.message or "ok",
            )


def resolve_slot(slot: ModelSlot, require_finetuned: bool = False) -> ResolvedModel:
    """Pick fine-tuned checkpoint if present; otherwise baseline or placeholder."""
    if not slot.finetuned_path:
        return ResolvedModel(
            slot=slot.name,
            path=slot.baseline,
            source="baseline",
            baseline=slot.baseline,
            description=slot.description,
            finetuned_path=None,
            ready=True,
            message="Using baseline pretrained model (no finetuned_path configured).",
        )

    path = Path(slot.finetuned_path)
    if not path.is_absolute():
        root = Path(__file__).resolve().parent.parent
        path = (root / path).resolve()

    if _has_artifacts(slot.name, path):
        resolved_path = str(path / "config.yaml") if (path / "config.yaml").is_file() else str(path)
        if slot.name == "diarization" and (path / "segmentation-finetuned.ckpt").is_file():
            resolved_path = str(path)  # diarization.py will build/load config.yaml
        return ResolvedModel(
            slot=slot.name,
            path=resolved_path,
            source="finetuned",
            baseline=slot.baseline,
            description=slot.description,
            finetuned_path=slot.finetuned_path,
            ready=True,
            message="Fine-tuned checkpoint loaded.",
        )

    msg = (
        f"Fine-tuned path configured but checkpoint not found: {path}. "
        f"Train your {slot.name} model and save artifacts here, "
        f"or set finetuned_path: null in config/models.yaml to use baseline."
    )

    if require_finetuned:
        raise FileNotFoundError(msg)

    logger.warning("%s Falling back to baseline: %s", slot.name, slot.baseline)
    return ResolvedModel(
        slot=slot.name,
        path=slot.baseline,
        source="placeholder",
        baseline=slot.baseline,
        description=slot.description,
        finetuned_path=slot.finetuned_path,
        ready=False,
        message=msg,
    )


def _has_artifacts(slot_name: str, path: Path) -> bool:
    if path.is_file():
        return path.exists()
    if not path.is_dir():
        return False
    if slot_name == "diarization":
        return (path / "config.yaml").is_file() and (path / "segmentation-finetuned.ckpt").is_file()
    if slot_name == "transcription":
        if path.is_file() and path.suffix == ".nemo":
            return True
        return any(path.glob("*.nemo")) or (
            (path / "config.json").is_file()
            and any(
                (path / name).is_file()
                for name in (
                    "model.safetensors",
                    "model.safetensors.index.json",
                    "pytorch_model.bin",
                    "adapter_model.safetensors",
                )
            )
        )
    if slot_name == "sentiment":
        ae = path / "aspect_extraction"
        asc = path / "aspect_sentiment_classification"
        if (ae / "config.json").is_file() and (asc / "config.json").is_file():
            return any((ae / n).is_file() for n in ("model.safetensors", "pytorch_model.bin")) and any(
                (asc / n).is_file() for n in ("model.safetensors", "pytorch_model.bin")
            )
    markers = _ARTIFACT_MARKERS.get(slot_name, ("config.json",))
    if not any((path / marker).is_file() for marker in markers):
        return False
    weight_names = (
        "model.safetensors",
        "model.safetensors.index.json",
        "pytorch_model.bin",
        "tf_model.h5",
        "adapter_model.safetensors",
        "adapter_model.bin",
        "segmentation-finetuned.ckpt",
    )
    return any((path / name).is_file() for name in weight_names)


def load_model_registry(config_path: Path | None = None) -> ModelRegistry:
    """Load model slots from config/models.yaml."""
    root = Path(__file__).resolve().parent.parent
    path = config_path or (root / "config" / "models.yaml")

    if not path.is_file():
        logger.warning("Model config not found at %s; using built-in baselines.", path)
        return _default_registry(path)

    with open(path, encoding="utf-8") as fp:
        raw = yaml.safe_load(fp) or {}

    slots: dict[str, ModelSlot] = {}
    for name, spec in (raw.get("models") or {}).items():
        slots[name] = ModelSlot(
            name=name,
            description=spec.get("description", name),
            finetuned_path=spec.get("finetuned_path"),
            baseline=spec.get("baseline", ""),
        )

    return ModelRegistry(
        slots=slots,
        require_finetuned=bool(raw.get("require_finetuned", False)),
        config_path=path,
    )


def _default_registry(path: Path) -> ModelRegistry:
    defaults = {
        "diarization": ("pyannote/speaker-diarization-community-1", "Speaker diarization"),
        "transcription": ("bodhan-ai/indic-transcribe-core", "Bodhan Indic-Transcribe-core Nepali"),
        "sentiment": ("nlptown/bert-base-multilingual-uncased-sentiment", "Sentiment"),
        "risk": ("gemini-2.5-flash", "Gemini LLM whole-call risk"),
        "summarization": ("facebook/mbart-large-50", "mBART-large-50 Nepali call summarization"),
    }
    slots = {
        name: ModelSlot(name=name, description=desc, finetuned_path=None, baseline=baseline)
        for name, (baseline, desc) in defaults.items()
    }
    return ModelRegistry(slots=slots, config_path=path)
