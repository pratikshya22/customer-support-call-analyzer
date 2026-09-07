"""Build pyannote pipeline config.yaml for a fine-tuned segmentation checkpoint."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

PIPELINE_ID = "pyannote/speaker-diarization-community-1"
DEFAULT_CKPT_NAME = "segmentation-finetuned.ckpt"
CONFIG_NAME = "config.yaml"


def ensure_diarization_config(
    model_dir: Path,
    hf_token: str | None,
    pipeline_id: str = PIPELINE_ID,
) -> Path:
    """
    Ensure models/diarization has a config.yaml pointing at segmentation-finetuned.ckpt.

    If config.yaml already exists, it is returned as-is.
    Otherwise one is generated from the pretrained community-1 pipeline template.
    """
    model_dir = Path(model_dir).resolve()
    config_path = model_dir / CONFIG_NAME
    ckpt_path = model_dir / DEFAULT_CKPT_NAME

    if config_path.is_file():
        return _normalize_config_paths(model_dir, config_path)

    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"No {CONFIG_NAME} or {DEFAULT_CKPT_NAME} found in {model_dir}"
        )

    if not hf_token:
        raise RuntimeError("HF_TOKEN required to build diarization config from checkpoint.")

    logger.info("Generating %s for fine-tuned checkpoint %s", config_path, ckpt_path.name)
    config = _build_config_from_pretrained(ckpt_path, hf_token, pipeline_id)
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    logger.info("Wrote diarization pipeline config: %s", config_path)
    return config_path


def _normalize_config_paths(model_dir: Path, config_path: Path) -> Path:
    """Rewrite stale absolute checkpoint paths to the local fine-tuned ckpt."""
    ckpt_path = model_dir / DEFAULT_CKPT_NAME
    if not ckpt_path.is_file():
        return config_path

    with open(config_path, encoding="utf-8") as fp:
        raw = yaml.safe_load(fp) or {}

    params = raw.setdefault("pipeline", {}).setdefault("params", {})
    wanted = ckpt_path.resolve().as_posix()
    current = str(params.get("segmentation") or "")
    current_path = Path(current) if current else None
    if current_path is not None and not current_path.is_absolute():
        current_path = model_dir / current_path
    if current_path is None or not current_path.is_file() or current_path.resolve().as_posix() != wanted:
        params["segmentation"] = wanted
        config_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
        logger.info("Normalized diarization checkpoint path in %s", config_path)
    return config_path


def _build_config_from_pretrained(ckpt_path: Path, hf_token: str, pipeline_id: str) -> dict:
    import torch
    from pyannote.audio import Pipeline

    pretrained = Pipeline.from_pretrained(pipeline_id, token=hf_token)

    def public_spec(spec, subfolder: str):
        if isinstance(spec, dict):
            return {k: v for k, v in spec.items() if k not in ("token", "cache_dir")}
        return {"checkpoint": pipeline_id, "subfolder": subfolder}

    # Published clustering hyper-parameters from the loaded pipeline
    tuned_params = {}
    if hasattr(pretrained, "parameters"):
        try:
            tuned_params = {
                k: float(v) if isinstance(v, (int, float)) else v
                for k, v in pretrained.parameters(instantiated=True)
            }
        except Exception:
            tuned_params = {}

    return {
        "pipeline": {
            "name": "pyannote.audio.pipelines.SpeakerDiarization",
            "params": {
                "segmentation": ckpt_path.as_posix(),
                "segmentation_step": float(pretrained.segmentation_step),
                "embedding": public_spec(pretrained.embedding, "embedding"),
                "embedding_exclude_overlap": bool(pretrained.embedding_exclude_overlap),
                "plda": public_spec(pretrained.plda, "plda"),
                "clustering": pretrained.klustering,
                "segmentation_batch_size": getattr(pretrained, "segmentation_batch_size", 32),
                "embedding_batch_size": getattr(pretrained, "embedding_batch_size", 32),
            },
        },
        "params": json.loads(json.dumps(tuned_params, default=float)),
    }


def resolve_diarization_model_path(model_dir: Path, hf_token: str | None) -> str:
    """Return path loadable by Pipeline.from_pretrained (config.yaml)."""
    model_dir = Path(model_dir).resolve()
    if (model_dir / CONFIG_NAME).is_file():
        _normalize_config_paths(model_dir, model_dir / CONFIG_NAME)
        return str(model_dir / CONFIG_NAME)
    if (model_dir / DEFAULT_CKPT_NAME).is_file():
        return str(ensure_diarization_config(model_dir, hf_token))
    if model_dir.is_file() and model_dir.suffix in {".yaml", ".yml"}:
        return str(model_dir)
    raise FileNotFoundError(f"No diarization config or checkpoint in {model_dir}")
