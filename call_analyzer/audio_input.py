"""Stage 1: Audio input — file upload and webhook ingestion."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from call_analyzer.config import PipelineConfig

SUPPORTED_EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".wma"}


class AudioInputError(ValueError):
    pass


def validate_audio_path(path: Path) -> Path:
    """Ensure the path exists and has a supported extension."""
    path = Path(path).resolve()
    if not path.is_file():
        raise AudioInputError(f"Audio file not found: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise AudioInputError(
            f"Unsupported audio format '{path.suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    return path


def ingest_file_upload(source: Path, config: PipelineConfig, call_id: str | None = None) -> tuple[str, Path]:
    """
    Copy an uploaded audio file into the pipeline workspace.

    Returns (call_id, staged_path).
    """
    source = validate_audio_path(source)
    call_id = call_id or _generate_call_id(source.stem)
    staged = config.output_dir / "uploads" / call_id / source.name
    staged.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != staged.resolve():
        shutil.copy2(source, staged)
    return call_id, staged


def ingest_bytes(
    data: bytes,
    filename: str,
    config: PipelineConfig,
    call_id: str | None = None,
) -> tuple[str, Path]:
    """Ingest raw audio bytes (e.g. from a webhook multipart upload)."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise AudioInputError(f"Unsupported audio format: {suffix}")
    call_id = call_id or uuid.uuid4().hex[:12]
    staged = config.output_dir / "uploads" / call_id / Path(filename).name
    staged.parent.mkdir(parents=True, exist_ok=True)
    staged.write_bytes(data)
    return call_id, staged


def _generate_call_id(stem: str) -> str:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)
    return f"{safe}_{uuid.uuid4().hex[:8]}"
