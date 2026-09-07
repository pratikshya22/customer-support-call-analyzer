"""Discover project datasets: audio, RTTM, JSON ground truth."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIO_EXTENSIONS = (".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".wma")


@dataclass
class DatasetPaths:
    audio_dir: Path
    rttm_dir: Path
    json_dir: Path


@dataclass
class GroundTruthBundle:
    stem: str
    audio: Path | None
    rttm: Path | None
    json_ref: Path | None
    reference_transcript: str = ""
    reference_segments: list[dict] | None = None


def default_dataset_paths() -> DatasetPaths:
    return DatasetPaths(
        audio_dir=_first_existing([ROOT / "dataset" / "CSR_Call_Records", ROOT / "dataset"]),
        rttm_dir=_first_existing([ROOT / "dataset" / "CSR_Call_Records", ROOT / "ground_truth"]),
        json_dir=_first_existing([ROOT / "json _gt", ROOT / "json_gt"]),
    )


def _first_existing(candidates: list[Path]) -> Path:
    for path in candidates:
        if path.is_dir():
            return path
    return candidates[0]


def find_audio(stem: str, audio_dir: Path) -> Path | None:
    for ext in AUDIO_EXTENSIONS:
        candidate = audio_dir / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    if audio_dir.is_dir():
        for path in sorted(audio_dir.rglob("*")):
            if path.suffix.lower() not in AUDIO_EXTENSIONS:
                continue
            if path.stem == stem or path.name.startswith(stem):
                return path
    return None


def find_ground_truth(stem: str, paths: DatasetPaths | None = None) -> GroundTruthBundle:
    paths = paths or default_dataset_paths()
    audio = find_audio(stem, paths.audio_dir)
    rttm = paths.rttm_dir / f"{stem}.rttm"
    json_ref = paths.json_dir / f"{stem}.json"

    bundle = GroundTruthBundle(
        stem=stem,
        audio=audio,
        rttm=rttm if rttm.is_file() else None,
        json_ref=json_ref if json_ref.is_file() else None,
    )

    if bundle.json_ref:
        segments = json.loads(bundle.json_ref.read_text(encoding="utf-8"))
        bundle.reference_segments = segments
        bundle.reference_transcript = " ".join(
            s.get("text", "").strip() for s in segments if s.get("text", "").strip()
        )
    return bundle


def list_available_recordings(paths: DatasetPaths | None = None) -> list[GroundTruthBundle]:
    paths = paths or default_dataset_paths()
    stems: set[str] = set()

    if paths.audio_dir.is_dir():
        for path in paths.audio_dir.rglob("*"):
            if path.suffix.lower() in AUDIO_EXTENSIONS:
                stems.add(path.stem)

    if paths.rttm_dir.is_dir():
        stems.update(p.stem for p in paths.rttm_dir.glob("*.rttm"))
    if paths.json_dir.is_dir():
        stems.update(p.stem for p in paths.json_dir.glob("*.json"))

    return [find_ground_truth(stem, paths) for stem in sorted(stems)]


def list_completed_reports(output_dir: Path) -> list[dict]:
    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        return []
    reports = []
    seen: set[Path] = set()

    candidates = [p / "analysis_report.json" for p in sorted(output_dir.iterdir())]
    candidates.append(output_dir / "analysis_report.json")

    for json_path in candidates:
        if not json_path.is_file() or json_path in seen:
            continue
        seen.add(json_path)
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            call_id = data.get("call_id") or json_path.parent.name
            if json_path.parent == output_dir:
                call_id = data.get("call_id") or "latest"
            reports.append({"call_id": call_id, "path": json_path, "data": data})
        except Exception:
            continue
    return reports
