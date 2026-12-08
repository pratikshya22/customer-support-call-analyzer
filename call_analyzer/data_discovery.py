"""Discover project datasets: audio, RTTM, JSON ground truth."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIO_EXTENSIONS = (".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".wma")

# Known stem aliases (spaces ↔ underscores, naming drift)
_STEM_ALIASES: dict[str, list[str]] = {
    "buddha air call center": ["buddha_air_call_center", "buddha air call center"],
    "buddha_air_call_center": ["buddha air call center", "buddha_air_call_center"],
}


@dataclass
class DatasetPaths:
    audio_dirs: list[Path]
    rttm_dirs: list[Path]
    json_dir: Path


@dataclass
class GroundTruthBundle:
    stem: str
    audio: Path | None
    rttm: Path | None
    json_ref: Path | None
    reference_transcript: str = ""
    reference_summary: str = ""
    reference_segments: list[dict] | None = None


def default_dataset_paths() -> DatasetPaths:
    audio_dirs = _existing_dirs(
        [
            ROOT / "dataset",
            ROOT / "dataset" / "CSR_Call_Records",
        ]
    )
    rttm_dirs = _existing_dirs(
        [
            ROOT / "dataset",
            ROOT / "dataset" / "CSR_Call_Records",
            ROOT / "ground_truth",
        ]
    )
    json_dir = _first_existing([ROOT / "json _gt", ROOT / "json_gt"]) or (ROOT / "json _gt")
    return DatasetPaths(audio_dirs=audio_dirs or [ROOT / "dataset"], rttm_dirs=rttm_dirs or [ROOT / "dataset"], json_dir=json_dir)


def _existing_dirs(candidates: list[Path]) -> list[Path]:
    return [p for p in candidates if p.is_dir()]


def _first_existing(candidates: list[Path]) -> Path | None:
    for path in candidates:
        if path.is_dir():
            return path
    return None


def normalize_stem(stem: str) -> str:
    s = (stem or "").strip()
    # Strip common upload / email-ish WifiNepal suffixes for matching
    s = re.sub(r"@[^\s]+", "", s)
    return s


def stem_candidates(stem: str) -> list[str]:
    """Generate alternate stems to try when locating audio/RTTM/JSON."""
    stem = normalize_stem(stem)
    cands = [stem]
    underscored = stem.replace(" ", "_")
    spaced = stem.replace("_", " ")
    for alt in (underscored, spaced, stem.lower(), underscored.lower()):
        if alt not in cands:
            cands.append(alt)
    for key, aliases in _STEM_ALIASES.items():
        if stem == key or stem in aliases or underscored in aliases or spaced in aliases:
            for a in aliases:
                if a not in cands:
                    cands.append(a)
    # Long WifiNepal filenames: first numeric token often unique
    m = re.match(r"^(\d{8,})", stem)
    if m:
        cands.append(m.group(1))
    return cands


def find_audio(stem: str, audio_dirs: list[Path] | Path) -> Path | None:
    dirs = [audio_dirs] if isinstance(audio_dirs, Path) else list(audio_dirs)
    for cand in stem_candidates(stem):
        for audio_dir in dirs:
            if not audio_dir.is_dir():
                continue
            for ext in AUDIO_EXTENSIONS:
                path = audio_dir / f"{cand}{ext}"
                if path.is_file():
                    return path
            for path in sorted(audio_dir.glob("*")):
                if path.suffix.lower() not in AUDIO_EXTENSIONS:
                    continue
                if path.stem == cand or path.stem.startswith(cand) or cand in path.stem:
                    return path
    return None


def find_rttm(stem: str, rttm_dirs: list[Path] | Path) -> Path | None:
    dirs = [rttm_dirs] if isinstance(rttm_dirs, Path) else list(rttm_dirs)
    for cand in stem_candidates(stem):
        for rttm_dir in dirs:
            if not rttm_dir.is_dir():
                continue
            path = rttm_dir / f"{cand}.rttm"
            if path.is_file():
                return path
            for path in rttm_dir.glob("*.rttm"):
                if path.stem == cand or cand in path.stem:
                    return path
    return None


def find_json_ref(stem: str, json_dir: Path) -> Path | None:
    if not json_dir.is_dir():
        return None
    for cand in stem_candidates(stem):
        path = json_dir / f"{cand}.json"
        if path.is_file():
            return path
        for path in json_dir.glob("*.json"):
            if path.stem == cand or path.stem.replace(" ", "_") == cand.replace(" ", "_"):
                return path
    return None


def find_ground_truth(stem: str, paths: DatasetPaths | None = None) -> GroundTruthBundle:
    paths = paths or default_dataset_paths()
    audio = find_audio(stem, paths.audio_dirs)
    rttm = find_rttm(stem, paths.rttm_dirs)
    json_ref = find_json_ref(stem, paths.json_dir)

    bundle = GroundTruthBundle(
        stem=stem,
        audio=audio,
        rttm=rttm,
        json_ref=json_ref,
    )

    if bundle.json_ref:
        segments = json.loads(bundle.json_ref.read_text(encoding="utf-8"))
        bundle.reference_segments = segments
        bundle.reference_transcript = " ".join(
            s.get("text", "").strip() for s in segments if s.get("text", "").strip()
        )
        # Optional companion .txt may hold a cleaner summary paragraph
        txt = bundle.json_ref.with_suffix(".txt")
        if txt.is_file():
            body = txt.read_text(encoding="utf-8").strip()
            # Prefer a SUMMARY: section if present; else leave empty (full txt is often transcript)
            m = re.search(r"(?is)summary\s*[:：]\s*(.+)$", body)
            if m:
                bundle.reference_summary = m.group(1).strip()
    return bundle


def list_available_recordings(paths: DatasetPaths | None = None) -> list[GroundTruthBundle]:
    paths = paths or default_dataset_paths()
    stems: set[str] = set()

    for audio_dir in paths.audio_dirs:
        if not audio_dir.is_dir():
            continue
        # Prefer short labelled eval stems at dataset root over thousands of CSR files
        for path in audio_dir.iterdir() if audio_dir.name != "CSR_Call_Records" else []:
            if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
                stems.add(path.stem)
        if audio_dir.name == "CSR_Call_Records":
            for path in audio_dir.glob("*.wav"):
                stems.add(path.stem)

    for rttm_dir in paths.rttm_dirs:
        if rttm_dir.is_dir() and rttm_dir.name != "CSR_Call_Records":
            stems.update(p.stem for p in rttm_dir.glob("*.rttm"))

    if paths.json_dir.is_dir():
        stems.update(p.stem for p in paths.json_dir.glob("*.json"))

    return [find_ground_truth(stem, paths) for stem in sorted(stems)]


def list_eval_ready_recordings(paths: DatasetPaths | None = None) -> list[GroundTruthBundle]:
    """Recordings that have JSON and/or RTTM ground truth (Objective 4).

    Prefer the short labeled eval set (json _gt stems) first; append CSR RTTM-only
    calls afterwards so the dashboard picker stays usable.
    """
    paths = paths or default_dataset_paths()
    bundles = list_available_recordings(paths)
    with_json = [b for b in bundles if b.json_ref]
    rttm_only = [b for b in bundles if not b.json_ref and b.rttm and b.audio]
    short_rttm = [b for b in rttm_only if len(b.stem) < 40]

    # Dedupe aliases (e.g. buddha air call center ↔ buddha_air_call_center)
    seen: set[str] = set()
    out: list[GroundTruthBundle] = []
    for b in with_json + short_rttm:
        key = b.stem.replace(" ", "_").lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(b)
    return out


def list_completed_reports(output_dir: Path) -> list[dict]:
    """List saved analysis reports under output_dir (newest first)."""
    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        return []
    reports = []
    seen: set[Path] = set()
    skip_names = {"uploads", "intermediate", "__pycache__"}

    for child in output_dir.iterdir():
        if not child.is_dir() or child.name.lower() in skip_names:
            continue
        json_path = child / "analysis_report.json"
        if not json_path.is_file() or json_path in seen:
            continue
        seen.add(json_path)
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            call_id = data.get("call_id") or child.name
            reports.append({"call_id": call_id, "path": json_path, "data": data})
        except Exception:
            continue

    flat = output_dir / "analysis_report.json"
    if flat.is_file() and flat not in seen:
        try:
            data = json.loads(flat.read_text(encoding="utf-8"))
            reports.append({"call_id": data.get("call_id") or "latest", "path": flat, "data": data})
        except Exception:
            pass

    def _mtime(item: dict) -> float:
        try:
            return Path(item["path"]).stat().st_mtime
        except Exception:
            return 0.0

    reports.sort(key=_mtime, reverse=True)
    return reports
