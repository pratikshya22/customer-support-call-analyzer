"""Shared helpers for all fine-tuning notebooks."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
AUDIO_EXTENSIONS = (".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".wma")


@dataclass
class SegmentRecord:
    uri: str
    audio_path: Path
    start: float
    end: float
    text: str
    speaker_id: str
    language: str | None = None


def project_paths():
    return {
        "root": ROOT,
        "audio_dir": _first_dir([ROOT / "dataset", ROOT / "dataset" / "CSR_Call_Records"]),
        "json_dir": _first_dir([ROOT / "json _gt", ROOT / "json_gt"]),
        "rttm_dir": _first_dir([ROOT / "ground_truth"]),
        "models_dir": ROOT / "models",
    }


def _first_dir(candidates: list[Path]) -> Path:
    for path in candidates:
        if path.is_dir():
            return path
    return candidates[0]


def find_audio(stem: str, audio_dir: Path) -> Path | None:
    for ext in AUDIO_EXTENSIONS:
        candidate = audio_dir / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    for path in sorted(audio_dir.glob(f"{stem}*")):
        if path.suffix.lower() in AUDIO_EXTENSIONS:
            return path
    return None


def load_json_segments(json_path: Path) -> list[dict]:
    return json.loads(json_path.read_text(encoding="utf-8"))


def iter_labeled_segments(audio_dir: Path, json_dir: Path) -> list[SegmentRecord]:
    records: list[SegmentRecord] = []
    for json_path in sorted(json_dir.glob("*.json")):
        stem = json_path.stem
        audio = find_audio(stem, audio_dir)
        if audio is None:
            continue
        for seg in load_json_segments(json_path):
            text = (seg.get("text") or "").strip()
            if not text:
                continue
            records.append(
                SegmentRecord(
                    uri=stem,
                    audio_path=audio,
                    start=float(seg["start_time"]),
                    end=float(seg["end_time"]),
                    text=text,
                    speaker_id=str(seg.get("speaker_id", "SPEAKER_00")),
                    language=seg.get("language"),
                )
            )
    return records


def load_full_transcripts(json_dir: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for json_path in sorted(json_dir.glob("*.json")):
        segments = load_json_segments(json_path)
        text = " ".join(s.get("text", "").strip() for s in segments if s.get("text", "").strip())
        if text:
            out[json_path.stem] = text
    return out


def extract_clip(path: Path, start: float, end: float, target_sr: int = 16000):
    import numpy as np

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if data.shape[1] > 1:
        data = data.mean(axis=1, keepdims=True)
    data = data[:, 0]
    s0 = max(0, int(start * sr))
    s1 = max(s0 + 1, int(end * sr))
    clip = data[s0:s1]
    if sr != target_sr and len(clip) > 0:
        import torch
        import torchaudio

        tensor = torch.from_numpy(clip).unsqueeze(0)
        clip = torchaudio.functional.resample(tensor, sr, target_sr).squeeze().numpy()
        sr = target_sr
    return clip, sr


def split_by_uri(records: list[SegmentRecord], ratios=(0.7, 0.15, 0.15), seed=0):
    uris = sorted({r.uri for r in records})
    rng = random.Random(seed)
    rng.shuffle(uris)
    n = len(uris)
    n_train = max(1, int(n * ratios[0]))
    n_val = max(1, int(n * ratios[1])) if n > 2 else 0
    train_u = set(uris[:n_train])
    val_u = set(uris[n_train : n_train + n_val]) if n_val else set()
    test_u = set(uris[n_train + n_val :]) or {uris[-1]}

    def pick(uri_set):
        return [r for r in records if r.uri in uri_set]

    return pick(train_u), pick(val_u), pick(test_u)


def pseudo_sentiment_label(text: str) -> str:
    lower = text.lower()
    pos = {"thank", "good", "great", "helpful", "solved", "dhanyabad", "thik", "ramro"}
    neg = {"bad", "angry", "complaint", "not working", "kharab", "ris", "gussa", "naraz", "problem"}
    tokens = set(re.sub(r"[^\w\s]", " ", lower).split())
    p = len(tokens & pos)
    n = len(tokens & neg)
    if n > p:
        return "negative"
    if p > n:
        return "positive"
    return "neutral"


def risk_multihot(text: str, categories: dict) -> dict[str, int]:
    lower = text.lower()
    labels = {}
    for cat, spec in categories.items():
        hit = any(p.lower() in lower for p in spec.get("patterns", []))
        labels[cat] = int(hit)
    return labels


def extractive_summary(text: str, max_sentences: int = 4) -> str:
    parts = re.split(r"[.!?\u0964\u0965]+", text)
    parts = [p.strip() for p in parts if p.strip()]
    if not parts:
        return text[:400]
    return ". ".join(parts[:max_sentences]) + "."


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
