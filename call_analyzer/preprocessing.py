"""Stage 2: Audio preprocessing — normalization, VAD, noise-aware filtering."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from call_analyzer.config import PipelineConfig
from call_analyzer.models import PreprocessedAudio

logger = logging.getLogger(__name__)


def preprocess_audio(audio_path: Path, config: PipelineConfig, call_id: str) -> PreprocessedAudio:
    """
    Normalize and filter audio for downstream diarization and ASR.

    Steps:
    1. Load and downmix to mono
    2. Resample to target sample rate (16 kHz)
    3. Peak normalization
    4. Optional noise reduction (spectral gating)
    5. Voice activity detection segments
    """
    waveform, sample_rate = _load_audio(audio_path)
    waveform = _to_mono(waveform)
    if sample_rate != config.target_sample_rate:
        waveform = torchaudio.functional.resample(waveform, sample_rate, config.target_sample_rate)
        sample_rate = config.target_sample_rate

    waveform = _peak_normalize(waveform, config.normalize_peak)

    if config.noise_reduction:
        waveform = _simple_noise_gate(waveform, sample_rate)

    vad_segments = _energy_vad(waveform.squeeze().numpy(), sample_rate, config.vad_threshold)
    duration = waveform.shape[-1] / sample_rate

    out_dir = config.intermediate_dir(call_id) if config.keep_intermediate else config.report_dir(call_id)
    out_path = out_dir / "preprocessed.wav"
    _save_waveform(waveform, sample_rate, out_path)

    logger.info(
        "Preprocessed %s: %.1fs, %d VAD segments",
        audio_path.name,
        duration,
        len(vad_segments),
    )

    return PreprocessedAudio(
        waveform_path=str(out_path),
        sample_rate=sample_rate,
        duration=duration,
        channels=1,
        vad_segments=vad_segments,
    )


def _load_audio(path: Path) -> tuple[torch.Tensor, int]:
    try:
        data, sr = sf.read(str(path), always_2d=True, dtype="float32")
        return torch.from_numpy(data.T), sr
    except Exception as exc:
        logger.warning("soundfile could not read %s (%s); trying librosa", path.name, exc)
    try:
        import librosa

        samples, sr = librosa.load(str(path), sr=None, mono=True)
        return torch.from_numpy(samples.astype("float32")).unsqueeze(0), int(sr)
    except Exception as exc:
        raise RuntimeError(f"Could not decode audio file {path}: {exc}") from exc


def _to_mono(waveform: torch.Tensor) -> torch.Tensor:
    if waveform.shape[0] == 1:
        return waveform
    return waveform.mean(dim=0, keepdim=True)


def _peak_normalize(waveform: torch.Tensor, peak: float) -> torch.Tensor:
    max_val = waveform.abs().max().item()
    if max_val > 1e-8:
        waveform = waveform * (peak / max_val)
    return waveform.clamp(-1.0, 1.0)


def _simple_noise_gate(waveform: torch.Tensor, sample_rate: int, floor_db: float = -40.0) -> torch.Tensor:
    """Light spectral gating using a noise floor estimate from the first 0.5s."""
    x = waveform.squeeze().numpy()
    frame_len = int(0.025 * sample_rate)
    hop = int(0.010 * sample_rate)
    if len(x) < frame_len:
        return waveform

    noise_ref = x[: min(len(x), int(0.5 * sample_rate))]
    noise_power = np.mean(noise_ref ** 2) + 1e-10

    out = x.copy()
    for start in range(0, len(x) - frame_len, hop):
        frame = x[start : start + frame_len]
        power = np.mean(frame ** 2)
        if power < noise_power * 2.5:
            out[start : start + frame_len] *= 0.3
    return torch.from_numpy(out).unsqueeze(0)


def _energy_vad(
    samples: np.ndarray,
    sample_rate: int,
    threshold: float,
    frame_ms: int = 30,
    hop_ms: int = 10,
) -> list[tuple[float, float]]:
    """Simple energy-based VAD returning speech segment boundaries."""
    frame_len = int(frame_ms * sample_rate / 1000)
    hop_len = int(hop_ms * sample_rate / 1000)
    if len(samples) < frame_len:
        return [(0.0, len(samples) / sample_rate)]

    energies = []
    for start in range(0, len(samples) - frame_len, hop_len):
        frame = samples[start : start + frame_len]
        energies.append(np.sqrt(np.mean(frame ** 2)))

    if not energies:
        return [(0.0, len(samples) / sample_rate)]

    median = np.median(energies)
    speech_threshold = median * (1.0 + threshold)
    speech_frames = [e > speech_threshold for e in energies]

    segments: list[tuple[float, float]] = []
    in_speech = False
    seg_start = 0.0
    for i, is_speech in enumerate(speech_frames):
        t = i * hop_len / sample_rate
        if is_speech and not in_speech:
            seg_start = t
            in_speech = True
        elif not is_speech and in_speech:
            segments.append((seg_start, t + frame_len / sample_rate))
            in_speech = False
    if in_speech:
        segments.append((seg_start, len(samples) / sample_rate))

    return _merge_close_segments(segments, gap=0.3)


def _merge_close_segments(segments: list[tuple[float, float]], gap: float) -> list[tuple[float, float]]:
    if not segments:
        return []
    merged = [segments[0]]
    for start, end in segments[1:]:
        prev_start, prev_end = merged[-1]
        if start - prev_end <= gap:
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    return merged


def _save_waveform(waveform: torch.Tensor, sample_rate: int, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), waveform.squeeze().numpy(), sample_rate)
