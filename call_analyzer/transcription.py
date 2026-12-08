"""Stage 4: Speaker-attributed transcription (Bodhan Indic-Transcribe-core only)."""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Callable

import numpy as np
import soundfile as sf
import torch

from call_analyzer.config import PipelineConfig
from call_analyzer.models import DiarizationSegment, PreprocessedAudio, SpeakerTurn

logger = logging.getLogger(__name__)

INDIC_TRANSCRIBE_CORE = "bodhan-ai/indic-transcribe-core"
NEPALI_LANGUAGE = "ne"

# Model trains at 30s and the wrapper refuses audio past max_seconds (~45s).
CHUNK_SECONDS = 30.0
MAX_DECODE_SECONDS = 40.0
MIN_CLIP_SECONDS = 0.40
PAD_SECONDS = 0.20
SILENCE_RMS = 0.004

_asr_cache: dict[str, object] = {}


def release_asr() -> None:
    """Drop the cached ASR model so later stages can use the memory."""
    _asr_cache.clear()


def transcribe_turns(
    preprocessed: PreprocessedAudio,
    segments: list[DiarizationSegment],
    config: PipelineConfig,
    on_status: Callable[[str], None] | None = None,
) -> list[SpeakerTurn]:
    """Transcribe diarized segments with bodhan-ai/indic-transcribe-core (lang=ne)."""

    def status(msg: str) -> None:
        logger.info(msg)
        if on_status is not None:
            on_status(msg)

    status("Loading Bodhan Indic-Transcribe-core (lang=ne)")
    asr = _get_asr(config)
    waveform, sr = sf.read(preprocessed.waveform_path, dtype="float32")
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    waveform = np.asarray(waveform, dtype=np.float32)

    if not segments:
        logger.warning("No diarization segments; transcribing the full recording as one turn")
        duration = len(waveform) / sr
        segments = [DiarizationSegment(speaker_id="SPEAKER_00", start=0.0, end=duration)]

    raw_n = len(segments)
    status(
        f"Transcribing {raw_n} speaker turns from the fine-tuned segmentation "
        "with indic-transcribe-core (one Nepali decode per segment)"
    )

    turns: list[SpeakerTurn] = []
    total = len(segments)
    for i, seg in enumerate(segments, 1):
        if seg.duration < MIN_CLIP_SECONDS:
            continue
        pad = int(PAD_SECONDS * sr)
        start_sample = max(0, int(seg.start * sr) - pad)
        end_sample = min(len(waveform), int(seg.end * sr) + pad)
        clip = waveform[start_sample:end_sample]
        if len(clip) < int(0.12 * sr):
            continue
        if float(np.sqrt(np.mean(np.square(clip)) + 1e-12)) < SILENCE_RMS:
            continue
        if i == 1 or i % 5 == 0 or i == total:
            status(f"Indic-Transcribe-core turn {i}/{total}")
        text = _transcribe_clip(asr, clip, sr)
        turns.append(
            SpeakerTurn(
                turn_id=len(turns) + 1,
                speaker_id=seg.speaker_id,
                start=seg.start,
                end=seg.end,
                text=text,
                language=NEPALI_LANGUAGE,
            )
        )

    logger.info(
        "Transcribed %d turns from %d diarization segments (indic-transcribe-core, lang=%s)",
        len(turns),
        raw_n,
        NEPALI_LANGUAGE,
    )
    return turns


def _get_asr(config: PipelineConfig):
    key = INDIC_TRANSCRIBE_CORE
    cached = _asr_cache.get(key)
    if cached is not None:
        return cached

    from huggingface_hub import snapshot_download

    token = (
        getattr(config, "hf_token", None)
        or os.getenv("HF_TOKEN")
        or os.getenv("HUGGING_FACE_HUB_TOKEN")
    )
    logger.info("Loading %s", key)
    try:
        try:
            local_dir = snapshot_download(key, token=token, local_files_only=True)
        except Exception:
            local_dir = snapshot_download(key, token=token)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load {key}. Accept the model license on Hugging Face and set HF_TOKEN. "
            "This pipeline does not fall back to another ASR model."
        ) from exc

    local_dir = str(local_dir)
    if local_dir not in sys.path:
        sys.path.insert(0, local_dir)

    from indic_transcribe import IndicTranscribe

    device = "cuda" if str(getattr(config, "device", "cpu")).startswith("cuda") else "cpu"
    logger.info("Loading IndicTranscribe from %s on %s", local_dir, device)
    asr = IndicTranscribe.from_pretrained(local_dir, device=device, max_seconds=MAX_DECODE_SECONDS)
    _asr_cache[key] = asr
    return asr


def _transcribe_clip(asr, clip: np.ndarray, sample_rate: int) -> str:
    """Decode one turn with Indic-Transcribe-core.

    Clips inside the training window are decoded in one pass. Longer clips use the
    model's pause-based long-form decoder so a single pass does not loop.
    """
    target_sr = int(getattr(getattr(asr, "fe", None), "sample_rate", 16000) or 16000)
    wav = torch.from_numpy(np.asarray(clip, dtype=np.float32))
    if wav.ndim > 1:
        wav = wav.mean(dim=0)
    if sample_rate != target_sr:
        import torchaudio

        wav = torchaudio.functional.resample(wav, sample_rate, target_sr)
    wav = wav.contiguous().float()

    if int(wav.shape[-1]) <= int(CHUNK_SECONDS * target_sr):
        return _clean_asr_text(_decode(asr, wav))

    from long_form import _decode_guarded, split_on_silence

    parts: list[str] = []
    decode_kwargs = {"max_new_tokens": 512}
    for start, end in split_on_silence(wav, sr=target_sr):
        piece = wav[start:end]
        if int(piece.numel()) < int(0.1 * target_sr):
            continue
        parts.append(_decode_guarded(asr, piece, NEPALI_LANGUAGE, "native", decode_kwargs))
    text = " ".join(part.strip() for part in parts if part and str(part).strip())
    return _clean_asr_text(text)


def _decode(asr, wav: torch.Tensor) -> str:
    audio = wav.detach().cpu().float()
    text = asr(audio, lang=NEPALI_LANGUAGE, mode="native")
    if isinstance(text, tuple):
        text = text[0]
    return str(text or "").strip()


def _clean_asr_text(text: str) -> str:
    from call_analyzer.asr_style import normalize_asr_style

    return normalize_asr_style(text)
