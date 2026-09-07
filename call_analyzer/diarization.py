"""Stage 3: Speaker diarization using pyannote.audio."""

from __future__ import annotations

import logging
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from pyannote.audio import Pipeline
from pyannote.core import Annotation, Segment

from call_analyzer.config import PipelineConfig
from call_analyzer.diarization_config import resolve_diarization_model_path
from call_analyzer.models import DiarizationSegment, PreprocessedAudio

logger = logging.getLogger(__name__)

_pipeline_cache: dict[str, Pipeline] = {}


class DiarizationError(RuntimeError):
    pass


def diarize(preprocessed: PreprocessedAudio, config: PipelineConfig, call_id: str) -> list[DiarizationSegment]:
    """Run speaker diarization and return ordered speaker segments."""
    model_info = config.get_model("diarization")
    pipeline = _get_pipeline(config, model_info.path)
    waveform_dict = _load_for_pipeline(Path(preprocessed.waveform_path), preprocessed.sample_rate)

    kwargs: dict = {}
    if config.num_speakers is not None:
        kwargs["num_speakers"] = config.num_speakers
    if config.min_speakers is not None:
        kwargs["min_speakers"] = config.min_speakers
    if config.max_speakers is not None:
        kwargs["max_speakers"] = config.max_speakers

    logger.info("Running diarization [%s] on %s", model_info.source, preprocessed.waveform_path)
    try:
        diarization = pipeline(waveform_dict, **kwargs)
    except Exception as exc:
        if kwargs:
            logger.warning(
                "Diarization with speaker constraints failed (%s); retrying unconstrained",
                exc,
            )
            diarization = pipeline(waveform_dict)
        else:
            raise

    # Newer pyannote returns DiarizeOutput; extract the Annotation.
    if hasattr(diarization, "speaker_diarization"):
        diarization = diarization.speaker_diarization
    elif hasattr(diarization, "annotation"):
        diarization = diarization.annotation
    elif hasattr(diarization, "rename_labels"):
        pass  # Already an Annotation

    segments = _annotation_to_segments(diarization)
    segments = _merge_adjacent_same_speaker(segments, gap=0.3)

    if config.keep_intermediate:
        _write_rttm(segments, config.intermediate_dir(call_id) / "diarization.rttm", call_id)

    logger.info("Diarization complete: %d segments, %d speakers", len(segments), _speaker_count(segments))
    return segments


def _get_pipeline(config: PipelineConfig, model_path: str) -> Pipeline:
    model_info = config.get_model("diarization")
    if model_info.source == "finetuned":
        load_path = resolve_diarization_model_path(Path(model_path), config.hf_token)
    else:
        load_path = model_path

    if load_path in _pipeline_cache:
        return _pipeline_cache[load_path]

    if not config.hf_token:
        raise DiarizationError(
            "Hugging Face token required for pyannote diarization. "
            "Set HF_TOKEN environment variable or accept the model licence at "
            "https://hf.co/pyannote/speaker-diarization-community-1"
        )

    logger.info("Loading diarization pipeline [%s]: %s", model_info.source, load_path)
    pipeline = Pipeline.from_pretrained(load_path, token=config.hf_token)
    if pipeline is None:
        raise DiarizationError(f"Could not load diarization pipeline from {load_path}")
    if hasattr(pipeline, "legacy"):
        pipeline.legacy = True  # return Annotation, not DiarizeOutput
    pipeline.segmentation_batch_size = 8 if config.device != "cuda" else 32
    pipeline.embedding_batch_size = 4 if config.device != "cuda" else 16
    try:
        instantiated = pipeline.parameters(instantiated=True)
        if not instantiated:
            pipeline.instantiate(pipeline.default_parameters())
    except Exception:
        try:
            pipeline.instantiate(pipeline.default_parameters())
        except Exception as exc:
            logger.warning("Could not instantiate diarization hyper-parameters: %s", exc)
    if config.device == "cuda":
        pipeline.to(torch.device("cuda"))
    _pipeline_cache[load_path] = pipeline
    return pipeline


def _load_for_pipeline(path: Path, target_sr: int) -> dict:
    data, sr = sf.read(str(path), always_2d=True, dtype="float32")
    waveform = torch.from_numpy(data.T)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
        sr = target_sr
    return {"waveform": waveform, "sample_rate": sr}


def _annotation_to_segments(annotation: Annotation) -> list[DiarizationSegment]:
    segments: list[DiarizationSegment] = []
    for segment, _, label in annotation.itertracks(yield_label=True):
        if segment.duration > 0:
            segments.append(
                DiarizationSegment(
                    speaker_id=str(label),
                    start=segment.start,
                    end=segment.end,
                )
            )
    segments.sort(key=lambda s: s.start)
    return segments


def _merge_adjacent_same_speaker(
    segments: list[DiarizationSegment],
    gap: float,
) -> list[DiarizationSegment]:
    if not segments:
        return []
    merged = [segments[0]]
    for seg in segments[1:]:
        prev = merged[-1]
        if seg.speaker_id == prev.speaker_id and seg.start - prev.end <= gap:
            merged[-1] = DiarizationSegment(prev.speaker_id, prev.start, seg.end)
        else:
            merged.append(seg)
    return merged


def _speaker_count(segments: list[DiarizationSegment]) -> int:
    return len({s.speaker_id for s in segments})


def _write_rttm(segments: list[DiarizationSegment], path: Path, uri: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for seg in segments:
        dur = seg.end - seg.start
        lines.append(
            f"SPEAKER {uri} 1 {seg.start:.3f} {dur:.3f} "
            f"<NA> <NA> {seg.speaker_id} <NA> <NA>"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
