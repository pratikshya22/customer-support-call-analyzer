"""Stage 3: Speaker diarization using pyannote.audio."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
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

# Join only abutting cuts of the same speaker. A real pause stays a new segment.
_STITCH_GAP = 0.15
# Silence at least this long inside a segment starts a new pause-wise turn.
_PAUSE_SECONDS = 0.35


def release_diarization() -> None:
    """Drop the cached diarization pipeline so later stages can use the memory."""
    _pipeline_cache.clear()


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
    # Speaker ids come from the community-1 embedding and clustering.
    # Only the same embedding cluster is stitched, and only across a tiny gap.
    segments = _merge_adjacent_same_speaker(segments, gap=_STITCH_GAP)
    audio = waveform_dict["waveform"].squeeze().detach().cpu().numpy()
    segments = _split_on_pauses(segments, audio, int(waveform_dict["sample_rate"]))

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
    _require_finetuned_segmentation(pipeline, load_path)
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


def _require_finetuned_segmentation(pipeline: Pipeline, load_path: str) -> None:
    """Speech regions come from the fine-tuned segmentation checkpoint.

    Speaker identity stays with the community-1 embedding. Each resulting
    speaker region is one Nepali transcription turn.
    """
    import yaml

    config_path = Path(load_path)
    if config_path.is_dir():
        config_path = config_path / "config.yaml"
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    params = raw.get("pipeline", {}).get("params", {})
    segmentation = str(params.get("segmentation") or "")
    embedding = params.get("embedding") or {}
    embedding_name = ""
    if isinstance(embedding, dict):
        embedding_name = str(embedding.get("checkpoint") or "")
    else:
        embedding_name = str(embedding)
    ckpt = Path(segmentation)
    if ckpt.name != "segmentation-finetuned.ckpt" or not ckpt.is_file():
        raise DiarizationError(
            "Diarization must use models/diarization/segmentation-finetuned.ckpt. "
            f"Config points at {segmentation or load_path}."
        )
    if "speaker-diarization-community-1" not in embedding_name:
        raise DiarizationError(
            "Speaker turns must use the community-1 speaker embedding. "
            f"Config embedding is {embedding_name or 'missing'}."
        )
    if hasattr(pipeline, "embedding_exclude_overlap"):
        pipeline.embedding_exclude_overlap = True
    logger.info(
        "Diarization locked: segmentation=%s embedding=%s overlap_excluded=%s",
        ckpt.name,
        embedding_name,
        getattr(pipeline, "embedding_exclude_overlap", True),
    )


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


def _split_on_pauses(
    segments: list[DiarizationSegment],
    audio: np.ndarray,
    sample_rate: int,
) -> list[DiarizationSegment]:
    """Break a speaker region wherever the waveform itself goes quiet."""
    split: list[DiarizationSegment] = []
    for seg in segments:
        for start, end in _pause_bounds(audio, sample_rate, seg.start, seg.end):
            split.append(DiarizationSegment(seg.speaker_id, start, end))
    return split


def _pause_bounds(
    audio: np.ndarray,
    sample_rate: int,
    start: float,
    end: float,
) -> list[tuple[float, float]]:
    start_sample = max(0, int(start * sample_rate))
    end_sample = min(len(audio), int(end * sample_rate))
    clip = audio[start_sample:end_sample]
    if len(clip) < int(0.4 * sample_rate):
        return [(start, end)]

    hop = max(1, int(0.01 * sample_rate))
    frame = max(hop, int(0.02 * sample_rate))
    energies = [
        float(np.sqrt(np.mean(clip[i : i + frame] ** 2) + 1e-12))
        for i in range(0, max(1, len(clip) - frame), hop)
    ]
    if not energies:
        return [(start, end)]
    level = np.asarray(energies)
    threshold = max(0.008, float(np.median(level)) * 0.35)
    speech = level > threshold

    cuts = [0.0]
    index = 0
    while index < len(speech):
        if speech[index]:
            index += 1
            continue
        stop = index
        while stop < len(speech) and not speech[stop]:
            stop += 1
        if (stop - index) * 0.01 >= _PAUSE_SECONDS:
            cuts.append(((index + stop) / 2) * 0.01)
        index = stop
    cuts.append(end - start)

    bounds: list[tuple[float, float]] = []
    for left, right in zip(cuts, cuts[1:]):
        if right - left >= 0.25:
            bounds.append((round(start + left, 3), round(start + right, 3)))
    return bounds or [(start, end)]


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
