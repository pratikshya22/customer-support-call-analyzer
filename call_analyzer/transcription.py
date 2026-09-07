"""Stage 4: Speaker-attributed transcription using pretrained IndicConformer."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from call_analyzer.config import PipelineConfig
from call_analyzer.models import DiarizationSegment, PreprocessedAudio, SpeakerTurn

logger = logging.getLogger(__name__)

_asr_cache: dict[str, object] = {}

INDIC_CONFORMER_PRETRAINED = "ai4bharat/indic-conformer-600m-multilingual"
# IndicConformer-600M is multilingual; we only ever use the Nepali head/tokenizer.
NEPALI_LANGUAGE = "ne"
DEFAULT_LANGUAGE = NEPALI_LANGUAGE
_NEPALI_ALIASES = frozenset({"ne", "nep", "nepali", "ne-np", "npi"})
CHUNK_SECONDS = 20


def _nepali_asr_language(requested: str | None = None) -> str:
    """Always decode with the Nepali tokenizer (`ne`), never hi/en/auto."""
    if requested and requested.strip().lower() not in _NEPALI_ALIASES:
        logger.warning(
            "Ignoring ASR language %r; baseline IndicConformer is locked to Nepali (%s)",
            requested,
            NEPALI_LANGUAGE,
        )
    return NEPALI_LANGUAGE


def transcribe_turns(
    preprocessed: PreprocessedAudio,
    segments: list[DiarizationSegment],
    config: PipelineConfig,
) -> list[SpeakerTurn]:
    """Transcribe each diarized segment with pretrained IndicConformer."""
    asr = _get_asr(config)
    waveform, sr = sf.read(preprocessed.waveform_path, dtype="float32")
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)

    if not segments:
        logger.warning("No diarization segments; transcribing the full recording as one turn")
        duration = len(waveform) / sr
        segments = [DiarizationSegment(speaker_id="SPEAKER_00", start=0.0, end=duration)]

    turns: list[SpeakerTurn] = []
    language = _nepali_asr_language(config.whisper_language)
    for seg in segments:
        if seg.duration < 0.2:
            continue
        start_sample = int(seg.start * sr)
        end_sample = int(seg.end * sr)
        clip = waveform[start_sample:end_sample]
        if len(clip) < int(0.1 * sr):
            continue

        text = _transcribe_clip(clip, sr, asr, config, language)
        turns.append(
            SpeakerTurn(
                turn_id=len(turns) + 1,
                speaker_id=seg.speaker_id,
                start=seg.start,
                end=seg.end,
                text=text.strip(),
                language=language,
            )
        )

    logger.info(
        "Transcribed %d turns from %d diarization segments (IndicConformer Nepali decoder, lang=%s)",
        len(turns),
        len(segments),
        language,
    )
    return turns


def _get_asr(config: PipelineConfig):
    model_info = config.get_model("transcription")
    key = model_info.path or INDIC_CONFORMER_PRETRAINED
    if key in _asr_cache:
        return _asr_cache[key]

    logger.info("Loading IndicConformer [%s]: %s", model_info.source, key)
    tf_error: Exception | None = None
    nemo_error: Exception | None = None
    bundle = None
    try:
        bundle = _load_transformers_conformer(key, config)
    except Exception as exc:
        tf_error = exc
        logger.exception("Transformers IndicConformer load failed")
    if bundle is None:
        try:
            bundle = _load_nemo_conformer(key, config)
        except Exception as exc:
            nemo_error = exc
            logger.exception("NeMo IndicConformer load failed")
    if bundle is None:
        detail = tf_error or nemo_error
        hint = (
            "Could not load IndicConformer. Install `onnxruntime` for "
            f"`{INDIC_CONFORMER_PRETRAINED}`, or AI4Bharat NeMo for a .nemo checkpoint."
        )
        if detail:
            hint = f"{hint} Underlying error: {detail}"
        raise RuntimeError(hint) from detail
    _asr_cache[key] = bundle
    _asr_cache[model_info.path] = bundle
    return bundle


def _load_transformers_conformer(key: str, config: PipelineConfig):
    """Load ai4bharat/indic-conformer-600m-multilingual from a local snapshot.

    The upstream `IndicASRModel.from_pretrained` always calls
    `snapshot_download(repo_id=...)`, which rejects a Windows cache path.
    We download/resume into the Hub cache, then construct the model from
    that folder so loading works offline.
    """
    path = Path(key)
    is_nemo = path.suffix == ".nemo" or "indicconformer_stt_" in key
    if is_nemo and not (path.is_dir() and (path / "config.json").is_file()):
        return None

    local_dir = _snapshot_conformer(key)
    logger.info("Loading IndicConformer from local cache: %s", local_dir)
    model = _instantiate_indic_conformer(local_dir)
    if hasattr(model, "eval"):
        model.eval()
    try:
        if hasattr(model, "to"):
            model.to(config.device)
    except Exception:
        logger.debug("IndicConformer .to(%s) skipped (ONNX sessions stay on load device)", config.device)
    model = _NepaliOnlyConformer(model)
    logger.info("Loaded transformers IndicConformer (Nepali decoder only): %s", key)
    return {"type": "transformers", "model": model}


def _snapshot_conformer(repo_id: str) -> str:
    """Resume-friendly download. The 600M repo has ~400 ONNX shards."""
    path = Path(repo_id)
    if path.is_dir() and (path / "config.json").is_file() and (path / "model_onnx.py").is_file():
        return str(path.resolve())

    from huggingface_hub import snapshot_download

    logger.info(
        "Downloading IndicConformer if needed (resumable). "
        "First time can take several minutes; later runs use the cache."
    )
    return snapshot_download(
        repo_id=repo_id,
        resume_download=True,
        max_workers=8,
    )


def _instantiate_indic_conformer(local_dir: str):
    """Build IndicASRModel from a cached folder without Hub repo-id validation."""
    import importlib.util
    import json
    import sys

    local_path = Path(local_dir)
    module_path = local_path / "model_onnx.py"
    if not module_path.is_file():
        raise FileNotFoundError(f"IndicConformer remote code missing: {module_path}")

    spec = importlib.util.spec_from_file_location("indic_conformer_onnx", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["indic_conformer_onnx"] = module
    spec.loader.exec_module(module)

    raw = {}
    cfg_file = local_path / "config.json"
    if cfg_file.is_file():
        raw = json.loads(cfg_file.read_text(encoding="utf-8"))
    cfg = module.IndicASRConfig(
        ts_folder=str(local_path),
        BLANK_ID=raw.get("BLANK_ID", 256),
        RNNT_MAX_SYMBOLS=raw.get("RNNT_MAX_SYMBOLS", 10),
        PRED_RNN_LAYERS=raw.get("PRED_RNN_LAYERS", 2),
        PRED_RNN_HIDDEN_DIM=raw.get("PRED_RNN_HIDDEN_DIM", 640),
        SOS=raw.get("SOS", 256),
        FRAME_DURATION_MS=0.08,
    )
    return module.IndicASRModel(cfg)


def _load_nemo_conformer(key: str, config: PipelineConfig):
    """Load Nepali IndicConformer .nemo / HF NeMo id if AI4Bharat NeMo is installed."""
    try:
        import nemo.collections.asr as nemo_asr
    except ImportError:
        logger.info("NeMo not installed; skipping .nemo IndicConformer loader")
        return None

    try:
        path = Path(key)
        if path.is_file() and path.suffix == ".nemo":
            model = nemo_asr.models.ASRModel.restore_from(restore_path=str(path))
        else:
            model = nemo_asr.models.ASRModel.from_pretrained(key)
        model.freeze()
        model = model.to(config.device)
        if hasattr(model, "cur_decoder"):
            model.cur_decoder = "ctc"
        logger.info("Loaded NeMo IndicConformer: %s", key)
        return {"type": "nemo", "model": model}
    except Exception as exc:
        logger.warning("NeMo IndicConformer load failed (%s)", exc)
        return None


class _NepaliOnlyConformer:
    """Wrap IndicConformer so inference always uses language code `ne`."""

    def __init__(self, model):
        self.model = model

    def __call__(self, wav, lang=None, decoding="ctc", *args, **kwargs):
        return self.model(wav, NEPALI_LANGUAGE, decoding, *args, **kwargs)


def _transcribe_clip(clip, sample_rate: int, asr: dict, config: PipelineConfig, language: str) -> str:
    if sample_rate != 16000:
        import torchaudio

        tensor = torch.from_numpy(np.asarray(clip)).unsqueeze(0)
        clip = torchaudio.functional.resample(tensor, sample_rate, 16000).squeeze().numpy()
        sample_rate = 16000

    max_samples = CHUNK_SECONDS * sample_rate
    pieces: list[str] = []
    for offset in range(0, max(len(clip), 1), max_samples):
        chunk = clip[offset : offset + max_samples]
        if len(chunk) < int(0.1 * sample_rate):
            continue
        if asr["type"] == "transformers":
            pieces.append(_infer_transformers(chunk, asr["model"], config.device, language))
        else:
            pieces.append(_infer_nemo(chunk, sample_rate, asr["model"], language))
    return " ".join(p for p in pieces if p)


def _infer_transformers(chunk, model, device: str, language: str) -> str:
    wav = torch.from_numpy(np.asarray(chunk, dtype=np.float32)).unsqueeze(0)
    if wav.abs().max() > 0:
        wav = wav / wav.abs().max().clamp(min=1e-6)
    wav = wav.to(device)
    lang = _nepali_asr_language(language)
    decoder = "ctc"
    with torch.no_grad():
        try:
            out = model(wav, lang, decoder)
        except TypeError:
            out = model(wav, lang=lang)
    return _as_text(out)


def _infer_nemo(chunk, sample_rate: int, model, language: str) -> str:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        sf.write(tmp_path, chunk, sample_rate)
        if hasattr(model, "cur_decoder"):
            model.cur_decoder = "ctc"
        lang = _nepali_asr_language(language)
        try:
            result = model.transcribe([tmp_path], batch_size=1, logprobs=False, language_id=lang)
        except TypeError:
            result = model.transcribe([tmp_path], batch_size=1)
        hyp = result[0] if isinstance(result, (list, tuple)) else result
        return _as_text(hyp)
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def _as_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)) and value:
        return _as_text(value[0])
    for attr in ("text", "transcript", "prediction"):
        if hasattr(value, attr):
            return str(getattr(value, attr)).strip()
    return str(value).strip()
