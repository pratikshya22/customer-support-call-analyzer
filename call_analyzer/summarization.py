"""Stage 7: Nepali call summarization (fine-tuned mBART-large-50)."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from call_analyzer.config import PipelineConfig
from call_analyzer.models import RiskFlag, SpeakerTurn

logger = logging.getLogger(__name__)

_summarizer_cache: dict[str, tuple] = {}

# Fine-tuned facebook/mbart-large-50 — notebooks/nepali-call-summarization-mbart50.ipynb
DEFAULT_SUMMARIZATION_DIR = Path(__file__).resolve().parent.parent / "models" / "summarization_mbart_large_50"
LANG = "ne_NP"
MAX_SOURCE_LEN = 640
EXTRA_ID_RE = re.compile(r"<extra_id_\d+>")

# Set by the last successful summarize_conversation call.
LAST_SUMMARY_SOURCE = ""


def summarize_conversation(
    turns: list[SpeakerTurn],
    config: PipelineConfig,
    risk_flags: list[RiskFlag] | None = None,
) -> str:
    """Summarize the call with the fine-tuned mBART model."""
    global LAST_SUMMARY_SOURCE
    del risk_flags
    transcript = _format_transcript(turns)
    if len(transcript) < 8:
        raise RuntimeError("No transcript text to summarize.")
    summary = _abstractive_summary(transcript, config)
    LAST_SUMMARY_SOURCE = "mbart"
    logger.info("Using fine-tuned mBART-50 call summary (%d chars)", len(summary))
    return summary


def _abstractive_summary(transcript: str, config: PipelineConfig) -> str:
    """Generate a Nepali call summary with fine-tuned mBART-large-50.

    Training used a single line ``speaker_00: ... speaker_01: ...`` and
    ``forced_bos_token_id`` = ``ne_NP``
    (notebooks/nepali-call-summarization-mbart50.ipynb).
    """
    tokenizer, model, gen_kwargs = _get_summarizer(config)
    text = transcript.strip()[:12000]
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_SOURCE_LEN,
    )
    inputs = {k: v.to(config.device) for k, v in inputs.items()}
    ne_id = tokenizer.convert_tokens_to_ids(LANG)
    if ne_id is not None and int(inputs["input_ids"][0, 0]) != int(ne_id):
        import torch

        prefix = torch.tensor([[int(ne_id)]], device=inputs["input_ids"].device)
        inputs["input_ids"] = torch.cat([prefix, inputs["input_ids"]], dim=-1)[:, :MAX_SOURCE_LEN]
        inputs["attention_mask"] = torch.cat(
            [torch.ones_like(prefix), inputs["attention_mask"]],
            dim=-1,
        )[:, :MAX_SOURCE_LEN]

    import torch

    with torch.no_grad():
        output_ids = model.generate(**inputs, **gen_kwargs)
    decoded = _clean_summary(tokenizer.decode(output_ids[0], skip_special_tokens=True))
    if not decoded:
        raise RuntimeError("Fine-tuned summarizer returned an empty summary.")
    return decoded


def _speaker_tag(speaker_id: str) -> str:
    """Keep agent and customer labels. Numbered cluster ids stay speaker_00."""
    label = (speaker_id or "").strip().lower()
    if label.startswith("agent") or label.startswith("customer"):
        return label
    match = re.search(r"(\d+)\s*$", speaker_id or "")
    if match:
        return f"speaker_{int(match.group(1)):02d}"
    cleaned = re.sub(r"\s+", "_", (speaker_id or "speaker_00").strip().lower())
    return cleaned or "speaker_00"


def _format_transcript(turns: list[SpeakerTurn]) -> str:
    """One line: ``agent: ... customer: ...`` after role labels, else speaker_00."""
    parts = []
    for turn in turns:
        text = re.sub(r"\s+", " ", (turn.text or "").replace("\n", " ")).strip()
        if len(text) < 2:
            continue
        parts.append(f"{_speaker_tag(turn.speaker_id)}: {text}")
    return " ".join(parts)


def _clean_summary(text: str) -> str:
    text = EXTRA_ID_RE.sub("", text or "")
    text = re.sub(r"\s+", " ", text.strip())
    text = re.sub(r"(\S{2,40})(?:\s+\1){2,}", r"\1", text)
    return text.strip()


def _get_summarizer(config: PipelineConfig):
    """Load fine-tuned mBART-large-50 call summarizer (or configured path)."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    model_info = config.get_model("summarization")
    explicit = getattr(config, "summarization_model", None)
    key = explicit or model_info.path or str(DEFAULT_SUMMARIZATION_DIR)
    path = Path(key)
    if not path.is_absolute() and not path.exists():
        root = Path(__file__).resolve().parent.parent
        cand = (root / key).resolve()
        if cand.exists():
            key = str(cand)
            path = cand

    if key in _summarizer_cache:
        return _summarizer_cache[key]

    logger.info("Loading summarization model [%s]: %s", model_info.source, key)

    tokenizer = AutoTokenizer.from_pretrained(key, src_lang=LANG, tgt_lang=LANG)
    try:
        tokenizer.src_lang = LANG
        tokenizer.tgt_lang = LANG
    except Exception:
        pass
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    ne_id = tokenizer.convert_tokens_to_ids(LANG)

    import torch

    # Checkpoint is fp16. CUDA keeps fp16. CPU needs fp32 to run, loaded
    # in place so the fp16 and fp32 copies are not both committed at once.
    on_cuda = str(config.device).startswith("cuda")
    dtype = torch.float16 if on_cuda else torch.float32
    load_kw = {"low_cpu_mem_usage": True}
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(key, dtype=dtype, **load_kw)
    except TypeError:
        try:
            model = AutoModelForSeq2SeqLM.from_pretrained(key, torch_dtype=dtype, **load_kw)
        except TypeError:
            model = AutoModelForSeq2SeqLM.from_pretrained(key, **load_kw)

    model.config.use_cache = True
    if on_cuda:
        model.to(config.device)
    model.eval()

    gen_cfg = getattr(model, "generation_config", None)
    forced_bos = ne_id
    max_new = int(getattr(config, "summary_max_length", 136) or 136)
    min_new = int(getattr(config, "summary_min_length", 33) or 33)
    num_beams = 4
    no_repeat = 4
    length_penalty = 1.0
    if gen_cfg is not None:
        if getattr(gen_cfg, "forced_bos_token_id", None) is not None:
            forced_bos = int(gen_cfg.forced_bos_token_id)
        if getattr(gen_cfg, "max_new_tokens", None):
            max_new = int(gen_cfg.max_new_tokens)
        if getattr(gen_cfg, "min_new_tokens", None):
            min_new = int(gen_cfg.min_new_tokens)
        if getattr(gen_cfg, "num_beams", None):
            num_beams = int(gen_cfg.num_beams)
        if getattr(gen_cfg, "no_repeat_ngram_size", None):
            no_repeat = int(gen_cfg.no_repeat_ngram_size)
        if getattr(gen_cfg, "length_penalty", None) is not None:
            length_penalty = float(gen_cfg.length_penalty)
        # max_length and max_new_tokens together make transformers warn and ignore one
        gen_cfg.max_length = None
    if not on_cuda:
        # Beam 4 on mBART-large commits several copies of the decoder state.
        num_beams = min(num_beams, 2)

    if forced_bos is None or forced_bos == getattr(tokenizer, "unk_token_id", None):
        forced_bos = ne_id

    gen_kwargs = {
        "num_beams": num_beams,
        "max_new_tokens": max_new,
        "min_new_tokens": min_new,
        "no_repeat_ngram_size": no_repeat,
        "length_penalty": length_penalty,
        "early_stopping": True,
        "forced_bos_token_id": int(forced_bos),
        "use_cache": True,
    }

    bundle = (tokenizer, model, gen_kwargs)
    _summarizer_cache[key] = bundle
    return bundle
