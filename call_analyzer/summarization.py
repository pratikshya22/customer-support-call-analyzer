"""Stage 7: Structured call summarization (no gold labels required)."""

from __future__ import annotations

import logging
import re

from call_analyzer.config import PipelineConfig
from call_analyzer.models import RiskFlag, SentimentLabel, SpeakerTurn

logger = logging.getLogger(__name__)

_summarizer_cache: dict[str, tuple] = {}

PROBLEM_LABEL = "ग्राहकको समस्या"
ACTION_LABEL = "एजेन्टको कार्य"
RESOLUTION_LABEL = "समाधान"

_GREETINGS = {
    "namaste", "hello", "hi", "good morning", "good afternoon", "good evening",
    "thank you", "thanks", "dhanyabad", "dhanyabaad", "ok", "okay", "hmm",
    "haan", "huss", "yes", "no", "sir", "maam", "madam",
}

_PROBLEM_CUES = (
    "slow", "disconnect", "not working", "down", "outage", "late", "delay",
    "bill", "payment", "recharge", "package", "internet", "wifi", "fiber",
    "router", "onu", "password", "complaint", "problem", "issue", "cut",
    "kaam gardaina", "kaam garena", "hudaina", "katyo", "dhilo", "bill",
    "इन्टरनेट", "बिल", "ढिलो", "काम गर्दैन", "काटियो", "समस्या", "गुनासो",
    "पैसा", "रिचार्ज", "प्याकेज", "रूटर", "पासवर्ड",
)

_ACTION_CUES = (
    "check", "checking", "track", "reset", "restart", "reconnect", "hold",
    "ticket", "recharge", "package", "update", "confirm", "status",
    "jaanch", "herne", "reset", "टिकट", "जाँच", "रिसेट", "स्थिति",
)

_RESOLUTION_CUES = (
    "solve", "solved", "fixed", "done", "within", "hour", "callback",
    "follow up", "thik cha", "hal bhayo", "phono garne",
    "समाधान", "ठिक छ", "घण्टा", "कल ब्याक", "फोन गर्ने",
)


def summarize_conversation(
    turns: list[SpeakerTurn],
    config: PipelineConfig,
    overall_sentiment: SentimentLabel | None = None,
    risk_flags: list[RiskFlag] | None = None,
) -> str:
    """Always return the 3-field Nepali call-summary format.

    Gold summaries are not required. Fields are filled from diarized turns,
    sentiment, risk flags, and (optionally) the seq2seq model if it produces
    a parseable structured answer.
    """
    meaningful = [t for t in turns if _usable_text(t.text)]
    if not meaningful:
        return _format_structured(
            "कलमा स्पष्ट बोली पत्ता लागेन।",
            "एजेन्टको कार्य रेकर्ड भएन।",
            "समाधान पुष्टि गर्न सकिएन।",
        )

    extractive = _extractive_structured(meaningful, overall_sentiment, risk_flags or [])

    transcript = _format_transcript(meaningful)
    if len(transcript) >= 80:
        try:
            generated = _abstractive_structured(transcript, config)
            if generated:
                logger.info("Using model-structured summary")
                return generated
        except Exception as exc:
            logger.warning("Abstractive structured summary failed (%s); using extractive fields", exc)

    return extractive


def _format_structured(problem: str, action: str, resolution: str) -> str:
    return (
        f"{PROBLEM_LABEL}: {_clean_field(problem)}\n\n"
        f"{ACTION_LABEL}: {_clean_field(action)}\n\n"
        f"{RESOLUTION_LABEL}: {_clean_field(resolution)}"
    )


def _extractive_structured(
    turns: list[SpeakerTurn],
    overall_sentiment: SentimentLabel | None,
    risk_flags: list[RiskFlag],
) -> str:
    agent_id, customer_id = _infer_roles(turns)
    customer_turns = [t for t in turns if t.speaker_id == customer_id]
    agent_turns = [t for t in turns if t.speaker_id == agent_id]

    problem = _pick_field(
        customer_turns,
        cues=_PROBLEM_CUES,
        prefer_negative=True,
        fallback="ग्राहकले सेवा/जडान सम्बन्धी समस्या राखेको देखिन्छ।",
    )
    action = _pick_field(
        agent_turns,
        cues=_ACTION_CUES,
        prefer_negative=False,
        fallback="एजेन्टले ग्राहकको विवरण लिएर स्थिति जाँच गरे।",
    )
    resolution = _resolution_field(turns, overall_sentiment, risk_flags)
    return _format_structured(problem, action, resolution)


def _infer_roles(turns: list[SpeakerTurn]) -> tuple[str, str]:
    """Guess agent vs customer without labels (greeting / brand cues)."""
    agent_cues = (
        "namaste", "wifi nepal", "wifinepal", "customer care", "hold",
        "how can i", "help you", "welcome", "ivr",
    )
    scores: dict[str, float] = {}
    for i, turn in enumerate(turns):
        text = turn.text.lower()
        scores.setdefault(turn.speaker_id, 0.0)
        if i == 0:
            scores[turn.speaker_id] += 0.4
        if any(cue in text for cue in agent_cues):
            scores[turn.speaker_id] += 2.0
        if turn.speaker_id.endswith("00"):
            scores[turn.speaker_id] += 0.2

    speakers = list(dict.fromkeys(t.speaker_id for t in turns))
    agent_id = max(scores, key=scores.get) if scores else (speakers[0] if speakers else "SPEAKER_00")
    customer_id = next((s for s in speakers if s != agent_id), agent_id)
    return agent_id, customer_id


def _pick_field(
    turns: list[SpeakerTurn],
    cues: tuple[str, ...],
    prefer_negative: bool,
    fallback: str,
) -> str:
    scored: list[tuple[float, str]] = []
    for turn in turns:
        text = _clean_field(turn.text)
        if not text or _is_greeting(text):
            continue
        score = min(len(text), 80) / 80.0
        lower = text.lower()
        if any(cue in lower for cue in cues):
            score += 2.0
        if prefer_negative and turn.sentiment == SentimentLabel.NEGATIVE:
            score += 1.2
        if turn.risks:
            score += 0.8
        if turn.duration >= 2.0:
            score += 0.3
        scored.append((score, text))

    if not scored:
        return fallback
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1]


def _resolution_field(
    turns: list[SpeakerTurn],
    overall_sentiment: SentimentLabel | None,
    risk_flags: list[RiskFlag],
) -> str:
    closing = " ".join(_clean_field(t.text) for t in turns[-4:] if _usable_text(t.text))
    lower = closing.lower()

    if any(cue in lower for cue in ("callback", "call back", "follow up", "phono", "कल ब्याक")):
        return "फॉलो-अप / कलब्याकको आश्वासन दिइएको छ।"
    if any(cue in lower for cue in ("manager", "escalate", "supervisor", "गुनासो")):
        return "कल एस्केलेट वा उच्च तहमा पठाइएको देखिन्छ।"
    if any(cue in lower for cue in ("thank", "dhanyab", "thik cha", "solved", "fixed", "ठिक छ", "धन्यवाद")):
        return "कलको अन्त्यमा समस्या समाधान वा ग्राहक सन्तुष्ट देखिन्छ।"
    if any(cue in lower for cue in ("not working", "still", "hudaina", "unresolved", "काम गर्दैन")):
        return "समस्या अझै समाधान नभएको देखिन्छ।"

    categories = {f.category for f in risk_flags}
    if "escalation" in categories:
        return "जोखिम संकेतका आधारमा कल एस्केलेसनको सम्भावना छ।"
    if "payment_dispute" in categories:
        return "भुक्तानी/बिल विवाद बाँकी रहेको देखिन्छ।"
    if overall_sentiment == SentimentLabel.NEGATIVE:
        return "ग्राहकको स्वर नकारात्मक छ; समाधान पुष्टि भएको छैन।"
    if overall_sentiment == SentimentLabel.POSITIVE:
        return "कल सकारात्मक रूपमा टुंगिएको देखिन्छ।"
    if closing:
        return closing[:160]
    return "समाधान स्पष्ट रूपमा उल्लेख भएन।"


def _abstractive_structured(transcript: str, config: PipelineConfig) -> str | None:
    """Ask the seq2seq model for the 3-field format; accept only a parseable answer."""
    tokenizer, model = _get_summarizer(config)
    prompt = (
        "summarize: ग्राहक सेवा कललाई तलको ढाँचामा छोटो सारांश लेख्नुहोस्।\n"
        f"{PROBLEM_LABEL}:\n{ACTION_LABEL}:\n{RESOLUTION_LABEL}:\n\n"
        f"{transcript}"
    )[:4000]
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    inputs = {k: v.to(config.device) for k, v in inputs.items()}
    import torch

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max(config.summary_max_length, 96),
            min_new_tokens=24,
            do_sample=False,
            no_repeat_ngram_size=3,
        )
    text = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
    parsed = _parse_structured(text)
    if parsed:
        return _format_structured(*parsed)
    return None


def _parse_structured(text: str) -> tuple[str, str, str] | None:
    if not text or "<extra_id_" in text:
        return None
    problem = _extract_labeled(text, PROBLEM_LABEL)
    action = _extract_labeled(text, ACTION_LABEL)
    resolution = _extract_labeled(text, RESOLUTION_LABEL)
    if problem and action and resolution:
        if any(_looks_like_garbage(x) for x in (problem, action, resolution)):
            return None
        return problem, action, resolution
    return None


def _extract_labeled(text: str, label: str) -> str:
    pattern = rf"{re.escape(label)}\s*[:：]\s*(.+?)(?=(?:{re.escape(PROBLEM_LABEL)}|{re.escape(ACTION_LABEL)}|{re.escape(RESOLUTION_LABEL)}|$))"
    match = re.search(pattern, text, flags=re.DOTALL)
    if not match:
        return ""
    return _clean_field(match.group(1))


def _format_transcript(turns: list[SpeakerTurn]) -> str:
    agent_id, customer_id = _infer_roles(turns)
    lines = []
    for turn in turns:
        if not _usable_text(turn.text):
            continue
        if turn.speaker_id == agent_id:
            role = "एजेन्ट"
        elif turn.speaker_id == customer_id:
            role = "ग्राहक"
        else:
            role = turn.speaker_id
        lines.append(f"{role}: {_clean_field(turn.text)}")
    return "\n".join(lines)


def _usable_text(text: str) -> bool:
    cleaned = _clean_field(text)
    if len(cleaned) < 8:
        return False
    if _looks_like_garbage(cleaned):
        return False
    letters = sum(ch.isalpha() or ("\u0900" <= ch <= "\u097F") for ch in cleaned)
    return letters >= 4


def _is_greeting(text: str) -> bool:
    lower = text.lower().strip()
    if lower in _GREETINGS:
        return True
    tokens = re.split(r"\s+", lower)
    return len(tokens) <= 4 and all(tok.strip(".,!") in _GREETINGS for tok in tokens)


def _looks_like_garbage(text: str) -> bool:
    if "<extra_id_" in text:
        return True
    words = re.findall(r"\S+", text)
    if len(words) >= 6:
        unique = len(set(w.lower() for w in words))
        if unique / len(words) < 0.35:
            return True
    digit_ratio = sum(ch.isdigit() for ch in text) / max(len(text), 1)
    return digit_ratio > 0.55


def _clean_field(text: str) -> str:
    text = re.sub(r"\s+", " ", (text or "").replace("\n", " ")).strip(" -:।")
    if len(text) > 180:
        text = text[:177].rstrip() + "…"
    return text


def _get_summarizer(config: PipelineConfig):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    model_info = config.get_model("summarization")
    key = model_info.path
    if key in _summarizer_cache:
        return _summarizer_cache[key]

    logger.info("Loading summarization model [%s]: %s", model_info.source, key)
    tokenizer = AutoTokenizer.from_pretrained(key)
    model = AutoModelForSeq2SeqLM.from_pretrained(key)
    model.to(config.device)
    model.eval()
    _summarizer_cache[key] = (tokenizer, model)
    return tokenizer, model
