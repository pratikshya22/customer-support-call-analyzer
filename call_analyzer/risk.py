"""Stage 6: Call risk from the customer's negative aspect count."""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

from call_analyzer.config import PipelineConfig
from call_analyzer.models import RiskFlag, RiskLevel, SpeakerTurn
from call_analyzer.roles import customer_ids, is_role_label, role_score

logger = logging.getLogger(__name__)

_VALID_LEVELS = {RiskLevel.LOW, RiskLevel.MEDIUM, RiskLevel.HIGH}

_SYSTEM_PROMPT = """You are a Nepali customer-support call risk auditor.
Given the full call transcript (agent + customer), judge the OVERALL risk of the conversation.

Return ONLY valid JSON with this schema:
{
  "level": "low" | "medium" | "high",
  "reason": "1-3 sentences explaining the overall risk in English or Nepali",
  "confidence": 0.0 to 1.0
}

Rubric:
- low: routine inquiry, polite tone, issue handled or expected to be handled; no escalation, abuse, fraud, or serious dispute.
- medium: frustration, billing/service dispute, incomplete resolution, mild escalation language, compliance concern, or repeated complaint — but no clear threat/fraud/abuse.
- high: abuse/threats, clear fraud suspicion, strong escalation (manager/authority/regulator), payment refusal with hostility, legal threats, or serious unresolved safety/service failure.

Judge the WHOLE call, not isolated words. Prefer "low" when unsure and the call is ordinary CSR."""


def detect_risks(turns: list[SpeakerTurn], config: PipelineConfig) -> tuple[list[SpeakerTurn], list[RiskFlag]]:
    """Set call risk from how many negative aspects belong to the customer.

    Five or more negatives is high. Three or four is medium. Fewer than three is low.
    """
    del config  # risk no longer depends on a hosted model
    for turn in turns:
        turn.risks = []

    customers = _customer_speakers(turns)
    negatives = _customer_negative_aspects(turns, customers)
    count = len(negatives)
    level = _level_for_negative_count(count)
    shown = ", ".join(negatives[:8]) if negatives else "none"
    reason = (
        f"Customer negative aspects: {count}. "
        f"High is 5 or more, medium is 3 or 4, low is under 3. "
        f"Counted: {shown}."
    )
    flag = _overall_flag(level, reason, 1.0, source="customer_aspects")
    logger.info(
        "Risk from customer aspects: count=%d level=%s speakers=%s",
        count,
        level.value,
        ",".join(sorted(customers)) or "-",
    )
    return turns, [flag]


def _level_for_negative_count(count: int) -> RiskLevel:
    if count >= 5:
        return RiskLevel.HIGH
    if count >= 3:
        return RiskLevel.MEDIUM
    return RiskLevel.LOW


def _customer_negative_aspects(turns: list[SpeakerTurn], customers: set[str]) -> list[str]:
    found: list[str] = []
    for turn in turns:
        if turn.speaker_id not in customers:
            continue
        for aspect, info in (turn.aspects or {}).items():
            label = info.get("label") if isinstance(info, dict) else None
            if str(label or "").strip().lower() == "negative":
                found.append(str(aspect))
    return found


def _customer_speakers(turns: list[SpeakerTurn]) -> set[str]:
    """Customer speakers from role labels, or from wording when labels are absent."""
    speakers = list(dict.fromkeys(turn.speaker_id for turn in turns if (turn.text or "").strip()))
    if not speakers:
        return set()
    if all(is_role_label(speaker) for speaker in speakers):
        return customer_ids(speakers)
    if len(speakers) == 1:
        return set(speakers)

    scores = {speaker: _role_score(turns, speaker) for speaker in speakers}
    ranked = sorted(speakers, key=lambda speaker: scores[speaker], reverse=True)
    agent = ranked[0]
    if scores[agent] > scores[ranked[1]]:
        return {speaker for speaker in speakers if speaker != agent}

    negatives = {
        speaker: len(_customer_negative_aspects(turns, {speaker}))
        for speaker in speakers
    }
    customer = max(speakers, key=lambda speaker: negatives[speaker])
    if negatives[customer] > 0:
        return {customer}
    return set(speakers)


def _role_score(turns: list[SpeakerTurn], speaker: str) -> int:
    return role_score(turns, speaker)


def aggregate_risk_level(flags: list[RiskFlag]) -> RiskLevel:
    """Overall call risk from LLM flag(s); empty → low."""
    if not flags:
        return RiskLevel.LOW
    priority = {
        RiskLevel.LOW: 0,
        RiskLevel.MEDIUM: 1,
        RiskLevel.HIGH: 2,
        RiskLevel.CRITICAL: 3,
    }
    # LLM path never emits critical; keep mapping for older reports
    return max(flags, key=lambda f: priority.get(f.level, 0)).level


def _overall_flag(
    level: RiskLevel,
    reason: str,
    confidence: float,
    source: str = "llm",
) -> RiskFlag:
    return RiskFlag(
        category="overall_call_risk",
        level=level,
        trigger="full_conversation",
        description=(reason or f"Overall call risk: {level.value}").strip(),
        source=source,
        confidence=max(0.0, min(1.0, confidence)),
    )


def _format_transcript(turns: list[SpeakerTurn], max_chars: int = 14000) -> str:
    lines: list[str] = []
    for turn in turns:
        text = (turn.text or "").strip()
        if not text:
            continue
        lines.append(f"[{turn.start:.1f}-{turn.end:.1f}] {turn.speaker_id}: {text}")
    full = "\n".join(lines)
    if len(full) <= max_chars:
        return full
    head = full[: max_chars // 2]
    tail = full[-(max_chars // 2) :]
    return head + "\n…\n" + tail


def _llm_assess_call(transcript: str, config: PipelineConfig) -> dict[str, Any]:
    """Call Gemini when GEMINI_API_KEY is set; otherwise heuristic fallback."""
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    model_name = getattr(config, "risk_llm_model", None) or "gemini-2.5-flash"

    if api_key:
        try:
            return _gemini_assess(transcript, api_key, model_name)
        except Exception as exc:
            logger.warning("LLM risk assessment failed (%s); using heuristic fallback", exc)
    else:
        logger.warning(
            "GEMINI_API_KEY not set — using heuristic whole-call risk fallback "
            "(set GEMINI_API_KEY to enable Gemini LLM risk)."
        )
    return _heuristic_assess(transcript)


def _gemini_assess(transcript: str, api_key: str, model_name: str) -> dict[str, Any]:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    prompt = f"Call transcript:\n\n{transcript}\n\nReturn the JSON risk assessment now."
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=_SYSTEM_PROMPT,
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )
    raw = (response.text or "").strip()
    data = _parse_json_object(raw)
    level = _coerce_level(data.get("level"))
    reason = str(data.get("reason") or data.get("explanation") or "").strip()
    try:
        confidence = float(data.get("confidence", 0.75))
    except (TypeError, ValueError):
        confidence = 0.75
    if not reason:
        reason = f"LLM assessed overall call risk as {level.value}."
    return {
        "level": level,
        "reason": reason,
        "confidence": confidence,
        "source": f"gemini:{model_name}",
    }


def _parse_json_object(raw: str) -> dict[str, Any]:
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if match:
        data = json.loads(match.group(0))
        if isinstance(data, dict):
            return data
    raise ValueError(f"Could not parse LLM JSON: {raw[:200]!r}")


def _coerce_level(value: Any) -> RiskLevel:
    text = str(value or "low").strip().lower()
    if text in {"critical", "p1", "severe", "urgent"}:
        return RiskLevel.HIGH
    if text in {"high", "h", "p2"}:
        return RiskLevel.HIGH
    if text in {"medium", "med", "moderate", "m", "p3"}:
        return RiskLevel.MEDIUM
    if text in {"low", "l", "p4", "none", "minimal"}:
        return RiskLevel.LOW
    return RiskLevel.LOW


def _heuristic_assess(transcript: str) -> dict[str, Any]:
    """Offline fallback: light cue scoring over the full transcript."""
    lower = transcript.lower()
    high_cues = [
        "fraud", "scam", "threat", "police", "lawyer", "court", "abuse",
        "गाली", "धम्की", "ठगी", "पुलिस", "कानुन", "कानूनी", "मुद्दा",
        "complaint to authority", "ncell office", "नेपाल टेलिकम गुनासो",
    ]
    medium_cues = [
        "refund", "dispute", "escalate", "manager", "supervisor", "angry",
        "complaint", "not working", "रिफण्ड", "गुनासो", "म्यानेजर", "सुपरभाइजर",
        "काम गर्दैन", "रिचार्ज काट्यो", "पैसा काट्यो", "छैन काम",
    ]
    high_hits = [c for c in high_cues if c.lower() in lower]
    med_hits = [c for c in medium_cues if c.lower() in lower]

    if high_hits:
        return {
            "level": RiskLevel.HIGH,
            "reason": f"Heuristic high-risk cues in call: {', '.join(high_hits[:4])}.",
            "confidence": 0.55,
            "source": "heuristic",
        }
    if len(med_hits) >= 2:
        return {
            "level": RiskLevel.MEDIUM,
            "reason": f"Heuristic medium-risk cues in call: {', '.join(med_hits[:4])}.",
            "confidence": 0.5,
            "source": "heuristic",
        }
    if med_hits:
        return {
            "level": RiskLevel.MEDIUM,
            "reason": f"Heuristic medium-risk cue in call: {med_hits[0]}.",
            "confidence": 0.45,
            "source": "heuristic",
        }
    return {
        "level": RiskLevel.LOW,
        "reason": "No strong risk cues in the full conversation (heuristic fallback).",
        "confidence": 0.4,
        "source": "heuristic",
    }
