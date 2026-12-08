"""Call outcome detection — Objective 3 (unified report with call outcomes)."""

from __future__ import annotations

import logging
from enum import Enum

from call_analyzer.models import RiskFlag, RiskLevel, SentimentLabel, SpeakerTurn

logger = logging.getLogger(__name__)


class CallOutcome(str, Enum):
    RESOLVED = "resolved"
    ESCALATED = "escalated"
    UNRESOLVED = "unresolved"
    CALLBACK_REQUIRED = "callback_required"
    COMPLAINT = "complaint"
    INFORMATION_ONLY = "information_only"


OUTCOME_DESCRIPTIONS = {
    CallOutcome.RESOLVED: "Customer issue appears resolved by end of call",
    CallOutcome.ESCALATED: "Call was escalated to supervisor or manager",
    CallOutcome.UNRESOLVED: "Issue remains unresolved at call end",
    CallOutcome.CALLBACK_REQUIRED: "Agent or customer agreed to a follow-up callback",
    CallOutcome.COMPLAINT: "Formal complaint registered during the call",
    CallOutcome.INFORMATION_ONLY: "Informational inquiry with no outstanding issue",
}


# Rule patterns for outcome detection (English + Nepali keywords)
OUTCOME_RULES: dict[CallOutcome, list[str]] = {
    CallOutcome.ESCALATED: [
        "speak to manager", "talk to supervisor", "escalate", "manager sanga",
        "supervisor", "timro manager", "higher authority",
        "म्यानेजर", "सुपरभाइजर", "माथि", "एस्केलेट",
    ],
    CallOutcome.COMPLAINT: [
        "complaint", "complain", "gunaso", "report you", "consumer court",
        "formal complaint", "register complaint",
        "गुनासो", "उजुरी", "शिकायत",
    ],
    CallOutcome.CALLBACK_REQUIRED: [
        "call you back", "callback", "call back", "phono garne", "pachhi phone",
        "follow up", "follow-up", "contact you later",
        "कल ब्याक", "फोन गर्ने", "पछि फोन", "फलो अप", "फेरि कल",
    ],
    CallOutcome.RESOLVED: [
        "thank you", "dhanyabad", "dhanyabaad", "problem solved", "solved",
        "fixed", "thik cha", "resolved", "helpful", "appreciate",
        "samasya hal", "hal bhayo",
        "धन्यवाद", "ठिक छ", "ठिक भयो", "सुलझ्यो", "समाधान भयो", "काम भयो",
    ],
    CallOutcome.UNRESOLVED: [
        "still not working", "still waiting", "not fixed", "problem remains",
        "same issue", "kaam garena", "hudaina", "satisfied nai", "not satisfied",
        "dissatisfied", "frustrated",
        "काम गर्दैन", "हुँदैन", "अझै", "सन्तुष्ट छैन", "समस्या छ",
    ],
}


def detect_call_outcome(
    turns: list[SpeakerTurn],
    risk_flags: list[RiskFlag],
    overall_sentiment: SentimentLabel | None = None,
) -> tuple[CallOutcome, float, list[str]]:
    """
    Hybrid call outcome detection from transcript, risk flags, and sentiment.

    Returns (outcome, confidence, supporting_evidence).
    """
    full_text = " ".join(t.text.lower() for t in turns if t.text.strip())
    if not full_text.strip():
        return CallOutcome.INFORMATION_ONLY, 0.5, ["No speech detected"]

    scores: dict[CallOutcome, float] = {o: 0.0 for o in CallOutcome}
    evidence: list[str] = []

    # Rule-based scoring
    for outcome, patterns in OUTCOME_RULES.items():
        for pattern in patterns:
            if pattern.lower() in full_text:
                scores[outcome] += 1.0
                evidence.append(f"Matched '{pattern}' -> {outcome.value}")

    # Risk-informed scoring
    escalation_risks = [r for r in risk_flags if r.category == "escalation"]
    if escalation_risks:
        scores[CallOutcome.ESCALATED] += 2.0
        scores[CallOutcome.COMPLAINT] += 1.0
        evidence.append("Escalation risk flag detected")

    payment_risks = [r for r in risk_flags if r.category == "payment_dispute"]
    if payment_risks:
        scores[CallOutcome.UNRESOLVED] += 1.0
        scores[CallOutcome.COMPLAINT] += 0.5

    abusive = [r for r in risk_flags if r.category == "abusive_language"]
    if abusive:
        scores[CallOutcome.ESCALATED] += 1.5
        scores[CallOutcome.COMPLAINT] += 1.0

    # Sentiment-informed scoring
    if overall_sentiment == SentimentLabel.NEGATIVE:
        scores[CallOutcome.UNRESOLVED] += 1.5
        scores[CallOutcome.COMPLAINT] += 0.5
    elif overall_sentiment == SentimentLabel.POSITIVE:
        scores[CallOutcome.RESOLVED] += 1.5

    # Closing-turn analysis (last 3 turns often indicate outcome)
    closing = [t.text.lower() for t in turns if t.text.strip()][-3:]
    closing_text = " ".join(closing)
    for outcome in (CallOutcome.RESOLVED, CallOutcome.UNRESOLVED, CallOutcome.CALLBACK_REQUIRED):
        for pattern in OUTCOME_RULES.get(outcome, []):
            if pattern.lower() in closing_text:
                scores[outcome] += 1.5
                evidence.append(f"Closing turn matched '{pattern}'")

    # Pick winner
    max_score = max(scores.values())
    if max_score == 0:
        return CallOutcome.INFORMATION_ONLY, 0.6, ["No strong outcome indicators; defaulting to informational"]

    winners = [o for o, s in scores.items() if s == max_score]
    outcome = winners[0]
    confidence = min(0.95, 0.5 + 0.1 * max_score)
    return outcome, confidence, evidence[:8]


def coaching_recommendations(
    turns: list[SpeakerTurn],
    outcome: CallOutcome,
    risk_flags: list[RiskFlag],
) -> list[str]:
    """Generate actionable coaching tips for managers (Objective 5)."""
    tips: list[str] = []

    by_speaker: dict[str, list[SpeakerTurn]] = {}
    for turn in turns:
        by_speaker.setdefault(turn.speaker_id, []).append(turn)

    for speaker_id, speaker_turns in by_speaker.items():
        neg = sum(1 for t in speaker_turns if t.sentiment.value == "negative")
        risks = sum(len(t.risks) for t in speaker_turns)
        if neg >= 2:
            tips.append(
                f"{speaker_id}: Multiple negative-sentiment turns detected — "
                "review empathy and de-escalation techniques."
            )
        if risks >= 2:
            tips.append(
                f"{speaker_id}: {risks} risk flags triggered — "
                "review policy compliance and phrasing."
            )

    if outcome == CallOutcome.ESCALATED:
        tips.append("Call was escalated — review agent authority limits and escalation scripts.")
    elif outcome == CallOutcome.UNRESOLVED:
        tips.append("Issue unresolved — consider follow-up protocol and first-call resolution training.")
    elif outcome == CallOutcome.COMPLAINT:
        tips.append("Complaint registered — ensure complaint logging procedure was followed.")
    elif outcome == CallOutcome.CALLBACK_REQUIRED:
        tips.append("Callback promised — verify CRM ticket was created with callback schedule.")

    if not tips:
        tips.append("No critical coaching flags — call meets baseline quality expectations.")

    return tips
