"""Name diarization clusters as agent or customer from the transcript.

Diarization only groups voices. These labels are assigned after transcription,
using which side's wording each cluster uses.
"""

from __future__ import annotations

import logging
import re

from call_analyzer.models import SpeakerTurn

logger = logging.getLogger(__name__)

# Company-side wording. A higher count pulls a cluster toward agent.
AGENT_CUES = (
    "सहयोग गर्न",
    "के सहयोग",
    "मद्दत गर्न",
    "पर्खिनु",
    "सर्भिस",
    "पठाउ",
    "हामीले",
)
# The person reporting their own service or money.
CUSTOMER_CUES = (
    "मेरो",
    "मैले",
    "मलाई",
    "भएन",
    "काट्यो",
    "रिफण्ड",
    "गुनासो",
    "ढिलो",
)

_ROLE_LABEL = re.compile(r"^(agent|customer)\d*$", re.IGNORECASE)


def assign_speaker_roles(turns: list[SpeakerTurn]) -> dict[str, str]:
    """Rename each cluster to agent, agent2, customer, or customer2.

    Returns the map from the original diarization id to the new label.
    """
    mapping = role_labels(turns)
    if not mapping:
        return {}
    for turn in turns:
        turn.speaker_id = mapping.get(turn.speaker_id, turn.speaker_id)
    logger.info(
        "Speaker roles: %s",
        ", ".join(f"{old}={new}" for old, new in mapping.items()),
    )
    return mapping


def role_labels(turns: list[SpeakerTurn]) -> dict[str, str]:
    """Decide agent and customer labels without changing the turns."""
    speakers = list(dict.fromkeys(turn.speaker_id for turn in turns if (turn.text or "").strip()))
    if not speakers:
        return {}
    if len(speakers) == 1:
        score = role_score(turns, speakers[0])
        return {speakers[0]: "agent" if score > 0 else "customer"}

    first_at = {
        speaker: min(turn.start for turn in turns if turn.speaker_id == speaker)
        for speaker in speakers
    }
    scores = {speaker: role_score(turns, speaker) for speaker in speakers}
    agents = [speaker for speaker in speakers if scores[speaker] > 0]
    agents.sort(key=lambda speaker: (-scores[speaker], first_at[speaker]))
    if not agents:
        ranked = sorted(speakers, key=lambda speaker: (-scores[speaker], first_at[speaker]))
        if scores[ranked[0]] > scores[ranked[1]]:
            agents = [ranked[0]]
        else:
            agents = [min(speakers, key=lambda speaker: first_at[speaker])]
    if len(agents) == len(speakers):
        agents = agents[:-1]

    agent_ids = set(agents)
    customers = [speaker for speaker in speakers if speaker not in agent_ids]
    customers.sort(key=lambda speaker: first_at[speaker])

    labels: dict[str, str] = {}
    for index, speaker in enumerate(agents):
        labels[speaker] = "agent" if index == 0 else f"agent{index + 1}"
    for index, speaker in enumerate(customers):
        labels[speaker] = "customer" if index == 0 else f"customer{index + 1}"
    return labels


def role_score(turns: list[SpeakerTurn], speaker: str) -> int:
    """Company cues minus customer cues. Positive means agent-like wording."""
    text = " ".join(turn.text for turn in turns if turn.speaker_id == speaker)
    agent_hits = sum(text.count(cue) for cue in AGENT_CUES)
    customer_hits = sum(text.count(cue) for cue in CUSTOMER_CUES)
    return agent_hits - customer_hits


def is_role_label(speaker_id: str) -> bool:
    return bool(_ROLE_LABEL.match((speaker_id or "").strip()))


def customer_ids(speaker_ids: list[str]) -> set[str]:
    """Speakers already named customer, customer2, and so on."""
    return {speaker for speaker in speaker_ids if speaker.lower().startswith("customer")}
