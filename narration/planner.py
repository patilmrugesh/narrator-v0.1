"""Deterministic, rule-based context-aware narration planner.

Splits scripts at natural semantic/paragraph boundaries without altering wording,
and pairs a stable speaker identity with role-specific delivery instructions.
"""
from dataclasses import dataclass
import re

from .segments import PARAGRAPH_MAX_CHARS, PARAGRAPH_MAX_WORDS, segment_script

_TRANSITION_RE = re.compile(
    r"^(?:here(?:'s| is) the thing|but\b|however\b|now\b|meanwhile\b|"
    r"the truth is|on the other hand|so\b|next\b|first\b|second\b|finally\b)",
    re.IGNORECASE,
)
_HOOK_RE = re.compile(
    r"^(?:wait\b|imagine\b|have you ever|let me ask|picture this|stop\b|look\b)",
    re.IGNORECASE,
)
_CONCLUSION_RE = re.compile(
    r"(?:let(?:'s| us) fix|remember\b|in short\b|at the end of the day|"
    r"that(?:'s| is) why|try this|thank you|see you)",
    re.IGNORECASE,
)

DELIVERY_INSTRUCTIONS: dict[str, str] = {
    "hook": "Engaging opening delivery, curious and inviting inflection, crisp emphasis on the hook.",
    "question": "Curious, natural upward inflection on the question, conversational and direct.",
    "transition": "Measured beat before the pivot, clear shift in focus, steady conversational flow.",
    "explanation": "Clear, steady storytelling cadence, natural emphasis on key details, unhurried.",
    "conclusion": "Grounded, sincere closing tone, slightly deliberate final phrase so the takeaway lands.",
}


@dataclass(frozen=True)
class PlannedSegment:
    text: str
    pause_ms: int
    role: str
    instruct: str


def classify_role(text: str, index: int, total: int) -> str:
    """Assign a discourse role using deterministic text cues."""
    stripped = text.strip()
    if index == 0 and (_HOOK_RE.search(stripped) or "?" in stripped or "—" in stripped):
        return "hook"
    if _TRANSITION_RE.search(stripped):
        return "transition"
    if stripped.endswith("?") or ("?" in stripped and index < total - 1):
        return "question"
    if index == total - 1 or _CONCLUSION_RE.search(stripped):
        return "conclusion"
    return "explanation"


def build_instruct(speaker_identity: str, role: str) -> str:
    """Combine stable speaker identity with role-specific delivery instruction."""
    identity = speaker_identity.strip()
    delivery = DELIVERY_INSTRUCTIONS.get(role, DELIVERY_INSTRUCTIONS["explanation"])
    if not identity:
        return delivery
    return f"{identity} Delivery: {delivery}"


def plan_narration(
    text: str,
    speaker_identity: str,
    *,
    context_aware: bool = True,
    max_chars: int = PARAGRAPH_MAX_CHARS,
    max_words: int = PARAGRAPH_MAX_WORDS,
) -> list[PlannedSegment]:
    """Plan segments with natural boundaries, role-aware pauses, and separated identity/delivery."""
    raw_segments = segment_script(
        text,
        max_chars=max_chars,
        max_words=max_words,
        sentence_pause=220,
        clause_pause=130,
        word_pause=75,
        paragraph_pause=380,
    )
    total = len(raw_segments)
    planned: list[PlannedSegment] = []
    for idx, seg in enumerate(raw_segments):
        role = classify_role(seg.text, idx, total) if context_aware else "explanation"
        instruct = build_instruct(speaker_identity, role) if context_aware else speaker_identity.strip()
        pause = seg.pause_ms
        if context_aware and pause > 0 and role in ("hook", "question"):
            pause = min(460, pause + 60)
        planned.append(PlannedSegment(text=seg.text, pause_ms=pause, role=role, instruct=instruct))
    return planned
