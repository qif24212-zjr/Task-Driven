"""Eq. (4)/(6): backend-injected query decomposition and grounding prompts."""
from collections.abc import Callable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Cue:
    cue_id: str
    text: str
    detector_prompt: str


def extract_cues(question_id: str, question: str,
                 decompose: Callable[[str], Sequence[tuple[str, str]]]) -> tuple[Cue, ...]:
    """One LLM backend produces ordered (cue, normalized prompt) pairs."""
    if not question_id.strip() or not question.strip():
        raise ValueError("A question ID and question are required")
    pairs = list(decompose(question))
    if not pairs or any(not text.strip() or not prompt.strip() for text, prompt in pairs):
        raise ValueError("Expected nonempty cue text and detector prompts")
    return tuple(Cue(f"{question_id}:{i}", text.strip(), prompt.strip())
                 for i, (text, prompt) in enumerate(pairs))
