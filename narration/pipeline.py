"""Drive inference a segment at a time and report progress to the caller."""
from collections.abc import Callable

from .audio import Exports, render
from .engine import NarratorEngine
from .segments import PARAGRAPH_MAX_CHARS, PARAGRAPH_MAX_WORDS, segment_script


def narrate(
    engine: NarratorEngine,
    text: str,
    voice: str,
    style: str,
    progress: Callable[[float, str], None],
    *,
    max_chars: int = PARAGRAPH_MAX_CHARS,
    max_words: int = PARAGRAPH_MAX_WORDS,
    paragraph_pause: int = 420,
    sentence_pause: int = 260,
    clause_pause: int = 140,
    word_pause: int = 75,
    **synth_kwargs,
) -> Exports:
    parts = segment_script(
        text,
        max_chars=max_chars,
        max_words=max_words,
        sentence_pause=sentence_pause,
        clause_pause=clause_pause,
        word_pause=word_pause,
        paragraph_pause=paragraph_pause,
    )
    total = len(parts)

    def clips():
        for i, part in enumerate(parts, 1):
            label = f"Segment {i} of {total}"
            progress((i - 1) / (total + 1), f"Generating segment {i} of {total}…")
            try:
                samples = engine.synthesize(part.text, voice, style, **synth_kwargs)
            except Exception as exc:
                raise RuntimeError(f"{label} failed. {exc}") from exc
            yield samples, part.pause_ms
        progress(total / (total + 1), "Encoding WAV and MP3…")

    output = render(clips())
    progress(1.0, "Narration ready")
    return output
