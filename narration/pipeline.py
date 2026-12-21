"""Drive inference a segment at a time and report progress to the caller."""
from collections.abc import Callable

from .audio import Exports, render
from .engine import Svara
from .segments import segment_script


def narrate(engine: Svara, text: str, voice: str, style: str,
            progress: Callable[[float, str], None]) -> Exports:
    parts = segment_script(text)
    total = len(parts)

    def clips():
        for i, part in enumerate(parts, 1):
            label = f"Segment {i} of {total}"
            progress((i - 1) / (total + 1), f"Generating segment {i} of {total}…")
            try:
                samples = engine.synthesize(part.text, voice, style)
            except Exception as exc:
                raise RuntimeError(f"{label} failed. {exc}") from exc
            yield samples, part.pause_ms
        progress(total / (total + 1), "Encoding WAV and MP3…")

    output = render(clips())
    progress(1.0, "Narration ready")
    return output
