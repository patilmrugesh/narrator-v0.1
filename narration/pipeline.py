"""Drive inference a segment at a time and report progress to the caller."""
from collections.abc import Callable

from .audio import Exports, render
from .engine import NarratorEngine, QWEN3_VOICE_PRESETS
from .planner import plan_narration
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
    context_aware: bool = False,
    **synth_kwargs,
) -> Exports:
    if context_aware and getattr(engine, "model_key", None) == "qwen3_voicedesign":
        base_instruct = (synth_kwargs.get("instruct") or "").strip() or QWEN3_VOICE_PRESETS.get(voice, "")
        planned = plan_narration(
            text,
            base_instruct,
            context_aware=True,
            max_chars=max_chars,
            max_words=max_words,
        )
        items = [(seg.text, seg.pause_ms, seg.instruct) for seg in planned]
    else:
        parts = segment_script(
            text,
            max_chars=max_chars,
            max_words=max_words,
            sentence_pause=sentence_pause,
            clause_pause=clause_pause,
            word_pause=word_pause,
            paragraph_pause=paragraph_pause,
        )
        items = [(seg.text, seg.pause_ms, None) for seg in parts]

    total = len(items)

    def clips():
        for i, (seg_text, pause_ms, seg_instruct) in enumerate(items, 1):
            label = f"Segment {i} of {total}"
            progress((i - 1) / (total + 1), f"Generating segment {i} of {total}…")
            call_kwargs = dict(synth_kwargs)
            if seg_instruct is not None:
                call_kwargs["instruct"] = seg_instruct
            try:
                samples = engine.synthesize(seg_text, voice, style, **call_kwargs)
            except Exception as exc:
                raise RuntimeError(f"{label} failed. {exc}") from exc
            yield samples, pause_ms
        progress(total / (total + 1), "Encoding WAV and MP3…")

    output = render(clips(), trim_long_silences_ms=1100, balance_loudness=True)
    progress(1.0, "Narration ready")
    return output
