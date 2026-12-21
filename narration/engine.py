"""Lazy, offline MLX inference, shared by Streamlit sessions."""
import os
from threading import Lock

import numpy as np

from .download import assets

SAMPLE_RATE = 24_000
VOICES = ("English (Indian) (Male)", "English (Indian) (Female)")
STYLES = {"Natural": "", "Happy": "<happy>", "Sad": "<sad>", "Angry": "<anger>", "Fearful": "<fear>"}
MAX_TOKENS = 2048


class Svara:
    def __init__(self):
        self._lock = Lock()
        self._model = None

    def _load(self):
        # Set before importing the hub or MLX Audio (the decoder loads on import).
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        try:
            local = assets()
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                "Svara or its decoder is missing. Run python -m narration.download "
                "in your virtual environment, then restart the app."
            ) from exc
        from mlx_audio.tts.utils import load_model

        # The generic Orpheus loader defaults to a different tokenizer.
        model = load_model(local, tokenizer_name=str(local))
        if model.sample_rate != SAMPLE_RATE:
            raise RuntimeError(f"Expected 24 kHz audio, received {model.sample_rate} Hz.")
        return model

    def synthesize(self, text: str, voice: str, style: str) -> np.ndarray:
        if voice not in VOICES or style not in STYLES:
            raise ValueError("Choose a listed voice and style.")
        tag = STYLES[style]
        prompt = f"{text} {tag}" if tag else text
        with self._lock:
            if self._model is None:
                self._model = self._load()
            import mlx.core as mx

            audio = []
            try:
                for piece in self._model.generate(
                    text=prompt, voice=voice, temperature=0.75, top_p=0.9, top_k=40,
                    repetition_penalty=1.1, max_tokens=MAX_TOKENS, stream=False,
                ):
                    if piece.token_count >= MAX_TOKENS:
                        raise RuntimeError("Speech reached the length limit. Insert a paragraph break here.")
                    audio.append(np.asarray(piece.audio.astype(mx.float32)).reshape(-1).copy())
                if not audio:
                    raise RuntimeError("The model returned no audio. Try a shorter sentence.")
                return audio[0] if len(audio) == 1 else np.concatenate(audio)
            finally:
                mx.clear_cache()
