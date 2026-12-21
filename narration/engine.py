"""Lazy MLX inference engines, shared by Streamlit sessions."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
from threading import Lock

import numpy as np

from .download import assets

SAMPLE_RATE = 24_000
VOICES = ("English (Indian) (Male)", "English (Indian) (Female)")
STYLES = {"Natural": "", "Happy": "<happy>", "Sad": "<sad>", "Angry": "<anger>", "Fearful": "<fear>"}
MAX_TOKENS = 4096

QWEN3_VOICE_PRESETS = {
    "Young urban Indian conversational speaker": (
        "A 24-year-old urban Indian male speaking naturally in clean, everyday Indian English, "
        "relaxed mid-range pitch, warm conversational tone, unhurried phrasing, gentle emphasis on key words, "
        "natural micro-pauses, sounding like he is talking one-on-one to a friend."
    ),
    "Confident Indian educational YouTuber": (
        "A 27-year-old confident Indian male educational YouTuber speaking in crisp, natural Indian English, "
        "steady mid-low pitch, articulate yet approachable, measured explanatory cadence, thoughtful pauses "
        "before key takeaways, engaged without sounding theatrical."
    ),
    "Calm and thoughtful storyteller": (
        "A 30-year-old Indian male storyteller with a calm, warm, slightly deeper voice in natural Indian English, "
        "unhurried narrative pacing, subtle emotional inflection, reflective pauses between ideas, "
        "intimate and grounded delivery."
    ),
    "Energetic technology YouTuber": (
        "A 25-year-old Indian male tech creator speaking in natural, fluent Indian English, "
        "bright and engaged mid-range voice, brisk yet clear conversational cadence, curious upward inflection "
        "on questions, genuine enthusiasm without overacting."
    ),
    "Warm motivational speaker": (
        "A 29-year-old Indian male speaker with a warm, reassuring, resonant voice in natural Indian English, "
        "steady grounded pacing, empathetic tone, deliberate pauses that let important points land, "
        "sincere and encouraging without theatricality."
    ),
    "Casual podcast host": (
        "A 28-year-old Indian male podcast host speaking off-the-cuff in natural Indian English, "
        "relaxed mid-low pitch, laid-back conversational rhythm, subtle vocal smile, easygoing transitions, "
        "sounding completely unscripted."
    ),
    "Custom Voice Instruction": "",
}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    repo_id: str
    license: str
    voices: tuple[str, ...]
    default_temperature: float
    default_top_p: float
    default_top_k: int
    default_repetition_penalty: float
    default_max_tokens: int
    default_max_chars: int


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NARRATORS_MANIFEST = PROJECT_ROOT / "narrators" / "manifest.json"


def load_saved_narrators(manifest_path: Path = NARRATORS_MANIFEST) -> dict[str, dict]:
    """Load saved synthetic reference narrator profiles from narrators/manifest.json."""
    if not manifest_path.is_file():
        return {}
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    result = {}
    for entry in entries:
        wav_path = PROJECT_ROOT / entry["wav"]
        if wav_path.is_file():
            result[entry["id"]] = {
                **entry,
                "wav_path": str(wav_path),
            }
    return result


MODELS: dict[str, ModelSpec] = {
    "qwen3_voicedesign": ModelSpec(
        key="qwen3_voicedesign",
        label="Qwen3-TTS VoiceDesign (8-bit)",
        repo_id="mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit",
        license="Apache 2.0",
        voices=tuple(QWEN3_VOICE_PRESETS),
        default_temperature=0.65,
        default_top_p=0.90,
        default_top_k=50,
        default_repetition_penalty=1.05,
        default_max_tokens=4096,
        default_max_chars=290,
    ),
    "qwen3_base": ModelSpec(
        key="qwen3_base",
        label="Qwen3-TTS Base (Reference-Locked, 8-bit)",
        repo_id="mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit",
        license="Apache 2.0",
        voices=tuple(load_saved_narrators().keys()) or ("urban_conversational_long",),
        default_temperature=0.70,
        default_top_p=0.90,
        default_top_k=50,
        default_repetition_penalty=1.05,
        default_max_tokens=4096,
        default_max_chars=290,
    ),
    "svara": ModelSpec(
        key="svara",
        label="Svara-TTS (8-bit)",
        repo_id="mlx-community/svara-tts-v1-8bit",
        license="Apache 2.0",
        voices=VOICES,
        default_temperature=0.65,
        default_top_p=0.85,
        default_top_k=50,
        default_repetition_penalty=1.25,
        default_max_tokens=MAX_TOKENS,
        default_max_chars=290,
    ),
    "chatterbox": ModelSpec(
        key="chatterbox",
        label="Chatterbox (8-bit)",
        repo_id="mlx-community/chatterbox-8bit",
        license="MIT / Apache 2.0",
        voices=("Default",),
        default_temperature=0.75,
        default_top_p=0.95,
        default_top_k=50,
        default_repetition_penalty=1.20,
        default_max_tokens=1500,
        default_max_chars=290,
    ),
}


class NarratorEngine:
    """Lazy, thread-safe MLX TTS engine supporting Svara, Qwen3-TTS VoiceDesign, and Chatterbox."""

    def __init__(self, model_key: str = "svara"):
        if model_key not in MODELS:
            raise ValueError(f"Unknown model {model_key!r}. Choose one of {tuple(MODELS)}.")
        self.model_key = model_key
        self.spec = MODELS[model_key]
        self._lock = Lock()
        self._model = None

    def _load(self):
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        from mlx_audio.tts.utils import load_model

        if self.model_key == "svara":
            os.environ["HF_HUB_OFFLINE"] = "1"
            try:
                local = assets(offline=True)
            except (OSError, ValueError) as exc:
                raise RuntimeError(
                    "Svara or its decoder is missing. Run python -m narration.download "
                    "in your virtual environment, then restart the app."
                ) from exc
            model = load_model(local, tokenizer_name=str(local))
        else:
            os.environ.pop("HF_HUB_OFFLINE", None)
            model = load_model(self.spec.repo_id)

        if model.sample_rate != SAMPLE_RATE:
            raise RuntimeError(f"Expected {SAMPLE_RATE} Hz audio, received {model.sample_rate} Hz.")
        return model

    def unload(self):
        """Release the loaded model from memory."""
        with self._lock:
            self._model = None
        import gc
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass
        gc.collect()

    def synthesize(
        self,
        text: str,
        voice: str,
        style: str = "Natural",
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        repetition_penalty: float | None = None,
        max_tokens: int | None = None,
        instruct: str | None = None,
        ref_audio: str | None = None,
        ref_text: str | None = None,
        exaggeration: float = 0.55,
        cfg_weight: float = 0.50,
        seed: int | None = None,
    ) -> np.ndarray:
        if voice not in self.spec.voices:
            raise ValueError(f"Choose a listed voice for {self.spec.label}.")

        temp = self.spec.default_temperature if temperature is None else float(temperature)
        tp = self.spec.default_top_p if top_p is None else float(top_p)
        tk = self.spec.default_top_k if top_k is None else int(top_k)
        rep = self.spec.default_repetition_penalty if repetition_penalty is None else float(repetition_penalty)
        mtok = self.spec.default_max_tokens if max_tokens is None else int(max_tokens)

        with self._lock:
            if self._model is None:
                self._model = self._load()
            import mlx.core as mx

            if seed is not None:
                mx.random.seed(int(seed))

            audio = []
            try:
                if self.model_key == "svara":
                    if style not in STYLES:
                        raise ValueError("Choose a listed voice and style.")
                    tag = STYLES[style]
                    prompt = f"{text} {tag}" if tag else text
                    gen = self._model.generate(
                        text=prompt,
                        voice=voice,
                        temperature=temp,
                        top_p=tp,
                        top_k=tk,
                        repetition_penalty=rep,
                        max_tokens=mtok,
                        stream=False,
                    )
                    for piece in gen:
                        if getattr(piece, "token_count", 0) >= mtok:
                            raise RuntimeError("Speech reached the length limit. Insert a paragraph break here.")
                        audio.append(np.asarray(piece.audio.astype(mx.float32)).reshape(-1).copy())

                elif self.model_key == "qwen3_voicedesign":
                    prompt_instruct = (instruct or "").strip() or QWEN3_VOICE_PRESETS.get(voice, "")
                    if not prompt_instruct:
                        raise ValueError("Provide a style instruction for Custom Style Prompt.")
                    gen = self._model.generate_voice_design(
                        text=text,
                        instruct=prompt_instruct,
                        language="English",
                        temperature=temp,
                        top_p=tp,
                        top_k=tk,
                        repetition_penalty=rep,
                        max_tokens=mtok,
                        stream=False,
                    )
                    for piece in gen:
                        audio.append(np.asarray(piece.audio.astype(mx.float32)).reshape(-1).copy())

                elif self.model_key == "qwen3_base":
                    if not ref_audio or not ref_text:
                        saved = load_saved_narrators().get(voice)
                        if not saved:
                            raise ValueError(f"Saved narrator profile {voice!r} not found in narrators/.")
                        ref_audio = saved["wav_path"]
                        ref_text = saved["transcript"]
                    gen = self._model.generate(
                        text=text,
                        ref_audio=str(ref_audio),
                        ref_text=str(ref_text),
                        lang_code="English",
                        temperature=temp,
                        top_p=tp,
                        top_k=tk,
                        repetition_penalty=rep,
                        max_tokens=mtok,
                        stream=False,
                    )
                    for piece in gen:
                        audio.append(np.asarray(piece.audio.astype(mx.float32)).reshape(-1).copy())

                elif self.model_key == "chatterbox":
                    gen = self._model.generate(
                        text=text,
                        exaggeration=float(exaggeration),
                        cfg_weight=float(cfg_weight),
                        temperature=temp,
                        top_p=tp,
                        repetition_penalty=rep,
                        max_new_tokens=mtok,
                        verbose=False,
                        stream=False,
                    )
                    for piece in gen:
                        audio.append(np.asarray(piece.audio.astype(mx.float32)).reshape(-1).copy())

                if not audio:
                    raise RuntimeError("The model returned no audio. Try a shorter sentence.")
                return audio[0] if len(audio) == 1 else np.concatenate(audio)
            finally:
                mx.clear_cache()


class Svara(NarratorEngine):
    """Backward-compatible Svara-TTS 8-bit engine."""

    def __init__(self):
        super().__init__(model_key="svara")
