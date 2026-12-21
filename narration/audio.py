"""Gentle boundary cleanup, one gain per script, and bounded PCM working memory."""
from collections.abc import Iterable
from dataclasses import dataclass
from io import BytesIO
from tempfile import TemporaryFile

import numpy as np
import soundfile as sf

from .engine import SAMPLE_RATE

TARGET_PEAK = 10 ** (-2 / 20)  # leave headroom for lossy encoding
MAX_GAIN = 10 ** (6 / 20)


@dataclass(frozen=True)
class Exports:
    wav: bytes
    mp3: bytes | None
    seconds: float
    mp3_error: str | None = None


def _samples(ms: int) -> int:
    return round(SAMPLE_RATE * ms / 1000)


def clean_clip(samples: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Keep quiet consonants and breaths. Return retained edge lengths in samples."""
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
        raise ValueError("Expected finite, nonempty mono audio.")
    peak = float(np.max(np.abs(x)))
    if peak < 1e-5:
        raise ValueError("The model returned silence.")
    frame = _samples(10)
    padded = np.pad(x, (0, -len(x) % frame))
    rms = np.sqrt(np.mean(padded.reshape(-1, frame) ** 2, axis=1))
    active = np.flatnonzero(rms >= max(1e-5, peak * 0.004))
    if not active.size:
        raise ValueError("The model returned no audible signal.")
    first = int(active[0]) * frame
    last = min(x.size, (int(active[-1]) + 1) * frame)
    lo = max(0, first - _samples(45))
    hi = min(x.size, last + _samples(65))
    clip = x[lo:hi].copy()
    fade = min(_samples(4), clip.size // 2)
    if fade:
        envelope = np.sin(np.linspace(0, np.pi / 2, fade, dtype=np.float32)) ** 2
        clip[:fade] *= envelope
        clip[-fade:] *= envelope[::-1]
    if not np.any(clip):
        raise ValueError("The model returned a silent or incomplete clip.")
    return clip, first - lo, hi - last


def _trim_long_interior_silences(
    clip: np.ndarray,
    max_silence_ms: int = 750,
    target_silence_ms: int = 480,
    thresh_ratio: float = 0.005,
) -> np.ndarray:
    """Shorten excessive interior dead air without chopping natural breaths or micro-pauses."""
    frame = _samples(10)
    if clip.size < _samples(max_silence_ms):
        return clip
    peak = float(np.max(np.abs(clip)))
    if peak < 1e-5:
        return clip
    n_frames = clip.size // frame
    rms = np.sqrt(np.mean(clip[: n_frames * frame].reshape(n_frames, frame) ** 2, axis=1))
    quiet = rms < max(1e-5, peak * thresh_ratio)
    max_frames = max(1, max_silence_ms // 10)
    keep_frames = max(1, target_silence_ms // 10)

    out_chunks = []
    i = 0
    while i < n_frames:
        if not quiet[i]:
            j = i
            while j < n_frames and not quiet[j]:
                j += 1
            out_chunks.append(clip[i * frame : j * frame])
            i = j
        else:
            j = i
            while j < n_frames and quiet[j]:
                j += 1
            run = j - i
            if run > max_frames and i > 0 and j < n_frames:
                half = keep_frames // 2
                out_chunks.append(clip[i * frame : (i + half) * frame])
                out_chunks.append(clip[(j - (keep_frames - half)) * frame : j * frame])
            else:
                out_chunks.append(clip[i * frame : j * frame])
            i = j
    if n_frames * frame < clip.size:
        out_chunks.append(clip[n_frames * frame :])
    return np.concatenate(out_chunks) if len(out_chunks) > 1 else out_chunks[0]


def _active_rms(clip: np.ndarray) -> float:
    frame = _samples(10)
    n_frames = clip.size // frame
    if n_frames == 0:
        return float(np.sqrt(np.mean(clip ** 2)))
    rms = np.sqrt(np.mean(clip[: n_frames * frame].reshape(n_frames, frame) ** 2, axis=1))
    peak = float(np.max(np.abs(clip)))
    active = rms[rms >= max(1e-5, peak * 0.01)]
    return float(np.median(active)) if active.size else float(np.mean(rms))


def _encode(raw, gain: float, fmt: str) -> bytes:
    buffer = BytesIO()
    options = ({"subtype": "PCM_16"} if fmt == "WAV" else
               {"subtype": "MPEG_LAYER_III", "compression_level": 0.1, "bitrate_mode": "VARIABLE"})
    raw.seek(0)
    with sf.SoundFile(buffer, "w", SAMPLE_RATE, 1, format=fmt, **options) as encoder:
        while block := raw.read(SAMPLE_RATE * 4 * 5):
            scaled = np.frombuffer(block, dtype=np.float32) * gain
            encoder.write(scaled)
    return buffer.getvalue()


def render(
    clips: Iterable[tuple[np.ndarray, int]],
    *,
    trim_long_silences_ms: int | None = None,
    balance_loudness: bool = False,
) -> Exports:
    """Spool floats once, then export in blocks. Pauses include retained silence."""
    prepared: list[tuple[np.ndarray, int, int, int]] = []
    rms_values: list[float] = []
    for samples, pause_ms in clips:
        clip, head, retained = clean_clip(samples)
        if trim_long_silences_ms is not None:
            clip = _trim_long_interior_silences(clip, max_silence_ms=trim_long_silences_ms)
        prepared.append((clip, head, retained, pause_ms))
        if balance_loudness:
            rms_values.append(_active_rms(clip))

    target_rms = float(np.median(rms_values)) if rms_values else 0.0

    with TemporaryFile() as raw:
        peak = 0.0
        gap = _samples(55)
        tail = 0
        for idx, (clip, head, retained, pause_ms) in enumerate(prepared):
            if balance_loudness and target_rms > 1e-5 and rms_values[idx] > 1e-5:
                # Gentle +/- 3 dB segment leveling to preserve natural dynamics.
                seg_gain = float(np.clip(target_rms / rms_values[idx], 10 ** (-3 / 20), 10 ** (3 / 20)))
                clip = clip * seg_gain
            pad = max(0, gap - tail - head)
            raw.write(bytes(4 * pad))
            raw.write(clip.tobytes())
            peak = max(peak, float(np.max(np.abs(clip))))
            gap, tail = _samples(pause_ms), retained
        if peak == 0:
            raise ValueError("No speech to export.")
        raw.write(bytes(4 * max(0, _samples(110) - tail)))
        duration = raw.tell() / (4 * SAMPLE_RATE)
        gain = min(MAX_GAIN, TARGET_PEAK / peak)
        wav = _encode(raw, gain, "WAV")
        try:
            mp3 = _encode(raw, gain, "MP3")
        except (RuntimeError, ValueError, OSError) as exc:
            return Exports(wav, None, duration, str(exc))
        return Exports(wav, mp3, duration)
