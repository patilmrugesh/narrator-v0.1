"""Streamlit front end. Run from the project directory."""
import time

import streamlit as st

from narration.engine import MODELS, QWEN3_VOICE_PRESETS, STYLES, NarratorEngine
from narration.pipeline import narrate

st.set_page_config(page_title="Narrator · Indian English", layout="centered")


@st.cache_resource
def get_engine(model_key: str) -> NarratorEngine:
    return NarratorEngine(model_key)


st.title("Narrator")
st.caption("Local expressive speech  ·  Apple Silicon MLX  ·  24 kHz")
script = st.text_area(
    "Script", height=230, placeholder="Paste the text you want to hear…",
    help="A blank line creates a longer pause. Single line breaks act as spaces.",
)

model_keys = list(MODELS.keys())
model_key = st.selectbox(
    "Model",
    model_keys,
    format_func=lambda k: MODELS[k].label,
)
spec = MODELS[model_key]

left, right = st.columns(2)
voice = left.selectbox("Voice", spec.voices)

style = "Natural"
instruct = None
exaggeration = 0.55
cfg_weight = 0.50

if model_key == "svara":
    style = right.selectbox(
        "Speaking style",
        tuple(STYLES),
        help="Native emotion cues are approximate. Natural adds no tag.",
    )
    expressive_summary = style
elif model_key == "qwen3_voicedesign":
    preset_prompt = QWEN3_VOICE_PRESETS[voice]
    instruct = right.text_input(
        "Style instruction",
        value=preset_prompt,
        key=f"instruct_{voice}",
        help="Natural-language delivery and accent direction.",
    )
    expressive_summary = "VoiceDesign"
else:
    exaggeration = right.slider("Exaggeration", 0.0, 1.0, 0.55, 0.05)
    cfg_weight = st.slider("CFG weight", 0.0, 1.0, 0.50, 0.05)
    expressive_summary = f"exag={exaggeration:.2f}, cfg={cfg_weight:.2f}"

with st.expander("Advanced generation parameters"):
    c1, c2, c3 = st.columns(3)
    temperature = c1.slider("Temperature", 0.1, 1.5, spec.default_temperature, 0.05, key=f"temp_{model_key}")
    top_p = c2.slider("Top-p", 0.1, 1.0, spec.default_top_p, 0.05, key=f"top_p_{model_key}")
    top_k = c3.number_input("Top-k", 1, 200, spec.default_top_k, 5, key=f"top_k_{model_key}")
    c4, c5, c6 = st.columns(3)
    repetition_penalty = c4.slider(
        "Repetition penalty", 1.0, 2.0, spec.default_repetition_penalty, 0.05, key=f"rep_{model_key}"
    )
    max_tokens = c5.number_input(
        "Max tokens", 512, 8192, spec.default_max_tokens, 256, key=f"max_tok_{model_key}"
    )
    max_chars = c6.number_input(
        "Max chars / segment", 120, 400, spec.default_max_chars, 10, key=f"max_chars_{model_key}"
    )

st.caption("Use punctuation for phrasing and blank lines for longer pauses.")
if st.button("Generate audio", type="primary"):
    if not script.strip():
        st.warning("Enter some text to narrate.")
    else:
        st.session_state.pop("take", None)
        status = st.progress(0.0, text="Preparing narration…")
        start = time.perf_counter()
        try:
            synth_kwargs = {
                "temperature": temperature,
                "top_p": top_p,
                "top_k": int(top_k),
                "repetition_penalty": repetition_penalty,
                "max_tokens": int(max_tokens),
            }
            if model_key == "qwen3_voicedesign":
                synth_kwargs["instruct"] = instruct
            elif model_key == "chatterbox":
                synth_kwargs["exaggeration"] = exaggeration
                synth_kwargs["cfg_weight"] = cfg_weight

            result = narrate(
                get_engine(model_key),
                script,
                voice,
                style,
                lambda fraction, label: status.progress(fraction, text=label),
                max_chars=int(max_chars),
                **synth_kwargs,
            )
            elapsed = time.perf_counter() - start
            st.session_state.take = (result, elapsed, spec.label, voice, expressive_summary)
        except MemoryError:
            st.error("Insufficient memory. Close memory-heavy apps and try a shorter passage.")
        except Exception as exc:
            st.error(f"Could not finish narration. {exc}")
        finally:
            status.empty()

if "take" in st.session_state:
    result, elapsed, used_model, used_voice, used_expr = st.session_state.take
    st.subheader("Last recording")
    st.caption(
        f"{used_model} · {used_voice} · {used_expr} · "
        f"{result.seconds:.1f} s of audio · Generated in {elapsed:.1f} s"
    )
    st.audio(result.wav, format="audio/wav")
    wav, mp3 = st.columns(2)
    wav.download_button("Download WAV", result.wav, "narration.wav", "audio/wav", on_click="ignore")
    if result.mp3 is not None:
        mp3.download_button("Download MP3", result.mp3, "narration.mp3", "audio/mpeg", on_click="ignore")
    else:
        st.warning(f"WAV is ready, but MP3 encoding failed. Check SoundFile. {result.mp3_error}")
