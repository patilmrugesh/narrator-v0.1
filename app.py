"""Streamlit front end. Run from the project directory."""
import time

import streamlit as st

from narration.engine import STYLES, VOICES, Svara
from narration.pipeline import narrate

st.set_page_config(page_title="Narrator · Indian English", layout="centered")


@st.cache_resource
def get_engine() -> Svara:
    return Svara()


st.title("Narrator")
st.caption("Indian English  ·  Svara 8-bit  ·  Local audio at 24 kHz")
script = st.text_area(
    "Script", height=230, placeholder="Paste the text you want to hear…",
    help="A blank line creates a longer pause. Single line breaks act as spaces.",
)
left, right = st.columns(2)
voice = left.selectbox("Voice", VOICES)
style = right.selectbox("Speaking style", tuple(STYLES),
                        help="Native emotion cues are approximate. Natural adds no tag.")
st.caption("Use punctuation for phrasing and blank lines for longer pauses.")
if st.button("Generate audio", type="primary"):
    if not script.strip():
        st.warning("Enter some text to narrate.")
    else:
        st.session_state.pop("take", None)
        status = st.progress(0.0, text="Preparing narration…")
        start = time.perf_counter()
        try:
            result = narrate(get_engine(), script, voice, style,
                             lambda fraction, label: status.progress(fraction, text=label))
            elapsed = time.perf_counter() - start
            st.session_state.take = (result, elapsed, voice, style)
        except MemoryError:
            st.error("Insufficient memory. Close memory-heavy apps and try a shorter passage.")
        except Exception as exc:
            st.error(f"Could not finish narration. {exc}")
        finally:
            status.empty()

if "take" in st.session_state:
    result, elapsed, used_voice, used_style = st.session_state.take
    st.subheader("Last recording")
    st.caption(f"{used_voice} · {used_style} · {result.seconds:.1f} s of audio · Generated in {elapsed:.1f} s")
    st.audio(result.wav, format="audio/wav")
    wav, mp3 = st.columns(2)
    wav.download_button("Download WAV", result.wav, "narration.wav", "audio/wav", on_click="ignore")
    if result.mp3 is not None:
        mp3.download_button("Download MP3", result.mp3, "narration.mp3", "audio/mpeg", on_click="ignore")
    else:
        st.warning(f"WAV is ready, but MP3 encoding failed. Check SoundFile. {result.mp3_error}")
