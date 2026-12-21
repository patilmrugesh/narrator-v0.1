# Narrator 0.1 | Engineering handoff

## 1. Delivery and structure

Extract the archive into `~/Downloads/narrator-v0.1/`. This is a source distribution. No model weights are bundled.

| Path inside the project | Responsibility |
| --- | --- |
| `app.py`, `.streamlit/config.toml` | Streamlit, cached engine, local-only binding, playback and downloads |
| `narration/download.py` | Public asset setup, integrity checks, offline lookup |
| `narration/engine.py` | MLX Audio inference, voice presets, native style tags, lock and lazy loading |
| `narration/segments.py` | English sentence, clause and paragraph boundaries |
| `narration/audio.py` | Edge cleanup, pauses, global gain, WAV and MP3 encoding |
| `narration/pipeline.py` | Sequential synthesis, progress and errors |
| `tests/test_segments.py`, `tests/test_audio.py`, `tests/test_app.py` | Unit, integration and Streamlit tests |
| `verify.py` | Optional real-model smoke check with timing and memory |
| `requirements.txt`, `README.md` | Pinned direct dependencies, setup and troubleshooting |

## 2. Model selection

Selected **Svara-TTS v1, 8-bit MLX**. Its named Indian English presets fit the accent requirement without reference recordings. The weight size leaves room on a 16 GB machine for the decoder, inference state and Streamlit. The 8-bit choice favors retaining more weight precision than 4-bit. There was no comparative listening test or Mac performance measurement.

| Candidate | Engineering trade-off |
| --- | --- |
| [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md) | Smallest candidate. The listed English voices target American and British English. |
| [Chatterbox](https://github.com/resemble-ai/chatterbox) | The 500M English model has expressive controls. The documented workflow offers less certainty about a stock Indian English voice without reference audio. |
| [Qwen3-TTS CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) | Strong instruction-based delivery controls in the 1.7B model. Its English speaker list lacks a named Indian English preset. |
| [AI4Bharat Indic Parler-TTS](https://huggingface.co/ai4bharat/indic-parler-tts) | Strong accent fit and native pacing prompts. Official access requires registration and agreement. Its standard PyTorch setup is less direct for a keyless MLX installation. |
| [Svara 8-bit](https://huggingface.co/mlx-community/svara-tts-v1-8bit) | Larger, with dedicated Indian English presets, lightweight emotion cues, public weights and an Apple Silicon conversion. Only this model and its required decoder were downloaded. |

## 3. Model and licensing

- [Kenpath Svara-TTS v1](https://huggingface.co/kenpath/svara-tts-v1) uses an Orpheus-style 3B backbone. The 8-bit weight file is 3,507,409,069 bytes. The [SNAC 24 kHz decoder](https://huggingface.co/mlx-community/snac_24khz) adds 79,404,951 bytes. Total download with tokenizer and configuration is about 3.61 GB. Disk size and runtime memory are separate quantities.
- The base and MLX cards declare [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). The decoder declares [MIT](https://opensource.org/license/mit). Both allow commercial use under their terms. This does not establish ownership of scripts or eligibility for monetization.
- The model lists 19 languages or varieties including Indian English, Hindi, Bengali, Marathi, Telugu, Kannada, Bhojpuri, Magahi, Chhattisgarhi, Maithili, Assamese, Bodo, Dogri, Gujarati, Malayalam, Punjabi, Tamil, Nepali and Sanskrit. The app deliberately exposes only the two Indian English presets.

## 4. Implemented behavior

Multiline script input, male and female voices, Natural plus four native emotion cues, per-segment progress, generation time, playback, PCM16 WAV and variable-bitrate MP3. MLX uses Svara's own tokenizer explicitly. Model load happens on first generation and one instance is reused. A lock serializes access. Inference uses local files only.

The app keeps the supplied words and punctuation, normalizing whitespace. Each segment contains up to 24 words and 150 characters. Short sentences stay together for prosody. Overflow splits at a sentence, clause or word boundary. Blank lines mark paragraphs. Segments use the same voice and style. Sampling uses temperature 0.75, top-p 0.9, top-k 40, repetition penalty 1.1 and a 2,048-token ceiling. No numeric speed setting is documented for this backend.

Audio stays mono at 24 kHz. A frame-based detector trims excess edge silence and retains margins. Four-millisecond fades soften endpoints. Target gaps are 85, 160, 320 and 510 ms for word, clause, sentence and paragraph splits, allowing for retained quiet audio. The assembled script receives a single peak gain targeting −2 dBFS with at most 6 dB amplification. There is no dynamic compression, pitch change or time stretching. A temporary float file keeps intermediate audio out of RAM. WAV remains available if MP3 encoding fails.

## 5. Reproduce on the target Mac

Use native Apple Silicon Python 3.12 on macOS 15 or later. If needed, install Python with `brew install python@3.12`. Skip extraction if Finder already unzipped the project.

```bash
cd ~/Downloads
unzip narrator-v0.1.zip
cd narrator-v0.1
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m narration.download
python -m unittest discover -s tests -v
python verify.py
python -m streamlit run app.py
```

After the first download, only environment activation and the last command are needed from the project directory. The optional verification command creates a new sample folder each time. The default app URL is [localhost](http://127.0.0.1:8501).

## 6. Test evidence

- Linux x86-64, Python 3.12.16, MLX CPU 0.33.0, MLX Audio 0.6.12. Installed packages passed dependency checks.
- **15 tests passed** covering segmentation, whitespace, punctuation, invalid input, long text, timing, fades, gain, decoded exports, voice reuse, style tags, length limits, progress, Streamlit controls, download visibility and failures. Model calls in the UI tests used synthetic audio.
- The running Streamlit server returned `ok` at its health endpoint. An empty-cache run produced setup guidance. Both downloaded weight hashes were checked against the expected digests. In this test environment the files were fetched separately and staged in the local cache. The setup command was run on that cache.
- A 250-segment synthetic-tone run produced 377.155 seconds. Both exports decoded to 9,051,720 samples. This validates the audio path, not long-form speech quality.
- Binary-only dependency resolution succeeded for CPython 3.12 on macOS 15 and 26 arm64, including MLX Metal 0.33.0. This checks wheel availability only.

## 7. Timing and memory

One real run used the male Indian English preset, no emotion tag and the prompt “Hello, Pune!” with seed 42 on a **Linux x86-64 CPU**. This was a direct MLX Audio run with the app's 8-bit model, local tokenizer and sampler settings. The test ceiling was 550 tokens. It finished at 115, below both the test and app limits. Times exclude model download and export.

| Measured or derived from that run | Result |
| --- | ---: |
| Loading model and decoder | 3.88 s |
| Generation including decoding | 652.48 s |
| Total from load start to waveform | 656.36 s |
| Raw mono output | 32,768 samples, 1.365 s |
| Generation time per raw audio second | 477.9 s |
| Peak process resident memory | 3.76 GiB |
| Peak MLX allocation | 3.49 GiB |

The two memory measurements overlap. This CPU backend was extremely slow. These results cannot predict M5 speed, thermal behavior or memory use. The project's own loader also initialized the model and decoder offline. A separate Streamlit test replayed the actual raw waveform in place of a second model run. Its downloads matched the separately processed WAV and MP3 byte for byte. The entire live UI-to-model flow was not timed.

## 8. Audio quality

I could hear both words in the short male greeting. Delivery was brisk. Excess silence was shorter after processing, with no obvious click in the sample. The WAV and MP3 both decoded to 20,040 samples (0.835 s) at 24 kHz. Measured sample peaks were −2.00 dBFS and −1.98 dBFS respectively, with zero full-scale samples. This greeting is too short to assess sustained Indian English pronunciation or conversational YouTube delivery. The female preset and emotional variations were not auditioned.

## 9. Limits

A voice selection is consistent across requests, but independent stochastic generations may vary in tone and cadence. Emotion tags are approximate. Sentence detection is heuristic. Numbers, uncommon names and acronyms may be misread. There is no automatic transcript alignment. Listen before publishing. The gain target is a sample peak, not a loudness or true-peak guarantee. Final download bytes still consume memory on long runs.

## 10. Next improvements

1. On the M5, run the smoke check and time a warmed-up 60-second script. Track wall time, output length, memory and thermal slowdown separately.
2. Listen blind to both voices on identical passages containing Indian names, rupee amounts, dates and questions. Log dropped words, accent consistency and changes at joins.
3. Tune segment and pause lengths from those results. Compare smaller quantization only if measured memory or speed justifies it.

## 11. Exclusions and open verification

No cloning, training, fine-tuning, video, writing assistance, authentication, database, hosted service, payment system or microservices. No speed slider. The M5 runtime, a clean online Mac install, sustained throughput, long-form voice continuity, emotion accuracy and subjective naturalness remain unverified.
