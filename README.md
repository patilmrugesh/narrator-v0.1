# Narrator 0.1

Render an English script with either of Svara's two Indian English presets. The app runs on localhost and uses your Mac's MLX backend. Your script stays on the machine.

## Install on an Apple Silicon Mac

Use macOS 15 or later and native **arm64 Python 3.12**. If you use Homebrew, `brew install python@3.12` provides the interpreter. Allow about 6 GB of free disk space for setup plus space for recordings. The model download is about 3.61 GB, including the decoder and tokenizer.

With the ZIP in Downloads, run the following in Terminal. Skip the unzip command if Finder already expanded the archive.

```bash
cd ~/Downloads
unzip narrator-v0.1.zip
cd narrator-v0.1
python3.12 -c 'import platform; assert platform.machine()=="arm64", "Use native arm64 Python"'
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m narration.download
python -m streamlit run app.py
```

The download command retrieves the public [Svara 8-bit weights](https://huggingface.co/mlx-community/svara-tts-v1-8bit) and [SNAC decoder](https://huggingface.co/mlx-community/snac_24khz) into the standard Hugging Face cache. Both weight files are checked against their SHA-256 digests. No account, token, cloud inference or FFmpeg installation is needed. On a later launch, even offline, run the following.

```bash
cd ~/Downloads/narrator-v0.1
source .venv/bin/activate
python -m streamlit run app.py
```

Open [the local app](http://127.0.0.1:8501). Press Control-C in Terminal to stop the server and release the model. Keep the same project directory when launching so Streamlit reads its localhost-only configuration.

## Narrate a script

1. Paste your final English text. Try a short paragraph first. Use punctuation for pacing and a blank line for a longer pause.
2. Choose the male or female preset. Start with **Natural**. The other styles append native Svara emotion tags to each segment. The result varies with the text and voice. The model provides no documented numeric speaking-rate setting.
3. Click **Generate audio**. The first render loads the model. Progress counts segments, so the bar can stay still during one long segment. The timer includes loading, synthesis and encoding.
4. Listen through the result and check phrasing, names and numbers against the script. Use the lossless WAV for editing or download the smaller MP3. Downloads reflect the last completed run. Save them before closing the tab or starting another render.

The app does not rewrite words, expand numbers or translate text. It normalizes whitespace and groups sentences, preferring clause breaks for overlong sentences. A single word longer than 150 characters is rejected. Long scripts are rendered sequentially. Sampling can still change pronunciation, pacing and timbre or skip a word. Insert a blank line before a difficult sentence if a segment reaches the generation limit.

## Tests and native smoke check

From the activated project environment, run the following.

```bash
python -m unittest discover -s tests -v
python verify.py
```

The automated tests use generated tones and test doubles. The optional second command really synthesizes “Hello, Pune!” with the downloaded weights and writes WAV and MP3 to a fresh `check-*` directory. It prints the MLX device, elapsed time, duration, elapsed/audio ratio, peak resident memory and peak MLX allocation. The two memory measurements overlap. Do not add them together. A cold run on a two-word greeting is a setup check, not a sustained throughput test.

## Troubleshooting

- **No compatible MLX wheel** — check `sw_vers -productVersion` and `python -c 'import platform; print(platform.machine())'`. Use a native arm64 terminal and interpreter. Recreate the environment if it was built under Rosetta.
- **Missing weights** — reconnect, rerun `python -m narration.download` in the same environment, then restart Streamlit. Use the same `HF_HOME` for setup and launch if you customized it. The app itself only loads local files.
- **Memory pressure** — close other memory-heavy programs. The model is cached once, intermediate floating-point audio uses a temporary file and both finished downloads are held in RAM. Split extremely long recordings at section boundaries.
- **MP3 encoder error** — save the WAV. Reinstall the pinned SoundFile wheel with `python -m pip install --force-reinstall --only-binary=:all: --no-deps soundfile==0.14.0`. It supplies libsndfile on arm64 macOS.

## Model terms

The [base model](https://huggingface.co/kenpath/svara-tts-v1) and MLX conversion are marked [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). The decoder is marked [MIT](https://opensource.org/license/mit). Both permit commercial use under their terms. The ZIP contains application source only, with no model weights or voice recordings. Use scripts you have rights to publish. Model licensing does not guarantee YouTube monetization.

See the accompanying implementation report for selection notes, test evidence and remaining checks.
