"""One-time public model setup. Only this command needs network access."""
import hashlib
from pathlib import Path

MODEL_ID = "mlx-community/svara-tts-v1-8bit"
REVISION = "4531082be5031017247db28b144d0d9390f82273"
CODEC_ID = "mlx-community/snac_24khz"
MODEL_FILES = ("config.json", "model.safetensors", "tokenizer.json",
               "tokenizer_config.json", "model.safetensors.index.json")
CODEC_FILES = ("config.json", "model.safetensors")
MODEL_HASH = "0a3ce5a39ac42a71b40e9e422225cd1a0d8f7d4c852dd49088953da9c2b28b39"
CODEC_HASH = "e61ae2f638f56ee07a37592cd5a6a9e7d642560ddc78a76ee4a7f96d6922f1be"


def assets(*, offline: bool = True) -> Path:
    from huggingface_hub import snapshot_download

    # MLX Audio's Orpheus module resolves the decoder at the cached main ref.
    for repo, revision, files, digest in (
        (CODEC_ID, "main", CODEC_FILES, CODEC_HASH),
        (MODEL_ID, REVISION, MODEL_FILES, MODEL_HASH),
    ):
        folder = Path(snapshot_download(
            repo_id=repo, revision=revision, token=False, local_files_only=offline,
            allow_patterns=list(files),
        ))
        for name in files:
            path = folder / name
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(f"Missing {repo}/{name}")
        if not offline:
            with (folder / "model.safetensors").open("rb") as weights:
                if hashlib.file_digest(weights, "sha256").hexdigest() != digest:
                    raise ValueError(f"Unexpected weights for {repo}. Check the revision and cache.")
    return folder


if __name__ == "__main__":
    try:
        print("Preparing Svara and its 24 kHz decoder (approximately 3.61 GB).")
        assets(offline=False)
        print("Verified both weight files. You can now start Streamlit offline.")
    except Exception as exc:
        raise SystemExit(f"Model setup failed: {exc}\nCheck your connection and disk space, then retry.") from exc
