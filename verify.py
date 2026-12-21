"""Optional local end-to-end test using real weights. No network required."""
from pathlib import Path
import resource
import sys
import time
from tempfile import mkdtemp

from narration.engine import Svara, VOICES
from narration.pipeline import narrate


def main():
    import mlx.core as mx

    engine = Svara()
    print("MLX device", mx.default_device(), flush=True)
    started = time.perf_counter()
    output = narrate(engine, "Hello, Pune!", VOICES[0], "Natural",
                     lambda _, message: print(message, flush=True))
    elapsed = time.perf_counter() - started
    root = Path(mkdtemp(prefix="check-", dir=Path.cwd()))
    (root / "hello-pune.wav").write_bytes(output.wav)
    if output.mp3 is None:
        raise RuntimeError(f"MP3 failed. WAV saved in {root}. {output.mp3_error}")
    (root / "hello-pune.mp3").write_bytes(output.mp3)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_bytes = rss if sys.platform == "darwin" else rss * 1024
    print(f"Files in {root}")
    print(f"Cold run including export {elapsed:.2f} s | Audio {output.seconds:.2f} s")
    print(f"Real-time factor (elapsed/audio) {elapsed / output.seconds:.2f}")
    print(f"Peak process RSS {rss_bytes / 2**30:.2f} GiB | MLX peak {mx.get_peak_memory() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
