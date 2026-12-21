import unittest
from io import BytesIO
from unittest.mock import patch

import numpy as np
import soundfile as sf

from narration import audio
from narration.engine import SAMPLE_RATE


def tone():
    return np.sin(2 * np.pi * 440 * np.arange(SAMPLE_RATE // 2) / SAMPLE_RATE).astype("float32")


class AudioTests(unittest.TestCase):
    def test_bad_audio_rejected(self):
        for clip in (np.array([]), np.zeros(1000), np.ones((10, 2)), [np.inf], [np.nan]):
            with self.assertRaises(ValueError):
                audio.clean_clip(clip)
        with self.assertRaises(ValueError):
            audio.render([])

    def test_edges_and_interior_pause(self):
        clip = np.concatenate((tone(), np.zeros(2400), tone()))
        cleaned, head, tail = audio.clean_clip(np.pad(clip, SAMPLE_RATE))
        self.assertEqual((head, tail), (1080, 1560))
        np.testing.assert_allclose(cleaned[head:-tail], clip)
        faded, _, _ = audio.clean_clip(np.ones(2400))
        self.assertEqual((faded[0], faded[-1], faded[500]), (0, 0, 1))

    def test_level_pauses_and_decodable_exports(self):
        out = audio.render([(np.pad(tone() * 1.5, 12000), 320), (np.pad(tone() * 0.75, 6000), 0)])
        self.assertAlmostEqual(out.seconds, 1.485)
        self.assertIsNone(out.mp3_error)
        wav, sr = sf.read(BytesIO(out.wav))
        self.assertEqual(sr, SAMPLE_RATE)
        self.assertAlmostEqual(np.max(np.abs(wav)), audio.TARGET_PEAK, places=4)
        self.assertTrue(np.all(wav[13400:20900] == 0))
        self.assertAlmostEqual(wav[:13000].max() / wav[-14000:].max(), 2, places=3)
        mp3, sr = sf.read(BytesIO(out.mp3))
        self.assertEqual(sr, SAMPLE_RATE)
        self.assertAlmostEqual(len(mp3) / sr, out.seconds, delta=0.06)
        self.assertTrue(np.isfinite(mp3).all())
        self.assertGreater(np.max(np.abs(mp3)), 0.3)

    def test_wav_survives_mp3_failure(self):
        with patch.object(audio, "_encode", side_effect=[b"wav", RuntimeError("codec")]):
            result = audio.render([(tone(), 0)])
        self.assertEqual((result.wav, result.mp3, result.mp3_error), (b"wav", None, "codec"))

    def test_gain_cap(self):
        result = audio.render([(tone() * 0.01, 0)])
        decoded, _ = sf.read(BytesIO(result.wav))
        self.assertAlmostEqual(decoded.max(), 0.01 * audio.MAX_GAIN, places=4)
