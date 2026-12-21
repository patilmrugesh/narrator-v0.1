import unittest

import numpy as np

from narration.audio import SAMPLE_RATE, _trim_long_interior_silences, render
from narration.planner import build_instruct, classify_role, plan_narration


class PlannerAndAudioTests(unittest.TestCase):
    def test_role_classification_and_wording_preserved(self):
        script = (
            "Wait — have you ever wondered why?\n\n"
            "Here is the thing. Most creators skip planning.\n\n"
            "Let's fix that today."
        )
        identity = "24-year-old urban Indian male."
        planned = plan_narration(script, identity, context_aware=True)
        self.assertEqual(len(planned), 3)
        self.assertEqual([p.role for p in planned], ["hook", "transition", "conclusion"])
        self.assertEqual(" ".join(p.text for p in planned), " ".join(script.split()))
        for p in planned:
            self.assertTrue(p.instruct.startswith(identity))
        self.assertNotEqual(planned[0].instruct, planned[1].instruct)

    def test_uniform_mode_uses_constant_identity(self):
        script = "Wait — why?\n\nLet's fix that."
        identity = "Steady Indian educator."
        planned = plan_narration(script, identity, context_aware=False)
        self.assertTrue(all(p.instruct == identity for p in planned))

    def test_classify_question_and_build_instruct(self):
        self.assertEqual(classify_role("Why does this happen?", 1, 3), "question")
        self.assertIn("Delivery:", build_instruct("Base voice.", "question"))

    def test_trim_long_interior_silences_shortens_dead_air_only(self):
        tone = (0.3 * np.sin(2 * np.pi * 440 * np.arange(SAMPLE_RATE // 4) / SAMPLE_RATE)).astype("float32")
        long_gap = np.zeros(SAMPLE_RATE, dtype="float32")  # 1000 ms
        clip = np.concatenate([tone, long_gap, tone])
        trimmed = _trim_long_interior_silences(clip, max_silence_ms=750, target_silence_ms=480)
        self.assertLess(trimmed.size, clip.size)
        self.assertGreater(trimmed.size, tone.size * 2 + int(SAMPLE_RATE * 0.4))

    def test_render_with_loudness_balance(self):
        t1 = (0.1 * np.sin(2 * np.pi * 440 * np.arange(SAMPLE_RATE // 4) / SAMPLE_RATE)).astype("float32")
        t2 = (0.4 * np.sin(2 * np.pi * 440 * np.arange(SAMPLE_RATE // 4) / SAMPLE_RATE)).astype("float32")
        out = render([(t1, 200), (t2, 0)], trim_long_silences_ms=750, balance_loudness=True)
        self.assertTrue(out.wav.startswith(b"RIFF"))
        self.assertGreater(out.seconds, 0.5)
