import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

from narration.engine import MAX_TOKENS, MODELS, NarratorEngine, Svara, VOICES
from narration.pipeline import narrate

APP = Path(__file__).resolve().parents[1] / "app.py"


def tone():
    return (0.25 * np.sin(np.arange(2400) * 0.1)).astype("float32")


class IntegrationTests(unittest.TestCase):
    def test_progress_and_voice_reuse(self):
        updates = []
        with patch.object(Svara, "synthesize", return_value=tone()) as generate:
            result = narrate(Svara(), "Hello.\n\nBye!", VOICES[1], "Happy",
                             lambda fraction, _: updates.append(fraction))
        self.assertTrue(result.wav.startswith(b"RIFF"))
        self.assertEqual([args.args for args in generate.call_args_list],
                         [("Hello.", VOICES[1], "Happy"), ("Bye!", VOICES[1], "Happy")])
        self.assertEqual(updates, sorted(updates))
        self.assertEqual((updates[0], updates[-1]), (0.0, 1.0))

    def test_engine_lazy_load_and_native_controls(self):
        import mlx.core as mx
        with patch.object(Svara, "_load") as load:
            engine = Svara()
            load.assert_not_called()
            model = load.return_value
            model.generate.return_value = [SimpleNamespace(audio=mx.array(tone()), token_count=50)]
            for style in ("Natural", "Happy"):
                np.testing.assert_allclose(engine.synthesize("Hi!", VOICES[0], style), tone())
            load.assert_called_once()
            self.assertEqual([c.kwargs["text"] for c in model.generate.call_args_list],
                             ["Hi!", "Hi! <happy>"])
            model.generate.return_value = [SimpleNamespace(token_count=MAX_TOKENS)]
            with self.assertRaisesRegex(RuntimeError, "length limit"):
                engine.synthesize("Hello.", VOICES[1], "Natural")
            model.generate.return_value = []
            with self.assertRaisesRegex(RuntimeError, "no audio"):
                engine.synthesize("Hello.", VOICES[1], "Natural")

    def test_qwen3_and_chatterbox_engines(self):
        import mlx.core as mx
        with patch.object(NarratorEngine, "_load") as load:
            model = load.return_value
            model.generate_voice_design.return_value = [SimpleNamespace(audio=mx.array(tone()))]
            qwen = NarratorEngine("qwen3_voicedesign")
            out = qwen.synthesize("Namaste!", MODELS["qwen3_voicedesign"].voices[0], instruct="Warm Indian tone")
            np.testing.assert_allclose(out, tone())
            self.assertEqual(model.generate_voice_design.call_args.kwargs["instruct"], "Warm Indian tone")

            model.generate.return_value = [SimpleNamespace(audio=mx.array(tone()))]
            cb = NarratorEngine("chatterbox")
            out_cb = cb.synthesize("Hello!", "Default", exaggeration=0.6, cfg_weight=0.4)
            np.testing.assert_allclose(out_cb, tone())
            self.assertEqual(model.generate.call_args.kwargs["exaggeration"], 0.6)
            self.assertEqual(model.generate.call_args.kwargs["cfg_weight"], 0.4)

    def test_qwen3_base_reference_conditioning(self):
        import mlx.core as mx
        with patch.object(NarratorEngine, "_load") as load:
            model = load.return_value
            model.generate.return_value = [SimpleNamespace(audio=mx.array(tone()))]
            base = NarratorEngine("qwen3_base")
            voice = MODELS["qwen3_base"].voices[0]
            out = base.synthesize("Testing locked identity.", voice, seed=42)
            np.testing.assert_allclose(out, tone())
            kwargs = model.generate.call_args.kwargs
            self.assertIn("ref_audio", kwargs)
            self.assertIn("ref_text", kwargs)
            self.assertEqual(kwargs["lang_code"], "English")
            self.assertNotIn("instruct", kwargs)

    def test_ui_preview_and_exports_with_synthetic_audio(self):
        with patch.object(NarratorEngine, "synthesize", return_value=tone()) as synth:
            app = AppTest.from_file(str(APP)).run()
            synth.assert_not_called()
            app.button[0].click().run()
            self.assertTrue(app.warning)
            app.text_area[0].set_value("Hello from Pune.")
            app.selectbox[0].select("svara").run()
            app.selectbox[1].select(VOICES[1])
            app.selectbox[2].select("Happy")
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            synth.assert_called_once()
            self.assertEqual(synth.call_args.args, ("Hello from Pune.", VOICES[1], "Happy"))
            self.assertEqual(len(app.get("audio")), 1)
            self.assertEqual(len(app.get("download_button")), 2)
            self.assertIn("Generated in", app.caption[-1].value)

    def test_preview_and_single_model_unload(self):
        with patch.object(NarratorEngine, "synthesize", return_value=tone()) as synth, \
             patch.object(NarratorEngine, "unload") as unload:
            app = AppTest.from_file(str(APP)).run()
            app.text_area[0].set_value("First sentence here. " * 20)
            app.button[1].click().run()  # Preview opening
            self.assertFalse(app.exception)
            synth.assert_called_once()
            self.assertLessEqual(len(synth.call_args.args[0]), 220)
            app.selectbox[0].select("chatterbox").run()
            app.button[1].click().run()
            unload.assert_called_once()

    def test_error_shows_segment(self):
        with patch.object(NarratorEngine, "synthesize", side_effect=RuntimeError("out of memory")):
            app = AppTest.from_file(str(APP)).run()
            app.text_area[0].set_value("Try this.")
            app.button[0].click().run()
            self.assertIn("Segment 1 of 1", app.error[0].value)
            self.assertFalse(app.get("audio"))
