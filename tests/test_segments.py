import unittest

from narration.segments import MAX_CHARS, MAX_WORDS, PARAGRAPH_MAX_CHARS, PARAGRAPH_MAX_WORDS, Segment, segment_script


class SegmentTests(unittest.TestCase):
    def test_short_sentences_stay_together(self):
        text = 'Ready? “Absolutely!” Let’s go to Pune.'
        self.assertEqual(segment_script(text), [Segment(text, 0)])

    def test_abbreviations_initials_and_decimals(self):
        first = "Here's what happened."
        text = first + " Dr. A. Patil paid Rs. 1,500.50 for a U.S. course " + "in Pune " * 20
        self.assertEqual(segment_script(text)[0], Segment(first, 320))

    def test_blank_line_is_a_pause(self):
        self.assertEqual(segment_script("One\r\nline.\r\n \r\nTwo."),
                         [Segment("One line.", 510), Segment("Two.", 0)])

    def test_clause_before_hard_split(self):
        parts = segment_script("Take a look, " + "really " * 34)
        self.assertEqual(parts[0], Segment("Take a look,", 160))
        self.assertEqual(parts[1].pause_ms, 85)

    def test_long_script_preserves_order_and_content(self):
        phrase = 'I spent ₹1,200.50. Was it worth it?\nनमस्ते! And then ' + "one " * 70
        text = ("\n\n".join([phrase] * 50)).strip()
        parts = segment_script(text)
        self.assertGreater(len(parts), 100)
        self.assertTrue(all(len(x.text) <= MAX_CHARS and len(x.text.split()) <= MAX_WORDS for x in parts))
        self.assertEqual(" ".join(x.text for x in parts), " ".join(text.split()))
        self.assertEqual(parts[-1].pause_ms, 0)

    def test_invalid_inputs_are_not_silently_lost(self):
        for text in ("", " \n ", "x" * (MAX_CHARS + 1)):
            with self.assertRaises(ValueError):
                segment_script(text)

    def test_paragraph_mode_keeps_multi_sentence_context(self):
        text = "Wait — have you wondered why? Last week in Bengaluru, I met a creator."
        parts = segment_script(text, max_chars=PARAGRAPH_MAX_CHARS, max_words=PARAGRAPH_MAX_WORDS, paragraph_pause=420)
        self.assertEqual(parts, [Segment(text, 0)])
