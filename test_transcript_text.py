import unittest

from transcript_text import clean_transcript, combine_transcripts


class TranscriptTextTests(unittest.TestCase):
    def test_whitespace_and_punctuation(self):
        self.assertEqual(
            clean_transcript("  سلام   دنیا ، خوبه ؟\n\n  متن دوم  "),
            "سلام دنیا، خوبه؟\n\nمتن دوم"
        )

    def test_session_is_one_clean_text(self):
        self.assertEqual(
            combine_transcripts(["  جلسه اول  ", "", "جلسه دوم ، تمام"]),
            "جلسه اول\n\nجلسه دوم، تمام"
        )

    def test_empty_parts_are_omitted(self):
        self.assertEqual(combine_transcripts(["", "  ", "متن"]), "متن")

    def test_plain_text_does_not_add_timecodes(self):
        self.assertEqual(clean_transcript("این فقط متن جزوه است."), "این فقط متن جزوه است.")


if __name__ == "__main__":
    unittest.main()
