import json
import os
import tempfile
import unittest


class UiSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        os.environ["LOCALAPPDATA"] = cls.temp.name
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from app import QApplication
        cls.qt_app = QApplication.instance() or QApplication([])

    @classmethod
    def tearDownClass(cls):
        cls.qt_app.processEvents()
        cls.temp.cleanup()

    def test_english_layout_and_clean_transcript_surface(self):
        from app import MainWindow, connect_db
        from PySide6.QtCore import Qt

        window = MainWindow()
        try:
            self.assertEqual(window.layoutDirection(), Qt.LayoutDirection.LeftToRight)
            self.assertEqual(window.session_combo.itemText(0), "My Sessions")
            self.assertEqual(window.file_title.text(), "Select a file")
            self.assertEqual(window.start_button.text(), "Start queue")
            self.assertEqual(
                window.preview.placeholderText(),
                "Your clean transcript will appear here."
            )
            self.assertEqual(window.preview.toPlainText(), "")
            self.assertGreaterEqual(window.model_combo.findData("whisper-large-v3"), 0)
            self.assertGreaterEqual(window.model_combo.findData("whisper-large-v3-turbo"), 0)
            self.assertEqual(window.model_combo.count(), 9)

            c = connect_db()
            session_id = window.current_session_id()
            c.execute(
                """INSERT INTO jobs(
                    session_id,path,status,progress,transcript,words_json,segments_json,
                    created_at,updated_at
                ) VALUES(?,?,?,?,?,?,?,?,?)""",
                (
                    session_id, "lecture.wav", "done", 1.0,
                    "سلام دنیا، متن پیوسته.",
                    json.dumps([{"text":"سلام","start":1.0,"end":1.4},{"text":"دنیا","start":1.5,"end":2.0}], ensure_ascii=False),
                    json.dumps([{"start":1.0,"end":2.0,"text":"سلام دنیا، متن پیوسته."}], ensure_ascii=False),
                    "now", "now"
                )
            )
            c.commit()
            c.close()
            window.refresh_jobs()
            self.assertEqual(window.preview.toPlainText(), "سلام دنیا، متن پیوسته.")
            self.assertNotIn("00:00:", window.preview.toPlainText())
            window.show()
            self.qt_app.processEvents()
        finally:
            window.close()
            self.qt_app.processEvents()


if __name__ == "__main__":
    unittest.main()
