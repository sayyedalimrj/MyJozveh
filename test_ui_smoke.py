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
        from app import MainWindow
        from PySide6.QtCore import Qt

        window = MainWindow()
        try:
            self.assertEqual(window.layoutDirection(), Qt.LayoutDirection.LeftToRight)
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
            window.show()
            self.qt_app.processEvents()
        finally:
            window.close()
            self.qt_app.processEvents()


if __name__ == "__main__":
    unittest.main()
