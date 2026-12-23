"""Offscreen desktop integration. No devices, downloads or real translation calls."""
import os
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

try:
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QApplication, QMessageBox
    from app.ui_main import MainWindow
except ModuleNotFoundError as exc:
    if exc.name != "PyQt6":
        raise
    QApplication = None


@unittest.skipIf(QApplication is None, "PyQt6 unavailable")
class DesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, QT_QPA_PLATFORM="offscreen"):
            cls.app = QApplication.instance() or QApplication(["DualSubTest"])

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.guard(patch.dict(os.environ, DUALSUB_HOME=folder.name))
        self.guard(patch("app.ui_main.audio_devices", return_value=[]))
        self.guard(patch.object(MainWindow, "_setup_tray"))
        self.fake = Mock()
        self.guard(patch("app.pipeline.recorder_for", return_value=self.fake))
        self.guard(patch("app.ui_main.whisper_ready", return_value=True))
        self.stt = self.guard(patch("app.pipeline.WhisperSTT")).return_value
        self.stt.detected_language = ""
        self.http = self.guard(patch("requests.Session.request", side_effect=AssertionError("No HTTP")))
        self.window = MainWindow()
        self.addCleanup(self.close_window)
        self.window.show()
        self.app.processEvents()

    def guard(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def close_window(self):
        self.window._really_quit = True
        self.window.close()
        self.app.processEvents()

    def choose_consent(self, role, show, destination, analysis=False):
        seen = []
        def click():
            box = self.app.activeModalWidget()
            if not isinstance(box, QMessageBox):
                if box:
                    box.reject()
                return
            default = box.defaultButton()
            seen.append((box.text(), default.text() if default else None))
            for button in box.buttons():
                if box.buttonRole(button) == role:
                    button.click()
                    return
            box.reject()
        QTimer.singleShot(0, click)
        result = show()
        self.assertEqual(len(seen), 1)
        text, default = seen[0]
        self.assertIn(destination, text)
        self.assertIn("표현 분석" if analysis else "정지까지", text)
        self.assertIn("동의는 저장하지 않습니다", text)
        self.assertEqual(default, "로컬 분석만" if analysis else "원문만 표시")
        return result

    def select(self, role):
        self.choose_consent(role, self.window.start_pipeline, "127.0.0.1:11434")

    def feed(self, original, count):
        self.stt.transcribe.return_value = original
        self.fake.call_args.kwargs["on_chunk"](None, 16000)
        deadline = time.monotonic() + 2
        while self.window.history_list.count() < count and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertEqual(self.window.history_list.count(), count)
        self.assertEqual(self.window.overlay.en_label.text(), original)

    def test_consent_destinations_and_safe_defaults(self):
        cfg = self.window.cfg.copy()
        choices = QMessageBox.ButtonRole
        for analysis in (False, True):
            engine = "ollama"
            cfg.analysis_backend = engine
            destination = "qwen3.5:4b"
            for role, expected in ((choices.RejectRole, None), (choices.NoRole, ""),
                                   (choices.AcceptRole, engine)):
                with self.subTest(analysis=analysis, engine=engine, role=role):
                    result = self.choose_consent(
                        role, lambda: self.window._consent(cfg, analysis=analysis),
                        destination, analysis)
                    self.assertEqual(result, expected)
        self.http.assert_not_called()
        self.fake.assert_not_called()

    def test_missing_model_blocks_capture(self):
        with patch("app.ui_main.whisper_ready", return_value=False), patch.object(QMessageBox,"information") as msg:
            self.window.start_pipeline()
            msg.assert_called_once()
            self.fake.assert_not_called()
            self.http.assert_not_called()

    def test_manual_google_only_after_local_failure(self):
        w = self.window
        row = dict(source_lang="ko", original="<문장> 내일 봐요", translation="",
                   error="시간 초과", latency=6, engine="ollama")
        with patch("app.ui_main.QDesktopServices.openUrl") as browser, \
                patch("app.ui_main.QApplication.clipboard") as clipboard:
            for change in (dict(original_only=True), dict(translation="OK"), dict(error=""), {}):
                w._on_result(dict(row, **change))
                w.history_list.setCurrentRow(0)
                self.assertEqual(w.btn_manual_google.isEnabled(), not change)
            observed = []
            def inspect():
                from PyQt6.QtWidgets import QPlainTextEdit, QLabel
                dialog = self.app.activeModalWidget()
                observed.append((dialog.findChild(QPlainTextEdit).toPlainText(),
                                 dialog.findChild(QLabel).text()))
                dialog.reject()
            QTimer.singleShot(20, inspect)
            w.btn_manual_google.click()
            self.assertEqual(observed[0][0], row["original"])
            self.assertIn("https://translate.google.com/", observed[0][1])
            self.assertIn("Google로 전송", observed[0][1])
            w.history_list.clear()
            self.assertFalse(w.btn_manual_google.isEnabled())
            browser.assert_not_called()
            clipboard.assert_not_called()
            self.http.assert_not_called()

    def test_whisper_default_and_explicit_selection(self):
        from app.config import load_config
        w = self.window
        self.assertEqual((w.cb_whisper.currentData(), w.cb_set_whisper_model.currentData(),
                          w.cb_lang.currentData()), ("base", "base", "auto"))
        self.assertEqual((w.cb_engine.count(), w.cb_set_engine.count()), (1, 1))
        self.assertTrue(w.ed_ollama_url.isReadOnly())
        self.assertFalse(w.cb_ollama_model.isEnabled())
        w.cb_set_whisper_model.setCurrentIndex(w.cb_set_whisper_model.findData("small"))
        w._save_settings_from_widgets(show_feedback=False)
        self.assertEqual(load_config().whisper_model, "small")
        self.assertEqual(w.cb_whisper.currentData(), "small")
        w.cb_whisper.setCurrentIndex(w.cb_whisper.findData("base"))
        self.assertEqual(w._collect_settings_from_widgets().whisper_model, "base")
        self.fake.assert_not_called()
        self.http.assert_not_called()

    def test_settings_save_is_local_and_mac_hides_cuda(self):
        import sys
        w = self.window
        if sys.platform == "darwin":
            self.assertEqual(w.cb_set_whisper_device.findData("cuda"), -1)
        w.cb_set_engine.setCurrentIndex(w.cb_set_engine.findData("ollama"))
        w.sp_beam.setValue(2)
        w.sp_silence.setValue(600)
        with patch.object(w, "_check_ollama_clicked") as check:
            w._save_settings_from_widgets(show_feedback=False)
            check.assert_not_called()
        self.assertEqual((w.cfg.stt_beam_size, w.cfg.vad_silence_ms), (2, 600))

    def test_cancel_decline_and_restart(self):
        w = self.window
        self.assertEqual(w.tabs.count(), 4)
        self.select(QMessageBox.ButtonRole.RejectRole)
        self.fake.assert_not_called()
        self.select(QMessageBox.ButtonRole.NoRole)
        self.feed("오늘 날씨가 좋네요", 1)
        self.assertIn("원문만", w.overlay.ko_label.text())
        self.assertFalse(w.overlay.btn_save.isEnabled())
        w.stop_pipeline()
        self.select(QMessageBox.ButtonRole.NoRole)
        self.feed("Take a walk", 2)
        self.http.assert_not_called()

    def test_both_directions_and_study_storage(self):
        w = self.window
        w.cb_source.setCurrentIndex(w.cb_source.findData("mic"))
        w.auto_save_check.setChecked(True)
        with patch("app.translator.TranslationService._ollama_chat",
                   side_effect=["See you tomorrow", "산책해요"]) as translate:
            self.select(QMessageBox.ButtonRole.AcceptRole)
            self.assertEqual(w.pipeline.config.audio_source, "mic")
            self.feed("내일 봐요", 1)
            self.assertEqual(w.overlay.ko_label.text(), "See you tomorrow")
            self.feed("Take a walk", 2)
            self.assertEqual(w.overlay.ko_label.text(), "산책해요")
            self.assertIn("내일 봐요", w.overlay.prev_label.text())
            self.assertIn("natural English", translate.call_args_list[0].args[0])
            self.assertIn("natural Korean", translate.call_args_list[1].args[0])
            self.assertIn(("See you tomorrow", "내일 봐요"),
                          [(row["english"], row["korean"]) for row in w.store.list_sentences()])
            w.stop_pipeline()
        self.http.assert_not_called()
