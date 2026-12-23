"""Deterministic tests. No real audio, model download, credentials or HTTP."""
import io
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import requests

from app import audio_capture as audio
from app.config import AppConfig, load_config, save_config
from app.pipeline import SubtitlePipeline
from app.stt_engine import WhisperSTT
from app.textutil import speech_language
from app.translator import TranslationService


class DirectionTests(unittest.TestCase):
    def test_settings_and_manual_override(self):
        self.assertEqual(AppConfig().whisper_language, "auto")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            save_config(AppConfig(whisper_language="ko", audio_source="mic"), path)
            cfg = load_config(path)
            self.assertEqual((cfg.whisper_language, cfg.audio_source), ("ko", "mic"))
            self.assertNotIn("consent", path.read_text(encoding="utf-8"))
        self.assertEqual(speech_language("OK", "ko", "en"), "ko")
        self.assertEqual(speech_language("AI 모델", "auto", "ko"), "ko")
        self.assertEqual(speech_language("안녕하세요", "auto", "en"), "ko")
        self.assertEqual(speech_language("Hello", "auto", "ko"), "en")
        self.assertEqual(speech_language("Hola", "auto", "es"), "")
        self.assertEqual(speech_language("123", "auto"), "")

    def test_korean_survives_whisper_and_metadata_is_kept(self):
        for mode in ("ko", "auto"):
            stt = WhisperSTT(language=mode)
            stt._model = Mock()
            stt._model.transcribe.return_value = ([SimpleNamespace(text="안녕하세요")],
                                                  SimpleNamespace(language="ko"))
            self.assertEqual(stt.transcribe(np.ones(8000), 16000), "안녕하세요")
            self.assertEqual(stt.detected_language, "ko")
            args = stt._model.transcribe.call_args.kwargs
            self.assertEqual(args["language"], None if mode == "auto" else "ko")
            self.assertEqual(args["task"], "transcribe")

    def test_either_direction_and_english_study_column(self):
        service, store = Mock(), Mock()
        service.translate_with_info.side_effect = [{"text": "See you"}, {"text": "지금 갑시다"}]
        results, previews = [], []
        pipe = SubtitlePipeline(AppConfig(auto_save_subtitles=True), service, store,
                                on_result=results.append)
        pipe.on_preview = previews.append
        pipe._stt = Mock(detected_language="")
        pipe._stt.transcribe.side_effect = ["다음에 봐요", "Let's go now"]
        for _ in range(2):
            pipe._audio_q.put((None, 16000, time.monotonic()))
        pipe._audio_q.put(None)
        pipe._stt_loop()
        self.assertEqual([p["original"] for p in previews], ["다음에 봐요", "Let's go now"])
        self.assertEqual([(r["source_lang"], r["target_lang"]) for r in results],
                         [("ko", "en"), ("en", "ko")])
        self.assertEqual(results[0]["translation"], "See you")
        store.add_sentence.assert_any_call("See you", "다음에 봐요", source="auto")
        store.add_sentence.assert_any_call("Let's go now", "지금 갑시다", source="auto")

    def test_stale_and_stopped_results(self):
        service, store, result = Mock(), Mock(), Mock()
        pipe = SubtitlePipeline(AppConfig(auto_save_subtitles=True), service, store, on_result=result)
        pipe._stt = Mock()
        pipe._audio_q.put((None, 16000, time.monotonic() - 8))
        pipe._audio_q.put(None)
        pipe._stt_loop()
        pipe._stt.transcribe.assert_not_called()
        service.translate_with_info.side_effect = lambda *a, **k: pipe.stop() or {"text": "late"}
        pipe._emit_subtitle("hello")
        store.add_sentence.assert_not_called()
        result.assert_not_called()


class IntegrationTests(unittest.TestCase):
    def test_offline_mode_never_requests_model_download(self):
        module = SimpleNamespace(WhisperModel=Mock(side_effect=OSError("cache miss")))
        from app.stt_engine import STTError
        with tempfile.TemporaryDirectory() as folder, patch.dict("os.environ", {"HF_HUB_OFFLINE": "1"}), \
                patch.dict("sys.modules", {"faster_whisper": module}):
            engine = WhisperSTT(device="cpu", download_root=Path(folder))
            with self.assertRaisesRegex(STTError, "오프라인"):
                engine.ensure_loaded()
            module.WhisperModel.assert_called_once()
            self.assertTrue(module.WhisperModel.call_args.kwargs["local_files_only"])

    def test_mac_rejects_cuda_and_applies_fast_search(self):
        model = Mock()
        model.transcribe.return_value = ([SimpleNamespace(text="여기요")], SimpleNamespace(language="ko"))
        module = SimpleNamespace(WhisperModel=Mock(return_value=model))
        with tempfile.TemporaryDirectory() as folder, patch("app.stt_engine.IS_MAC", True), \
                patch.dict("sys.modules", {"faster_whisper": module}):
            engine = WhisperSTT(device="cuda", beam_size=1, language="auto", download_root=Path(folder))
            self.assertEqual(engine.transcribe(np.ones(16000), 16000), "여기요")
            self.assertEqual(module.WhisperModel.call_args.kwargs["device"], "cpu")
            self.assertEqual(model.transcribe.call_args.kwargs["beam_size"], 1)
            self.assertEqual(WhisperSTT._detect_device(), "cpu")

    def test_config_bounds_and_mac_isolation(self):
        from app.config import app_home
        with patch.dict("os.environ", {"DUALSUB_HOME": ""}), patch("sys.platform", "darwin"):
            self.assertEqual(app_home().name, ".dualsub-cross-platform")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.json"
            save_config(AppConfig(stt_beam_size=99, vad_silence_ms=0), path)
            loaded = load_config(path)
            self.assertEqual((loaded.stt_beam_size, loaded.vad_silence_ms), (5, 150))

    def test_revisions_and_repeated_speech(self):
        svc = Mock()
        svc.translate_with_info.return_value = {"text": "translated"}
        results = []
        pipe = SubtitlePipeline(AppConfig(), svc, on_result=results.append)
        pipe._stt = Mock(detected_language="ko")
        a, b = "예약은 내일 오후 3시입니다", "예약은 내일 오후 4시입니다"
        pipe._stt.transcribe.side_effect = [a, a, b, b]
        now = time.monotonic()
        items = [(None, 16000, now - age) for age in (5, 4.9, 4, 0)]
        with patch.object(pipe._audio_q, "get", side_effect=items + [None]):
            pipe._stt_loop()
        self.assertEqual([r["original"] for r in results], [a, b, b])

    def test_mac_errors_do_not_suggest_another_input(self):
        self.assertIn("마이크", audio.mac_capture_error("mic", 10))
        self.assertIn("시스템 오디오", audio.mac_capture_error("system", 11))
        self.assertIn("연결", audio.mac_capture_error("system", 2))
        self.assertIn("형식", audio.mac_capture_error("mic", 3))


class PrivacyTests(unittest.TestCase):
    def test_no_consent_blocks_every_provider_and_analysis(self):
        for engine in ("free_google", "ollama", "openai", "gemini"):
            cfg = AppConfig(translation_engine=engine, analysis_backend="openai")
            http = Mock()
            svc = TranslationService(cfg, http)
            with patch("app.translator.list_ollama_models") as models:
                self.assertFalse(svc.translate_with_info("private")["text"])
                self.assertEqual(svc.analyze("Give up")["backend"], "free_local")
                models.assert_not_called()
                http.request.assert_not_called()

    def test_consent_is_scoped_and_revocable(self):
        http = Mock()
        svc = TranslationService(AppConfig(), http, translation_consent="ollama")
        self.assertEqual(svc.translate("test", engine="openai"), "")
        self.assertEqual(svc.analyze("test", backend="openai")["backend"], "free_local")
        svc.revoke()
        self.assertEqual(svc.translate("test"), "")
        http.request.assert_not_called()

    def test_timeout_redirect_and_rate_limit_preserve_original(self):
        for response in (requests.Timeout("secret"), Mock(status_code=307), Mock(status_code=429)):
            http, store = Mock(), Mock()
            http.request.side_effect = [response]
            svc = TranslationService(session=http, translation_consent="ollama")
            pipe = SubtitlePipeline(AppConfig(auto_save_subtitles=True), svc, store)
            result = pipe._emit_subtitle("내일 봐요", source_lang="ko")
            self.assertEqual(result["original"], "내일 봐요")
            self.assertEqual(result["translation"], "")
            self.assertTrue(result["error"])
            self.assertNotIn("secret", result["error"])
            self.assertEqual(http.request.call_count, 1)
            self.assertFalse(http.request.call_args.kwargs["allow_redirects"])
            self.assertEqual(http.request.call_args.kwargs["timeout"], 6)
            store.add_sentence.assert_not_called()

    def test_llm_prompts_reverse_and_never_retry_elsewhere(self):
        svc = TranslationService(AppConfig(), translation_consent="ollama")
        with patch.object(svc, "_ollama_chat", side_effect=RuntimeError) as generate:
            self.assertEqual(svc.translate_with_info("안녕", source_lang="ko")["text"], "")
            self.assertIn("Korean line into natural English", generate.call_args.args[0])
            generate.assert_called_once()


class AudioTests(unittest.TestCase):
    def test_platform_selection(self):
        with patch.object(audio.sys, "platform", "darwin"):
            self.assertIs(audio.recorder_for("mic"), audio.MacMicrophoneRecorder)
            self.assertIs(audio.recorder_for("system"), audio.MacRecorder)
        with patch.object(audio.sys, "platform", "win32"):
            self.assertIs(audio.recorder_for("mic"), audio.MicrophoneRecorder)
            self.assertIs(audio.recorder_for("system"), audio.LoopbackRecorder)

    def test_windows_input_excludes_loopback(self):
        p = Mock()
        p.get_host_api_info_by_type.return_value = {"index": 2, "defaultInputDevice": 1}
        p.get_device_count.return_value = 2
        devices = [dict(hostApi=2, index=0, name="speaker", maxInputChannels=2, isLoopbackDevice=True),
                   dict(hostApi=2, index=1, name="mic", maxInputChannels=1)]
        p.get_device_info_by_index.side_effect = devices.__getitem__
        with patch.object(audio, "_import_pyaudio"):
            self.assertEqual(audio.resolve_microphone(p)["name"], "mic")
            with self.assertRaises(audio.AudioCaptureError):
                audio.resolve_microphone(p, "speaker")

    def test_mac_start_limit(self):
        errors = []
        with patch.object(audio, "MAC_HELPER"), patch.object(audio.subprocess, "Popen") as launch, \
                patch.object(audio.select, "select", return_value=([], [], [])):
            proc = launch.return_value.__enter__.return_value
            proc.poll.return_value = None
            audio.MacRecorder(on_error=errors.append)._run()
            proc.stdout.readline.assert_not_called()
            proc.terminate.assert_called_once()
        self.assertIn("30초", errors[0])

    def test_mac_pcm_pipe_and_eof(self):
        proc = MagicMock()
        proc.wait.return_value = 0
        proc.stdout = io.BytesIO(b"16000\n" + np.ones(80000, dtype="<f4").tobytes())
        chunks, errors = [], []
        rec = audio.MacRecorder(on_chunk=lambda data, rate: chunks.append(rate), on_error=errors.append)
        with patch.object(audio, "MAC_HELPER"), patch.object(audio.subprocess, "Popen") as launch, \
                patch.object(audio.select, "select", return_value=([proc.stdout], [], [])):
            launch.return_value.__enter__.return_value = proc
            rec._run()
            self.assertEqual(launch.call_args.args[0][-1], "system")
        self.assertIn(16000, chunks)
        self.assertIn("종료", errors[0])
