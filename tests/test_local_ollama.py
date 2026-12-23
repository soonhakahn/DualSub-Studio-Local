"""No sockets or models. Exercise the shared desktop policy."""
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

from app.config import AppConfig, load_config
from app import translator as tr

BASE = "http://127.0.0.1:11434"
MODEL = "qwen3.5:4b"


class LocalOnlyTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        env = patch.dict(os.environ, DUALSUB_HOME=folder.name, HTTP_PROXY="http://invalid.example",
                         HTTPS_PROXY="http://invalid.example", ALL_PROXY="http://invalid.example", NO_PROXY="")
        env.start()
        self.addCleanup(env.stop)
        self.cfg = AppConfig(translation_engine="ollama", ollama_model=MODEL, ollama_base_url=BASE)
        self.request_impl = tr.requests.Session.request
        transport = patch("requests.Session.request")
        self.request = transport.start()
        self.addCleanup(transport.stop)

    def test_empty_and_stale_config(self):
        from app.config import config_path
        for stale in (False, True):
            if stale:
                config_path().write_text('{"translation_engine":"openai","analysis_backend":"gemini",'
                                         '"ollama_base_url":"https://invalid.example","ollama_model":"other"}')
            cfg = load_config()
            self.assertEqual((cfg.translation_engine, cfg.ollama_model, cfg.ollama_base_url,
                              cfg.analysis_backend), ("ollama", MODEL, BASE, "free_local"))

    def test_provider_consent_and_destination(self):
        for engine, model, base, consent in (
                ("ollama", MODEL, BASE, ""),
                ("free_google", MODEL, BASE, "free_google"),
                ("ollama", "another:cloud", BASE, "ollama"),
                ("ollama", MODEL, BASE + "@invalid.example", "ollama"),
                ("ollama", MODEL, "http://127.0.0.1:11435", "ollama")):
            cfg = AppConfig(translation_engine=engine, ollama_model=model, ollama_base_url=base)
            service = tr.TranslationService(cfg, translation_consent=consent)
            self.assertFalse(service.translate_with_info("Hello", source_lang="en")["text"])
        self.assertFalse(tr.check_ollama("https://invalid.example")["ok"])
        self.request.assert_not_called()

    def test_disabled_provider_settings_are_not_restored(self):
        import json
        from app.config import config_path, save_config
        config_path().write_text(json.dumps({"translation_engine": "gemini",
            "openai_api_key": "dummy", "gemini_api_key": "dummy", "analysis_backend": "openai"}))
        cfg = load_config()
        save_config(cfg)
        self.assertNotIn("dummy", config_path().read_text())
        self.assertEqual(cfg.translation_engine, "ollama")
        self.assertEqual(cfg.analysis_backend, "free_local")
        self.request.assert_not_called()

    def test_no_redirect_or_remote_alias(self):
        service = tr.TranslationService(self.cfg, translation_consent="ollama")
        for status, record in [(302, {}), (200, {"name": MODEL, "remote_host":"example.invalid"}),
                               (200, {"name": MODEL, "digest": "wrong"})]:
            self.request.reset_mock()
            response = Mock(status_code=status)
            response.json.return_value = {"models":[record]}
            self.request.return_value = response
            self.assertFalse(service.translate_with_info("Test", source_lang="en")["text"])
            self.request.assert_called_once()
            self.assertFalse(self.request.call_args.kwargs["allow_redirects"])

    def test_loopback_model_no_proxy(self):
        service = tr.TranslationService(self.cfg, translation_consent="ollama")
        self.assertFalse(service.session.trust_env)
        tags, chat = Mock(status_code=200), Mock(status_code=200)
        tags.json.return_value = {"models":[{"name":MODEL,"digest":tr.LOCAL_DIGEST}]}
        chat.json.return_value = {"message":{"content":"안녕하세요"}}
        self.request.side_effect = [tags, chat]
        self.assertEqual(service.translate_with_info("Hello", source_lang="en")["text"], "안녕하세요")
        check, send = self.request.call_args_list
        self.assertEqual(check.args[:2], ("GET", BASE + "/api/tags"))
        self.assertEqual(send.args[:2], ("POST", BASE + "/api/chat"))
        self.assertEqual(send.kwargs["json"]["model"], MODEL)
        self.assertFalse(send.kwargs["json"]["think"])
        self.assertFalse(send.kwargs["allow_redirects"])

    def test_external_engines_blocked_even_with_consent(self):
        for engine in ("free_google", "openai", "gemini", "claude", "unknown"):
            svc = tr.TranslationService(self.cfg, translation_consent=engine, analysis_consent=engine)
            self.assertFalse(svc.translate("Hello", engine=engine))
            self.assertEqual(svc.analyze("Hello", backend=engine)["backend"], "free_local")
        self.request.assert_not_called()

    def test_chat_redirect_never_followed_or_retried(self):
        tags = Mock(status_code=200)
        tags.json.return_value = {"models":[{"name":MODEL,"digest":tr.GGUF_DIGEST}]}
        self.request.side_effect = [tags, Mock(status_code=307, headers={"Location":"https://invalid.example"})]
        svc = tr.TranslationService(self.cfg, translation_consent="ollama")
        self.assertFalse(svc.translate("Hello"))
        self.assertEqual(self.request.call_count, 2)
        self.assertFalse(self.request.call_args.kwargs["allow_redirects"])

    def test_real_request_preparation_ignores_environment_proxies(self):
        self.request.side_effect = AssertionError("do not use patched wrapper")
        with patch("requests.sessions.Session.send") as send:
            # Invoke the installed requests implementation without a socket.
            session = tr.requests.Session()
            session.request = self.request_impl.__get__(session)
            send.return_value = Mock(status_code=503)
            with self.assertRaises(tr.TranslationError):
                tr._local_request(session, 1)
            self.assertEqual(send.call_args.args[0].url, BASE + "/api/tags")
            self.assertFalse(send.call_args.kwargs["proxies"])
            self.assertFalse(send.call_args.kwargs["allow_redirects"])

    def test_whisper_preflight_requires_all_assets(self):
        from app.config import models_dir
        from app.stt_engine import whisper_ready
        root = models_dir() / "models--Systran--faster-whisper-base"
        (root/"refs").mkdir(parents=True)
        (root/"refs"/"main").write_text("a"*40)
        files = root/"snapshots"/("a"*40)
        files.mkdir(parents=True)
        for asset in ("config.json", "tokenizer.json", "vocabulary.txt", "model.bin"):
            self.assertFalse(whisper_ready("base"))
            (files/asset).write_text("mock")
        self.assertTrue(whisper_ready("base"))
        self.assertFalse(whisper_ready("../base"))

    def test_no_external_clients_in_runtime_sources(self):
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        for folder, suffix in (("app", "*.py"), ("ios/DualSub", "*.swift")):
            for file in (root / folder).glob(suffix):
                code = file.read_text()
                for marker in ("api.openai.com", "generativelanguage.googleapis.com",
                               "translate.googleapis.com", "api.anthropic.com", "URLSession",
                               "setOpenExternalLinks(True)", "local_files_only=False"):
                    self.assertNotIn(marker, code, str(file))
        iphone = (root / "ios/DualSub").joinpath("Speech.swift").read_text()
        self.assertIn("requiresOnDeviceRecognition = true", iphone)
        ui = (root / "ios/DualSub/DualSubApp.swift").read_text()
        self.assertIn("if case .installed = status", ui)
        self.assertIn("guard Self.canTranslate(status)", ui)
