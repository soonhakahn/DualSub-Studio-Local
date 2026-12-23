"""DualSub Studio 핵심 단위 테스트 (리눅스·Windows 모두에서 실행 가능, Qt·오디오 장치 불필요).

실행:
    python -m unittest discover -s tests -v
또는 pytest 가 설치되어 있으면:
    pytest -q
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import analyzer_rules
from app import config as cfgmod
from app import ocr_engine as ocrmod
from app import translator as tr
from app.config import (
    ANALYSIS_FREE_LOCAL,
    ENGINE_OLLAMA,
    MODE_OCR,
    MODE_STT,
    AppConfig,
    format_roi_label,
    has_ocr_roi,
    load_config,
    ocr_roi,
    save_config,
    set_ocr_roi,
)
from app.formatting import analysis_to_html, analysis_to_plain_text, quiz_back_html
from app.ocr_engine import (
    OCRCaptureError,
    OCRError,
    OCRResult,
    OCRRouter,
    OCRUnavailableError,
    RapidOCREngine,
    ScreenCapture,
    WindowsOCREngine,
    available_ocr_backends,
    backend_chain,
    clean_ocr_text,
    create_ocr_engine,
    describe_ocr_backends,
    preprocess_frame,
)
from app.pipeline import OcrSubtitlePipeline, SubtitlePipeline
from app.storage import STATUS_DONE, STATUS_LEARNING, StudyStore, normalize_english
from app.stt_engine import STTError, WhisperSTT, is_cuda_runtime_error, resample_audio
from app.textutil import (
    DedupeFilter,
    clean_subtitle,
    is_hallucination,
    is_near_duplicate,
    normalize_text,
)
from app.vad import VADChunker, VADConfig, frame_rms


# ---------------------------------------------------------------------------
# 1. 설정 (무료 기본값)
# ---------------------------------------------------------------------------
class ConfigTests(unittest.TestCase):
    def test_defaults_are_free_mode(self):
        cfg = AppConfig()
        self.assertEqual(cfg.translation_engine, ENGINE_OLLAMA)
        self.assertEqual(cfg.analysis_backend, ANALYSIS_FREE_LOCAL)
        self.assertEqual(cfg.whisper_model, "base")
        self.assertEqual(cfg.whisper_device, "auto")

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            cfg = AppConfig(
                translation_engine="ollama",
                analysis_backend="ollama",
                overlay_font_size=28,
                overlay_opacity=0.55,
                overlay_geometry="10,20,900,240",
                ollama_base_url="http://localhost:11434/",
            )
            save_config(cfg, p)
            loaded = load_config(p)
            self.assertEqual(loaded.translation_engine, "ollama")
            self.assertEqual(loaded.analysis_backend, "ollama")
            self.assertEqual(loaded.overlay_font_size, 28)
            self.assertAlmostEqual(loaded.overlay_opacity, 0.55)
            self.assertEqual(loaded.overlay_geometry, "10,20,900,240")
            self.assertEqual(loaded.ollama_base_url, "http://127.0.0.1:11434")

    def test_missing_file_returns_free_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            loaded = load_config(Path(d) / "none.json")
            self.assertEqual(loaded.translation_engine, "ollama")
            self.assertEqual(loaded.analysis_backend, "free_local")

    def test_invalid_values_fall_back_to_free_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(json.dumps({
                "translation_engine": "paid_magic",
                "analysis_backend": "unknown",
                "overlay_font_size": 9999,
                "overlay_opacity": -3,
                "whisper_model": "gigantic",
            }), encoding="utf-8")
            cfg = load_config(p)
            self.assertEqual(cfg.translation_engine, "ollama")
            self.assertEqual(cfg.analysis_backend, "free_local")
            self.assertEqual(cfg.overlay_font_size, 64)
            self.assertEqual(cfg.overlay_opacity, 0.1)
            self.assertEqual(cfg.whisper_model, "base")

    def test_broken_json_is_backed_up(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text("{not valid json", encoding="utf-8")
            cfg = load_config(p)
            self.assertEqual(cfg.translation_engine, "ollama")
            self.assertTrue((Path(d) / "config.json.broken").exists())

    def test_home_env_override(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.dict(os.environ, {"DUALSUB_HOME": d}):
                self.assertEqual(cfgmod.app_home(), Path(d))
                self.assertEqual(cfgmod.db_path(), Path(d) / "study.db")


# ---------------------------------------------------------------------------
# 2. SQLite 저장소
# ---------------------------------------------------------------------------
class StorageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "study.db"
        self.store = StudyStore(self.db)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_add_sentence_dedupe_and_fill_korean(self):
        sid, created = self.store.add_sentence("The weather is nice today.", "", source="live")
        self.assertTrue(created)
        sid2, created2 = self.store.add_sentence("the weather is nice today", "오늘 날씨가 좋네요.", source="live")
        self.assertFalse(created2)
        self.assertEqual(sid, sid2)
        row = self.store.get_sentence(sid)
        self.assertEqual(row["korean"], "오늘 날씨가 좋네요.")
        self.assertEqual(row["status"], STATUS_LEARNING)
        self.assertEqual(row["review_count"], 0)
        self.assertIsNone(row["analysis"])
        self.assertEqual(row["vocab"], [])

    def test_empty_sentence_raises(self):
        with self.assertRaises(ValueError):
            self.store.add_sentence("   ", "빈 문장")
        self.assertEqual(self.store.stats()["sentences_total"], 0)

    def test_list_search_filter_and_like_escape(self):
        self.store.add_sentence("I need 100% effort.", "100% 노력이 필요해.")
        self.store.add_sentence("Look forward to the weekend.", "주말이 기대돼.")
        sid3, _ = self.store.add_sentence("Figure it out yourself.", "스스로 알아내.")
        self.store.set_sentence_status(sid3, STATUS_DONE)

        self.assertEqual(len(self.store.list_sentences()), 3)
        self.assertEqual(len(self.store.list_sentences(query="weekend")), 1)
        self.assertEqual(len(self.store.list_sentences(query="주말")), 1)
        self.assertEqual(len(self.store.list_sentences(query="100%")), 1)
        self.assertEqual(len(self.store.list_sentences(query="%")), 1)  # 와일드카드로 전부 잡히지 않음
        self.assertEqual(len(self.store.list_sentences(status=STATUS_DONE)), 1)
        self.assertEqual(len(self.store.list_sentences(status=STATUS_LEARNING)), 2)

    def test_toggle_status_update_note_delete(self):
        sid, _ = self.store.add_sentence("Run out of time.", "시간이 떨어지다.")
        self.assertEqual(self.store.toggle_sentence_status(sid), STATUS_DONE)
        self.assertEqual(self.store.toggle_sentence_status(sid), STATUS_LEARNING)
        self.assertTrue(self.store.update_sentence(sid, note="회의 표현"))
        self.assertEqual(self.store.get_sentence(sid)["note"], "회의 표현")
        with self.assertRaises(ValueError):
            self.store.update_sentence(sid, status="weird")
        self.assertTrue(self.store.delete_sentence(sid))
        self.assertIsNone(self.store.get_sentence(sid))
        self.assertIsNone(self.store.toggle_sentence_status(sid))

    def test_analysis_save_and_vocab_items(self):
        sid, _ = self.store.add_sentence("I'm looking forward to it.", "기대하고 있어요.")
        analysis = {
            "summary_ko": "기대하고 있어요.",
            "vocab": [
                {"term": "look forward to", "meaning_ko": "~을 기대하다", "part_of_speech": "구동사",
                 "nuance_ko": "to 뒤에 명사·동명사", "example_en": "I look forward to it.",
                 "example_ko": "기대돼요.", "link": "https://example.com/1"},
                {"term": "figure out", "meaning_ko": "알아내다", "part_of_speech": "구동사",
                 "nuance_ko": "", "example_en": "", "example_ko": "", "link": ""},
            ],
            "grammar_note_ko": "",
            "difficulty": "B1",
            "backend": "free_local",
        }
        self.assertTrue(self.store.save_analysis(sid, analysis))
        row = self.store.get_sentence(sid)
        self.assertEqual(row["analysis"]["vocab"][0]["term"], "look forward to")
        self.assertEqual(row["analysis_backend"], "free_local")
        self.assertEqual(row["difficulty"], "B1")

        ids = self.store.save_vocab_items(sid, row["english"], analysis["vocab"])
        self.assertEqual(len(ids), 2)
        vocab = self.store.list_vocab(sentence_id=sid)
        self.assertEqual(len(vocab), 2)
        self.assertEqual(vocab[0]["source_sentence_en"], "I'm looking forward to it.")
        self.assertEqual(vocab[0]["sentence_id"], sid)

        # 다른 문장에서 같은 표현이 또 나오면 새로 만들지 않고 빈 칸만 채운다
        sid2, _ = self.store.add_sentence("We need to figure it out now.", "지금 알아내야 해.")
        ids2 = self.store.save_vocab_items(sid2, "We need to figure it out now.",
                                            [{"term": "figure out", "meaning_ko": "해결책을 찾다", "example_ko": "예"}])
        self.assertEqual(ids2, [ids[1]])
        self.assertEqual(len(self.store.list_vocab()), 2)
        fig = self.store.get_vocab(ids2[0])
        self.assertEqual(fig["meaning_ko"], "알아내다")  # 기존 뜻 유지
        self.assertEqual(fig["example_ko"], "예")        # 빈 칸은 채움

    def test_review_known_and_again(self):
        sid, _ = self.store.add_sentence("Show up on time.", "제시간에 나타나.")
        vid, created = self.store.add_vocab("show up", "나타나다", example_en="Show up on time.")
        self.assertTrue(created)
        # 다시 보기 → 학습중 유지, 복습 횟수 증가
        updated = self.store.record_review("vocab", vid, known=False)
        self.assertEqual(updated["status"], STATUS_LEARNING)
        self.assertEqual(updated["review_count"], 1)
        self.assertTrue(updated["last_reviewed_at"])
        # 알고 있음 → 완료
        updated = self.store.record_review("vocab", vid, known=True)
        self.assertEqual(updated["status"], STATUS_DONE)
        self.assertEqual(updated["review_count"], 2)
        updated_s = self.store.record_review("sentence", sid, known=True)
        self.assertEqual(updated_s["status"], STATUS_DONE)
        self.assertEqual(updated_s["review_count"], 1)
        self.assertIsNone(self.store.record_review("vocab", 99999, known=True))
        with self.assertRaises(ValueError):
            self.store.record_review("other", 1, known=True)

    def test_delete_sentence_keeps_vocab_with_null_sentence_id(self):
        sid, _ = self.store.add_sentence("Give up now.", "지금 포기해.")
        vid, _ = self.store.add_vocab("give up", "포기하다", sentence_id=sid,
                                      source_sentence_en="Give up now.")
        self.store.delete_sentence(sid)
        v = self.store.get_vocab(vid)
        self.assertIsNotNone(v)
        self.assertIsNone(v["sentence_id"])
        self.assertEqual(v["source_sentence_en"], "Give up now.")

    def test_vocab_update_toggle_delete_search(self):
        vid, _ = self.store.add_vocab("make sense", "말이 되다", nuance_ko="이해 가능", part_of_speech="구동사")
        self.assertTrue(self.store.update_vocab(vid, meaning_ko="이해가 되다"))
        self.assertEqual(self.store.get_vocab(vid)["meaning_ko"], "이해가 되다")
        self.assertEqual(len(self.store.list_vocab(query="이해")), 1)
        self.assertEqual(len(self.store.list_vocab(query="sense")), 1)
        self.store.update_vocab(vid, status=STATUS_DONE)
        self.assertEqual(len(self.store.list_vocab(status=STATUS_DONE)), 1)
        with self.assertRaises(ValueError):
            self.store.add_vocab("  ", "빈 단어")
        self.assertTrue(self.store.delete_vocab(vid))
        self.assertIsNone(self.store.get_vocab(vid))

    def test_stats(self):
        self.store.add_sentence("One sentence.", "하나.")
        sid2, _ = self.store.add_sentence("Two sentence.", "둘.")
        self.store.set_sentence_status(sid2, STATUS_DONE)
        self.store.add_vocab("one", "하나")
        stats = self.store.stats()
        self.assertEqual(stats["sentences_total"], 2)
        self.assertEqual(stats["sentences_learning"], 1)
        self.assertEqual(stats["sentences_done"], 1)
        self.assertEqual(stats["vocab_total"], 1)

    def test_settings_kv(self):
        self.store.set_setting("last_device", {"name": "Speakers"})
        self.assertEqual(self.store.get_setting("last_device")["name"], "Speakers")
        self.assertEqual(self.store.get_setting("missing", "기본"), "기본")

    def test_export_csv_and_json(self):
        sid, _ = self.store.add_sentence("그 표현 있을까요? No, it's a piece of cake.", "식은 죽 먹기야.")
        self.store.save_vocab_items(sid, "It's a piece of cake.", [
            {"term": "a piece of cake", "meaning_ko": "식은 죽 먹기", "part_of_speech": "관용구"},
        ])
        out_dir = Path(self.tmp.name) / "exports"
        paths = self.store.export_all(out_dir)
        for key in ("sentences_csv", "vocab_csv", "json"):
            self.assertTrue(paths[key].exists(), key)
        # CSV 는 엑셀 호환을 위해 UTF-8 BOM(utf-8-sig)
        raw = paths["sentences_csv"].read_bytes()
        self.assertTrue(raw.startswith(b"\xef\xbb\xbf"))
        with paths["sentences_csv"].open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows[0][:3], ["id", "english", "korean"])
        self.assertEqual(len(rows), 2)
        self.assertIn("a piece of cake", rows[1][rows[0].index("vocab_terms")])
        with paths["vocab_csv"].open("r", encoding="utf-8-sig", newline="") as f:
            vrows = list(csv.reader(f))
        self.assertEqual(vrows[1][vrows[0].index("term")], "a piece of cake")
        payload = json.loads(paths["json"].read_text(encoding="utf-8"))
        self.assertEqual(payload["app"], "DualSub Studio")
        self.assertEqual(len(payload["sentences"]), 1)
        self.assertEqual(payload["sentences"][0]["analysis"], None)
        self.assertEqual(len(payload["vocab"]), 1)

    def test_quiz_cards(self):
        sid, _ = self.store.add_sentence("Break a leg tonight!", "오늘 밤 행운을 빌어!")
        v1, _ = self.store.add_vocab("break a leg", "행운을 빌어", sentence_id=sid)
        v2, _ = self.store.add_vocab("piece of cake", "식은 죽 먹기")
        self.store.record_review("vocab", v2, known=True)  # 완료
        cards = self.store.quiz_cards(kind="all", shuffle=False)
        self.assertEqual(len(cards), 3)
        kinds = {c["kind"] for c in cards}
        self.assertEqual(kinds, {"sentence", "vocab"})
        # 문장 카드 앞면=영어, 뒷면=한국어
        sc = [c for c in cards if c["kind"] == "sentence"][0]
        self.assertEqual(sc["front"], "Break a leg tonight!")
        self.assertEqual(sc["back"], "오늘 밤 행운을 빌어!")
        vc = [c for c in cards if c["kind"] == "vocab" and c["id"] == v1][0]
        self.assertEqual(vc["front"], "break a leg")
        self.assertEqual(vc["back"], "행운을 빌어")
        # 학습중 카드가 앞쪽 (shuffle=False 에서도 학습중이 먼저)
        self.assertEqual(cards[0]["status"], STATUS_LEARNING)
        only_vocab = self.store.quiz_cards(kind="vocab", shuffle=False)
        self.assertEqual(len(only_vocab), 2)
        learning_only = self.store.quiz_cards(kind="all", include_done=False, shuffle=False)
        self.assertEqual(len(learning_only), 2)

    def test_persistence_across_reopen(self):
        self.store.add_sentence("Keep it up!", "계속해!")
        self.store.close()
        store2 = StudyStore(self.db)
        try:
            self.assertEqual(len(store2.list_sentences()), 1)
        finally:
            store2.close()


# ---------------------------------------------------------------------------
# 3. 번역기 · 분석기
# ---------------------------------------------------------------------------
class TranslatorTests(unittest.TestCase):
    def _service(self, **kwargs):
        cfg = AppConfig(**kwargs)
        return tr.TranslationService(cfg, timeout=2.0, translation_consent=cfg.translation_engine,
                                     analysis_consent=cfg.analysis_backend)

    # --- JSON 파싱 ---
    def test_parse_analysis_json_plain_and_fenced(self):
        payload = {
            "summary_ko": "그럴 만하다.",
            "vocab": [
                {"term": "make sense", "meaning_ko": "말이 되다", "part_of_speech": "구동사",
                 "nuance_ko": "이해 가능", "example_en": "It makes sense.", "example_ko": "말이 돼."}
            ],
            "grammar_note_ko": "it 가주어",
            "difficulty": "B1",
        }
        parsed = tr.parse_analysis_json(json.dumps(payload, ensure_ascii=False))
        self.assertEqual(parsed["summary_ko"], "그럴 만하다.")
        self.assertEqual(parsed["vocab"][0]["term"], "make sense")
        self.assertEqual(parsed["difficulty"], "B1")

        fenced = "```json\n" + json.dumps(payload, ensure_ascii=False) + "\n```"
        self.assertEqual(tr.parse_analysis_json(fenced)["vocab"][0]["meaning_ko"], "말이 되다")

        prose = "물론이죠! 분석 결과입니다:\n" + json.dumps(payload, ensure_ascii=False) + "\n도움이 되길 바라요."
        self.assertEqual(tr.parse_analysis_json(prose)["vocab"][0]["term"], "make sense")

    def test_parse_analysis_json_aliases_and_links(self):
        raw = json.dumps({
            "summary": "요약",
            "words": [
                {"word": "look forward to", "meaning": "기대하다", "pos": "구동사",
                 "nuance": "to+명사", "example": "I look forward to it.", "example_kr": "기대돼요"},
                {"expression": "figure out", "meaning": "알아내다"},
                "not a dict",
                {"meaning": "term 없음"},
            ],
            "grammar": "현재완료",
            "level": "B2",
        }, ensure_ascii=False)
        parsed = tr.parse_analysis_json(raw)
        self.assertEqual(parsed["summary_ko"], "요약")
        self.assertEqual(parsed["grammar_note_ko"], "현재완료")
        self.assertEqual(parsed["difficulty"], "B2")
        self.assertEqual(len(parsed["vocab"]), 2)
        first = parsed["vocab"][0]
        self.assertEqual(first["term"], "look forward to")
        self.assertEqual(first["meaning_ko"], "기대하다")
        self.assertEqual(first["part_of_speech"], "구동사")
        self.assertEqual(first["nuance_ko"], "to+명사")
        self.assertEqual(first["example_ko"], "기대돼요")
        self.assertTrue(first["link"].startswith("https://"))
        self.assertIn("naver", first["link"])

    def test_parse_analysis_json_invalid_raises(self):
        with self.assertRaises(tr.AnalysisParseError):
            tr.parse_analysis_json("설명만 있고 JSON이 없어요")
        with self.assertRaises(tr.AnalysisParseError):
            tr.parse_analysis_json('{"summary_ko": "x"}')  # vocab 없음
        with self.assertRaises(tr.AnalysisParseError):
            tr.parse_analysis_json("")

    def test_build_prompts(self):
        self.assertIn("Hello there", tr.build_translation_prompt("Hello there"))
        p = tr.build_analysis_prompt("Hello there", "안녕")
        self.assertIn("Hello there", p)
        self.assertIn("안녕", p)
        self.assertIn("vocab", p)
        self.assertIn("summary_ko", p)

    # --- 무료 번역 ---
    def test_direction_cache(self):
        svc = self._service()
        with mock.patch.object(svc, "_ollama_chat", side_effect=["안녕", "Hello"]) as chat:
            self.assertEqual(svc.translate_with_info("Hi", source_lang="en")["text"], "안녕")
            self.assertTrue(svc.translate_with_info("Hi", source_lang="en")["cached"])
            self.assertEqual(svc.translate_with_info("Hi", source_lang="ko")["text"], "Hello")
            self.assertEqual(chat.call_count, 2)

    def test_ollama_analysis_retries_invalid_json_locally(self):
        svc = self._service(analysis_backend="ollama")
        with mock.patch.object(svc, "_ollama_chat", side_effect=[
                "bad json", json.dumps({"summary_ko":"기대돼","vocab":[
                    {"term":"look forward to","meaning_ko":"기대하다"}]})]) as chat:
            res = svc.analyze("I look forward to it")
            self.assertEqual(chat.call_count, 2)
            self.assertEqual(res["backend"], "ollama")
            self.assertTrue(chat.call_args.kwargs["json_mode"])

    def test_check_ollama_ok_and_error(self):
        with mock.patch.object(tr, "list_ollama_models", return_value=["a", "b"]):
            res = tr.check_ollama("http://localhost:11434")
        self.assertTrue(res["ok"])
        self.assertEqual(res["models"], ["a", "b"])
        with mock.patch.object(tr, "list_ollama_models", side_effect=RuntimeError("refused")):
            res = tr.check_ollama("http://localhost:11434")
        self.assertFalse(res["ok"])
        self.assertIn("refused", res["error"])

    # --- 분석 오케스트레이션 ---
    def test_default_analysis_is_free_local_without_keys(self):
        svc = self._service()
        self.assertEqual(svc.config.analysis_backend, "free_local")
        res = svc.analyze("I'm looking forward to it, but we need to figure out what went wrong.",
                          "기대되지만 무엇이 잘못됐는지 알아내야 해요.")
        self.assertEqual(res["backend"], "free_local")
        self.assertFalse(res["fallback"])
        self.assertEqual(res["summary_ko"], "기대되지만 무엇이 잘못됐는지 알아내야 해요.")
        terms = [v["term"] for v in res["vocab"]]
        self.assertIn("look forward to", terms)
        self.assertIn("figure out", terms)
        for item in res["vocab"]:
            self.assertTrue(item["meaning_ko"])
            self.assertTrue(item["link"].startswith("https://"))

    def test_ollama_analysis_failure_falls_back_to_free(self):
        svc = self._service(analysis_backend="ollama", ollama_model="test", ollama_base_url="http://localhost:1")
        with mock.patch.object(svc, "_ollama_chat", side_effect=tr.TranslationError("connection refused")):
            res = svc.analyze("Take it easy.", "진정해.")
        self.assertEqual(res["backend"], "free_local")
        self.assertTrue(res["fallback"])
        self.assertIn("ollama", res["note"])

    def test_module_level_convenience_functions(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.dict(os.environ, {"DUALSUB_HOME": d}):
                tr.reset_default_service()
                cfg = AppConfig()
                res = tr.analyze_sentence("Break a leg tonight!", "행운을 빌어!", config=cfg)
                self.assertEqual(res["backend"], "free_local")
                svc = self._service()
                with mock.patch.object(svc, "_ollama_chat", return_value="가자"):
                    self.assertEqual(tr.translate_sentence("Let's go", service=svc), "가자")


# ---------------------------------------------------------------------------
# 4. 무료 오프라인 분석기 데이터/규칙
# ---------------------------------------------------------------------------
class AnalyzerRulesTests(unittest.TestCase):
    def test_data_files_loaded(self):
        idioms = analyzer_rules.load_idioms()
        vocab = analyzer_rules.load_vocab()
        self.assertGreaterEqual(len(idioms), 100)
        self.assertGreaterEqual(len(vocab), 400)
        self.assertIn("look forward to", [i.phrase for i in idioms])
        self.assertIn("policy", vocab)
        self.assertIn("abandon", vocab)

    def test_dictionary_links(self):
        links = analyzer_rules.dictionary_links("look forward to")
        self.assertIn("naver", links)
        self.assertIn("cambridge", links)
        self.assertIn("youglish", links)
        self.assertIn("look", links["cambridge"])
        self.assertTrue(all(v.startswith("https://") for v in links.values()))

    def test_word_variants_and_inflections(self):
        self.assertIn("figure", analyzer_rules.word_variants("figured"))
        self.assertIn("study", analyzer_rules.word_variants("studying"))
        self.assertIn("run", analyzer_rules.word_variants("running"))
        self.assertIn("give", analyzer_rules.word_variants("gave"))
        self.assertIn("take", analyzer_rules.word_variants("taking"))

    def test_idiom_inflection_matching(self):
        res = analyzer_rules.analyze_local("She figured out the problem and gave up on the plan.", "그녀는 문제를 알아냈고 계획을 포기했다.")
        terms = [v["term"] for v in res["vocab"]]
        self.assertIn("figure out", terms)
        self.assertIn("give up", terms)

    def test_analysis_schema_and_limits(self):
        sentence = ("Surprisingly, the extraordinarily complicated international organization "
                    "nevertheless demonstrated remarkable responsibility yesterday.")
        res = analyzer_rules.analyze_local(sentence, "놀랍게도…")
        self.assertEqual(res["backend"], "free_local")
        self.assertFalse(res["fallback"])
        self.assertEqual(res["summary_ko"], "놀랍게도…")
        self.assertLessEqual(len(res["vocab"]), analyzer_rules.MAX_VOCAB_ITEMS)
        for item in res["vocab"]:
            for key in ("term", "meaning_ko", "part_of_speech", "nuance_ko", "example_en", "example_ko", "link"):
                self.assertIn(key, item)
            self.assertTrue(item["term"])
            self.assertTrue(item["meaning_ko"])
            self.assertTrue(item["link"].startswith("https://"))
        self.assertIn(res["difficulty"], ("A1~A2", "A2", "B1", "B2", "C1", "C1+"))

    def test_grammar_hints(self):
        self.assertIn("현재완료 진행", analyzer_rules.grammar_notes("I have been working here for years."))
        self.assertIn("would/could/should have", analyzer_rules.grammar_notes("I should have studied harder."))
        self.assertIn("used to", analyzer_rules.grammar_notes("She used to live in Busan."))
        self.assertEqual(analyzer_rules.grammar_notes("Water boils at 100 degrees."), "")
        self.assertIn("not only", analyzer_rules.grammar_notes("Not only he but also she came."))

    def test_empty_or_function_words_sentence(self):
        res = analyzer_rules.analyze_local("It is what it is.", "그게 그거야.")
        self.assertEqual(res["backend"], "free_local")
        self.assertIsInstance(res["vocab"], list)
        self.assertTrue(res["note"])  # 뽑을 단어가 없으면 안내 문구

    def test_stopwords_not_extracted_as_vocab(self):
        res = analyzer_rules.analyze_local("The quick administration announced a new policy.", "새 정책을 발표했다.")
        terms = [v["term"].lower() for v in res["vocab"]]
        for stop in ("the", "a", "is", "it"):
            self.assertNotIn(stop, terms)


# ---------------------------------------------------------------------------
# 5. VAD 청킹
# ---------------------------------------------------------------------------
def _tone(duration_sec: float, sr: int, amp: float = 0.2, freq: float = 440.0) -> np.ndarray:
    n = int(duration_sec * sr)
    t = np.arange(n, dtype=np.float32) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _silence(duration_sec: float, sr: int) -> np.ndarray:
    return np.zeros(int(duration_sec * sr), dtype=np.float32)


class VADTests(unittest.TestCase):
    def test_silence_produces_no_chunks(self):
        sr = 16000
        ch = VADChunker(VADConfig(sample_rate=sr))
        audio = _silence(4.0, sr)
        noise = np.random.default_rng(1).normal(0, 0.0004, sr * 2).astype(np.float32)
        out = ch.feed(np.concatenate([audio, noise]))
        out += ch.flush()
        self.assertEqual(out, [])

    def test_two_bursts_produce_two_chunks(self):
        sr = 16000
        ch = VADChunker(VADConfig(sample_rate=sr))
        audio = np.concatenate([
            _silence(0.5, sr), _tone(1.2, sr), _silence(0.9, sr),
            _tone(1.3, sr, amp=0.25), _silence(0.8, sr),
        ])
        out = ch.feed(audio)
        out += ch.flush()
        self.assertEqual(len(out), 2)
        for c in out:
            dur = len(c) / sr
            self.assertGreaterEqual(dur, 0.5)
            self.assertLessEqual(dur, 4.35)

    def test_long_speech_split_without_overlap(self):
        sr = 16000
        ch = VADChunker(VADConfig(sample_rate=sr))
        speech = _tone(9.0, sr)
        out = ch.feed(speech)
        out += ch.flush()
        self.assertGreaterEqual(len(out), 3)
        for c in out:
            dur = len(c) / sr
            self.assertLessEqual(dur, 4.05)  # max_chunk_sec(4.0) 근처
            self.assertGreaterEqual(dur, 1.0)
        total_emitted = sum(len(c) for c in out)
        # 겹침이 없으므로 방출된 총 길이가 입력보다 클 수 없다
        self.assertLessEqual(total_emitted, len(speech))
        self.assertGreaterEqual(total_emitted, len(speech) - sr * 1.0)

    def test_flush_emits_remaining_speech(self):
        sr = 16000
        ch = VADChunker(VADConfig(sample_rate=sr))
        out = ch.feed(_tone(1.2, sr))
        self.assertEqual(out, [])  # 아직 말이 이어지는 중
        out = ch.flush()
        self.assertEqual(len(out), 1)
        self.assertGreaterEqual(len(out[0]) / sr, 0.5)
        self.assertFalse(ch.in_speech)

    def test_short_blip_is_dropped(self):
        sr = 16000
        ch = VADChunker(VADConfig(sample_rate=sr, min_emit_sec=0.5))
        audio = np.concatenate([_tone(0.15, sr), _silence(1.0, sr)])
        out = ch.feed(audio) + ch.flush()
        self.assertEqual(out, [])

    def test_adaptive_noise_floor_ignores_background(self):
        sr = 16000
        rng = np.random.default_rng(7)
        bg = rng.normal(0, 0.002, sr * 3).astype(np.float32)
        ch = VADChunker(VADConfig(sample_rate=sr))
        out = ch.feed(bg)
        self.assertEqual(out, [])
        self.assertIsNotNone(ch.noise_floor)
        self.assertLess(ch.noise_floor, 0.01)
        # 이후 말소리는 잡아야 함
        out = ch.feed(_tone(1.5, sr, amp=0.2)) + ch.flush()
        self.assertEqual(len(out), 1)

    def test_sensitivity_changes_threshold(self):
        low = VADChunker(VADConfig(sample_rate=16000, sensitivity=0.5))
        high = VADChunker(VADConfig(sample_rate=16000, sensitivity=2.0))
        low._noise_floor = 0.01
        high._noise_floor = 0.01
        self.assertGreater(low.threshold(), high.threshold())

    def test_block_size_independence(self):
        sr = 16000
        audio = np.concatenate([_silence(0.4, sr), _tone(1.4, sr), _silence(0.7, sr), _tone(1.1, sr), _silence(0.6, sr)])

        def run(block: int) -> int:
            ch = VADChunker(VADConfig(sample_rate=sr))
            out = []
            for i in range(0, len(audio), block):
                out += ch.feed(audio[i:i + block])
            out += ch.flush()
            return len(out)

        self.assertEqual(run(len(audio)), 2)
        self.assertEqual(run(1000), 2)
        self.assertEqual(run(137), 2)

    def test_frame_rms(self):
        self.assertEqual(frame_rms(np.zeros(100, dtype=np.float32)), 0.0)
        self.assertAlmostEqual(frame_rms(np.ones(100, dtype=np.float32) * 0.5), 0.5, places=5)

    def test_vad_config_clamps(self):
        c = VADConfig(min_chunk_sec=0.2, max_chunk_sec=0.25, frame_ms=1, pre_roll_sec=-1)
        self.assertGreaterEqual(c.frame_ms, 10)
        self.assertGreater(c.max_chunk_sec, c.min_chunk_sec)
        self.assertEqual(c.pre_roll_sec, 0.0)


# ---------------------------------------------------------------------------
# 6. 텍스트 유틸 · STT · 포맷 · 파이프라인
# ---------------------------------------------------------------------------
class TextUtilTests(unittest.TestCase):
    def test_clean_subtitle(self):
        self.assertEqual(clean_subtitle("[Music] Hello there. (laughs)"), "Hello there.")
        self.assertEqual(clean_subtitle(">> I I think so"), "I think so")
        self.assertEqual(clean_subtitle("  Thanks   for   watching  "), "Thanks for watching")

    def test_hallucination(self):
        self.assertTrue(is_hallucination("Thank you."))
        self.assertTrue(is_hallucination("[Music]"))
        self.assertTrue(is_hallucination(""))
        self.assertFalse(is_hallucination("Thank you for coming to my birthday party."))

    def test_dedupe_filter(self):
        f = DedupeFilter(window=3)
        self.assertTrue(f.accept("We need to figure out what went wrong."))
        self.assertFalse(f.accept("we need to figure out what went wrong"))
        self.assertFalse(f.accept("We need to figure out what went wrong!"))
        self.assertTrue(f.accept("Let's go to the park."))
        self.assertFalse(f.accept("Let's go to the park, I said."))  # 포함 관계
        f.reset()
        self.assertTrue(f.accept("We need to figure out what went wrong."))

    def test_near_duplicate_and_normalize(self):
        self.assertTrue(is_near_duplicate("I love this movie", "I love this movie."))
        self.assertFalse(is_near_duplicate("I love this movie", "This is a different sentence entirely."))
        self.assertEqual(normalize_text("  Hello,   WORLD!  "), "hello world")


class STTTests(unittest.TestCase):
    def test_resample_audio(self):
        sr = 48000
        x = _tone(1.0, sr)
        y = resample_audio(x, sr, 16000)
        self.assertAlmostEqual(len(y), 16000, delta=2)
        self.assertEqual(y.dtype, np.float32)
        self.assertEqual(resample_audio(np.zeros(0, dtype=np.float32), sr).size, 0)
        same = resample_audio(x, 16000, 16000)
        self.assertEqual(len(same), len(x))

    def _stt_with_fake_model(self, segments_text, **kwargs):
        stt = WhisperSTT(model_size="tiny", **kwargs)
        calls = {}

        class FakeModel:
            def transcribe(self, audio, **kw):
                calls.update(kw)
                segs = [types.SimpleNamespace(text=t) for t in segments_text]
                return segs, None

        stt._model = FakeModel()
        return stt, calls

    def test_transcribe_joins_and_cleans(self):
        stt, calls = self._stt_with_fake_model(["[Music]", " Hello", " world. "], language="en")
        out = stt.transcribe(_tone(1.0, 48000), 48000)
        self.assertEqual(out, "Hello world.")
        self.assertEqual(calls["language"], "en")
        self.assertFalse(calls["condition_on_previous_text"])
        self.assertFalse(calls["vad_filter"])

    def test_transcribe_filters_hallucination_and_wrong_language(self):
        stt, _ = self._stt_with_fake_model(["Thank you."], language="en")
        self.assertEqual(stt.transcribe(_tone(1.0, 48000), 48000), "Thank you.")
        stt2, _ = self._stt_with_fake_model(["안녕하세요 반갑습니다"], language="en")
        self.assertEqual(stt2.transcribe(_tone(1.0, 48000), 48000), "")
        stt3, calls3 = self._stt_with_fake_model(["Hello"], language="auto")
        self.assertEqual(stt3.transcribe(_tone(1.0, 48000), 48000), "Hello")
        self.assertIsNone(calls3["language"])

    def test_transcribe_error_raises_stt_error(self):
        stt = WhisperSTT(model_size="tiny")
        class BoomModel:
            def transcribe(self, audio, **kw):
                raise RuntimeError("decoder failed")
        stt._model = BoomModel()
        with self.assertRaises(STTError):
            stt.transcribe(_tone(1.0, 48000), 48000)

    def test_detect_device_returns_valid(self):
        self.assertIn(WhisperSTT._detect_device(), ("cuda", "cpu"))

    def test_missing_faster_whisper_raises_stt_error(self):
        with mock.patch.dict(sys.modules, {"faster_whisper": None}), tempfile.TemporaryDirectory() as d:
            stt = WhisperSTT(model_size="tiny", download_root=Path(d))
            with self.assertRaises(STTError):
                stt.ensure_loaded()


class _FakePyAudioModule:
    """pyaudiowpatch 를 흉내 내어 audio_capture 로직을 리눅스에서 검증한다."""

    paWASAPI = 1
    paInt16 = 8

    def __init__(self, sr: int = 16000, with_loopback: bool = True):
        self.sr = sr
        self.with_loopback = with_loopback
        self.terminated = False
        self.opened = []


class AudioCaptureTests(unittest.TestCase):
    def _install_fake(self, sr: int = 16000, with_loopback: bool = True):
        mod = types.ModuleType("pyaudiowpatch")
        sr_ref = sr
        loopback_ref = with_loopback

        class FakeStream:
            def __init__(self, kwargs, sr: int):
                self.kwargs = kwargs
                self.sr = sr
                self.total = int(sr * 2.8)  # 무음 1.0초 + 소리 1.2초 + 무음
                self.pos = 0
                self.stopped = False

            def read(self, frames, exception_on_overflow=False):
                n = frames
                out = np.zeros(n, dtype=np.int16)
                start_tone = int(self.sr * 1.0)
                end_tone = int(self.sr * 2.2)
                for i in range(n):
                    idx = self.pos + i
                    if start_tone <= idx < end_tone:
                        t = (idx - start_tone) / self.sr
                        out[i] = int(16000 * np.sin(2 * np.pi * 440 * t))
                self.pos += n
                # half-duplex 형태로 2채널 int16 바이트 반환
                ch = int(self.kwargs.get("channels", 2))
                if ch >= 2:
                    stereo = np.repeat(out, ch).reshape(-1, ch)
                    return stereo.tobytes()
                return out.tobytes()

            def is_stopped(self):
                return self.stopped

            def stop_stream(self):
                self.stopped = True

            def close(self):
                pass

        class FakePyAudio:
            def __init__(self):
                self.terminated = False

            def get_host_api_info_by_type(self, t):
                return {"defaultOutputDevice": 1}

            def get_device_info_by_index(self, idx):
                return {"index": 1, "name": "Speakers (Realtek)", "isLoopbackDevice": False,
                        "defaultSampleRate": float(sr_ref), "maxInputChannels": 2}

            def get_loopback_device_info_generator(self):
                if not loopback_ref:
                    return iter(())
                return iter([
                    {"index": 5, "name": "Speakers (Realtek) [Loopback]", "isLoopbackDevice": True,
                     "defaultSampleRate": float(sr_ref), "maxInputChannels": 2},
                    {"index": 6, "name": "Headphones (USB) [Loopback]", "isLoopbackDevice": True,
                     "defaultSampleRate": float(sr_ref), "maxInputChannels": 2},
                ])

            def open(self, **kwargs):
                mod.opened.append(kwargs)
                return FakeStream(kwargs, sr_ref)

            def terminate(self):
                self.terminated = True

        mod.PyAudio = FakePyAudio
        mod.paWASAPI = _FakePyAudioModule.paWASAPI
        mod.paInt16 = _FakePyAudioModule.paInt16
        mod.opened = []
        return mod

    def test_list_and_resolve_loopback_devices(self):
        fake = self._install_fake()
        from app import audio_capture as ac

        with mock.patch.dict(sys.modules, {"pyaudiowpatch": fake}):
            devices = ac.list_loopback_devices()
            self.assertEqual(len(devices), 2)
            self.assertTrue(devices[0]["default"])
            self.assertIn("Realtek", devices[0]["name"])
            p = fake.PyAudio()
            d = ac.resolve_capture_device(p, "")
            self.assertEqual(d["index"], 5)  # 기본 출력 장치의 루프백
            d = ac.resolve_capture_device(p, "headphones")
            self.assertEqual(d["index"], 6)  # 이름 지정
            d = ac.resolve_capture_device(p, "nonexistent")
            self.assertEqual(d["index"], 5)  # 못 찾으면 기본
            probe = ac.probe_audio_environment()
            self.assertTrue(probe["ok"])

    def test_no_loopback_device_raises(self):
        fake = self._install_fake(with_loopback=False)
        from app import audio_capture as ac

        with mock.patch.dict(sys.modules, {"pyaudiowpatch": fake}):
            self.assertEqual(ac.list_loopback_devices(), [])
            with self.assertRaises(ac.AudioCaptureError):
                ac.resolve_capture_device(fake.PyAudio(), "")
            probe = ac.probe_audio_environment()
            self.assertFalse(probe["ok"])
            self.assertIn("루프백", probe["error"])

    def test_recorder_captures_and_chunks_fake_stream(self):
        fake = self._install_fake(sr=16000)
        from app import audio_capture as ac

        chunks, errors, started = [], [], []
        with mock.patch.dict(sys.modules, {"pyaudiowpatch": fake}):
            rec = ac.LoopbackRecorder(
                device_name="",
                vad_config=VADConfig(sample_rate=16000),
                on_chunk=lambda c, sr: chunks.append((c, sr)),
                on_error=errors.append,
                on_started=started.append,
            )
            rec.start()
            deadline = time.time() + 3.0
            while time.time() < deadline and not chunks:
                time.sleep(0.02)
            rec.stop(timeout=3.0)
        self.assertEqual(errors, [])
        self.assertEqual(len(started), 1)
        self.assertIn("Realtek", started[0]["name"])
        self.assertEqual(started[0]["sample_rate"], 16000)
        # open() 에 루프백 장치 index 와 int16·2ch 가 넘어갔는지
        self.assertTrue(fake.opened)
        self.assertEqual(fake.opened[0]["input_device_index"], 5)
        self.assertEqual(fake.opened[0]["format"], fake.paInt16)
        self.assertEqual(fake.opened[0]["channels"], 2)
        self.assertGreaterEqual(len(chunks), 1)
        chunk, sr = chunks[0]
        self.assertEqual(sr, 16000)
        self.assertGreater(np.max(np.abs(chunk)), 0.2)  # 모노로 합쳐진 소리
        self.assertLessEqual(len(chunk) / sr, 4.4)


class FormattingTests(unittest.TestCase):
    def test_analysis_to_html_escapes_and_links(self):
        analysis = {
            "backend": "free_local", "fallback": True, "note": "대체됨 <b>",
            "summary_ko": "해석", "difficulty": "B1", "grammar_note_ko": "현재완료",
            "vocab": [{"term": "make <script>sense</script>", "meaning_ko": "말이 되다",
                       "part_of_speech": "구동사", "nuance_ko": "뉘앙스", "example_en": "It makes sense.",
                       "example_ko": "말이 돼.", "link": "https://en.dict.naver.com/#/search?query=x"}],
        }
        html = analysis_to_html(analysis)
        self.assertIn("make &lt;script&gt;sense&lt;/script&gt;", html)
        self.assertNotIn("<script>", html)
        self.assertIn("YouGlish", html)
        self.assertIn("Naver", html)
        self.assertIn("현재완료", html)
        self.assertIn("대체됨", html)

    def test_analysis_to_html_handles_empty(self):
        html = analysis_to_html({})
        self.assertIn("추출된", html)
        self.assertEqual(analysis_to_plain_text({}), "")

    def test_quiz_back_html(self):
        html = quiz_back_html({"back": "<b>뜻</b>", "nuance": "메모", "example": "Ex.", "example_ko": "예.",
                               "kind": "vocab", "front": "term"})
        self.assertIn("&lt;b&gt;뜻&lt;/b&gt;", html)
        self.assertIn("메모", html)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = StudyStore(Path(self.tmp.name) / "study.db")

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def _run_pipeline(self, stt_texts, service, auto_save=True):
        results, errors, statuses, analyses = [], [], [], []
        done = threading.Event()

        class FakeRecorder:
            def __init__(self, device_name="", vad_config=None, on_chunk=None, on_error=None,
                         on_started=None, on_level=None):
                self.on_chunk = on_chunk
                self.on_started = on_started
                self.running = False

            def start(self):
                self.running = True
                if self.on_started:
                    self.on_started({"name": "Fake Speakers", "sample_rate": 16000})
                for _ in range(len(stt_texts) + 1):
                    self.on_chunk(_tone(1.0, 16000), 16000)

            def stop(self):
                self.running = False

        class FakeSTT:
            def __init__(self, model_size="base", device="auto", language="en", status_cb=None, beam_size=3):
                self.status_cb = status_cb
                self.i = 0
                if status_cb:
                    status_cb("Whisper 모델 'base' 준비 완료 (cpu, int8)")

            def transcribe(self, chunk, sr):
                if self.i < len(stt_texts):
                    text = stt_texts[self.i]
                else:
                    text = ""
                self.i += 1
                return text

        def on_result(r):
            results.append(r)
            if r["english"]:
                done.set()

        cfg = AppConfig(auto_save_subtitles=auto_save, chunk_min_sec=1.0)
        pipe = SubtitlePipeline(
            cfg, service=service, store=self.store,
            on_status=statuses.append, on_result=on_result, on_error=errors.append,
            on_analysis=analyses.append,
            recorder_factory=FakeRecorder, stt_factory=FakeSTT,
        )
        pipe.start()
        deadline = time.time() + 3.0
        while time.time() < deadline and len(results) < 2:
            time.sleep(0.02)
        # 분석 요청
        self.assertTrue(pipe.request_analysis("Hello world", "안녕 세상"))
        deadline = time.time() + 2.0
        while time.time() < deadline and not analyses:
            time.sleep(0.02)
        pipe.stop()
        return pipe, results, errors, statuses, analyses

    def test_stt_translate_dedupe_and_autosave(self):
        svc = mock.MagicMock()
        svc.translate_with_info.return_value = {"text": "안녕 세상", "engine": "ollama",
                                                 "fallback": False, "error": "", "cached": False}
        svc.analyze.return_value = {"backend": "free_local", "vocab": [], "summary_ko": "안녕 세상"}
        pipe, results, errors, statuses, analyses = self._run_pipeline(
            ["Hello world", "Hello world", "Second sentence"], svc)
        eng = [r["english"] for r in results]
        self.assertEqual(eng, ["Hello world", "Second sentence"])  # 중복 제거됨
        self.assertEqual(results[0]["korean"], "안녕 세상")
        self.assertTrue(results[0]["saved"])
        # 자동 저장됨
        self.assertEqual(len(self.store.list_sentences()), 2)
        self.assertEqual(len(analyses), 1)
        self.assertEqual(analyses[0]["analysis"]["backend"], "free_local")
        self.assertTrue(any("Fake Speakers" in s for s in statuses))
        self.assertFalse(pipe.is_running)

    def test_no_autosave_leaves_store_empty(self):
        svc = mock.MagicMock()
        svc.translate_with_info.return_value = {"text": "번역", "engine": "ollama",
                                                 "fallback": False, "error": "", "cached": False}
        svc.analyze.return_value = {"backend": "free_local", "vocab": []}
        pipe, results, errors, statuses, analyses = self._run_pipeline(["Hi there"], svc, auto_save=False)
        self.assertEqual(len(results), 1)
        self.assertFalse(results[0]["saved"])
        self.assertEqual(len(self.store.list_sentences()), 0)

    def test_request_analysis_false_when_stopped(self):
        svc = mock.MagicMock()
        pipe = SubtitlePipeline(AppConfig(), service=svc, on_result=lambda r: None)
        self.assertFalse(pipe.request_analysis("Hello", "안녕"))
        self.assertFalse(pipe.request_analysis("", ""))


# ---------------------------------------------------------------------------
# 7. 소스 위생 · 문법 컴파일 · 무료 기본값 회귀 방지
# ---------------------------------------------------------------------------
class SourceHygieneTests(unittest.TestCase):
    def test_all_python_files_compile(self):
        files = sorted((ROOT / "app").glob("*.py")) + sorted((ROOT / "tests").glob("*.py"))
        self.assertGreaterEqual(len(files), 10)
        for path in files:
            # Compile without writing __pycache__ into a read-only source tree.
            compile(path.read_bytes(), str(path), "exec", dont_inherit=True)

        patterns = [
            re.compile(r"AIza[0-9A-Za-z_\-]{30,}"),
            re.compile(r"sk-[A-Za-z0-9]{30,}"),
            re.compile(r"sk-proj-[A-Za-z0-9_\-]{20,}"),
        ]
        for path in list((ROOT / "app").glob("*.py")) + [ROOT / "README.md", ROOT / "setup.bat", ROOT / "run.bat"]:
            if not path.exists():
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for pat in patterns:
                self.assertIsNone(pat.search(text), f"하드코딩된 키 의심: {path.name}")

    def test_ground_defaults_stay_free_in_source(self):
        """설정 기본값이 실수로 유료/키 필요 모드로 바뀌지 않았는지 확인."""
        src = (ROOT / "app" / "config.py").read_text(encoding="utf-8")
        self.assertIn('translation_engine: str = ENGINE_OLLAMA', src)
        self.assertIn('analysis_backend: str = ANALYSIS_FREE_LOCAL', src)
        cfg = AppConfig()
        self.assertEqual(cfg.translation_engine, "ollama")
        self.assertEqual(cfg.analysis_backend, "free_local")

    def test_required_packaging_files_exist(self):
        for name in ("requirements.txt", "setup.bat", "run.bat", "README.md",
                     "app/data/idioms.tsv", "app/data/core_vocab.tsv"):
            self.assertTrue((ROOT / name).exists(), name)
        req = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
        for pkg in ("pyqt6", "pyaudiowpatch", "numpy", "faster-whisper", "requests"):
            self.assertIn(pkg, req)

    def test_setup_requires_python_310_to_312(self):
        setup = (ROOT / "setup.bat").read_text(encoding="utf-8")
        self.assertIn("3.12", setup)
        self.assertIn("3.10", setup)
        self.assertIn(".venv", setup)
        self.assertIn("requirements.txt", setup)
        run = (ROOT / "run.bat").read_text(encoding="utf-8")
        self.assertIn("pythonw.exe", run)
        self.assertIn("app.main", run)

    def test_readme_documents_local_only_mode(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for topic in ("setup.bat", "run.bat", "Ollama", "qwen3.5:4b", "로컬"):
            self.assertIn(topic, readme)
        ui_src = (ROOT / "app" / "ui_main.py").read_text(encoding="utf-8")
        self.assertNotIn("API 키 (선택", ui_src)
        # 기본 분석기 목록의 첫 항목은 무료(키 불필요)여야 한다
        self.assertIn('addItem("무료 (키 불필요)', ui_src)


# ---------------------------------------------------------------------------
# 8. CUDA/cuBLAS 런타임 오류 → CPU(int8) 자동 전환
# ---------------------------------------------------------------------------
class CudaFallbackTests(unittest.TestCase):
    def setUp(self):
        platform_guard = mock.patch("app.stt_engine.IS_MAC", False)
        platform_guard.start()
        self.addCleanup(platform_guard.stop)
        WhisperSTT.reset_runtime_flags()

    def tearDown(self):
        WhisperSTT.reset_runtime_flags()

    @staticmethod
    def _fake_faster_whisper(load_log, transcribe_fn, fail_cpu_load=False):
        mod = types.ModuleType("faster_whisper")

        class FakeModel:
            def __init__(self, model_size, device="cpu", compute_type="int8",
                         download_root=None, local_files_only=False, **kw):
                self.device = device
                self.compute_type = compute_type
                load_log.append((model_size, device, compute_type))
                if fail_cpu_load and device == "cpu":
                    raise RuntimeError("cpu load failed")

            def transcribe(self, audio, **kw):
                return transcribe_fn(self, audio, kw)

        mod.WhisperModel = FakeModel
        return mod

    def test_is_cuda_runtime_error_keywords(self):
        self.assertTrue(is_cuda_runtime_error("Library cublas64_12.dll is not found or cannot be loaded"))
        self.assertTrue(is_cuda_runtime_error(RuntimeError("cudnn failed")))
        self.assertTrue(is_cuda_runtime_error("CUDA error: out of memory"))
        self.assertTrue(is_cuda_runtime_error("failed to load some.dll"))
        self.assertFalse(is_cuda_runtime_error("decoder failed"))
        self.assertFalse(is_cuda_runtime_error(""))

    def test_transcribe_cublas_error_falls_back_to_cpu_and_retries(self):
        load_log, statuses = [], []

        def transcribe_fn(model, audio, kw):
            if model.device == "cuda":
                raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")
            return [types.SimpleNamespace(text="Hello from CPU")], None

        fake = self._fake_faster_whisper(load_log, transcribe_fn)
        with mock.patch.dict(sys.modules, {"faster_whisper": fake}):
            stt = WhisperSTT(model_size="base", device="cuda", language="en",
                             download_root=Path(tempfile.mkdtemp()), status_cb=statuses.append)
            out = stt.transcribe(_tone(1.0, 48000), 48000)
            self.assertEqual(out, "Hello from CPU")
            # cuda/float16 로드 → transcribe 실패 → cpu/int8 재로드 후 같은 조각 재시도
            self.assertEqual(load_log, [
                ("base", "cuda", "float16"),
                ("base", "cpu", "int8"),
            ])
            self.assertEqual(stt.device_in_use, "cpu")
            self.assertTrue(stt._force_cpu)
            self.assertTrue(any(
                "CUDA 라이브러리(cublas64_12.dll)를 찾을 수 없어 CPU(int8) 모드로 자동 전환합니다" in s
                for s in statuses
            ))
            # 이후 호출은 CPU 모델을 그대로 쓰고 CUDA 를 다시 시도하지 않는다
            out2 = stt.transcribe(_tone(1.0, 48000), 48000)
            self.assertEqual(out2, "Hello from CPU")
            stt.ensure_loaded()
            self.assertEqual(len(load_log), 2)

            # 같은 실행 중 새 인스턴스(정지 → 다시 시작)도 CPU(int8)로 바로 시작
            stt2 = WhisperSTT(model_size="base", device="cuda", language="en",
                              download_root=Path(tempfile.mkdtemp()))
            stt2.ensure_loaded()
            self.assertEqual(load_log[-1], ("base", "cpu", "int8"))
            self.assertEqual(len(load_log), 3)
            self.assertEqual(stt2.device_in_use, "cpu")

    def test_non_cuda_error_does_not_reload_cpu(self):
        load_log = []

        def transcribe_fn(model, audio, kw):
            raise RuntimeError("decoder failed")

        fake = self._fake_faster_whisper(load_log, transcribe_fn)
        with mock.patch.dict(sys.modules, {"faster_whisper": fake}):
            stt = WhisperSTT(model_size="tiny", device="cuda", download_root=Path(tempfile.mkdtemp()))
            with self.assertRaises(STTError):
                stt.transcribe(_tone(1.0, 48000), 48000)
            self.assertEqual(load_log, [("tiny", "cuda", "float16")])
            self.assertEqual(stt.device_in_use, "cuda")

    def test_cpu_mode_cuda_keyword_error_raises_without_retry(self):
        load_log = []

        def transcribe_fn(model, audio, kw):
            raise RuntimeError("Library cublas64_12.dll is not found")

        fake = self._fake_faster_whisper(load_log, transcribe_fn)
        with mock.patch.dict(sys.modules, {"faster_whisper": fake}):
            stt = WhisperSTT(model_size="tiny", device="cpu", download_root=Path(tempfile.mkdtemp()))
            with self.assertRaises(STTError):
                stt.transcribe(_tone(1.0, 48000), 48000)
            self.assertEqual(load_log, [("tiny", "cpu", "int8")])

    def test_cpu_reload_failure_raises_stt_error(self):
        load_log, statuses = [], []

        def transcribe_fn(model, audio, kw):
            raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")

        fake = self._fake_faster_whisper(load_log, transcribe_fn, fail_cpu_load=True)
        with mock.patch.dict(sys.modules, {"faster_whisper": fake}):
            stt = WhisperSTT(model_size="tiny", device="cuda", download_root=Path(tempfile.mkdtemp()),
                             status_cb=statuses.append)
            with self.assertRaises(STTError):
                stt.transcribe(_tone(1.0, 48000), 48000)
            self.assertEqual(load_log, [("tiny", "cuda", "float16"), ("tiny", "cpu", "int8")])
            self.assertTrue(any("CPU(int8) 모드로 자동 전환합니다" in s for s in statuses))


# ---------------------------------------------------------------------------
# 9. 화면 자막 OCR — 설정(ROI) 저장
# ---------------------------------------------------------------------------
class OCRConfigTests(unittest.TestCase):
    def test_defaults_are_stt_and_roi_unset(self):
        cfg = AppConfig()
        self.assertEqual(cfg.capture_mode, MODE_STT)
        self.assertEqual(cfg.ocr_backend, "auto")
        self.assertAlmostEqual(cfg.ocr_interval_sec, 0.25)
        self.assertFalse(has_ocr_roi(cfg))
        self.assertIsNone(ocr_roi(cfg))
        self.assertEqual(format_roi_label(cfg), "미지정")

    def test_roi_and_ocr_fields_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            cfg = AppConfig(
                capture_mode=MODE_OCR,
                ocr_backend="rapidocr",
                ocr_interval_sec=0.35,
                ocr_left=320,
                ocr_top=820,
                ocr_width=1280,
                ocr_height=140,
            )
            save_config(cfg, p)
            loaded = load_config(p)
            self.assertEqual(loaded.capture_mode, "ocr")
            self.assertEqual(loaded.ocr_backend, "rapidocr")
            self.assertAlmostEqual(loaded.ocr_interval_sec, 0.35)
            self.assertTrue(has_ocr_roi(loaded))
            self.assertEqual(ocr_roi(loaded), {"left": 320, "top": 820, "width": 1280, "height": 140})
            self.assertEqual(format_roi_label(loaded), "영역: 320,820 (1280×140)")

    def test_invalid_ocr_values_are_sanitized(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(json.dumps({
                "capture_mode": "magic",
                "ocr_backend": "paid_cloud_ocr",
                "ocr_interval_sec": 9.0,
                "ocr_left": -50,
                "ocr_top": -1,
                "ocr_width": -100,
                "ocr_height": "bad",
            }), encoding="utf-8")
            cfg = load_config(p)
            self.assertEqual(cfg.capture_mode, MODE_STT)
            self.assertEqual(cfg.ocr_backend, "auto")
            self.assertAlmostEqual(cfg.ocr_interval_sec, 1.0)
            self.assertEqual(cfg.ocr_left, 0)
            self.assertEqual(cfg.ocr_top, 0)
            self.assertEqual(cfg.ocr_width, 0)
            self.assertEqual(cfg.ocr_height, 0)
            self.assertFalse(has_ocr_roi(cfg))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(json.dumps({"ocr_interval_sec": 0.01}), encoding="utf-8")
            self.assertAlmostEqual(load_config(p).ocr_interval_sec, 0.15)

    def test_set_ocr_roi_helper_and_min_size(self):
        cfg = AppConfig()
        set_ocr_roi(cfg, 320, 820, 1280, 140)
        self.assertTrue(has_ocr_roi(cfg))
        self.assertEqual(format_roi_label(cfg), "영역: 320,820 (1280×140)")
        # 너무 작은 영역은 미지정 취급
        tiny = AppConfig(ocr_width=10, ocr_height=5)
        self.assertFalse(has_ocr_roi(tiny))
        self.assertIsNone(ocr_roi(tiny))
        self.assertEqual(format_roi_label(tiny), "미지정")


# ---------------------------------------------------------------------------
# 10. 화면 자막 OCR 엔진 — 목 백엔드 · 폴백 체인 · 전처리 · 텍스트 정리
# ---------------------------------------------------------------------------
def _stub_engine(name, available=True, fail=False, text=""):
    class Stub(ocrmod.BaseOCREngine):
        pass

    Stub.name = name
    Stub.label = ocrmod.BACKEND_DISPLAY.get(name, name)
    Stub._available = available
    Stub._fail = fail
    Stub._text = text
    Stub.available = lambda self: self._available

    def recognize(self, image, lang="en"):
        self.calls = getattr(self, "calls", 0) + 1
        if self._fail:
            raise RuntimeError("stub failure")
        return OCRResult(text=self._text, confidence=0.9, backend=self.label, engine=self.name)

    Stub.recognize = recognize
    return Stub


class OCREngineTests(unittest.TestCase):
    def test_backend_chain_order(self):
        self.assertEqual(backend_chain("auto"), ["windows", "rapidocr", "tesseract"])
        self.assertEqual(backend_chain("rapidocr"), ["rapidocr", "windows", "tesseract"])
        self.assertEqual(backend_chain("windows"), ["windows", "rapidocr", "tesseract"])
        self.assertEqual(backend_chain(""), ["windows", "rapidocr", "tesseract"])
        self.assertEqual(backend_chain("unknown"), ["windows", "rapidocr", "tesseract"])

    def test_create_engine_prefers_available_and_falls_back(self):
        classes = {
            "windows": _stub_engine("windows", available=False),
            "rapidocr": _stub_engine("rapidocr", available=True, text="Hello"),
            "tesseract": _stub_engine("tesseract", available=False),
        }
        router = create_ocr_engine("auto", classes=classes)
        self.assertEqual([e.name for e in router.engines], ["rapidocr"])
        self.assertEqual(router.describe(), "RapidOCR")

        # Windows OCR 를 지정했는데 미설치 → 설치된 RapidOCR 로 폴백
        router2 = create_ocr_engine("windows", classes=classes)
        self.assertEqual([e.name for e in router2.engines], ["rapidocr"])

    def test_create_engine_auto_order_windows_first(self):
        classes = {
            "windows": _stub_engine("windows", available=True, text="Win"),
            "rapidocr": _stub_engine("rapidocr", available=True, text="Rapid"),
            "tesseract": _stub_engine("tesseract", available=False),
        }
        router = create_ocr_engine("auto", classes=classes)
        self.assertEqual([e.name for e in router.engines], ["windows", "rapidocr"])
        res = router.recognize(np.zeros((10, 10, 3), dtype=np.uint8))
        self.assertEqual(res.text, "Win")
        self.assertEqual(router.backend_used, "windows")
        self.assertEqual(router.active_label, "Windows OCR")

    def test_no_backend_installed_raises_with_install_hint(self):
        classes = {
            "windows": _stub_engine("windows", available=False),
            "rapidocr": _stub_engine("rapidocr", available=False),
            "tesseract": _stub_engine("tesseract", available=False),
        }
        with self.assertRaises(OCRUnavailableError) as ctx:
            create_ocr_engine("auto", classes=classes)
        msg = str(ctx.exception)
        if sys.platform == "darwin":
            self.assertNotIn("winocr", msg)
        else:
            self.assertIn("winocr", msg)
        self.assertIn("rapidocr-onnxruntime", msg)

    def test_router_falls_back_when_engine_fails_at_runtime(self):
        eng_w = _stub_engine("windows", available=True, fail=True)()
        eng_r = _stub_engine("rapidocr", available=True, text="Hello from Rapid")()
        router = OCRRouter([eng_w, eng_r])
        res = router.recognize(np.zeros((10, 10, 3), dtype=np.uint8))
        self.assertEqual(res.text, "Hello from Rapid")
        self.assertEqual(router.backend_used, "rapidocr")
        self.assertEqual(router.active_label, "RapidOCR")
        self.assertEqual(eng_w.calls, 1)
        self.assertEqual(eng_r.calls, 1)
        self.assertTrue(router.failures)
        self.assertIn("Windows OCR", router.failures[0])

    def test_router_all_fail_and_empty_router(self):
        eng_a = _stub_engine("windows", available=True, fail=True)()
        eng_b = _stub_engine("rapidocr", available=True, fail=True)()
        router = OCRRouter([eng_a, eng_b])
        with self.assertRaises(OCRError) as ctx:
            router.recognize(np.zeros((10, 10, 3), dtype=np.uint8))
        self.assertIn("OCR 인식에 실패했습니다", str(ctx.exception))
        with self.assertRaises(OCRUnavailableError):
            OCRRouter([]).recognize(np.zeros((10, 10, 3), dtype=np.uint8))

    def test_describe_and_available_backends(self):
        classes = {
            "windows": _stub_engine("windows", available=True),
            "rapidocr": _stub_engine("rapidocr", available=True),
            "tesseract": _stub_engine("tesseract", available=False),
        }
        self.assertEqual(available_ocr_backends(classes), ["windows", "rapidocr"])
        desc = describe_ocr_backends(classes)
        self.assertIn("Windows OCR", desc)
        self.assertIn("RapidOCR", desc)
        none_classes = {k: _stub_engine(k, available=False) for k in ("windows", "rapidocr", "tesseract")}
        self.assertEqual(available_ocr_backends(none_classes), [])
        self.assertIn("OCR 백엔드 없음", describe_ocr_backends(none_classes))

    def test_rapidocr_engine_parses_result(self):
        engine = RapidOCREngine()
        fake = types.ModuleType("rapidocr_onnxruntime")
        calls = {}

        class FakeRapid:
            def __call__(self, img):
                calls["shape"] = tuple(img.shape)
                return ([[[[0, 0], [10, 0], [10, 5], [0, 5]], "Hello", 0.95],
                         [[[0, 6], [10, 6], [10, 12], [0, 12]], "world", 0.85]], [0.1])

        fake.RapidOCR = FakeRapid
        with mock.patch.dict(sys.modules, {"rapidocr_onnxruntime": fake}):
            res = engine.recognize(np.zeros((20, 100, 4), dtype=np.uint8))
        self.assertEqual(res.text, "Hello world")
        self.assertAlmostEqual(res.confidence, 0.9)
        self.assertEqual(res.engine, "rapidocr")
        self.assertEqual(calls["shape"], (20, 100, 3))

        # 빈 결과
        class EmptyRapid:
            def __call__(self, img):
                return (None, [0.1])

        fake.RapidOCR = EmptyRapid
        engine2 = RapidOCREngine()
        with mock.patch.dict(sys.modules, {"rapidocr_onnxruntime": fake}):
            self.assertEqual(engine2.recognize(np.zeros((20, 100, 4), dtype=np.uint8)).text, "")

    def test_windows_ocr_winocr_route_and_lang_error(self):
        engine = WindowsOCREngine()
        fake = types.ModuleType("winocr")
        seen = {}

        def recognize_pil_sync(img, lang="en"):
            seen["mode"] = img.mode
            seen["size"] = img.size
            seen["lang"] = lang
            return {"text": "Hello from Windows OCR", "lines": []}

        fake.recognize_pil_sync = recognize_pil_sync
        with mock.patch.dict(sys.modules, {"winocr": fake}):
            res = engine.recognize(np.zeros((40, 200, 4), dtype=np.uint8), lang="en")
        self.assertEqual(res.text, "Hello from Windows OCR")
        self.assertEqual(res.engine, "windows")
        self.assertEqual(seen["mode"], "RGBA")
        self.assertEqual(seen["size"], (200, 40))

        # 언어 미설치(AssertionError) → 설치 안내가 담긴 OCRError
        def raising(img, lang="en"):
            raise AssertionError("Add-WindowsCapability ...")

        fake.recognize_pil_sync = raising
        with mock.patch.dict(sys.modules, {"winocr": fake}):
            with self.assertRaises(OCRError) as ctx:
                engine.recognize(np.zeros((40, 200, 4), dtype=np.uint8))
        self.assertIn("Windows OCR", str(ctx.exception))
        self.assertIn("OCR", str(ctx.exception))

    def test_windows_ocr_result_extraction(self):
        self.assertEqual(ocrmod._extract_winocr_text({"text": "Hi there"}), "Hi there")
        self.assertEqual(
            ocrmod._extract_winocr_text({"text": "", "lines": [{"text": "Line one"}, {"text": "Line two"}]}),
            "Line one Line two",
        )
        self.assertEqual(ocrmod._extract_winocr_text(types.SimpleNamespace(text="Obj text")), "Obj text")
        self.assertEqual(ocrmod._extract_winocr_text(None), "")

    def test_screen_capture_with_fake_mss(self):
        frame = np.zeros((40, 100, 4), dtype=np.uint8)
        frame[:, :, 0] = 7
        grabbed = {}

        class FakeShot:
            def __init__(self):
                self.bgra = frame.tobytes()
                self.width = 100
                self.height = 40

        class FakeSct:
            def grab(self, roi):
                grabbed.update(roi)
                return FakeShot()

            def close(self):
                grabbed["closed"] = True

        class FakeMSSModule:
            def mss(self):
                return FakeSct()

        cap = ScreenCapture(mss_module=FakeMSSModule())
        out = cap.capture({"left": 320, "top": 820, "width": 100, "height": 40})
        self.assertEqual(out.shape, (40, 100, 4))
        self.assertEqual(int(out[0, 0, 0]), 7)
        self.assertEqual(grabbed["left"], 320)
        self.assertEqual(grabbed["top"], 820)
        cap.close()
        self.assertTrue(grabbed["closed"])

    def test_screen_capture_errors(self):
        with self.assertRaises(OCRCaptureError) as ctx:
            ScreenCapture(mss_module=object()).capture({"left": 0, "top": 0, "width": 0, "height": 0})
        self.assertIn("자막 영역", str(ctx.exception))
        # mss 미설치 시 설치 안내
        with mock.patch.dict(sys.modules, {"mss": None}):
            with self.assertRaises(OCRCaptureError) as ctx2:
                ScreenCapture().capture({"left": 0, "top": 10, "width": 200, "height": 50})
        self.assertIn("mss", str(ctx2.exception))

    def test_preprocess_frame_grayscale_contrast_and_scale(self):
        frame = np.zeros((20, 60, 4), dtype=np.uint8)
        frame[:, :, :3] = 12
        frame[:, :, 3] = 255
        frame[5:15, 10:50, :3] = 230  # 밝은 글자 영역
        out = preprocess_frame(frame, grayscale=True, contrast=True, scale=1.0)
        self.assertEqual(out.shape, (20, 60, 3))
        self.assertEqual(out.dtype, np.uint8)
        # 흑백이므로 세 채널이 같다
        self.assertTrue(np.array_equal(out[:, :, 0], out[:, :, 1]))
        self.assertTrue(np.array_equal(out[:, :, 1], out[:, :, 2]))
        # 명암비 스트레치로 어두운 배경은 0, 밝은 글자는 255 근처
        self.assertLess(int(out[0, 0, 0]), 10)
        self.assertGreater(int(out[10, 30, 0]), 240)
        up = preprocess_frame(frame, grayscale=True, contrast=True, scale=2.0)
        self.assertEqual(up.shape, (40, 120, 3))

    def test_clean_ocr_text(self):
        self.assertEqual(clean_ocr_text("I think we should\njust leave."), "I think we should just leave.")
        self.assertEqual(clean_ocr_text("  Hello,   world!  "), "Hello, world!")
        self.assertEqual(clean_ocr_text("[Music]"), "")
        self.assertEqual(clean_ocr_text("...\n---\n"), "")
        self.assertEqual(clean_ocr_text("\u200b\n"), "")
        self.assertEqual(clean_ocr_text("a"), "")  # 한 글자 짜리 잡음
        self.assertEqual(clean_ocr_text("No."), "No.")
        self.assertEqual(clean_ocr_text(""), "")


# ---------------------------------------------------------------------------
# 11. 화면 자막 OCR 파이프라인 (캡처 → OCR → 중복 제거 → 번역 → 저장)
# ---------------------------------------------------------------------------
class _ScriptedOCR:
    """테스트용 OCR — texts 를 순서대로 돌려준다 (다하면 빈 문자열)."""

    name = "scripted"
    label = "ScriptedOCR"
    backend_used = "windows"

    def __init__(self, texts):
        self.texts = list(texts)
        self.calls = 0
        self.langs = []
        self.closed = False

    def recognize(self, image, lang=None):
        self.calls += 1
        self.langs.append(lang)
        text = self.texts.pop(0) if self.texts else ""
        return OCRResult(text=text, confidence=0.95, backend="Windows OCR", engine="windows")

    def close(self):
        self.closed = True


class _FakeCapture:
    def __init__(self):
        self.rois = []
        self.closed = False

    def capture(self, roi):
        self.rois.append(dict(roi))
        return np.full((140, 1280, 4), 30, dtype=np.uint8)

    def close(self):
        self.closed = True


class OcrPipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = StudyStore(Path(self.tmp.name) / "study.db")

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def _cfg(self, **kw):
        base = dict(capture_mode=MODE_OCR, auto_save_subtitles=True, ocr_backend="auto",
                    ocr_interval_sec=0.15, ocr_left=320, ocr_top=820, ocr_width=1280, ocr_height=140)
        base.update(kw)
        return AppConfig(**base)

    def _service(self):
        svc = mock.MagicMock()
        svc.translate_with_info.return_value = {"text": "한국어 번역", "engine": "ollama",
                                                 "fallback": False, "error": "", "cached": False}
        svc.analyze.return_value = {"backend": "free_local", "vocab": [], "summary_ko": "한국어 번역"}
        return svc

    def test_run_once_dedupe_hallucination_language_and_autosave(self):
        svc = self._service()
        cap = _FakeCapture()
        ocr = _ScriptedOCR([
            "Hello world",          # 새 문장 → 결과
            "Hello world",          # 같은 프레임 → 중복 무시
            "",                     # 자막 사라짐
            "Hello  world!",        # 공백·문장부호만 다름 → 중복 무시
            "Thanks for watching",  # 환각 문구 무시
            "안녕하세요 반갑습니다",   # 영어 자리에 한글 → 무시
            "I think we should\njust leave.",  # 2줄 자막 → 합쳐서 새 문장
            "Second clean sentence.",          # 새 문장
        ])
        results, errors, statuses = [], [], []
        pipe = OcrSubtitlePipeline(
            self._cfg(), service=svc, store=self.store,
            on_status=statuses.append, on_result=results.append, on_error=errors.append,
            capture_factory=lambda: cap, ocr_factory=lambda **kw: ocr,
        )
        # 1) 새 문장
        r1 = pipe.run_once()
        self.assertIsNotNone(r1)
        self.assertEqual(r1["english"], "Hello world")
        self.assertEqual(r1["korean"], "한국어 번역")
        self.assertEqual(r1["mode"], "ocr")
        self.assertEqual(r1["source"], "OCR")
        self.assertEqual(r1["ocr_backend"], "Windows OCR")
        self.assertTrue(r1["saved"])
        # 2)~6) 무시
        for _ in range(5):
            self.assertIsNone(pipe.run_once())
        # 7) 줄바꿈 합침 + 새 문장
        r7 = pipe.run_once()
        self.assertIsNotNone(r7)
        self.assertEqual(r7["english"], "I think we should just leave.")
        # 8) 새 문장
        r8 = pipe.run_once()
        self.assertEqual(r8["english"], "Second clean sentence.")

        self.assertEqual(svc.translate_with_info.call_count, 3)
        self.assertEqual(pipe.frames_seen, 8)
        self.assertEqual(pipe.duplicates_skipped, 2)
        self.assertEqual([r["english"] for r in results], ["Hello world", "I think we should just leave.", "Second clean sentence."])
        self.assertEqual(errors, [])
        self.assertEqual(cap.rois[0], {"left": 320, "top": 820, "width": 1280, "height": 140})
        self.assertEqual(ocr.langs[0], "en")
        # 자동 저장: source='OCR' 로 3개 저장
        rows = self.store.list_sentences()
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(r["source"] == "OCR" for r in rows))

    def test_run_once_without_roi_raises(self):
        svc = self._service()
        pipe = OcrSubtitlePipeline(self._cfg(ocr_width=0, ocr_height=0), service=svc,
                                   capture_factory=_FakeCapture, ocr_factory=lambda **kw: _ScriptedOCR([]))
        with self.assertRaises(OCRError):
            pipe.run_once()

    def test_start_without_roi_emits_error_and_not_running(self):
        svc = self._service()
        errors = []
        pipe = OcrSubtitlePipeline(self._cfg(ocr_width=0, ocr_height=0), service=svc,
                                   on_error=errors.append,
                                   capture_factory=_FakeCapture, ocr_factory=lambda **kw: _ScriptedOCR([]))
        pipe.start()
        self.assertFalse(pipe.is_running)
        self.assertTrue(errors)
        self.assertIn("자막 영역", errors[0])

    def test_start_with_unavailable_ocr_emits_hint(self):
        svc = self._service()
        errors = []

        def boom(**kw):
            raise OCRUnavailableError(ocrmod.OCR_INSTALL_HINT)

        pipe = OcrSubtitlePipeline(self._cfg(), service=svc, on_error=errors.append,
                                   capture_factory=_FakeCapture, ocr_factory=boom)
        pipe.start()
        self.assertFalse(pipe.is_running)
        self.assertTrue(errors)
        self.assertIn("rapidocr-onnxruntime" if sys.platform == "darwin" else "winocr", errors[0])

    def test_threaded_ocr_loop_and_analysis(self):
        svc = self._service()
        cap = _FakeCapture()
        ocr = _ScriptedOCR(["First OCR line."] + ["First OCR line."] * 50)
        results, statuses, analyses = [], [], []
        done = threading.Event()

        def on_result(r):
            results.append(r)
            done.set()

        pipe = OcrSubtitlePipeline(
            self._cfg(ocr_interval_sec=0.15), service=svc, store=self.store,
            on_status=statuses.append, on_result=on_result, on_error=lambda m: None,
            on_analysis=analyses.append,
            capture_factory=lambda: cap, ocr_factory=lambda **kw: ocr,
        )
        pipe.start()
        self.assertTrue(pipe.is_running)
        self.assertTrue(done.wait(timeout=3.0))
        self.assertTrue(pipe.request_analysis("First OCR line.", "한국어 번역"))
        deadline = time.time() + 3.0
        while time.time() < deadline and not analyses:
            time.sleep(0.02)
        pipe.stop()
        self.assertFalse(pipe.is_running)
        self.assertTrue(cap.closed)
        self.assertTrue(ocr.closed)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["english"], "First OCR line.")
        self.assertTrue(any("화면 자막 OCR 캡처 중" in s for s in statuses))
        self.assertTrue(any("정지" in s for s in statuses))
        self.assertEqual(len(analyses), 1)
        self.assertEqual(analyses[0]["analysis"]["backend"], "free_local")


# ---------------------------------------------------------------------------
# 12. 패키징 문서 · setup.bat (Python 3.12 직접 경로 폴백 · OCR 안내)
# ---------------------------------------------------------------------------
class OCRPackagingTests(unittest.TestCase):
    def test_setup_bat_python312_direct_path_fallback(self):
        setup = (ROOT / "setup.bat").read_text(encoding="utf-8")
        path312 = r"C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python312\python.exe"
        self.assertIn(path312, setup)
        self.assertIn(r"Python311\python.exe", setup)
        self.assertIn(r"Python310\python.exe", setup)
        # 직접 경로 확인이 실패 안내보다 먼저 나와야 한다
        self.assertLess(setup.index(path312), setup.index("찾지 못했습니다"))
        # 설치 확인에 mss 포함 · winocr 선택 설치는 실패해도 계속 진행
        self.assertIn("faster_whisper, mss", setup)
        self.assertIn("winocr", setup)
        self.assertIn(">nul 2>nul", setup)

    def test_requirements_add_mss_and_document_ocr(self):
        req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        low = req.lower()
        self.assertIn("mss>=9.0", low)
        self.assertIn("pillow>=10.0", low)
        self.assertIn("winocr", low)
        self.assertIn("rapidocr-onnxruntime", low)
        # 필수 설치를 막지 않도록 OCR 엔진은 주석으로만 안내 (실제 패키지 줄 아님)
        for line in req.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            self.assertNotIn("winocr", s.lower())
            self.assertNotIn("rapidocr", s.lower())

    def test_readme_documents_ocr_mode_and_cublas_fix(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for topic in ("화면 자막 OCR", "자막 영역 지정", "하드웨어 가속", "cublas64_12.dll",
                      "winocr", "rapidocr-onnxruntime", "capture_mode", "ocr_left",
                      "ocr_interval_sec", "CPU(int8)"):
            self.assertIn(topic, readme, topic)

    def test_ui_source_has_ocr_controls_and_region_selector(self):
        ui = (ROOT / "app" / "ui_main.py").read_text(encoding="utf-8")
        for token in ("class RegionSelector", "화면 자막 OCR (고속 · 자막 켜짐용)", "음성 인식 (STT)",
                      "자막 영역 지정", "OCR 엔진", "OcrSubtitlePipeline"):
            self.assertIn(token, ui, token)


if __name__ == "__main__":
    unittest.main(verbosity=2)
