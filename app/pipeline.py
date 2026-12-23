"""실시간 자막 파이프라인 (두 가지 방식).

1) SubtitlePipeline — 음성 인식(STT) 모드
   컴퓨터 소리 또는 마이크 → VAD → Whisper STT → 중복 제거 → 번역 → 콜백.
   스레드: 캡처(레코더 내부) / STT / 분석

2) OcrSubtitlePipeline — 화면 자막 OCR 모드 (고속 · 자막 켜짐용)
   mss 영역 캡처 → 무료 로컬 OCR → 중복 제거 → 번역 → 콜백.
   스레드: OCR / 분석

Qt 에 의존하지 않는다. UI 는 콜백에서 Qt 시그널을 emit 해 메인 스레드로 넘긴다.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from datetime import datetime
from typing import Any, Callable, Dict, Optional

import numpy as np

from .audio_capture import LoopbackRecorder, recorder_for
from .config import AppConfig, OCR_INTERVAL_MAX, OCR_INTERVAL_MIN, ocr_roi
from .ocr_engine import (
    BACKEND_DISPLAY,
    OCRError,
    OCRUnavailableError,
    PREPROCESS_SCALE,
    ScreenCapture,
    clean_ocr_text,
    create_ocr_engine,
    preprocess_frame,
)
from .stt_engine import STTError, WhisperSTT
from .textutil import DedupeFilter, is_hallucination, looks_like_wrong_language, speech_language
from .translator import TranslationService
from .vad import VADConfig

logger = logging.getLogger(__name__)


class SubtitlePipeline:
    mode = "stt"

    def __init__(
        self,
        config: AppConfig,
        service: Optional[TranslationService] = None,
        store: Any = None,
        on_status: Optional[Callable[[str], None]] = None,
        on_result: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
        on_analysis: Optional[Callable[[Dict[str, Any]], None]] = None,
        recorder_factory: Optional[Callable[..., LoopbackRecorder]] = None,
        stt_factory: Optional[Callable[..., WhisperSTT]] = None,
    ):
        self.config = config.copy()
        self.on_preview = None
        self.service = service
        self.store = store
        self.on_status = on_status
        self.on_result = on_result
        self.on_error = on_error
        self.on_analysis = on_analysis
        self._recorder_factory = recorder_factory or recorder_for(config.audio_source)
        self._stt_factory = stt_factory or WhisperSTT
        self._recorder: Optional[LoopbackRecorder] = None
        self._stt: Optional[WhisperSTT] = None
        self._audio_q: "queue.Queue[Any]" = queue.Queue(maxsize=4)
        self._analysis_q: "queue.Queue[Any]" = queue.Queue()
        self._stop = threading.Event()
        self._threads: Dict[str, threading.Thread] = {}
        self._capture_started = False

    # ------------------------------------------------------------------ 상태
    @property
    def is_running(self) -> bool:
        return self._capture_started and not self._stop.is_set()

    def _emit_status(self, msg: str) -> None:
        logger.info(msg)
        if self.on_status:
            try:
                self.on_status(msg)
            except Exception:
                logger.exception("on_status callback failed")

    def _emit_error(self, msg: str) -> None:
        logger.error(msg)
        if self.on_error:
            try:
                self.on_error(msg)
            except Exception:
                logger.exception("on_error callback failed")

    # ------------------------------------------------------------------ 시작/정지
    def start(self) -> None:
        if self.is_running:
            return
        cfg = self.config
        self._stop.clear()
        self._audio_q = queue.Queue(maxsize=4)
        self._analysis_q = queue.Queue()
        if self.service is None:
            self.service = TranslationService(cfg)

        vad_cfg = VADConfig(
            sample_rate=48000,
            min_chunk_sec=cfg.chunk_min_sec,
            max_chunk_sec=cfg.chunk_max_sec,
            silence_end_sec=max(0.15, cfg.vad_silence_ms / 1000.0),
            sensitivity=cfg.vad_sensitivity,
        )

        def _chunk_cb(chunk: np.ndarray, sr: int) -> None:
            if self._stop.is_set():
                return
            item = (chunk, sr, time.monotonic())
            try:
                self._audio_q.put_nowait(item)
            except queue.Full:
                # 밀린 조각은 버리고 가장 최근 것만 유지
                try:
                    self._audio_q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._audio_q.put_nowait(item)
                    self._emit_status("처리가 늦어 가장 오래된 음성 구간을 건너뛰었습니다.")
                except queue.Full:
                    pass

        self._recorder = self._recorder_factory(
            device_name=cfg.microphone_name if cfg.audio_source == "mic" else cfg.audio_device_name,
            vad_config=vad_cfg,
            on_chunk=_chunk_cb,
            on_error=self._capture_failed,
            on_started=self._on_audio_started,
        )

        self._stt = self._stt_factory(
            model_size=cfg.whisper_model,
            device=cfg.whisper_device,
            language=cfg.whisper_language,
            beam_size=cfg.stt_beam_size,
            status_cb=self._emit_status,
        )

        self._threads = {}
        t_stt = threading.Thread(target=self._stt_loop, name="DualSub-STT", daemon=True)
        t_an = threading.Thread(target=self._analysis_loop, name="DualSub-Analysis", daemon=True)
        t_stt.start()
        t_an.start()
        self._threads["stt"] = t_stt
        self._threads["analysis"] = t_an

        self._capture_started = True
        self._emit_status("오디오 캡처를 시작합니다…")
        self._recorder.start()

    def _capture_failed(self, message: str) -> None:
        if not self._stop.is_set():
            self._stop.set()
            self._capture_started = False
            self._emit_error(message)

    def _on_audio_started(self, info: Dict[str, Any]) -> None:
        name = info.get("name", "")
        sr = info.get("sample_rate", "")
        self._emit_status(f"오디오 캡처 중: {name} ({sr} Hz)")

    def stop(self) -> None:
        self._capture_started = False
        self._stop.set()
        if isinstance(self.service, TranslationService):
            self.service.revoke()
        rec = self._recorder
        if rec is not None:
            try:
                rec.stop()
            except Exception:
                logger.exception("recorder stop failed")
        try:
            self._audio_q.put_nowait(None)
        except queue.Full:
            pass
        try:
            self._analysis_q.put_nowait(None)
        except Exception:
            pass
        for t in self._threads.values():
            if t is not None and t.is_alive() and t is not threading.current_thread():
                t.join(timeout=0.15)
        self._threads = {}
        self._emit_status("정지했습니다.")

    # ------------------------------------------------------------------ STT + 번역 루프
    def _stt_loop(self) -> None:
        assert self.service is not None and self._stt is not None
        previous = None
        previous_at = 0.0
        while True:
            try:
                item = self._audio_q.get(timeout=0.2)
            except queue.Empty:
                if self._stop.is_set():
                    break
                continue
            if item is None:
                break
            if self._stop.is_set():
                break
            chunk, sr, queued = item
            if time.monotonic() - queued > 6:
                self._emit_status("6초 넘게 대기한 음성은 건너뛰고 최신 구간부터 처리합니다.")
                continue
            try:
                original = self._stt.transcribe(chunk, sr)
            except STTError as exc:
                self._emit_error(str(exc))
                continue
            except Exception as exc:  # 예상 못한 오류에도 스레드는 살아 있게
                logger.exception("stt loop error")
                self._emit_error(f"음성 인식 오류: {type(exc).__name__}: {exc}")
                continue
            if not original or self._stop.is_set():
                continue
            lang = speech_language(original, self.config.whisper_language,
                                   getattr(self._stt, "detected_language", ""))
            if not lang:
                self._emit_status("언어 판별이 어렵습니다. 한국어 또는 영어를 선택하세요.")
                continue
            # Near matches are useful for flickering OCR, but can hide spoken corrections.
            key = (lang, " ".join(original.casefold().split()))
            if key == previous and queued - previous_at < 2.0:
                continue
            result = self._emit_subtitle(original, source_lang=lang, started=queued)
            if result.get("translation") or result.get("original_only"):
                previous, previous_at = key, queued
            else:
                previous = None  # allow a spoken retry after a failed request

    def _emit_subtitle(self, original: str, save_source: str = "auto",
                       extra: Optional[Dict[str, Any]] = None, *, source_lang: str = "en",
                       started: Optional[float] = None) -> Dict[str, Any]:
        """표시 순서는 원문 우선, 학습장 컬럼은 항상 영어/한국어 순서."""
        assert self.service is not None
        started = started if started is not None else time.monotonic()
        if self._stop.is_set():
            return {}
        if self.on_preview:
            self.on_preview({"original": original, "source_lang": source_lang})
        try:
            info = self.service.translate_with_info(original, source_lang=source_lang)
        except Exception as exc:
            info = {"error": f"번역 실패 ({type(exc).__name__})"}
        if self._stop.is_set():
            return {}
        translation = info.get("text", "")
        english, korean = (translation, original) if source_lang == "ko" else (original, translation)
        result: Dict[str, Any] = {
            "source_lang": source_lang,
            "target_lang": "en" if source_lang == "ko" else "ko",
            "original": original,
            "translation": translation,
            "latency": time.monotonic() - started,
            "english": english,
            "korean": korean,
            "engine": info.get("engine", ""),
            "fallback": bool(info.get("fallback")),
            "error": info.get("error", ""),
            "original_only": bool(info.get("original_only")),
            "ts": datetime.now().isoformat(timespec="seconds"),
            "saved": False,
            "mode": self.mode,
        }
        if extra:
            result.update(extra)
        if info.get("error") and not result["original_only"]:
            self._emit_error(f"번역 안내: {info['error']}")
        if english and self.config.auto_save_subtitles and self.store is not None:
            try:
                self.store.add_sentence(english, korean, source=save_source)
                result["saved"] = True
            except Exception:
                logger.exception("auto save failed")
        if self.on_result:
            try:
                self.on_result(result)
            except Exception:
                logger.exception("on_result callback failed")
        return result

    # ------------------------------------------------------------------ 표현 분석 루프
    def request_analysis(self, english: str, korean: str = "") -> bool:
        """현재 문장의 표현 분석을 백그라운드 스레드에 요청한다."""
        if not english.strip():
            return False
        if not self.is_running:
            return False
        self._analysis_q.put({"english": english.strip(), "korean": (korean or "").strip()})
        return True

    def _analysis_loop(self) -> None:
        while True:
            try:
                req = self._analysis_q.get(timeout=0.2)
            except queue.Empty:
                if self._stop.is_set():
                    break
                continue
            if req is None:
                break
            if self._stop.is_set():
                break
            try:
                assert self.service is not None
                analysis = self.service.analyze(req["english"], req.get("korean", ""))
                if self.on_analysis:
                    self.on_analysis({
                        "english": req["english"],
                        "korean": req.get("korean", ""),
                        "analysis": analysis,
                    })
            except Exception as exc:
                logger.exception("analysis loop error")
                self._emit_error(f"표현 분석 오류: {type(exc).__name__}: {exc}")


class OcrSubtitlePipeline(SubtitlePipeline):
    """화면 자막 OCR 모드 파이프라인: mss 영역 캡처 → 무료 OCR → 중복 제거 → 번역 → 콜백.

    - config.capture_mode == 'ocr' 일 때 UI 가 선택한다.
    - 기존 SubtitlePipeline 의 분석 스레드·request_analysis 를 그대로 재사용한다.
    - 자동 저장은 source='OCR' 로 저장한다 (기존 스키마·복습 퀴즈 그대로 호환).
    """

    mode = "ocr"

    def __init__(
        self,
        config: AppConfig,
        service: Optional[TranslationService] = None,
        store: Any = None,
        on_status: Optional[Callable[[str], None]] = None,
        on_result: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
        on_analysis: Optional[Callable[[Dict[str, Any]], None]] = None,
        capture_factory: Optional[Callable[[], Any]] = None,
        ocr_factory: Optional[Callable[..., Any]] = None,
    ):
        super().__init__(
            config, service=service, store=store, on_status=on_status,
            on_result=on_result, on_error=on_error, on_analysis=on_analysis,
        )
        self._dedupe = DedupeFilter(window=3, threshold=0.88)
        self._capture_factory = capture_factory or ScreenCapture
        self._ocr_factory = ocr_factory or create_ocr_engine
        self._capture = None
        self._ocr = None
        self._last_used_backend = ""
        self._last_error_at = 0.0
        self.frames_seen = 0
        self.duplicates_skipped = 0
        self.last_ocr_text = ""

    # ------------------------------------------------------------------ 시작/정지
    def start(self) -> None:
        if self.is_running:
            return
        cfg = self.config
        if ocr_roi(cfg) is None:
            self._emit_error(
                "자막 영역이 지정되지 않았습니다. ① 실시간 자막 탭의 [🎯 자막 영역 지정]을 먼저 눌러 주세요."
            )
            return
        self._stop.clear()
        self._dedupe.reset()
        self._analysis_q = queue.Queue()
        self.frames_seen = 0
        self.duplicates_skipped = 0
        self._last_used_backend = ""
        self._last_error_at = 0.0
        if self.service is None:
            self.service = TranslationService(cfg)
        self._capture = self._capture_factory()
        try:
            self._ocr = self._ocr_factory(backend=cfg.ocr_backend, lang=cfg.source_lang or "en")
        except Exception as exc:
            self._capture = None
            self._emit_error(str(exc))
            return

        self._threads = {}
        t_ocr = threading.Thread(target=self._ocr_loop, name="DualSub-OCR", daemon=True)
        t_an = threading.Thread(target=self._analysis_loop, name="DualSub-OCR-Analysis", daemon=True)
        self._capture_started = True
        t_ocr.start()
        t_an.start()
        self._threads["ocr"] = t_ocr
        self._threads["analysis"] = t_an

    def stop(self) -> None:
        self._capture_started = False
        self._stop.set()
        if isinstance(self.service, TranslationService):
            self.service.revoke()
        cap = self._capture
        if cap is not None:
            try:
                cap.close()
            except Exception:
                logger.exception("screen capture close failed")
        ocr = self._ocr
        if ocr is not None:
            try:
                ocr.close()
            except Exception:
                logger.exception("ocr close failed")
        try:
            self._analysis_q.put_nowait(None)
        except Exception:
            pass
        for t in self._threads.values():
            if t is not None and t.is_alive() and t is not threading.current_thread():
                t.join(timeout=0.15)
        self._threads = {}
        self._capture = None
        self._ocr = None
        self._emit_status("정지했습니다.")

    # ------------------------------------------------------------------ OCR 루프
    def _backend_label(self) -> str:
        ocr = self._ocr
        if ocr is None:
            return ""
        label = getattr(ocr, "active_label", None) or getattr(ocr, "label", "") or getattr(ocr, "name", "")
        return BACKEND_DISPLAY.get(str(label), str(label))

    def run_once(self) -> Optional[Dict[str, Any]]:
        """한 프레임을 캡처·OCR·번역해 결과를 돌려준다 (새 자막이 없으면 None)."""
        cfg = self.config
        roi = ocr_roi(cfg)
        if roi is None:
            raise OCRError("자막 영역이 지정되지 않았습니다. [🎯 자막 영역 지정]을 먼저 눌러 주세요.")
        if self._capture is None:
            self._capture = self._capture_factory()
        if self._ocr is None:
            self._ocr = self._ocr_factory(backend=cfg.ocr_backend, lang=cfg.source_lang or "en")
        if self.service is None:
            self.service = TranslationService(cfg)

        frame = self._capture.capture(roi)
        self.frames_seen += 1
        processed = preprocess_frame(frame, grayscale=True, contrast=True, scale=PREPROCESS_SCALE)
        res = self._ocr.recognize(processed, lang=cfg.source_lang or "en")
        raw_text = res.text if hasattr(res, "text") else (res if isinstance(res, str) else "")
        text = clean_ocr_text(raw_text)
        if not text:
            return None
        # 기존 STT 필터 재사용: 환각 문구·영어 자리에 다른 문자 오인식 무시
        if is_hallucination(text) or looks_like_wrong_language(text, expect_english=True):
            return None
        self.last_ocr_text = text
        if not self._dedupe.accept(text):
            self.duplicates_skipped += 1
            logger.debug("중복 OCR 자막 무시")
            return None

        backend_key = str(getattr(self._ocr, "backend_used", "") or getattr(self._ocr, "name", ""))
        extra: Dict[str, Any] = {"source": "OCR"}
        if backend_key in BACKEND_DISPLAY:
            extra["ocr_backend"] = BACKEND_DISPLAY[backend_key]
        return self._emit_subtitle(text, save_source="OCR", extra=extra)

    def _ocr_loop(self) -> None:
        assert self._ocr is not None
        cfg = self.config
        interval = max(OCR_INTERVAL_MIN, min(OCR_INTERVAL_MAX, float(cfg.ocr_interval_sec)))
        self._emit_status(
            f"화면 자막 OCR 캡처 중: {cfg.ocr_left},{cfg.ocr_top} ({cfg.ocr_width}×{cfg.ocr_height})"
            f" · {interval:.2f}초 간격 · {self._backend_label()} — 영어 자막을 켜 두세요."
        )
        consecutive_errors = 0
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                self.run_once()
                consecutive_errors = 0
                used = self._backend_label()
                if used and used != self._last_used_backend:
                    self._last_used_backend = used
                    if self.frames_seen > 1:
                        self._emit_status(f"화면 자막 OCR 캡처 중 — OCR 엔진: {used}")
            except OCRUnavailableError as exc:
                self._capture_failed(str(exc))
                break
            except Exception as exc:
                consecutive_errors += 1
                now = time.monotonic()
                # 캡처 실패가 이어져도 2초에 한 번만 안내한다 (상태 표시 도배 방지)
                if now - self._last_error_at >= 2.0:
                    self._last_error_at = now
                    if isinstance(exc, OCRError):
                        self._emit_error(str(exc))
                    else:
                        logger.exception("ocr loop error")
                        self._emit_error(f"화면 OCR 오류: {type(exc).__name__}: {exc}")
            # 고정 간격 유지: 인식이 빠르면(Windows OCR) 남은 시간만큼 쉬고,
            # 인식이 간격보다 오래 걸리면(RapidOCR 폴백 등) 최소 20ms 만 쉬고 바로 다음 프레임으로
            elapsed = time.monotonic() - started
            self._stop.wait(max(interval - elapsed, 0.02))
        if self._stop.is_set():
            logger.info("OCR loop stopped (frames=%d, dup=%d, errors=%d)",
                        self.frames_seen, self.duplicates_skipped, consecutive_errors)
