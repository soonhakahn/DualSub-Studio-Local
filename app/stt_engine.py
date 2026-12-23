"""faster-whisper 로컬 음성 인식 래퍼 (완전 무료, 오프라인 동작).

- 앱 데이터 폴더에 미리 준비한 모델만 사용한다.
- 장치 auto: NVIDIA GPU(CUDA)를 사용할 수 있으면 쓰고, 없거나 실패하면 CPU(int8)로 자동 전환.
- Qt 의존 없음 → 리눅스에서 단위 테스트 가능 (faster_whisper import 는 지연 실행).
"""
from __future__ import annotations

import logging
import threading
import sys
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .config import models_dir, WHISPER_MODELS
from .textutil import clean_subtitle, is_hallucination, looks_like_wrong_language

logger = logging.getLogger(__name__)

IS_MAC = sys.platform == "darwin"
TARGET_SAMPLE_RATE = 16000


def whisper_ready(size: str) -> bool:
    """Check the same local HF snapshot used by faster-whisper before opening a device."""
    if size not in WHISPER_MODELS:
        return False
    repo = models_dir() / f"models--Systran--faster-whisper-{size}"
    try:
        revision = (repo / "refs" / "main").read_text().strip()
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            return False
        snapshot = repo / "snapshots" / revision
        return all((snapshot / name).is_file() and (snapshot / name).stat().st_size > 0
                   for name in ("model.bin", "tokenizer.json", "config.json", "vocabulary.txt"))
    except (OSError, UnicodeError):
        return False


class STTError(RuntimeError):
    pass


# CUDA 전사 시 실제로 자주 나는 런타임 오류 키워드
#   예) RuntimeError: Library cublas64_12.dll is not found or cannot be loaded
_CUDA_RUNTIME_KEYWORDS = ("cublas", "cudnn", "cuda", "dll")


def is_cuda_runtime_error(error: BaseException | str) -> bool:
    """CUDA/cuBLAS/cuDNN 라이브러리 문제로 transcribe() 가 실패한 오류인지 판별한다."""
    text = str(error or "").lower()
    return any(k in text for k in _CUDA_RUNTIME_KEYWORDS)


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """선형 보간으로 리샘플링한다 (48k → 16k). Whisper 입력용."""
    if audio is None or len(audio) == 0:
        return np.zeros(0, dtype=np.float32)
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if int(orig_sr) == int(target_sr):
        return x.copy()
    duration = len(x) / float(orig_sr)
    n_out = max(1, int(round(duration * target_sr)))
    if len(x) == 1:
        return np.full(n_out, x[0], dtype=np.float32)
    xp = np.linspace(0.0, 1.0, num=len(x), endpoint=False)
    fp = x
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    out = np.interp(x_new, xp, fp).astype(np.float32)
    return out


class WhisperSTT:
    """faster-whisper 모델을 지연 로드하고 조각 오디오를 텍스트로 바꾼다."""

    # cublas/cudnn DLL 누락은 PC(런타임) 문제라, 한 번 확인되면 같은 실행 중의
    # 뒤따르는 인스턴스(정지 후 재시작 등)도 CUDA 를 다시 시도하지 않고 CPU(int8)로 바로 시작한다.
    _cuda_runtime_failed = False

    @classmethod
    def reset_runtime_flags(cls) -> None:
        """테스트용: CUDA 런타임 실패 기억을 초기화한다."""
        cls._cuda_runtime_failed = False

    def __init__(
        self,
        model_size: str = "base",
        device: str = "auto",
        language: str = "en",
        download_root: Optional[Path] = None,
        status_cb: Optional[Callable[[str], None]] = None,
        beam_size: int = 3,
    ):
        self.model_size = model_size or "base"
        self.device = device or "auto"
        self.language = (language or "en").strip()
        self.download_root = Path(download_root) if download_root else models_dir()
        self.status_cb = status_cb
        self.detected_language = ""
        self.beam_size = max(1, min(5, int(beam_size)))
        self._model = None
        self._lock = threading.Lock()
        self.device_in_use = ""
        self._force_cpu = False

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _status(self, message: str) -> None:
        logger.info(message)
        if self.status_cb:
            try:
                self.status_cb(message)
            except Exception:
                pass

    def ensure_loaded(self):
        """저장된 모델만 로드한다."""
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from faster_whisper import WhisperModel  # type: ignore
            except Exception as exc:
                raise STTError(
                    "faster-whisper 가 설치되어 있지 않습니다. README의 OS별 설치 방법을 확인하세요. "
                    f"({exc})"
                ) from exc

            self.download_root.mkdir(parents=True, exist_ok=True)
            device = "cpu" if IS_MAC else self.device
            if device == "auto":
                device = self._detect_device()
            if device == "cuda" and (self._cuda_runtime_failed or self._force_cpu):
                # 이전 transcribe() 에서 cublas/cudnn 런타임 오류가 확인됨 → CPU(int8) 유지
                device = "cpu"

            attempts = []
            if device == "cuda":
                attempts.append(("cuda", "float16"))
                attempts.append(("cpu", "int8"))
            else:
                attempts.append(("cpu", "int8"))

            last_error: Optional[Exception] = None
            for dev, compute_type in attempts:
                try:
                    self._status(f"저장된 Whisper 모델 '{self.model_size}' 준비 중…")
                    model = WhisperModel(
                        self.model_size,
                        device=dev,
                        compute_type=compute_type,
                        download_root=str(self.download_root),
                        local_files_only=True,
                    )
                    self._model = model
                    self.device_in_use = dev
                    if dev != self.device and self.device != "auto":
                        self._status(f"요청한 장치({self.device})를 쓸 수 없어 {dev} 로 실행합니다.")
                    self._status(f"Whisper 모델 '{self.model_size}' 준비 완료 ({dev}, {compute_type})")
                    return model
                except Exception as exc:  # CUDA DLL 누락 등
                    last_error = exc
                    logger.warning("WhisperModel load failed on %s/%s: %s", dev, compute_type, exc)
            raise STTError(
                f"오프라인 모드에서 Whisper '{self.model_size}' 모델을 열지 못했습니다. "
                "저장된 모델을 확인하세요. 자동 다운로드는 꺼져 있습니다."
            ) from last_error

    @staticmethod
    def _detect_device() -> str:
        if IS_MAC:
            return "cpu"
        try:
            import ctranslate2  # type: ignore

            if ctranslate2.get_cuda_device_count() > 0:
                return "cuda"
        except Exception:
            pass
        return "cpu"

    def _transcribe_with_model(self, model, x: np.ndarray, lang: Optional[str]) -> str:
        """로드된 모델로 한 조각을 전사해 문자열로 합친다."""
        segments, _info = model.transcribe(
            x,
            language=lang,
            task="transcribe",
            beam_size=self.beam_size,
            best_of=self.beam_size,
            temperature=[0.0, 0.2, 0.4],
            condition_on_previous_text=False,  # 반복 환각 방지
            vad_filter=False,                  # 앞단 VADChunker 가 이미 말 구간만 잘라 줌
            without_timestamps=True,
            no_speech_threshold=0.6,
        )
        self.detected_language = lang or getattr(_info, "language", "") or ""
        parts = []
        for seg in segments:
            text = (getattr(seg, "text", "") or "").strip()
            if text:
                parts.append(text)
        return " ".join(parts)

    def _fallback_to_cpu(self):
        """CUDA(cublas/cudnn) 런타임 오류 시 모델을 비우고 CPU(int8)로 다시 로드한다."""
        self._status(
            "CUDA 라이브러리(cublas64_12.dll)를 찾을 수 없어 CPU(int8) 모드로 자동 전환합니다"
        )
        WhisperSTT._cuda_runtime_failed = True
        self._force_cpu = True
        self.device_in_use = "cpu"
        with self._lock:
            self._model = None
        return self.ensure_loaded()

    def transcribe(self, audio: np.ndarray, sample_rate: int = 48000) -> str:
        """float32 모노 오디오 조각을 원문으로 바꾼다. 실패하면 STTError.

        CUDA 로딩은 됐더라도 transcribe() 에서 cublas64_12.dll / cudnn 등 CUDA 런타임 오류가
        나면 자동으로 CPU(int8) 모델을 다시 로드해 같은 오디오 조각을 한 번 더 인식한다.
        (이후 ensure_loaded() 는 CPU(int8)를 유지한다.)
        """
        model = self.ensure_loaded()
        x = resample_audio(audio, sample_rate, TARGET_SAMPLE_RATE)
        if x.size == 0:
            return ""
        lang = None if self.language.lower() in ("auto", "") else self.language
        try:
            raw_text = self._transcribe_with_model(model, x, lang)
        except Exception as exc:
            if not (self.device_in_use == "cuda" and is_cuda_runtime_error(exc)):
                raise STTError(f"음성 인식 중 오류: {type(exc).__name__}: {exc}") from exc
            # --- CUDA/cuBLAS/cuDNN 런타임 오류 → CPU(int8) 자동 전환 후 같은 조각 재시도
            logger.warning("CUDA transcribe failed (%s) — switching to CPU(int8)", exc)
            try:
                model = self._fallback_to_cpu()
                raw_text = self._transcribe_with_model(model, x, lang)
            except STTError:
                raise
            except Exception as exc2:
                raise STTError(
                    "CPU(int8) 모드로 전환했지만 음성 인식에 실패했습니다: "
                    f"{type(exc2).__name__}: {exc2}"
                ) from exc2

        text = clean_subtitle(raw_text)
        if not text:
            return ""
        if is_hallucination(text) and text.lower().strip(" .!?") not in {"thank you", "thanks", "bye", "yeah"}:
            return ""
        if looks_like_wrong_language(text, expect_english=(lang == "en")):
            # 영어 고정 모드인데 한자·한글이 나오는 건 대부분 잡음 오인식이다.
            return ""
        return text
