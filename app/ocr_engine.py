"""화면 자막 OCR 엔진 (100% 무료 · 로컬).

지원 백엔드 (전부 무료, API 키·결제 없음)
  1) Windows OCR : Windows 10/11 기본 OCR(Windows.Media.Ocr) — `winocr`(우선) 또는 `winsdk`
  2) RapidOCR    : `rapidocr-onnxruntime` (오프라인 ONNX, 가벼운 로컬 모델)
  3) Tesseract   : `pytesseract` (Tesseract 본체가 설치되어 있으면 자동 폴백)

화면 캡처는 `mss` 를 사용한다 (없으면 설치 안내와 함께 OCRCaptureError).

- Qt 의존 없음 → 리눅스에서 단위 테스트 가능 (무거운 패키지는 지연 import).
- 전처리(`preprocess_frame`)는 자막 글자를 읽기 좋게 흑백 + 명암비 강조(선택적 확대)만 한다.
"""
from __future__ import annotations

import asyncio
import importlib.util
import logging
import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .textutil import clean_subtitle, normalize_text

logger = logging.getLogger(__name__)

OCR_INSTALL_HINT = (
    "무료 OCR 백엔드를 찾지 못했습니다. 명령 창에서 "
    "`.venv\\Scripts\\python.exe -m pip install winocr` (Windows 기본 OCR · 가볍고 빠름) 또는 "
    "`.venv\\Scripts\\python.exe -m pip install rapidocr-onnxruntime` (오프라인 ONNX · 설치 용량 큼) "
    "를 실행한 뒤 다시 시도하세요."
)
MSS_INSTALL_HINT = (
    "화면 캡처 라이브러리(mss)가 설치되어 있지 않습니다. "
    "`.venv\\Scripts\\python.exe -m pip install mss` 를 실행하거나 setup.bat 을 다시 실행하세요."
)

if sys.platform == "darwin":
    OCR_INSTALL_HINT = "OCR 백엔드 없음 — Mac 화면 OCR에는 rapidocr-onnxruntime 또는 Tesseract가 별도로 필요합니다. 음성 인식은 그대로 사용할 수 있습니다."
    MSS_INSTALL_HINT = "화면 캡처 라이브러리(mss)가 없습니다. README의 Mac 준비 절차를 확인하세요."

# 백엔드 키 → 표시 이름
BACKEND_DISPLAY = {
    "windows": "Windows OCR",
    "rapidocr": "RapidOCR",
    "tesseract": "Tesseract",
}

# 자동 선택 우선순위: Windows 기본 OCR → RapidOCR → Tesseract
AUTO_ORDER: Tuple[str, ...] = ("windows", "rapidocr", "tesseract")

# 자막 글자 전처리 기본 확대 배율 (작은 글씨 인식률 향상)
PREPROCESS_SCALE = 1.5


class OCRError(RuntimeError):
    """OCR/캡처 공통 오류."""


class OCRUnavailableError(OCRError):
    """설치된 무료 OCR 백엔드가 하나도 없을 때."""


class OCRCaptureError(OCRError):
    """화면 캡처(mss) 실패 또는 ROI 미지정."""


@dataclass
class OCRResult:
    text: str = ""
    confidence: float = 1.0
    backend: str = ""
    engine: str = ""


# ---------------------------------------------------------------------------
# 화면 캡처 (mss)
# ---------------------------------------------------------------------------
class ScreenCapture:
    """mss 로 화면의 지정 영역(ROI)을 캡처한다.

    - ROI: {"left", "top", "width", "height"} (화면 픽셀 좌표)
    - 반환: BGRA uint8 배열 (H, W, 4)
    """

    def __init__(self, mss_module: Any = None):
        self._mss_module = mss_module
        self._sct = None

    def _load(self):
        if self._mss_module is None:
            try:
                import mss as mss_module  # type: ignore
            except Exception as exc:  # mss 미설치
                raise OCRCaptureError(MSS_INSTALL_HINT) from exc
            self._mss_module = mss_module
        return self._mss_module

    def capture(self, roi: Dict[str, int]) -> np.ndarray:
        w, h = int(roi.get("width", 0)), int(roi.get("height", 0))
        if w <= 0 or h <= 0:
            raise OCRCaptureError("자막 영역이 지정되지 않았습니다. [자막 영역 지정]을 먼저 눌러 주세요.")
        mss_mod = self._load()
        if self._sct is None:
            try:
                self._sct = mss_mod.mss()
            except Exception as exc:
                raise OCRCaptureError(f"화면 캡처를 시작하지 못했습니다: {type(exc).__name__}: {exc}") from exc
        try:
            shot = self._sct.grab(
                {"left": int(roi.get("left", 0)), "top": int(roi.get("top", 0)), "width": w, "height": h}
            )
            raw = shot.bgra if hasattr(shot, "bgra") else bytes(shot)
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(int(shot.height), int(shot.width), 4).copy()
        except OCRCaptureError:
            raise
        except Exception as exc:
            raise OCRCaptureError(f"화면 캡처 실패: {type(exc).__name__}: {exc}") from exc
        return frame

    def close(self) -> None:
        sct = self._sct
        self._sct = None
        if sct is not None:
            try:
                sct.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# 이미지 전처리 / 변환
# ---------------------------------------------------------------------------
def to_bgr(frame: np.ndarray) -> np.ndarray:
    """BGRA / RGBA / RGB / 회색 배열을 BGR uint8 (H, W, 3) 로 맞춘다.

    mss 캡처 결과는 BGRA 이므로 앞 3채널이 그대로 BGR 이다.
    """
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] >= 4:
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def preprocess_frame(
    frame: np.ndarray,
    *,
    grayscale: bool = True,
    contrast: bool = True,
    scale: float = 1.0,
) -> np.ndarray:
    """자막 글자를 읽기 좋게 가볍게 전처리한다 (흑백 + 명암비 스트레치 + 선택적 확대).

    반환은 OCR 엔진들이 공통으로 받는 BGR uint8 (H, W, 3) 배열.
    """
    bgr = to_bgr(frame)
    img = bgr.astype(np.float32)
    if grayscale:
        # BGR 가중 평균 → 회색조 (엔진들이 3채널을 기대하므로 3채널 유지)
        gray = 0.114 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.299 * img[:, :, 2]
        img = np.repeat(gray[:, :, None], 3, axis=2)
    if contrast:
        lo, hi = np.percentile(img, (5, 99))
        if hi - lo > 2.0:
            img = (img - lo) * (255.0 / (hi - lo))
    out = np.clip(img, 0, 255).astype(np.uint8)
    scale = float(scale or 1.0)
    if scale > 1.01:
        new_w = max(1, int(round(out.shape[1] * scale)))
        new_h = max(1, int(round(out.shape[0] * scale)))
        try:
            from PIL import Image  # Pillow 는 requirements.txt 에 포함

            rgb = out[:, :, ::-1]
            resized = Image.fromarray(rgb).resize((new_w, new_h), Image.LANCZOS)
            out = np.asarray(resized)[:, :, ::-1].copy()
        except Exception:
            # Pillow 가 없으면 numpy 최근접 이웃 확대 (성능·정확도 모두 무난)
            ys = (np.arange(new_h) * out.shape[0] / new_h).astype(np.int32)
            xs = (np.arange(new_w) * out.shape[1] / new_w).astype(np.int32)
            out = out[ys][:, xs]
    return np.ascontiguousarray(out)


def to_pil_image(bgr: np.ndarray, mode: str = "RGB"):
    """BGR uint8 배열을 PIL Image 로 변환한다. (Pillow 필요)"""
    from PIL import Image

    arr = to_bgr(bgr)
    if mode == "L":
        return Image.fromarray(arr).convert("L")
    rgb = arr[:, :, ::-1].copy()
    img = Image.fromarray(rgb)
    if mode and mode != "RGB":
        img = img.convert(mode)
    return img


# ---------------------------------------------------------------------------
# 무료 OCR 백엔드들
# ---------------------------------------------------------------------------
class BaseOCREngine:
    name = "base"
    label = "OCR"

    def available(self) -> bool:  # pragma: no cover - 자식 클래스에서 구현
        raise NotImplementedError

    def recognize(self, image: np.ndarray, lang: str = "en") -> OCRResult:  # pragma: no cover
        raise NotImplementedError

    def close(self) -> None:
        pass


def _extract_winocr_text(res: Any) -> str:
    """winocr 반환값(dict/객체)에서 전체 텍스트를 꺼낸다."""
    if res is None:
        return ""
    if isinstance(res, str):
        return res
    if isinstance(res, dict):
        text = res.get("text")
        if text:
            return str(text)
        parts = []
        for line in res.get("lines") or []:
            if isinstance(line, dict):
                parts.append(str(line.get("text") or ""))
            else:
                parts.append(str(getattr(line, "text", "") or ""))
        return " ".join(p for p in parts if p)
    if hasattr(res, "text"):
        return str(getattr(res, "text") or "")
    return str(res)


class WindowsOCREngine(BaseOCREngine):
    """Windows 10/11 기본 OCR (Windows.Media.Ocr) — `winocr` 우선, 없으면 `winsdk` 직접 호출."""

    name = "windows"
    label = "Windows OCR"

    @staticmethod
    def _winocr_module():
        try:
            import winocr  # type: ignore

            return winocr
        except Exception:
            return None

    @staticmethod
    def _winsdk_available() -> bool:
        try:
            import winsdk.windows.media.ocr  # type: ignore  # noqa: F401
            import winsdk.windows.graphics.imaging  # type: ignore  # noqa: F401
            import winsdk.windows.globalization  # type: ignore  # noqa: F401
            import winsdk.windows.storage.streams  # type: ignore  # noqa: F401
            return True
        except Exception:
            return False

    def available(self) -> bool:
        return self._winocr_module() is not None or self._winsdk_available()

    def recognize(self, image: np.ndarray, lang: str = "en") -> OCRResult:
        bgr = to_bgr(image)
        lang = (lang or "en").strip()
        # winocr 는 'en' 형태, winsdk Language 는 'en-US' 형태를 받는다
        winocr_mod = self._winocr_module()
        if winocr_mod is not None:
            text, conf = self._recognize_winocr(winocr_mod, bgr, lang)
            return OCRResult(text=text, confidence=conf, backend=self.label, engine=self.name)
        if self._winsdk_available():
            text = self._recognize_winsdk(bgr, lang)
            return OCRResult(text=text, confidence=1.0, backend=self.label, engine=self.name)
        raise OCRError("Windows OCR(winocr/winsdk)를 불러올 수 없습니다.")

    def _recognize_winocr(self, winocr_mod: Any, bgr: np.ndarray, lang: str) -> Tuple[str, float]:
        try:
            # 1) OpenCV 배열 경로 (cv2 가 있으면 가장 빠르고 Pillow 불필요)
            if hasattr(winocr_mod, "recognize_cv2_sync"):
                try:
                    import cv2  # noqa: F401  # type: ignore

                    res = winocr_mod.recognize_cv2_sync(bgr, lang)
                    return _extract_winocr_text(res), 1.0
                except ImportError:
                    pass
                except AssertionError as exc:
                    raise OCRError(self._lang_hint(lang)) from exc
            # 2) Pillow 경로
            if hasattr(winocr_mod, "recognize_pil_sync"):
                res = winocr_mod.recognize_pil_sync(to_pil_image(bgr, mode="RGBA"), lang)
                return _extract_winocr_text(res), 1.0
            # 3) 비동기 API 만 있는 구버전
            if hasattr(winocr_mod, "recognize_pil"):
                img = to_pil_image(bgr, mode="RGBA")
                res = asyncio.run(_await(winocr_mod.recognize_pil(img, lang)))
                return _extract_winocr_text(res), 1.0
            raise OCRError("설치된 winocr 버전에서 인식 함수를 찾지 못했습니다.")
        except OCRError:
            raise
        except AssertionError as exc:
            raise OCRError(self._lang_hint(lang)) from exc
        except Exception as exc:
            raise OCRError(f"Windows OCR 실패: {type(exc).__name__}: {exc}") from exc

    @staticmethod
    def _lang_hint(lang: str) -> str:
        return (
            f"Windows OCR에 '{lang}' 언어가 설치되어 있지 않습니다. "
            "Windows 설정 → 시간 및 언어 → 언어 및 지역 → English(미국) → 언어 옵션 → "
            "'OCR(광학 문자 인식)'을 설치하거나, OCR 엔진을 RapidOCR 로 선택하세요."
        )

    def _recognize_winsdk(self, bgr: np.ndarray, lang: str) -> str:
        """winsdk 로 Windows.Media.Ocr 를 직접 호출한다 (winocr 미설치 시)."""
        try:
            from winsdk.windows.globalization import Language  # type: ignore
            from winsdk.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap  # type: ignore
            from winsdk.windows.media.ocr import OcrEngine  # type: ignore
            from winsdk.windows.storage.streams import DataWriter  # type: ignore

            h, w = bgr.shape[0], bgr.shape[1]
            rgba = np.dstack([bgr[:, :, 2], bgr[:, :, 1], bgr[:, :, 0], np.full((h, w), 255, dtype=np.uint8)])
            tag = "en-US" if lang.lower() in ("en", "en-us", "") else lang

            async def _run() -> str:
                engine = OcrEngine.try_create_from_language(Language(tag))
                if engine is None:
                    engine = OcrEngine.try_create_from_user_profile_languages()
                if engine is None:
                    raise OCRError(self._lang_hint(tag))
                writer = DataWriter()
                writer.write_bytes(rgba.tobytes())
                buf = writer.detach_buffer()
                sb = SoftwareBitmap.create_copy_from_buffer(buf, BitmapPixelFormat.RGBA8, w, h)
                res = await engine.recognize_async(sb)
                return str(getattr(res, "text", "") or "")

            return asyncio.run(_run())
        except OCRError:
            raise
        except Exception as exc:
            raise OCRError(f"Windows OCR(winsdk) 실패: {type(exc).__name__}: {exc}") from exc


async def _await(awaitable: Any) -> Any:
    return await awaitable


class RapidOCREngine(BaseOCREngine):
    """rapidocr-onnxruntime (오프라인 ONNX 기반 무료 OCR)."""

    name = "rapidocr"
    label = "RapidOCR"

    def __init__(self):
        self._engine = None

    def available(self) -> bool:
        try:
            return importlib.util.find_spec("rapidocr_onnxruntime") is not None
        except Exception:
            return False

    def _get_engine(self):
        if self._engine is None:
            try:
                from rapidocr_onnxruntime import RapidOCR  # type: ignore
            except Exception as exc:
                raise OCRError(
                    "RapidOCR(rapidocr-onnxruntime)를 불러오지 못했습니다. "
                    "`.venv\\Scripts\\python.exe -m pip install rapidocr-onnxruntime` 을 실행하세요."
                ) from exc
            self._engine = RapidOCR()
        return self._engine

    def recognize(self, image: np.ndarray, lang: str = "en") -> OCRResult:
        engine = self._get_engine()
        try:
            out = engine(to_bgr(image))
        except Exception as exc:
            raise OCRError(f"RapidOCR 인식 실패: {type(exc).__name__}: {exc}") from exc
        # rapidocr-onnxruntime 반환: (result, elapse) — result: [[box, text, score], ...] 또는 None
        result = out[0] if isinstance(out, tuple) and len(out) >= 1 else out
        if not result:
            return OCRResult(text="", confidence=0.0, backend=self.label, engine=self.name)
        parts: List[str] = []
        scores: List[float] = []
        for item in result:
            try:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    text = str(item[1] or "").strip()
                    if not text:
                        continue
                    parts.append(text)
                    if len(item) >= 3 and item[2] is not None:
                        scores.append(float(item[2]))
            except Exception:
                continue
        conf = sum(scores) / len(scores) if scores else 0.0
        return OCRResult(text=" ".join(parts), confidence=conf, backend=self.label, engine=self.name)


class TesseractEngine(BaseOCREngine):
    """pytesseract (Tesseract-OCR 본체가 설치되어 있을 때만 동작)."""

    name = "tesseract"
    label = "Tesseract"

    def available(self) -> bool:
        try:
            return importlib.util.find_spec("pytesseract") is not None
        except Exception:
            return False

    def recognize(self, image: np.ndarray, lang: str = "en") -> OCRResult:
        try:
            import pytesseract  # type: ignore

            img = to_pil_image(to_bgr(image), mode="L")
            tlang = "eng" if (lang or "en").lower().startswith("en") else (lang or "eng")
            text = pytesseract.image_to_string(img, lang=tlang, config="--psm 6")
            return OCRResult(text=text or "", confidence=1.0, backend=self.label, engine=self.name)
        except Exception as exc:
            raise OCRError(f"Tesseract 인식 실패: {type(exc).__name__}: {exc}") from exc


ENGINE_CLASSES: Dict[str, type] = {
    "windows": WindowsOCREngine,
    "rapidocr": RapidOCREngine,
    "tesseract": TesseractEngine,
}


# ---------------------------------------------------------------------------
# 백엔드 선택 · 폴백 체인
# ---------------------------------------------------------------------------
def backend_chain(backend: str = "auto") -> List[str]:
    """요청 백엔드를 먼저, 그 다음 자동 우선순위 순서로 시도할 키 목록."""
    key = (backend or "auto").strip().lower()
    if key in ENGINE_CLASSES:
        return [key] + [b for b in AUTO_ORDER if b != key]
    return list(AUTO_ORDER)


class OCRRouter(BaseOCREngine):
    """설치된 무료 OCR 백엔드들을 순서대로 시도하는 래퍼 (인식 실패 시 다음 백엔드로 폴백)."""

    name = "router"
    label = "OCR"

    def __init__(self, engines: Sequence[BaseOCREngine] = (), lang: str = "en"):
        self.engines: List[BaseOCREngine] = list(engines)
        self.lang = lang or "en"
        self.backend_used = ""
        self.failures: List[str] = []

    def available(self) -> bool:
        return bool(self.engines)

    def describe(self) -> str:
        return " → ".join(BACKEND_DISPLAY.get(e.name, e.name) for e in self.engines) or "없음"

    @property
    def active_label(self) -> str:
        if self.backend_used:
            return BACKEND_DISPLAY.get(self.backend_used, self.backend_used)
        return self.describe()

    def recognize(self, image: np.ndarray, lang: Optional[str] = None) -> OCRResult:
        if not self.engines:
            raise OCRUnavailableError(OCR_INSTALL_HINT)
        used_lang = lang or self.lang
        errors: List[str] = []
        for eng in self.engines:
            try:
                res = eng.recognize(image, lang=used_lang)
                self.backend_used = eng.name
                self.failures = errors
                return res
            except Exception as exc:
                err = f"{BACKEND_DISPLAY.get(eng.name, eng.name)}: {type(exc).__name__}: {exc}"
                errors.append(err)
                logger.warning("OCR engine %s failed: %s", eng.name, exc)
        self.failures = errors
        raise OCRError("OCR 인식에 실패했습니다 — " + " | ".join(errors[-2:]))

    def close(self) -> None:
        for eng in self.engines:
            try:
                eng.close()
            except Exception:
                pass


def create_ocr_engine(
    backend: str = "auto",
    lang: str = "en",
    *,
    classes: Optional[Dict[str, type]] = None,
) -> OCRRouter:
    """설치된 무료 OCR 백엔드 중 사용 가능한 것을 골라 폴백 체인(OCRRouter)으로 감싼다.

    classes 는 테스트용 주입점(기본: ENGINE_CLASSES).
    """
    registry = classes or ENGINE_CLASSES
    engines: List[BaseOCREngine] = []
    for key in backend_chain(backend):
        cls = registry.get(key)
        if cls is None:
            continue
        try:
            eng = cls()
            if eng.available():
                engines.append(eng)
        except Exception as exc:
            logger.debug("OCR engine %s not available: %s", key, exc)
    if not engines:
        raise OCRUnavailableError(OCR_INSTALL_HINT)
    return OCRRouter(engines, lang=lang)


def available_ocr_backends(classes: Optional[Dict[str, type]] = None) -> List[str]:
    """사용 가능한 무료 OCR 백엔드 키 목록 (UI 상태 표시용)."""
    registry = classes or ENGINE_CLASSES
    out: List[str] = []
    for key in AUTO_ORDER:
        cls = registry.get(key)
        if cls is None:
            continue
        try:
            if cls().available():
                out.append(key)
        except Exception:
            continue
    return out


def describe_ocr_backends(classes: Optional[Dict[str, type]] = None) -> str:
    """UI 상태 표시용 한 줄 요약."""
    avail = available_ocr_backends(classes)
    if not avail:
        if sys.platform == "darwin":
            return OCR_INSTALL_HINT
        return "OCR 백엔드 없음 — 명령 창에서  pip install winocr  (또는 rapidocr-onnxruntime)"
    names = ", ".join(BACKEND_DISPLAY.get(k, k) for k in avail)
    return f"사용 가능: {names}"


# ---------------------------------------------------------------------------
# OCR 텍스트 정리
# ---------------------------------------------------------------------------
_JUNK_LINE_RE = re.compile(r"^[\W_]+$", re.UNICODE)


def clean_ocr_text(raw: str) -> str:
    """OCR 원문을 자막 문장으로 다듬는다.

    - 줄바꿈(2줄 자막 포함)을 한 줄로 합친다.
    - 기호만 있는 줄, 화면 가장자리 아이콘을 잘못 읽은 잡음 줄을 버린다.
    - 기존 textutil.clean_subtitle 로 군더더기 제거·공백 정리·즉시 반복 제거.
    - 글자 1개짜리 잡음은 빈 문자열로 본다.
    """
    text = (raw or "").replace("\r", "\n").replace("\u200b", "")
    lines: List[str] = []
    for line in text.split("\n"):
        ln = re.sub(r"\s+", " ", line).strip()
        if not ln:
            continue
        if _JUNK_LINE_RE.match(ln):
            continue
        lines.append(ln)
    if not lines:
        return ""
    cleaned = clean_subtitle(" ".join(lines))
    if len(normalize_text(cleaned)) < 2:
        return ""
    return cleaned
