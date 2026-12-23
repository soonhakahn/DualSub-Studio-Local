"""로컬 전용 설정과 데이터 경로. 이전 온라인 서비스 키는 읽지 않는다."""
from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Any

APP_ID = "dualsub"
APP_TITLE = "DualSub Studio"

# 번역 엔진
ENGINE_OLLAMA = "ollama"
TRANSLATION_ENGINES = (ENGINE_OLLAMA,)
ANALYSIS_FREE_LOCAL = "free_local"
ANALYSIS_OLLAMA = "ollama"
ANALYSIS_BACKENDS = (ANALYSIS_FREE_LOCAL, ANALYSIS_OLLAMA)
LOCAL_URL = "http://127.0.0.1:11434"
LOCAL_MODEL = "qwen3.5:4b"

WHISPER_MODELS = ("tiny", "base", "small", "medium")
WHISPER_DEVICES = ("auto", "cpu", "cuda")

# 자막 방식: 음성 인식(STT) / 화면 자막 OCR
MODE_STT = "stt"
MODE_OCR = "ocr"
CAPTURE_MODES = (MODE_STT, MODE_OCR)

# 화면 자막 OCR — 무료 로컬 백엔드 (auto = Windows OCR 우선 → RapidOCR → Tesseract)
OCR_BACKEND_AUTO = "auto"
OCR_BACKEND_WINDOWS = "windows"
OCR_BACKEND_RAPIDOCR = "rapidocr"
OCR_BACKEND_TESSERACT = "tesseract"
OCR_BACKENDS = (OCR_BACKEND_AUTO, OCR_BACKEND_WINDOWS, OCR_BACKEND_RAPIDOCR, OCR_BACKEND_TESSERACT)
OCR_BACKEND_LABELS = {
    OCR_BACKEND_AUTO: "자동 (Windows OCR 우선)",
    OCR_BACKEND_WINDOWS: "Windows OCR",
    OCR_BACKEND_RAPIDOCR: "RapidOCR",
    OCR_BACKEND_TESSERACT: "Tesseract",
}
OCR_INTERVAL_MIN = 0.15
OCR_INTERVAL_MAX = 1.0
OCR_ROI_MIN_WIDTH = 20
OCR_ROI_MIN_HEIGHT = 10


def app_home() -> Path:
    """플랫폼별 데이터 폴더. 테스트에서는 DUALSUB_HOME 으로 바꾼다."""
    override = os.environ.get("DUALSUB_HOME")
    if override:
        return Path(override).expanduser()
    # Keep the Mac-only edition's settings, keys and database intact.
    return Path.home() / (".dualsub-cross-platform" if sys.platform == "darwin" else ".dualsub")


def config_path() -> Path:
    return app_home() / "config.json"


def db_path() -> Path:
    return app_home() / "study.db"


def models_dir() -> Path:
    return app_home() / "models"


def logs_dir() -> Path:
    return app_home() / "logs"


def exports_dir() -> Path:
    return app_home() / "exports"


def ensure_home() -> Path:
    home = app_home()
    home.mkdir(parents=True, exist_ok=True)
    return home


@dataclass
class AppConfig:
    # --- 번역 / 표현 분석 (기본: 무료) ---
    translation_engine: str = ENGINE_OLLAMA
    analysis_backend: str = ANALYSIS_FREE_LOCAL
    source_lang: str = "en"
    target_lang: str = "ko"

    ollama_base_url: str = LOCAL_URL
    ollama_model: str = LOCAL_MODEL

    # --- 음성 인식 (faster-whisper, 로컬 무료) ---
    whisper_model: str = "base"          # tiny | base | small | medium
    whisper_device: str = "auto"         # auto | cpu | cuda
    whisper_language: str = "auto"       # auto | en | ko
    stt_beam_size: int = 1 if sys.platform == "darwin" else 3

    # --- 오디오 캡처 / VAD ---
    audio_source: str = "system"         # system | mic
    microphone_name: str = ""
    audio_device_name: str = ""          # 빈 값이면 Windows 기본 출력 장치의 루프백
    chunk_min_sec: float = 1.5
    chunk_max_sec: float = 4.0
    vad_silence_ms: int = 450
    vad_sensitivity: float = 1.0         # 0.5(둔감) ~ 2.0(민감)

    # --- 자막 방식: 음성 인식(STT) / 화면 자막 OCR (무료·로컬) ---
    capture_mode: str = MODE_STT          # stt | ocr
    ocr_backend: str = OCR_BACKEND_AUTO   # auto | windows | rapidocr | tesseract
    ocr_interval_sec: float = 0.25        # 캡처 간격(초) 0.15 ~ 1.0
    ocr_left: int = 0                     # 자막 영역(ROI) 화면 좌표 — 화면 픽셀 기준
    ocr_top: int = 0
    ocr_width: int = 0                    # 0 이면 미지정
    ocr_height: int = 0

    # --- 오버레이 ---
    overlay_font_family: str = "Apple SD Gothic Neo" if sys.platform == "darwin" else "Malgun Gothic"
    overlay_font_size: int = 22
    overlay_opacity: float = 0.72
    overlay_geometry: str = ""           # "x,y,w,h" (빈 값이면 기본 위치)
    overlay_always_on_top: bool = True
    overlay_click_through: bool = False
    show_previous_line: bool = True

    # --- 기타 ---
    history_limit: int = 200
    auto_save_subtitles: bool = False

    def copy(self) -> "AppConfig":
        return AppConfig(**asdict(self))


_FIELD_TYPES = {f.name: f.type for f in fields(AppConfig)}


def _coerce(name: str, value: Any) -> Any:
    """잘못된 타입을 기본값으로 안전하게 변환한다."""
    default = AppConfig()
    base = getattr(default, name)
    if isinstance(base, bool):
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)
    if isinstance(base, int):
        try:
            return int(value)
        except (TypeError, ValueError):
            return base
    if isinstance(base, float):
        try:
            return float(value)
        except (TypeError, ValueError):
            return base
    if isinstance(base, str):
        return "" if value is None else str(value)
    return value


def _sanitize(cfg: AppConfig) -> AppConfig:
    """허용된 값 범위를 벗어나면 안전한 기본값으로 되돌린다."""
    if cfg.translation_engine not in TRANSLATION_ENGINES:
        cfg.translation_engine = ENGINE_OLLAMA
    if cfg.analysis_backend not in ANALYSIS_BACKENDS:
        cfg.analysis_backend = ANALYSIS_FREE_LOCAL
    if cfg.whisper_model not in WHISPER_MODELS:
        cfg.whisper_model = "base"
    if cfg.whisper_device not in WHISPER_DEVICES:
        cfg.whisper_device = "auto"
    if sys.platform == "darwin" and cfg.whisper_device == "cuda":
        cfg.whisper_device = "cpu"
    cfg.stt_beam_size = max(1, min(5, int(cfg.stt_beam_size)))
    if cfg.whisper_language not in ("en", "ko", "auto"):
        cfg.whisper_language = "auto"
    if cfg.audio_source not in ("system", "mic"):
        cfg.audio_source = "system"
    cfg.chunk_min_sec = max(0.5, min(3.0, float(cfg.chunk_min_sec)))
    cfg.chunk_max_sec = max(cfg.chunk_min_sec + 0.5, min(10.0, float(cfg.chunk_max_sec)))
    cfg.vad_silence_ms = max(150, min(1500, int(cfg.vad_silence_ms)))
    cfg.vad_sensitivity = max(0.3, min(3.0, float(cfg.vad_sensitivity)))
    if cfg.capture_mode not in CAPTURE_MODES:
        cfg.capture_mode = MODE_STT
    if cfg.ocr_backend not in OCR_BACKENDS:
        cfg.ocr_backend = OCR_BACKEND_AUTO
    cfg.ocr_interval_sec = max(OCR_INTERVAL_MIN, min(OCR_INTERVAL_MAX, float(cfg.ocr_interval_sec)))
    cfg.ocr_left = max(0, min(20000, int(cfg.ocr_left)))
    cfg.ocr_top = max(0, min(20000, int(cfg.ocr_top)))
    cfg.ocr_width = max(0, min(20000, int(cfg.ocr_width)))
    cfg.ocr_height = max(0, min(20000, int(cfg.ocr_height)))
    cfg.overlay_font_size = max(12, min(64, int(cfg.overlay_font_size)))
    cfg.overlay_opacity = max(0.1, min(1.0, float(cfg.overlay_opacity)))
    cfg.history_limit = max(20, min(2000, int(cfg.history_limit)))
    cfg.ollama_base_url = LOCAL_URL
    cfg.ollama_model = LOCAL_MODEL
    for k in ("audio_device_name", "overlay_font_family", "overlay_geometry"):
        setattr(cfg, k, (getattr(cfg, k) or "").strip())
    return cfg


def load_config(path: Path | None = None) -> AppConfig:
    """설정을 불러온다. 파일이 없거나 깨져 있으면 기본값(무료 모드)을 돌려준다."""
    p = Path(path) if path else config_path()
    cfg = AppConfig()
    if not p.exists():
        return cfg
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("config root is not an object")
    except Exception:
        # 깨진 파일은 백업해 두고 기본값으로 시작한다.
        try:
            p.replace(p.with_suffix(p.suffix + ".broken"))
        except Exception:
            pass
        return cfg
    for name in _FIELD_TYPES:
        if name in raw:
            setattr(cfg, name, _coerce(name, raw[name]))
    return _sanitize(cfg)


def save_config(cfg: AppConfig, path: Path | None = None) -> Path:
    """설정을 원자적으로 저장한다. 가능하면 파일 권한을 소유자 전용(600)으로 제한."""
    p = Path(path) if path else config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    data = asdict(_sanitize(cfg.copy()))
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass  # Windows에서는 무시되거나 제한적일 수 있음
    return p


def has_ocr_roi(cfg: AppConfig) -> bool:
    """화면 OCR 영역(ROI)이 유효하게 지정되어 있는지."""
    return int(cfg.ocr_width) >= OCR_ROI_MIN_WIDTH and int(cfg.ocr_height) >= OCR_ROI_MIN_HEIGHT


def ocr_roi(cfg: AppConfig) -> dict | None:
    """mss 캡처에 넘길 ROI 딕셔너리. 미지정이면 None."""
    if not has_ocr_roi(cfg):
        return None
    return {
        "left": int(cfg.ocr_left),
        "top": int(cfg.ocr_top),
        "width": int(cfg.ocr_width),
        "height": int(cfg.ocr_height),
    }


def set_ocr_roi(cfg: AppConfig, left: int, top: int, width: int, height: int) -> AppConfig:
    """자막 영역(ROI)을 설정에 기록한다 (저장은 save_config 로)."""
    cfg.ocr_left = max(0, int(left))
    cfg.ocr_top = max(0, int(top))
    cfg.ocr_width = max(0, int(width))
    cfg.ocr_height = max(0, int(height))
    return cfg


def format_roi_label(cfg: AppConfig) -> str:
    """UI 표시용 ROI 문구. 예: '영역: 320,820 (1280×140)' 또는 '미지정'."""
    if not has_ocr_roi(cfg):
        return "미지정"
    return f"영역: {int(cfg.ocr_left)},{int(cfg.ocr_top)} ({int(cfg.ocr_width)}×{int(cfg.ocr_height)})"


def backup_database(dest_dir: Path | None = None) -> Path | None:
    """study.db 를 타임스탬프 백업으로 복사한다."""
    src = db_path()
    if not src.exists():
        return None
    out_dir = Path(dest_dir) if dest_dir else app_home() / "backups"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    dst = out_dir / f"study-{stamp}.db"
    shutil.copy2(src, dst)
    return dst
