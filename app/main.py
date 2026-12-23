"""DualSub Studio 엔트리포인트.

실행:  .venv\\Scripts\\pythonw.exe -m app.main     (run.bat)
진단:  .venv\\Scripts\\python.exe -m app.main --diagnose
"""
from __future__ import annotations

import argparse
import logging
import logging.handlers
import platform
import sys
import traceback
from pathlib import Path

from . import __version__
from .config import (
    APP_TITLE,
    app_home,
    config_path,
    db_path,
    ensure_home,
    format_roi_label,
    load_config,
    logs_dir,
)

logger = logging.getLogger("dualsub")


def setup_logging(debug: bool = False) -> Path:
    ensure_home()
    log_dir = logs_dir()
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "app.log"
    root = logging.getLogger()
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    root.setLevel(logging.DEBUG if debug else logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    try:
        fh = logging.handlers.RotatingFileHandler(
            log_file, maxBytes=1_000_000, backupCount=3, encoding="utf-8"
        )
        fh.setFormatter(fmt)
        root.addHandler(fh)
    except Exception:
        pass
    # 콘솔(python.exe / run.bat debug)에서 실행하면 표준출력에도 남긴다
    if sys.stderr is not None and sys.stderr.isatty():
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        root.addHandler(sh)
    return log_file


def run_diagnose() -> int:
    """설치 환경 점검용 출력 (--diagnose)."""
    cfg = load_config()
    print(f"=== {APP_TITLE} v{__version__} 진단 ===")
    print(f"Python      : {sys.version.split()[0]} ({platform.machine()})")
    print(f"OS          : {platform.platform()}")
    print(f"데이터 폴더 : {app_home()}")
    print(f"설정 파일   : {config_path()} ({'있음' if config_path().exists() else '없음'})")
    print(f"학습 DB     : {db_path()} ({'있음' if db_path().exists() else '없음 — 첫 실행 시 생성'})")
    print("")
    print("[패키지]")
    packages = ["PyQt6", "numpy", "requests", "faster_whisper", "mss", "PIL"]
    if sys.platform == "win32":
        packages.append("pyaudiowpatch")
    for mod in packages:
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "")
            print(f"  {mod:<18} OK  {ver}")
        except Exception as exc:
            print(f"  {mod:<18} 없음/오류  ({type(exc).__name__})")
    print("")
    print("[설정 요약 — 무료 기본값 확인]")
    print(f"  번역 엔진     : {cfg.translation_engine}  (로컬 qwen3.5:4b)")
    print(f"  표현 분석     : {cfg.analysis_backend}  (기본: free_local)")
    print(f"  Whisper 모델  : {cfg.whisper_model} / 장치 {cfg.whisper_device} / 언어 {cfg.whisper_language}")
    print(f"  Ollama        : {cfg.ollama_base_url} / 모델 {cfg.ollama_model or '(자동)'}")
    print("")
    print("[오디오 장치]")
    try:
        from .audio_capture import probe_audio_environment

        probe = probe_audio_environment(cfg.audio_source, sys.platform)
        if probe["ok"]:
            for d in probe["devices"]:
                star = "★" if d["default"] else " "
                rate = f"{d['sample_rate']} Hz" if d.get("sample_rate") else "시작 시 결정"
                print(f"  {star} [{d['index']}] {d['name']}  {rate}")
        else:
            print(f"  확인 불가: {probe['error']}")
    except Exception as exc:
        print(f"  확인 불가: {exc}")
    print("")
    print("[화면 자막 OCR (100% 무료 · 로컬)]")
    try:
        from .ocr_engine import describe_ocr_backends

        print(f"  OCR 백엔드    : {describe_ocr_backends()}")
    except Exception as exc:
        print(f"  OCR 백엔드    : 확인 불가: {exc}")
    try:
        import mss  # noqa: F401  # type: ignore

        print("  mss 화면캡처 : OK")
    except Exception:
        print("  mss 화면캡처 : 없음/오류  (pip install mss)")
    print(
        f"  자막 방식     : {cfg.capture_mode} · ROI {format_roi_label(cfg)} · "
        f"간격 {cfg.ocr_interval_sec}초 · 백엔드 {cfg.ocr_backend}"
    )
    print("")
    print("[Ollama 연결]")
    try:
        from .translator import check_ollama

        res = check_ollama(cfg.ollama_base_url, timeout=2.0)
        if res["ok"]:
            print(f"  연결됨 — 모델: {', '.join(res['models']) or '(없음)'}")
        else:
            print(f"  연결 안 됨 (선택 사항 — 무료 기본 분석기는 정상 동작): {res['error']}")
    except Exception as exc:
        print(f"  확인 불가: {exc}")
    return 0


def _install_excepthook(app) -> None:
    def _hook(exc_type, exc_value, exc_tb):
        text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logger.error("Unhandled exception:\n%s", text)
        try:
            from PyQt6.QtWidgets import QMessageBox

            QMessageBox.critical(
                None,
                f"{APP_TITLE} 오류",
                "예상하지 못한 오류가 발생했습니다.\n\n"
                f"{exc_type.__name__}: {exc_value}\n\n"
                f"자세한 기록: {logs_dir() / 'app.log'}",
            )
        except Exception:
            pass

    sys.excepthook = _hook


def run_gui(debug: bool = False) -> int:
    try:
        from PyQt6.QtWidgets import QApplication
    except Exception as exc:  # pragma: no cover
        print("PyQt6 를 불러오지 못했습니다. README의 OS별 패키지 설치 절차를 확인하세요.")
        print(f"({exc})")
        return 1

    if sys.platform.startswith("win"):
        try:  # 작업 표시줄 아이콘 그룹을 이 앱으로 분리
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("DualSub.Studio.1.0")
        except Exception:
            pass

    app = QApplication(sys.argv)
    app.setApplicationName(APP_TITLE)
    app.setApplicationDisplayName(APP_TITLE)
    app.setOrganizationName("DualSub")

    from .ui_main import MainWindow, make_app_icon

    app.setWindowIcon(make_app_icon())
    _install_excepthook(app)

    window = MainWindow()
    window.show()
    logger.info("%s v%s started", APP_TITLE, __version__)
    return int(app.exec())


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dualsub", description=f"{APP_TITLE} — 한영 동시 자막 & 영어 학습")
    parser.add_argument("--version", action="store_true", help="버전 출력")
    parser.add_argument("--diagnose", action="store_true", help="설치 환경 점검 출력")
    parser.add_argument("--debug", action="store_true", help="자세한 로그")
    args, _unknown = parser.parse_known_args(argv)

    if args.version:
        print(f"{APP_TITLE} v{__version__}")
        return 0
    if args.diagnose:
        return run_diagnose()

    log_file = setup_logging(debug=args.debug)
    logger.info("---- start (log: %s) ----", log_file)
    return run_gui(debug=args.debug)


if __name__ == "__main__":
    sys.exit(main())
