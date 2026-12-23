"""DualSub Studio 메인 창 (PyQt6) — 컨트롤 · 학습장 · 복습 퀴즈 · 설정.

탭 구성
  1. 실시간 자막 : 자막 방식(음성 STT / 화면 OCR) · 자막 영역(ROI) 지정 · 시작/정지 · 오디오 장치·Whisper 모델·OCR 백엔드·번역 엔진 선택, 자막 히스토리(클릭 저장)
  2. 내 문장·단어장 : 저장한 문장/표현 검색·필터·학습완료 토글·삭제·표현 분석·CSV/JSON 내보내기
  3. 복습 퀴즈 : 플래시카드 (앞: 영어 / 뒤: 한국어 뜻·예문·뉘앙스) + 알고 있음/다시 보기
  4. 설정 : 번역·분석 엔진(기본 무료), 오버레이 글꼴/투명도/위치, 데이터 폴더
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from PyQt6.QtCore import QObject, QPoint, QRect, QRunnable, Qt, QThreadPool, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import (
    QAction,
    QColor,
    QCursor,
    QDesktopServices,
    QFont,
    QGuiApplication,
    QIcon,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
    QShortcut,
)
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QSystemTrayIcon,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from . import __version__
from .analyzer_rules import dictionary_links
from .audio_capture import audio_devices
from .config import (
    ANALYSIS_FREE_LOCAL,
    ANALYSIS_OLLAMA,
    ENGINE_OLLAMA, LOCAL_URL, LOCAL_MODEL, models_dir,
    MODE_OCR,
    MODE_STT,
    OCR_BACKEND_AUTO,
    OCR_BACKEND_LABELS,
    OCR_BACKEND_RAPIDOCR,
    OCR_BACKEND_WINDOWS,
    OCR_INTERVAL_MAX,
    OCR_INTERVAL_MIN,
    AppConfig,
    app_home,
    db_path,
    ensure_home,
    exports_dir,
    format_roi_label,
    has_ocr_roi,
    load_config,
    save_config,
    set_ocr_roi,
)
from .formatting import BACKEND_LABELS, ENGINE_LABELS, analysis_to_html, quiz_back_html
from .ocr_engine import describe_ocr_backends
from .pipeline import OcrSubtitlePipeline, SubtitlePipeline
from .storage import STATUS_DONE, STATUS_LEARNING, StudyStore, normalize_english
from .stt_engine import whisper_ready
from .translator import TranslationService, check_ollama
from .ui_overlay import SubtitleOverlay

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 유틸리티
# ---------------------------------------------------------------------------
def make_app_icon() -> QIcon:
    """간단한 'DS' 아이콘을 코드로 그린다 (외부 이미지 파일 불필요)."""
    pm = QPixmap(64, 64)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setBrush(QColor("#2563EB"))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawRoundedRect(2, 2, 60, 60, 14, 14)
    p.setPen(QColor("#FFFFFF"))
    f = QFont("Segoe UI", 24) if sys.platform == "win32" else QApplication.font()
    f.setPointSize(24)
    f.setBold(True)
    p.setFont(f)
    p.drawText(pm.rect(), Qt.AlignmentFlag.AlignCenter, "DS")
    p.end()
    return QIcon(pm)


def open_in_explorer(path: Path) -> None:
    """탐색기(파일 관리자)로 폴더를 연다."""
    target = str(path)
    try:
        if sys.platform.startswith("win"):
            os.startfile(target)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", target])
        else:
            subprocess.Popen(["xdg-open", target])
    except Exception:
        QDesktopServices.openUrl(QUrl.fromLocalFile(target))


def _status_label(status: str) -> str:
    return "완료" if status == STATUS_DONE else "학습중"


class _WorkerSignals(QObject):
    finished = pyqtSignal(object)
    failed = pyqtSignal(str)


class _FunctionTask(QRunnable):
    """백그라운드 스레드에서 함수 하나를 실행하고 결과를 Qt 시그널로 돌려준다."""

    def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any):
        super().__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs
        self.signals = _WorkerSignals()

    def run(self) -> None:  # noqa: D401
        try:
            result = self.fn(*self.args, **self.kwargs)
            self.signals.finished.emit(result)
        except Exception as exc:
            logger.exception("background task failed")
            self.signals.failed.emit(f"{type(exc).__name__}: {exc}")


class PipelineBridge(QObject):
    event = pyqtSignal(int, str, object)


# ---------------------------------------------------------------------------
# 단어 직접 추가/편집 대화상자
# ---------------------------------------------------------------------------
class VocabDialog(QDialog):
    def __init__(self, parent: Optional[QWidget] = None, item: Optional[Dict[str, Any]] = None):
        super().__init__(parent)
        self.setWindowTitle("단어·표현 편집" if item else "단어·표현 추가")
        self.setMinimumWidth(460)
        self._item = item or {}
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.ed_term = QLineEdit(self._item.get("term", ""))
        self.ed_term.setPlaceholderText("예: figure out, make sense")
        self.ed_meaning = QLineEdit(self._item.get("meaning_ko", ""))
        self.ed_meaning.setPlaceholderText("한국어 뜻")
        self.cb_pos = QComboBox()
        self.cb_pos.setEditable(True)
        self.cb_pos.addItems(["명사", "동사", "형용사", "부사", "구동사", "관용구", "기타"])
        pos0 = self._item.get("part_of_speech", "")
        if pos0:
            self.cb_pos.setCurrentText(pos0)
        self.ed_nuance = QPlainTextEdit(self._item.get("nuance_ko", ""))
        self.ed_nuance.setPlaceholderText("뉘앙스·쓰임새 메모")
        self.ed_nuance.setFixedHeight(64)
        self.ed_ex_en = QLineEdit(self._item.get("example_en", ""))
        self.ed_ex_en.setPlaceholderText("영어 예문")
        self.ed_ex_ko = QLineEdit(self._item.get("example_ko", ""))
        self.ed_ex_ko.setPlaceholderText("예문 한국어 해석")
        self.ed_link = QLineEdit(self._item.get("link", ""))
        self.ed_link.setPlaceholderText("비워 두면 Naver 사전 링크 자동")
        form.addRow("단어·표현 *", self.ed_term)
        form.addRow("뜻", self.ed_meaning)
        form.addRow("품사", self.cb_pos)
        form.addRow("뉘앙스", self.ed_nuance)
        form.addRow("예문 (영어)", self.ed_ex_en)
        form.addRow("예문 (한국어)", self.ed_ex_ko)
        form.addRow("링크", self.ed_link)
        layout.addLayout(form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("저장")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("취소")
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _on_accept(self) -> None:
        if not self.ed_term.text().strip():
            QMessageBox.information(self, "확인", "단어·표현을 입력하세요.")
            return
        self.accept()

    def get_data(self) -> Dict[str, str]:
        term = self.ed_term.text().strip()
        link = self.ed_link.text().strip() or dictionary_links(term)["naver"]
        return {
            "term": term,
            "meaning_ko": self.ed_meaning.text().strip(),
            "part_of_speech": self.cb_pos.currentText().strip(),
            "nuance_ko": self.ed_nuance.toPlainText().strip(),
            "example_en": self.ed_ex_en.text().strip(),
            "example_ko": self.ed_ex_ko.text().strip(),
            "link": link,
        }


# ---------------------------------------------------------------------------
# 화면 자막 영역(ROI) 선택기
# ---------------------------------------------------------------------------
class RegionSelector(QWidget):
    """화면 전체를 덮는 반투명 영역 선택기 — 영어 자막 영역(ROI)을 드래그로 지정.

    - 드래그 중 픽셀 크기(가로×세로)를 표시, 놓으면 selected(dict) 시그널을 emit
    - Esc 또는 오른쪽 클릭으로 취소(cancelled 시그널)
    - 좌표는 화면 픽셀 기준(고해상도 배율이면 devicePixelRatio 적용)
    """

    selected = pyqtSignal(dict)
    cancelled = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None, hint: str = ""):
        super().__init__(parent)
        self.setWindowTitle("자막 영역 지정")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._origin: Optional[QPoint] = None
        self._current: Optional[QPoint] = None
        self._screen_geometry: Optional[QRect] = None
        self._hint = hint or (
            "영어 자막 영역을 마우스로 드래그하세요  ·  자막이 표시되는 부분만 감싸면 됩니다  ·  Esc: 취소"
        )

    # ------------------------------------------------------------------ 표시
    def start(self) -> None:
        """커서가 있는 모니터(없으면 주 모니터) 전체를 덮어 표시한다."""
        screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        if screen is not None:
            self._screen_geometry = QRect(screen.geometry())
            self.setGeometry(self._screen_geometry)
        else:
            self._screen_geometry = QRect(0, 0, 1920, 1080)
            self.setGeometry(self._screen_geometry)
        self.showFullScreen()
        self.raise_()
        self.activateWindow()
        self.setFocus()

    @staticmethod
    def _rect_between(a: QPoint, b: QPoint) -> QRect:
        """두 점을 꼭짓점으로 하는 사각형 (가로·세로 길이를 정확히 dx, dy 로)."""
        x0, x1 = sorted((int(a.x()), int(b.x())))
        y0, y1 = sorted((int(a.y()), int(b.y())))
        return QRect(x0, y0, max(0, x1 - x0), max(0, y1 - y0))

    def roi_from_rect(self, rect: QRect) -> Dict[str, int]:
        """로컬(위젯) 좌표 사각형을 화면 픽셀 기준 ROI 딕셔너리로 바꿘다."""
        rect = rect.normalized()
        geo = self._screen_geometry or QRect(0, 0, 0, 0)
        dpr = 1.0
        try:
            dpr = float(self.devicePixelRatioF() or 1.0)
        except Exception:
            dpr = 1.0
        if dpr <= 0:
            dpr = 1.0
        left = int(round((geo.x() + rect.x()) * dpr))
        top = int(round((geo.y() + rect.y()) * dpr))
        width = int(round(rect.width() * dpr))
        height = int(round(rect.height() * dpr))
        return {"left": max(0, left), "top": max(0, top), "width": max(0, width), "height": max(0, height)}

    def finish_selection(self, rect: QRect) -> None:
        """선택 완료 처리 — ROI 를 emit 하고 닫는다."""
        roi = self.roi_from_rect(rect)
        self.selected.emit(roi)
        self.close()

    def cancel(self) -> None:
        self.cancelled.emit()
        self.close()

    # ------------------------------------------------------------------ 이벤트
    def paintEvent(self, event) -> None:  # noqa: N802 (Qt 이름)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(0, 0, 0, 130))

        if self._origin is not None and self._current is not None:
            r = self._rect_between(self._origin, self._current)
            # 선택 영역을 밝게(투명하게) 뚫어 보여 준다
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
            painter.fillRect(r, Qt.GlobalColor.transparent)
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            painter.setPen(QPen(QColor("#22D3EE"), 2))
            painter.drawRect(r)
            label = f"{r.width()} × {r.height()} px"
            f = painter.font()
            f.setPixelSize(15)
            f.setBold(True)
            painter.setFont(f)
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(label) + 16
            tx = min(max(8, r.left()), max(8, self.width() - tw - 8))
            ty = r.top() - 30 if r.top() > 40 else r.bottom() + 8
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(17, 24, 39, 225))
            painter.drawRoundedRect(QRect(tx, ty, tw, 24), 6, 6)
            painter.setPen(QColor("#E0F2FE"))
            painter.drawText(QRect(tx, ty, tw, 24), Qt.AlignmentFlag.AlignCenter, label)
            painter.setBrush(Qt.BrushStyle.NoBrush)

        # 상단 안내
        f = painter.font()
        f.setPixelSize(17)
        f.setBold(True)
        painter.setFont(f)
        fm = painter.fontMetrics()
        hw = fm.horizontalAdvance(self._hint) + 36
        hr = QRect(max(0, (self.width() - hw) // 2), 28, hw, 42)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(17, 24, 39, 230))
        painter.drawRoundedRect(hr, 10, 10)
        painter.setPen(QColor("#F8FAFC"))
        painter.drawText(hr, Qt.AlignmentFlag.AlignCenter, self._hint)
        painter.end()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.RightButton:
            self.cancel()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._origin = event.position().toPoint()
            self._current = self._origin
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._origin is not None:
            self._current = event.position().toPoint()
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton or self._origin is None:
            super().mouseReleaseEvent(event)
            return
        rect = self._rect_between(self._origin, event.position().toPoint())
        self._origin = None
        self._current = None
        self.update()
        if rect.width() < 20 or rect.height() < 10:
            return  # 너무 작으면 무시하고 다시 지정하게 한다
        self.finish_selection(rect)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            self.cancel()
            return
        super().keyPressEvent(event)


# ---------------------------------------------------------------------------
# 메인 창
# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        ensure_home()
        self.cfg: AppConfig = load_config()
        self.store = StudyStore()
        self._generation = 0
        self.overlay = SubtitleOverlay(self.cfg)
        self.bridge = PipelineBridge()
        self.pipeline: Optional[SubtitlePipeline] = None
        self.pool = QThreadPool.globalInstance()
        self._active_tasks: set = set()
        self.current_result: Optional[Dict[str, Any]] = None
        self._analysis_by_text: Dict[str, Dict[str, Any]] = {}
        self._sentence_rows: Dict[int, Dict[str, Any]] = {}
        self._vocab_rows: Dict[int, Dict[str, Any]] = {}
        self._really_quit = False
        self._tray_notice_shown = False
        self.tray: Optional[QSystemTrayIcon] = None

        # 퀴즈 상태
        self.quiz_cards: List[Dict[str, Any]] = []
        self.quiz_index = 0
        self.quiz_flipped = False

        self.setWindowTitle(f"DualSub Studio v{__version__} — 한영 동시 자막 & 영어 학습")
        self.setWindowIcon(make_app_icon())
        self.resize(1160, 800)

        self._build_central()
        self._build_shortcuts()
        self._connect_signals()
        self._load_settings_into_widgets()
        self._setup_tray()
        self._geometry_timer = QTimer(self)
        self._geometry_timer.setSingleShot(True)
        self._geometry_timer.setInterval(700)
        self._geometry_timer.timeout.connect(self._save_geometry_now)

        self.refresh_devices()
        self.refresh_library()
        self.load_quiz()

        self.statusBar().showMessage(
            "준비 완료 — 로컬 전용 · 음성 인식은 미리 준비한 Whisper 모델이 필요합니다."
        )
        QTimer.singleShot(300, self._show_overlay_on_start)

    # ------------------------------------------------------------------ 레이아웃
    def _build_central(self) -> None:
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_tab_live(), "① 실시간 자막")
        self.tabs.addTab(self._build_tab_library(), "② 내 문장·단어장")
        self.tabs.addTab(self._build_tab_quiz(), "③ 복습 퀴즈")
        self.tabs.addTab(self._build_tab_settings(), "④ 설정")
        self.setCentralWidget(self.tabs)
        self.setStatusBar(QStatusBar(self))

    # ------------------------------------------------------------------ 탭1: 실시간 자막
    def _build_tab_live(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)

        controls = QGroupBox("자막 시작 · 엔진 선택")
        cv = QVBoxLayout(controls)

        # --- 자막 방식: 음성 인식(STT) / 화면 자막 OCR ---
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("🎯 자막 방식:"))
        self.cb_capture_mode = QComboBox()
        self.cb_capture_mode.addItem("음성 인식 (STT)", MODE_STT)
        self.cb_capture_mode.addItem("화면 자막 OCR (고속 · 자막 켜짐용)", MODE_OCR)
        self.cb_capture_mode.setToolTip(
            "음성 인식: 영상 소리를 받아씁니다 (문장이 끝나야 표시 → 2~6초 지연).\n"
            "화면 OCR: 화면에 뜬 영어 자막을 바로 읽습니다 (영어 자막 켜짐 · 0.3~0.5초 내외 · 100% 무료)."
        )
        self.cb_capture_mode.setMinimumWidth(240)
        mode_row.addWidget(self.cb_capture_mode)
        self.lbl_mode_hint = QLabel("영상 소리를 듣고 받아쓰기 (문장이 끝나면 표시)")
        self.lbl_mode_hint.setStyleSheet("color: #555; font-size: 12px;")
        self.lbl_mode_hint.setWordWrap(True)
        mode_row.addWidget(self.lbl_mode_hint, 1)
        cv.addLayout(mode_row)

        # --- 화면 OCR 설정 (OCR 모드일 때 활성) ---
        ocr_row = QHBoxLayout()
        self.btn_ocr_region = QPushButton("🎯 자막 영역 지정")
        self.btn_ocr_region.setToolTip("화면에서 영어 자막이 표시되는 부분만 마우스로 드래그해 주세요. (Esc 취소)")
        ocr_row.addWidget(self.btn_ocr_region)
        self.lbl_ocr_roi = QLabel("미지정")
        self.lbl_ocr_roi.setStyleSheet("font-weight: bold; color: #1F2937;")
        self.lbl_ocr_roi.setMinimumWidth(190)
        ocr_row.addWidget(self.lbl_ocr_roi)
        ocr_row.addSpacing(8)
        ocr_row.addWidget(QLabel("OCR 엔진:"))
        self.cb_ocr_backend = QComboBox()
        mac = sys.platform == "darwin"
        self.cb_ocr_backend.addItem("자동 (RapidOCR 우선)" if mac else OCR_BACKEND_LABELS[OCR_BACKEND_AUTO], OCR_BACKEND_AUTO)
        if not mac:
            self.cb_ocr_backend.addItem(OCR_BACKEND_LABELS[OCR_BACKEND_WINDOWS], OCR_BACKEND_WINDOWS)
        self.cb_ocr_backend.addItem(OCR_BACKEND_LABELS[OCR_BACKEND_RAPIDOCR], OCR_BACKEND_RAPIDOCR)
        self.cb_ocr_backend.setToolTip(
            "자동: RapidOCR → Tesseract" if mac else
            "자동: Windows 기본 OCR(winocr) → RapidOCR → Tesseract 순서로 설치된 것을 사용합니다. 전부 무료·로컬입니다."
        )
        ocr_row.addWidget(self.cb_ocr_backend)
        ocr_row.addWidget(QLabel("캡처 간격:"))
        self.sp_ocr_interval = QDoubleSpinBox()
        self.sp_ocr_interval.setRange(float(OCR_INTERVAL_MIN), float(OCR_INTERVAL_MAX))
        self.sp_ocr_interval.setSingleStep(0.05)
        self.sp_ocr_interval.setDecimals(2)
        self.sp_ocr_interval.setSuffix(" 초")
        self.sp_ocr_interval.setValue(0.25)
        self.sp_ocr_interval.setToolTip("화면을 다시 읽는 간격 (0.15~1.0초). 기본 0.25초.")
        ocr_row.addWidget(self.sp_ocr_interval)
        ocr_row.addStretch(1)
        cv.addLayout(ocr_row)

        ocr_status_row = QHBoxLayout()
        self.lbl_ocr_status = QLabel("")
        self.lbl_ocr_status.setStyleSheet("color: #555; font-size: 12px;")
        self.lbl_ocr_status.setWordWrap(True)
        ocr_status_row.addWidget(self.lbl_ocr_status, 1)
        cv.addLayout(ocr_status_row)

        row1 = QHBoxLayout()
        self.btn_start = QPushButton("▶ 자막 시작 (F5)")
        self.btn_stop = QPushButton("■ 정지 (F6)")
        self.btn_start.setStyleSheet(
            "QPushButton { background-color: #2563EB; color: white; font-weight: bold;"
            " padding: 8px 16px; border-radius: 8px; }"
            "QPushButton:hover { background-color: #1D4ED8; }"
            "QPushButton:disabled { background-color: #9DB8F0; }"
        )
        self.btn_stop.setStyleSheet("QPushButton { padding: 8px 16px; border-radius: 8px; }")
        self.btn_stop.setEnabled(False)
        row1.addWidget(self.btn_start)
        row1.addWidget(self.btn_stop)
        row1.addSpacing(12)
        row1.addWidget(QLabel("번역:"))
        self.cb_engine = QComboBox()
        self.cb_engine.addItem("Ollama 로컬 (무료)", ENGINE_OLLAMA)
        row1.addWidget(self.cb_engine)
        row1.addWidget(QLabel("Whisper:"))
        self.cb_whisper = QComboBox()
        for label, val in (
            ("tiny (가장 빠름)", "tiny"),
            ("base (권장)", "base"),
            ("small (정확↑)", "small"),
            ("medium (고사양)", "medium"),
        ):
            self.cb_whisper.addItem(label, val)
        row1.addWidget(self.cb_whisper)
        row1.addWidget(QLabel("언어:"))
        self.cb_lang = QComboBox()
        self.cb_lang.addItem("자동 감지 (한↔영)", "auto")
        self.cb_lang.addItem("한국어 → 영어", "ko")
        self.cb_lang.addItem("영어 → 한국어", "en")
        row1.addWidget(self.cb_lang)
        row1.addStretch(1)
        cv.addLayout(row1)

        row2 = QHBoxLayout()
        self.cb_source = QComboBox()
        self.cb_source.addItem("컴퓨터 소리", "system")
        self.cb_source.addItem("마이크", "mic")
        row2.addWidget(self.cb_source)
        self.cb_device = QComboBox()
        self.cb_device.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        row2.addWidget(self.cb_device, 1)
        self.btn_refresh_dev = QPushButton("🔄 장치 새로고침")
        row2.addWidget(self.btn_refresh_dev)
        if sys.platform == "darwin":
            help_button = QPushButton("Mac 입력 안내")
            help_button.clicked.connect(self._show_mac_audio_help)
            row2.addWidget(help_button)
        cv.addLayout(row2)
        hint = QLabel(
            "• 컴퓨터 소리는 재생 중인 다른 앱과 알림까지 포함할 수 있습니다. 마이크는 주변 대화도 인식합니다.\n"
            "• 동의하면 이 컴퓨터의 Ollama에서만 원문을 처리합니다. 거절하면 원문만 표시합니다. "
            "입력과 번역 설정은 정지 후 다시 시작할 때 적용됩니다. OCR은 영어 자막 전용입니다."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #555; font-size: 12px;")
        cv.addWidget(hint)
        v.addWidget(controls)

        status_row = QHBoxLayout()
        self.live_status_label = QLabel("● 대기 중")
        self.live_status_label.setTextFormat(Qt.TextFormat.PlainText)
        self.live_status_label.setStyleSheet("font-weight: bold; color: #1F2937;")
        self.live_status_label.setWordWrap(True)
        self.live_status_label.setTextFormat(Qt.TextFormat.PlainText)
        status_row.addWidget(self.live_status_label, 1)
        self.session_label = QLabel()
        self.session_label.setTextFormat(Qt.TextFormat.PlainText)
        self.session_label.setStyleSheet("font-weight: bold; color: #995110;")
        status_row.addWidget(self.session_label)
        v.addLayout(status_row)

        self.history_list = QListWidget()
        self.history_list.setWordWrap(True)
        self.history_list.setStyleSheet("QListWidget::item { padding: 6px 4px; }")
        self.history_list.setToolTip("문장을 더블클릭하면 학습장에 저장됩니다.")
        v.addWidget(self.history_list, 1)

        row3 = QHBoxLayout()
        self.btn_save_selected = QPushButton("⭐ 선택 문장 저장")
        self.btn_analyze_selected = QPushButton("🔍 선택 문장 표현 분석")
        self.btn_clear_history = QPushButton("🗑 목록만 지우기")
        self.auto_save_check = QCheckBox("새 자막 자동 저장")
        row3.addWidget(self.btn_save_selected)
        row3.addWidget(self.btn_analyze_selected)
        self.btn_manual_google = QPushButton("Google 번역 수동 안내")
        self.btn_manual_google.setToolTip("로컬 번역에 실패한 문장을 선택하세요. 자동 복사나 전송은 없습니다.")
        self.btn_manual_google.setEnabled(False)
        row3.addWidget(self.btn_manual_google)
        row3.addWidget(self.btn_clear_history)
        row3.addStretch(1)
        row3.addWidget(self.auto_save_check)
        v.addLayout(row3)

        tip = QLabel(
            "💡 팁: 자막은 화면 위 투명 오버레이 창에 뜹니다. 오버레이를 드래그해 옮기고, [⭐ 저장]·[🔍 표현 분석] 버튼으로 "
            "현재 문장을 저장하고 분석할 수 있습니다. 번역은 이 컴퓨터의 qwen3.5:4b에서만 처리합니다."
        )
        tip.setWordWrap(True)
        tip.setStyleSheet("color: #555; font-size: 12px;")
        v.addWidget(tip)
        return w

    # ------------------------------------------------------------------ 탭2: 내 문장·단어장
    def _build_tab_library(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)

        top = QHBoxLayout()
        self.lib_search = QLineEdit()
        self.lib_search.setPlaceholderText("🔎 영어·한국어·단어 검색 (입력하면 바로 걸러집니다)")
        self.lib_search.setClearButtonEnabled(True)
        self.cb_lib_filter = QComboBox()
        self.cb_lib_filter.addItem("전체", "all")
        self.cb_lib_filter.addItem("학습중", STATUS_LEARNING)
        self.cb_lib_filter.addItem("완료", STATUS_DONE)
        self.btn_lib_refresh = QPushButton("🔄 새로고침")
        self.btn_export_csv = QPushButton("📄 CSV 내보내기")
        self.btn_export_json = QPushButton("🧾 JSON 내보내기")
        top.addWidget(self.lib_search, 1)
        top.addWidget(QLabel("상태:"))
        top.addWidget(self.cb_lib_filter)
        top.addWidget(self.btn_lib_refresh)
        top.addWidget(self.btn_export_csv)
        top.addWidget(self.btn_export_json)
        v.addLayout(top)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # 왼쪽: 문장 목록
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        self.lbl_sent_count = QLabel("📚 저장한 문장 (0)")
        self.lbl_sent_count.setStyleSheet("font-weight: bold;")
        lv.addWidget(self.lbl_sent_count)
        self.sent_list = QListWidget()
        self.sent_list.setWordWrap(True)
        self.sent_list.setStyleSheet("QListWidget::item { padding: 6px 4px; }")
        lv.addWidget(self.sent_list, 1)
        sbtn = QHBoxLayout()
        self.btn_sent_toggle = QPushButton("✅ 학습완료/학습중")
        self.btn_sent_analyze = QPushButton("🔍 표현 분석")
        self.btn_sent_delete = QPushButton("🗑 삭제")
        sbtn.addWidget(self.btn_sent_toggle)
        sbtn.addWidget(self.btn_sent_analyze)
        sbtn.addWidget(self.btn_sent_delete)
        sbtn.addStretch(1)
        lv.addLayout(sbtn)

        # 오른쪽: 단어·표현 목록
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        self.lbl_vocab_count = QLabel("🔤 단어·표현 (0)")
        self.lbl_vocab_count.setStyleSheet("font-weight: bold;")
        rv.addWidget(self.lbl_vocab_count)
        self.vocab_list = QListWidget()
        self.vocab_list.setWordWrap(True)
        self.vocab_list.setStyleSheet("QListWidget::item { padding: 6px 4px; }")
        rv.addWidget(self.vocab_list, 1)
        vbtn = QHBoxLayout()
        self.btn_vocab_add = QPushButton("➕ 직접 추가")
        self.btn_vocab_edit = QPushButton("✏️ 편집")
        self.btn_vocab_toggle = QPushButton("✅ 토글")
        self.btn_vocab_delete = QPushButton("🗑 삭제")
        vbtn.addWidget(self.btn_vocab_add)
        vbtn.addWidget(self.btn_vocab_edit)
        vbtn.addWidget(self.btn_vocab_toggle)
        vbtn.addWidget(self.btn_vocab_delete)
        vbtn.addStretch(1)
        rv.addLayout(vbtn)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([580, 480])
        v.addWidget(splitter, 3)

        detail_box = QGroupBox("문장 상세 · 표현 분석")
        dv = QVBoxLayout(detail_box)
        self.detail_meta = QLabel("문장을 선택하면 여기에 분석 결과가 표시됩니다.")
        self.detail_meta.setStyleSheet("color: #555; font-size: 12px;")
        self.detail_meta.setWordWrap(True)
        dv.addWidget(self.detail_meta)
        self.detail_browser = QTextBrowser()
        self.detail_browser.setOpenLinks(False)
        self.detail_browser.setMinimumHeight(180)
        self.detail_browser.setStyleSheet(
            "QTextBrowser { background-color: #111827; color: #E8ECF4; border: 1px solid #CBD5E1;"
            " border-radius: 8px; padding: 6px; }"
        )
        dv.addWidget(self.detail_browser, 1)
        v.addWidget(detail_box, 2)
        return w

    # ------------------------------------------------------------------ 탭3: 복습 퀴즈
    def _build_tab_quiz(self) -> QWidget:
        w = QWidget()
        self.tab_quiz = w
        v = QVBoxLayout(w)

        top = QHBoxLayout()
        top.addWidget(QLabel("복습 범위:"))
        self.cb_quiz_kind = QComboBox()
        self.cb_quiz_kind.addItem("전체 (문장 + 단어)", "all")
        self.cb_quiz_kind.addItem("문장만", "sentence")
        self.cb_quiz_kind.addItem("단어·표현만", "vocab")
        top.addWidget(self.cb_quiz_kind)
        self.chk_quiz_done = QCheckBox("완료한 카드도 포함")
        self.chk_quiz_done.setChecked(True)
        top.addWidget(self.chk_quiz_done)
        self.btn_quiz_reload = QPushButton("🔄 카드 새로 불러오기")
        top.addWidget(self.btn_quiz_reload)
        top.addStretch(1)
        self.lbl_quiz_progress = QLabel("0 / 0")
        self.lbl_quiz_progress.setStyleSheet("font-weight: bold;")
        top.addWidget(self.lbl_quiz_progress)
        v.addLayout(top)

        card = QFrame()
        card.setStyleSheet(
            "QFrame { background-color: #111827; border: 1px solid #334155; border-radius: 14px; }"
        )
        card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        cv = QVBoxLayout(card)
        cv.setContentsMargins(28, 22, 28, 22)
        self.lbl_quiz_kind = QLabel("카드를 불러오는 중…")
        self.lbl_quiz_kind.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_quiz_kind.setStyleSheet("color: #94A3B8; font-size: 12px; border: none; background: transparent;")
        cv.addWidget(self.lbl_quiz_kind)
        self.lbl_quiz_front = QLabel("")
        self.lbl_quiz_front.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_quiz_front.setWordWrap(True)
        self.lbl_quiz_front.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        f = self.lbl_quiz_front.font()
        f.setPixelSize(26)
        f.setBold(True)
        self.lbl_quiz_front.setFont(f)
        self.lbl_quiz_front.setStyleSheet("color: #F8FAFC; border: none; background: transparent;")
        cv.addWidget(self.lbl_quiz_front, 1)
        self.quiz_back_browser = QTextBrowser()
        self.quiz_back_browser.setOpenLinks(False)
        self.quiz_back_browser.setStyleSheet(
            "QTextBrowser { border: none; background: transparent; color: #E8ECF4; }"
        )
        self.quiz_back_browser.setMinimumHeight(120)
        self.quiz_back_browser.setVisible(False)
        cv.addWidget(self.quiz_back_browser, 1)
        v.addWidget(card, 1)

        btns = QHBoxLayout()
        btns.addStretch(1)
        self.btn_quiz_flip = QPushButton("뒷면 보기 (Space)")
        self.btn_quiz_known = QPushButton("✔ 알고 있음 (1)")
        self.btn_quiz_again = QPushButton("↺ 다시 보기 (2)")
        self.btn_quiz_known.setStyleSheet(
            "QPushButton { background-color: #16A34A; color: white; font-weight: bold;"
            " padding: 8px 18px; border-radius: 8px; }"
        )
        self.btn_quiz_again.setStyleSheet(
            "QPushButton { background-color: #F59E0B; color: white; font-weight: bold;"
            " padding: 8px 18px; border-radius: 8px; }"
        )
        for b in (self.btn_quiz_flip, self.btn_quiz_known, self.btn_quiz_again):
            b.setMinimumHeight(36)
            btns.addWidget(b)
        btns.addStretch(1)
        v.addLayout(btns)

        hint = QLabel("Space: 뒤집기 · 1: 알고 있음(완료 처리) · 2: 다시 보기(학습중 유지 + 복습 횟수 증가)")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setStyleSheet("color: #555; font-size: 12px;")
        v.addWidget(hint)
        return w

    # ------------------------------------------------------------------ 탭4: 설정
    def _build_tab_settings(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        v = QVBoxLayout(inner)

        banner = QLabel(
            "<b>이 컴퓨터에서만 번역합니다.</b> Whisper는 저장된 모델만 사용합니다.<br>"
            "번역은 로컬 qwen3.5:4b 전용입니다. 연결 실패 시 원문을 유지합니다.<br>"
            "표현 분석은 기본 규칙 또는 같은 로컬 모델을 사용합니다. API 키는 필요 없습니다."
        )
        banner.setWordWrap(True)
        banner.setTextFormat(Qt.TextFormat.RichText)
        banner.setStyleSheet(
            "background-color: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 8px;"
            " padding: 10px; color: #1E3A8A;"
        )
        v.addWidget(banner)

        # --- 번역·표현 분석 ---
        g1 = QGroupBox("번역 · 표현 분석")
        f1 = QFormLayout(g1)
        self.cb_set_engine = QComboBox()
        self.cb_set_engine.addItem("Ollama 로컬 (무료)", ENGINE_OLLAMA)
        f1.addRow("번역 엔진", self.cb_set_engine)

        self.cb_set_analysis = QComboBox()
        self.cb_set_analysis.addItem("무료 (키 불필요) — 오프라인 기본 분석기", ANALYSIS_FREE_LOCAL)
        self.cb_set_analysis.addItem("Ollama 로컬 (무료)", ANALYSIS_OLLAMA)
        f1.addRow("표현 분석", self.cb_set_analysis)

        ollama_row = QWidget()
        ol = QHBoxLayout(ollama_row)
        ol.setContentsMargins(0, 0, 0, 0)
        self.ed_ollama_url = QLineEdit(LOCAL_URL)
        self.ed_ollama_url.setReadOnly(True)
        self.cb_ollama_model = QComboBox()
        self.cb_ollama_model.addItem(LOCAL_MODEL)
        self.cb_ollama_model.setEnabled(False)
        self.btn_ollama_check = QPushButton("🔌 연결 확인")
        ol.addWidget(self.ed_ollama_url)
        ol.addWidget(self.cb_ollama_model, 1)
        ol.addWidget(self.btn_ollama_check)
        f1.addRow("Ollama 서버 · 모델", ollama_row)
        self.lbl_ollama_status = QLabel("연결 확인은 로컬 모델 목록만 조회합니다. 자동 설치는 하지 않습니다.")
        self.lbl_ollama_status.setWordWrap(True)
        self.lbl_ollama_status.setStyleSheet("color: #555; font-size: 12px;")
        f1.addRow("", self.lbl_ollama_status)

        v.addWidget(g1)

        # --- 음성 인식 ---
        g2 = QGroupBox("음성 인식 (faster-whisper · 내 PC에서 무료)")
        f2 = QFormLayout(g2)
        self.cb_set_whisper_device = QComboBox()
        mac = sys.platform == "darwin"
        self.cb_set_whisper_device.addItem("자동 (Mac CPU)" if mac else "자동 (CUDA 또는 CPU)", "auto")
        self.cb_set_whisper_device.addItem("CPU (int8)", "cpu")
        if not mac:
            self.cb_set_whisper_device.addItem("CUDA (NVIDIA GPU)", "cuda")
        f2.addRow("실행 장치", self.cb_set_whisper_device)
        self.cb_set_whisper_model = QComboBox()
        for label, val in (
            ("tiny — 가장 빠름 (~75MB)", "tiny"),
            ("base — 권장 (균형, ~148MB)", "base"),
            ("small — 정확도 우선 (~486MB)", "small"),
            ("medium — 고사양 GPU 권장 (~1.5GB)", "medium"),
        ):
            self.cb_set_whisper_model.addItem(label, val)
        f2.addRow("기본 모델", self.cb_set_whisper_model)
        self.sp_beam = QSpinBox()
        self.sp_beam.setRange(1, 5)
        self.sp_beam.setToolTip("1은 빠른 인식, 큰 값은 더 많은 후보를 비교합니다. 속도와 정확도는 환경에 따라 다릅니다.")
        f2.addRow("인식 후보 수 (1~5)", self.sp_beam)
        self.sp_silence = QSpinBox()
        self.sp_silence.setRange(150, 1500)
        self.sp_silence.setSingleStep(50)
        self.sp_silence.setSuffix(" ms")
        self.sp_silence.setToolTip("짧으면 빠르게 끊고 길면 문장 중간의 짧은 쉼을 기다립니다.")
        f2.addRow("발화 종료 무음", self.sp_silence)
        note_stt = QLabel(
            "처음 사용할 때 모델을 한 번 내려받습니다(인터넷 필요). 이후에는 오프라인으로 동작하며 오디오는 PC 밖으로 나가지 않습니다."
        )
        note_stt.setWordWrap(True)
        note_stt.setStyleSheet("color: #555; font-size: 12px;")
        f2.addRow("", note_stt)
        v.addWidget(g2)

        # --- 오버레이 ---
        g3 = QGroupBox("자막 오버레이")
        f3 = QFormLayout(g3)
        self.cb_font_family = QComboBox()
        self.cb_font_family.setEditable(True)
        self.cb_font_family.addItems(["Malgun Gothic", "맑은 고딕", "NanumGothic", "Segoe UI", "Arial"])
        f3.addRow("글꼴", self.cb_font_family)
        size_row = QWidget()
        sl = QHBoxLayout(size_row)
        sl.setContentsMargins(0, 0, 0, 0)
        self.sp_font_size = QSpinBox()
        self.sp_font_size.setRange(12, 64)
        self.sp_font_size.setSuffix(" px")
        sl.addWidget(self.sp_font_size)
        sl.addStretch(1)
        f3.addRow("글자 크기", size_row)
        op_row = QWidget()
        opl = QHBoxLayout(op_row)
        opl.setContentsMargins(0, 0, 0, 0)
        self.sl_opacity = QSlider(Qt.Orientation.Horizontal)
        self.sl_opacity.setRange(20, 100)
        self.lbl_opacity = QLabel("72%")
        self.lbl_opacity.setMinimumWidth(44)
        opl.addWidget(self.sl_opacity, 1)
        opl.addWidget(self.lbl_opacity)
        f3.addRow("배경 불투명도", op_row)
        opt_row = QWidget()
        opr = QHBoxLayout(opt_row)
        opr.setContentsMargins(0, 0, 0, 0)
        self.chk_always_top = QCheckBox("항상 위에 표시")
        self.chk_click_through = QCheckBox("마우스 클릭 투과 (버튼을 누를 수 없게 됨)")
        self.chk_show_prev = QCheckBox("이전 문장 한 줄 함께 표시")
        opr.addWidget(self.chk_always_top)
        opr.addWidget(self.chk_click_through)
        opr.addWidget(self.chk_show_prev)
        opr.addStretch(1)
        f3.addRow("표시 옵션", opt_row)
        ov_btns = QWidget()
        obl = QHBoxLayout(ov_btns)
        obl.setContentsMargins(0, 0, 0, 0)
        self.btn_overlay_toggle = QPushButton("👁 오버레이 보이기/숨기기")
        self.btn_overlay_reset = QPushButton("📍 위치·크기 초기화")
        obl.addWidget(self.btn_overlay_toggle)
        obl.addWidget(self.btn_overlay_reset)
        obl.addStretch(1)
        f3.addRow("", ov_btns)
        v.addWidget(g3)

        # --- 저장·데이터 ---
        g4 = QGroupBox("저장 · 데이터")
        f4 = QFormLayout(g4)
        path_label = QLabel(
            f"데이터 폴더: <code>{app_home()}</code><br>"
            f"학습 DB: <code>{db_path()}</code><br>"
            "학습장과 설정은 로컬에 저장됩니다. 외부 API를 사용하지 않습니다."
        )
        path_label.setTextFormat(Qt.TextFormat.RichText)
        path_label.setWordWrap(True)
        f4.addRow("", path_label)
        data_btns = QWidget()
        dbl = QHBoxLayout(data_btns)
        dbl.setContentsMargins(0, 0, 0, 0)
        self.btn_open_data = QPushButton("📂 데이터 폴더 열기")
        self.btn_save_settings = QPushButton("💾 설정 저장")
        self.btn_save_settings.setStyleSheet(
            "QPushButton { background-color: #2563EB; color: white; font-weight: bold;"
            " padding: 8px 18px; border-radius: 8px; }"
        )
        self.lbl_settings_saved = QLabel("")
        self.lbl_settings_saved.setStyleSheet("color: #15803D; font-size: 12px;")
        dbl.addWidget(self.btn_open_data)
        dbl.addWidget(self.btn_save_settings)
        dbl.addWidget(self.lbl_settings_saved)
        dbl.addStretch(1)
        f4.addRow("", data_btns)
        v.addWidget(g4)

        v.addStretch(1)
        scroll.setWidget(inner)
        return scroll

    # ------------------------------------------------------------------ 단축키 / 시그널
    def _build_shortcuts(self) -> None:
        self._shortcuts = []
        for key, slot in (
            ("F5", self.start_pipeline),
            ("F6", self.stop_pipeline),
            ("F8", self._toggle_overlay),
        ):
            sc = QShortcut(QKeySequence(key), self)
            sc.activated.connect(slot)
            self._shortcuts.append(sc)

    def _connect_signals(self) -> None:
        # 실시간 탭
        self.btn_start.clicked.connect(self.start_pipeline)
        self.btn_stop.clicked.connect(self.stop_pipeline)
        self.btn_refresh_dev.clicked.connect(self.refresh_devices)
        self.sp_beam.valueChanged.connect(self._mark_settings_dirty)
        self.sp_silence.valueChanged.connect(self._mark_settings_dirty)
        self.cb_source.currentIndexChanged.connect(self.refresh_devices)
        self.cb_capture_mode.currentIndexChanged.connect(self._on_mode_changed)
        self.btn_ocr_region.clicked.connect(self._select_ocr_region)
        self.cb_ocr_backend.currentIndexChanged.connect(self._on_ocr_settings_changed)
        self.sp_ocr_interval.valueChanged.connect(self._on_ocr_settings_changed)
        self.btn_save_selected.clicked.connect(self._save_selected_history)
        self.btn_analyze_selected.clicked.connect(self._analyze_selected_history)
        self.history_list.currentItemChanged.connect(self._update_manual_google)
        self.btn_manual_google.clicked.connect(self._show_manual_google)
        self.btn_clear_history.clicked.connect(self.history_list.clear)
        self.history_list.itemDoubleClicked.connect(lambda _item: self._save_selected_history())

        # 파이프라인 브리지
        self.bridge.event.connect(self._pipeline_event)

        # 탭 전환 시 최신 데이터로 갱신 (복습 퀴즈 카드·학습장 목록)
        self.tabs.currentChanged.connect(self._on_tab_changed)

        # 오버레이
        self.overlay.save_clicked.connect(self._on_overlay_save)
        self.overlay.analyze_clicked.connect(self._on_overlay_analyze)
        self.overlay.font_size_changed.connect(self._on_overlay_font_size)
        self.overlay.geometry_changed.connect(self._on_overlay_geometry)

        # 내 문장·단어장 탭
        self.lib_search.textChanged.connect(lambda _t: self.refresh_library())
        self.cb_lib_filter.currentIndexChanged.connect(lambda _i: self.refresh_library())
        self.btn_lib_refresh.clicked.connect(lambda: self.refresh_library())
        self.sent_list.itemSelectionChanged.connect(self._show_selected_sentence)
        self.sent_list.itemDoubleClicked.connect(lambda _i: self._toggle_selected_sentence())
        self.btn_sent_toggle.clicked.connect(self._toggle_selected_sentence)
        self.btn_sent_analyze.clicked.connect(self._analyze_selected_sentence)
        self.btn_sent_delete.clicked.connect(self._delete_selected_sentence)
        self.vocab_list.itemDoubleClicked.connect(lambda _i: self._edit_selected_vocab())
        self.btn_vocab_add.clicked.connect(self._add_vocab)
        self.btn_vocab_edit.clicked.connect(self._edit_selected_vocab)
        self.btn_vocab_toggle.clicked.connect(self._toggle_selected_vocab)
        self.btn_vocab_delete.clicked.connect(self._delete_selected_vocab)
        self.btn_export_csv.clicked.connect(self._export_csv)
        self.btn_export_json.clicked.connect(self._export_json)

        # 복습 퀴즈 탭
        self.btn_quiz_reload.clicked.connect(self.load_quiz)
        self.cb_quiz_kind.currentIndexChanged.connect(lambda _i: self.load_quiz())
        self.chk_quiz_done.toggled.connect(lambda _c: self.load_quiz())
        self.btn_quiz_flip.clicked.connect(self.flip_card)
        self.btn_quiz_known.clicked.connect(lambda: self.answer_quiz(True))
        self.btn_quiz_again.clicked.connect(lambda: self.answer_quiz(False))
        for key, slot in (
            ("Space", self.flip_card),
            ("1", lambda: self.answer_quiz(True)),
            ("2", lambda: self.answer_quiz(False)),
        ):
            sc = QShortcut(QKeySequence(key), self.tab_quiz)
            sc.activated.connect(slot)
            self._shortcuts.append(sc)

        # 설정 탭
        self.cb_set_engine.currentIndexChanged.connect(lambda _i: self._mark_settings_dirty())
        self.cb_set_analysis.currentIndexChanged.connect(lambda _i: self._mark_settings_dirty())
        self.btn_ollama_check.clicked.connect(self._check_ollama_clicked)
        self.sl_opacity.valueChanged.connect(self._opacity_changed)
        self.sp_font_size.valueChanged.connect(self._font_size_spin_changed)
        self.btn_overlay_toggle.clicked.connect(self._toggle_overlay)
        self.btn_overlay_reset.clicked.connect(self._reset_overlay_position)
        self.btn_open_data.clicked.connect(lambda: open_in_explorer(app_home()))
        self.btn_save_settings.clicked.connect(lambda: self._save_settings_from_widgets(show_feedback=True))

    def _mark_settings_dirty(self) -> None:
        self.lbl_settings_saved.setText("변경 사항이 있습니다 — [💾 설정 저장]을 누르세요.")

    # ------------------------------------------------------------------ 자막 방식 / OCR 설정
    def _ocr_status_text(self) -> str:
        try:
            return describe_ocr_backends()
        except Exception:
            return ""

    def _apply_mode_widget_states(self, mode: str) -> None:
        """선택된 자막 방식에 따라 활성화되는 위젯을 바꿘다."""
        is_ocr = (mode == MODE_OCR)
        for w in (self.btn_ocr_region, self.cb_ocr_backend, self.sp_ocr_interval):
            w.setEnabled(is_ocr)
        for w in (self.cb_whisper, self.cb_lang, self.cb_source, self.cb_device, self.btn_refresh_dev):
            w.setEnabled(not is_ocr)
        if is_ocr:
            self.lbl_mode_hint.setText("화면에 뜬 영어 자막을 바로 읽습니다 (영어 자막 켜짐 · 고속 · 100% 무료)")
        else:
            self.lbl_mode_hint.setText("영상 소리를 듣고 받아쓰기 (문장이 끝나면 표시)")

    def _on_mode_changed(self, *_args: Any) -> None:
        mode = self.cb_capture_mode.currentData() or MODE_STT
        self.cfg.capture_mode = mode
        self._apply_mode_widget_states(mode)
        self._on_ocr_settings_changed()

    def _on_ocr_settings_changed(self, *_args: Any) -> None:
        if not hasattr(self, "cb_ocr_backend"):
            return
        self.cfg.ocr_backend = self.cb_ocr_backend.currentData() or OCR_BACKEND_AUTO
        try:
            self.cfg.ocr_interval_sec = float(self.sp_ocr_interval.value())
        except Exception:
            pass
        self.lbl_ocr_roi.setText(format_roi_label(self.cfg))
        self.lbl_ocr_status.setText(self._ocr_status_text())
        try:
            save_config(self.cfg)
        except Exception:
            logger.exception("OCR 설정 저장 실패")

    def _select_ocr_region(self) -> None:
        """전체 화면 반투명 선택기를 띄워 자막 영역(ROI)을 드래그로 받는다."""
        self._was_visible_before_region = self.isVisible()
        try:
            self.hide()
        except Exception:
            pass
        sel = RegionSelector(self)
        self._region_selector = sel
        sel.selected.connect(self._on_region_selected)
        sel.cancelled.connect(self._on_region_cancelled)
        QTimer.singleShot(150, sel.start)

    def _on_region_selected(self, roi: Dict[str, int]) -> None:
        set_ocr_roi(self.cfg, int(roi.get("left", 0)), int(roi.get("top", 0)),
                    int(roi.get("width", 0)), int(roi.get("height", 0)))
        try:
            save_config(self.cfg)
        except Exception:
            logger.exception("ROI 저장 실패")
        self.lbl_ocr_roi.setText(format_roi_label(self.cfg))
        self._restore_after_region_selection()
        self.statusBar().showMessage(
            f"자막 영역을 지정했습니다 — {format_roi_label(self.cfg)}  (영어 자막을 켜고 [▶ 자막 시작 (F5)]을 누르세요)",
            7000,
        )

    def _on_region_cancelled(self) -> None:
        self._restore_after_region_selection()
        self.statusBar().showMessage("자막 영역 지정을 취소했습니다.", 3000)

    def _restore_after_region_selection(self) -> None:
        self._region_selector = None
        if getattr(self, "_was_visible_before_region", True):
            self.showNormal()
            self.raise_()
            self.activateWindow()

    def _on_tab_changed(self, index: int) -> None:
        widget = self.tabs.widget(index)
        if widget is self.tab_quiz:
            # 저장된 문장·단어가 늘었을 수 있으므로 퀴즈 탭에 들어올 때마다 카드를 새로 채운다
            self.load_quiz()
        elif index == 1:
            self.refresh_library()

    # ------------------------------------------------------------------ 설정 위젯 <-> cfg
    def _set_combo_data(self, combo: QComboBox, value: Any) -> None:
        idx = combo.findData(value)
        if idx >= 0 and idx != combo.currentIndex():
            combo.blockSignals(True)
            combo.setCurrentIndex(idx)
            combo.blockSignals(False)

    def _load_settings_into_widgets(self) -> None:
        c = self.cfg
        self._set_combo_data(self.cb_engine, c.translation_engine)
        self._set_combo_data(self.cb_whisper, c.whisper_model)
        self._set_combo_data(self.cb_lang, c.whisper_language)
        self._set_combo_data(self.cb_source, c.audio_source)
        self.auto_save_check.setChecked(bool(c.auto_save_subtitles))

        # 자막 방식 · 화면 OCR 설정
        self._set_combo_data(self.cb_capture_mode, c.capture_mode)
        self._set_combo_data(self.cb_ocr_backend, c.ocr_backend)
        self.sp_ocr_interval.blockSignals(True)
        self.sp_ocr_interval.setValue(float(c.ocr_interval_sec))
        self.sp_ocr_interval.blockSignals(False)
        self.lbl_ocr_roi.setText(format_roi_label(c))
        self.lbl_ocr_status.setText(self._ocr_status_text())
        self._apply_mode_widget_states(c.capture_mode)

        self._set_combo_data(self.cb_set_engine, c.translation_engine)
        self._set_combo_data(self.cb_set_analysis, c.analysis_backend)
        self._set_combo_data(self.cb_set_whisper_device, c.whisper_device)
        self.sp_beam.setValue(c.stt_beam_size)
        self.sp_silence.setValue(c.vad_silence_ms)
        self._set_combo_data(self.cb_set_whisper_model, c.whisper_model)

        if self.cb_font_family.findText(c.overlay_font_family) < 0:
            self.cb_font_family.addItem(c.overlay_font_family)
        self.cb_font_family.setCurrentText(c.overlay_font_family)
        self.sp_font_size.blockSignals(True)
        self.sp_font_size.setValue(int(c.overlay_font_size))
        self.sp_font_size.blockSignals(False)
        self.sl_opacity.blockSignals(True)
        self.sl_opacity.setValue(int(round(c.overlay_opacity * 100)))
        self.sl_opacity.blockSignals(False)
        self.lbl_opacity.setText(f"{int(round(c.overlay_opacity * 100))}%")
        self.chk_always_top.setChecked(bool(c.overlay_always_on_top))
        self.chk_click_through.setChecked(bool(c.overlay_click_through))
        self.chk_show_prev.setChecked(bool(c.show_previous_line))
        self.lbl_settings_saved.setText("")

    def _collect_settings_from_widgets(self, prefer: str = "live") -> AppConfig:
        """위젯 값을 설정으로 모은다.

        prefer='live'     : 실시간 자막 탭의 번역 엔진·Whisper 모델 선택을 우선 (▶ 시작 시)
        prefer='settings' : 설정 탭의 번역 엔진·Whisper 모델 선택을 우선 (💾 설정 저장 시)
        두 탭의 콤보 값은 항상 같게 맞춰 준다.
        """
        c = self.cfg.copy()
        if prefer == "settings":
            engine = self.cb_set_engine.currentData() or ENGINE_OLLAMA
            whisper_model = self.cb_set_whisper_model.currentData() or c.whisper_model
        else:
            engine = self.cb_engine.currentData() or self.cb_set_engine.currentData() or ENGINE_OLLAMA
            whisper_model = self.cb_whisper.currentData() or c.whisper_model
        c.translation_engine = engine
        c.analysis_backend = self.cb_set_analysis.currentData() or ANALYSIS_FREE_LOCAL
        self._set_combo_data(self.cb_engine, c.translation_engine)
        self._set_combo_data(self.cb_set_engine, c.translation_engine)
        c.whisper_model = whisper_model
        self._set_combo_data(self.cb_whisper, c.whisper_model)
        self._set_combo_data(self.cb_set_whisper_model, c.whisper_model)
        c.whisper_language = self.cb_lang.currentData() or c.whisper_language
        c.auto_save_subtitles = bool(self.auto_save_check.isChecked())
        c.whisper_device = self.cb_set_whisper_device.currentData() or "auto"
        c.stt_beam_size = self.sp_beam.value()
        c.vad_silence_ms = self.sp_silence.value()
        c.capture_mode = self.cb_capture_mode.currentData() or MODE_STT
        c.ocr_backend = self.cb_ocr_backend.currentData() or OCR_BACKEND_AUTO
        c.ocr_interval_sec = float(self.sp_ocr_interval.value())

        c.overlay_font_family = self.cb_font_family.currentText().strip() or "Malgun Gothic"
        c.overlay_font_size = int(self.sp_font_size.value())
        c.overlay_opacity = float(self.sl_opacity.value()) / 100.0
        c.overlay_always_on_top = bool(self.chk_always_top.isChecked())
        c.overlay_click_through = bool(self.chk_click_through.isChecked())
        c.show_previous_line = bool(self.chk_show_prev.isChecked())
        c.audio_source = self.cb_source.currentData()
        if c.audio_source == "mic":
            c.microphone_name = self.cb_device.currentData() or ""
        else:
            c.audio_device_name = self.cb_device.currentData() or ""
        return c

    def _save_settings_from_widgets(self, show_feedback: bool = True) -> None:
        cfg = self._collect_settings_from_widgets(prefer="settings")
        self.cfg = cfg
        save_config(cfg)
        self.overlay.apply_config(cfg)
        self._load_settings_into_widgets()
        msg = "✅ 설정을 저장했습니다. 실시간 자막이 실행 중이면 [정지] 후 다시 [시작]하세요."
        self.lbl_settings_saved.setText("✅ 저장됨")
        self.statusBar().showMessage(msg, 6000)
        if show_feedback:
            self.lbl_settings_saved.setText("✅ 저장됨 — 다음 [시작]부터 적용됩니다")
            if self.pipeline is not None and self.pipeline.is_running:
                QMessageBox.information(
                    self, "설정 저장",
                    "설정을 저장했습니다.\n실시간 자막이 켜져 있으므로, 새 설정을 적용하려면 [■ 정지] 후 [▶ 시작]을 눌러 주세요.",
                )

    def _opacity_changed(self, value: int) -> None:
        self.lbl_opacity.setText(f"{value}%")
        self.cfg.overlay_opacity = value / 100.0
        self.overlay.cfg.overlay_opacity = self.cfg.overlay_opacity
        self.overlay.update()
        self._mark_settings_dirty()

    def _font_size_spin_changed(self, value: int) -> None:
        self.cfg.overlay_font_size = int(value)
        self.overlay.cfg.overlay_font_size = int(value)
        self.overlay._font_size = int(value)
        self.overlay._apply_fonts()
        self._mark_settings_dirty()

    def _reset_overlay_position(self) -> None:
        self.overlay.reset_position()
        self._save_geometry_now()
        self.statusBar().showMessage("오버레이 위치·크기를 화면 아래 가운데로 되돌렸습니다.", 4000)

    def _on_overlay_font_size(self, size: int) -> None:
        self.sp_font_size.blockSignals(True)
        self.sp_font_size.setValue(int(size))
        self.sp_font_size.blockSignals(False)
        self.cfg.overlay_font_size = int(size)
        save_config(self.cfg)

    def _on_overlay_geometry(self, geom: str) -> None:
        self.cfg.overlay_geometry = geom
        self._geometry_timer.start()

    def _save_geometry_now(self) -> None:
        try:
            self.cfg.overlay_geometry = self.overlay.geometry_string()
            save_config(self.cfg)
        except Exception:
            logger.exception("geometry save failed")

    def _toggle_overlay(self) -> None:
        if self.overlay.isVisible():
            self.overlay.hide()
        else:
            self.overlay.show()
            self.overlay.raise_()

    def _show_overlay_on_start(self) -> None:
        if not self.overlay.isVisible():
            self.overlay.show()
            self.overlay.raise_()

    # ------------------------------------------------------------------ 오디오 장치
    def _show_mac_audio_help(self) -> None:
        QMessageBox.information(
            self, "Mac 오디오 입력",
            "컴퓨터 소리 · macOS 13 이상에서 재생 중인 앱의 소리와 알림을 함께 받습니다. "
            "시스템 설정 → 개인정보 보호 및 보안 → 화면 및 시스템 오디오 기록에서 실행 호스트를 확인하세요.\n\n"
            "마이크 · 시스템 설정 → 사운드 → 입력의 기본 장치를 사용합니다. "
            "개인정보 보호 및 보안 → 마이크 권한과 실제 입력 장치를 확인하세요. "
            "이미 구성된 가상 입력도 기본 장치인 경우 이 경로로 들어옵니다.\n\n"
            "입력 변경 후 정지하고 다시 시작하세요. 이 안내는 권한이나 장치를 변경하지 않습니다.",
        )

    def refresh_devices(self) -> None:
        self.cb_device.clear()
        source = self.cb_source.currentData()
        self.cb_device.addItem("기본 입력 장치" if source == "mic" else
                               ("ScreenCaptureKit" if sys.platform == "darwin" else "기본 출력 장치"), "")
        self.cb_device.setToolTip("")
        if sys.platform != "darwin":
            try:
                for d in audio_devices(source, sys.platform):
                    self.cb_device.addItem(f"{d['name']}  [{d['sample_rate']}Hz]", d["name"])
            except Exception as exc:
                self.cb_device.setToolTip(str(exc))
            name = self.cfg.microphone_name if source == "mic" else self.cfg.audio_device_name
            self._set_combo_data(self.cb_device, name)
        self._apply_mode_widget_states(self.cb_capture_mode.currentData() or MODE_STT)

    def _consent(self, cfg: AppConfig, analysis: bool = False) -> Optional[str]:
        engine = cfg.analysis_backend if analysis else cfg.translation_engine
        if engine == ANALYSIS_FREE_LOCAL:
            return ""
        if engine != ENGINE_OLLAMA:
            return ""
        scope = ("이번 표현 분석에 선택한 영어·한국어 문장을" if analysis else
                 "이번 시작부터 정지까지 인식한 모든 음성 또는 OCR 원문을")
        box = QMessageBox(self)
        box.setWindowTitle("로컬 텍스트 처리 동의")
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText(f"{scope} 이 컴퓨터에서 처리할까요?\n\n로컬 Ollama · {LOCAL_URL} · {LOCAL_MODEL}\n\n"
                    "녹음과 화면 이미지는 보내지 않습니다. 민감한 대화가 포함될 수 있으며 "
                    "이 컴퓨터의 Ollama에서만 처리합니다. 동의는 저장하지 않습니다.")
        if not analysis:
            box.setInformativeText("창을 닫아 트레이로 이동해도 로컬 처리는 계속됩니다. 정지(F6)로 중단하세요.")
        allow = box.addButton("로컬 처리 동의", QMessageBox.ButtonRole.AcceptRole)
        offline = box.addButton("로컬 분석만" if analysis else "원문만 표시", QMessageBox.ButtonRole.NoRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(offline)
        box.exec()
        if box.clickedButton() is allow:
            return engine
        return "" if box.clickedButton() is offline else None

    def _analysis_service(self) -> Optional[TranslationService]:
        cfg = self.cfg.copy()
        consent = self._consent(cfg, analysis=True)
        if consent is not None:
            return TranslationService(cfg, analysis_consent=consent)
        return None

    def _pipeline_event(self, generation: int, kind: str, value: Any) -> None:
        if generation != self._generation:
            return
        if kind == "preview":
            self.overlay.preview(value["original"])
        elif kind == "result":
            self._on_result(value)
        elif kind == "error":
            if self.pipeline and not self.pipeline.is_running:
                self.stop_pipeline(silent=True)
                self.overlay.set_state_text("● 입력 중단")
                self.overlay.set_status_text(value)
            self._on_error(value)
        elif kind == "status":
            self._on_status(value)
        else:
            self._on_pipeline_analysis(value)

    # ------------------------------------------------------------------ 실시간 파이프라인
    def start_pipeline(self) -> None:
        if self.pipeline is not None and self.pipeline.is_running:
            return
        # 현재 위젯 설정을 저장하고 서비스·오버레이에 반영
        cfg = self._collect_settings_from_widgets()
        self.cfg = cfg
        save_config(cfg)
        if cfg.capture_mode == MODE_STT and not whisper_ready(cfg.whisper_model):
            QMessageBox.information(self, "로컬 음성 모델 필요",
                                    f"Whisper {cfg.whisper_model} 파일이 없어 입력을 시작하지 않았습니다.\n"
                                    f"{models_dir()}\n자동 다운로드는 꺼져 있습니다.")
            return
        consent = self._consent(cfg)
        if consent is None:
            return
        self._generation += 1
        generation = self._generation

        def callback(kind):
            return lambda value: self.bridge.event.emit(generation, kind, value)

        service = TranslationService(cfg, translation_consent=consent)
        self.overlay.apply_config(cfg)
        self.overlay.clear()
        self.overlay.set_state_text("● 시작 중…")
        mode = cfg.capture_mode if cfg.capture_mode in (MODE_STT, MODE_OCR) else MODE_STT

        if mode == MODE_OCR:
            if not has_ocr_roi(cfg):
                QMessageBox.information(
                    self, "자막 영역 미지정",
                    "화면 OCR 모드는 먼저 영어 자막 영역을 지정해야 합니다.\n\n"
                    "[🎯 자막 영역 지정]을 누른 뒤, 넷플릭스·유튜브의 영어 자막 부분만 드래그해 주세요.",
                )
                self.overlay.set_state_text("● 대기 중")
                self.overlay.set_status_text("자막을 기다리는 중…")
                return
            self.overlay.set_status_text("화면 자막 OCR을 준비하는 중… (영어 자막을 켜 두세요)")
            init_msg = (
                f"▶ 화면 자막 OCR 시작 중… {cfg.ocr_left},{cfg.ocr_top} ({cfg.ocr_width}×{cfg.ocr_height}) 영역을 "
                f"{float(cfg.ocr_interval_sec):.2f}초 간격으로 읽습니다. (영어 자막을 켜 두세요)"
            )
            ok_msg = "화면 OCR 자막을 시작했습니다. 넷플릭스·유튜브에서 영어 자막을 켜세요."
        else:
            self.overlay.set_status_text("Whisper 모델을 준비하는 중…")
            init_msg = "▶ 시작 중… Whisper 모델을 준비하고 있습니다 (저장된 파일만 사용)."
            ok_msg = "자막을 시작했습니다. 마이크에 말하거나 선택한 출력에서 영상을 재생하세요."

        self.overlay.show()
        self.overlay.raise_()
        pipeline_type = OcrSubtitlePipeline if mode == MODE_OCR else SubtitlePipeline
        self.pipeline = pipeline_type(
            cfg, service=service, store=self.store,
            on_status=callback("status"), on_result=callback("result"),
            on_error=callback("error"), on_analysis=callback("analysis"),
        )
        if consent:
            self.pipeline.on_preview = callback("preview")
        self.pipeline.start()
        if not self.pipeline.is_running:
            # OCR 백엔드 없음·영역 미지정·시작 실패 → 버튼 상태를 원래대로
            self.pipeline = None
            self.btn_start.setEnabled(True)
            self.btn_stop.setEnabled(False)
            self.overlay.set_state_text("● 대기 중")
            if not self.live_status_label.text().startswith("⚠️"):
                self.live_status_label.setText("⚠️ 시작하지 못했습니다 — 상태 메시지를 확인하세요.")
            return
        source = "화면 OCR" if mode == MODE_OCR else self.cb_source.currentText()
        destination = ENGINE_LABELS[consent] if consent else "원문만 표시"
        self.session_label.setText(f"{source} · {destination} · F6 정지")
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.live_status_label.setText(init_msg)
        self.statusBar().showMessage(ok_msg, 5000)

    def stop_pipeline(self, silent: bool = False) -> None:
        self._generation += 1
        self.session_label.clear()
        self.overlay.cancel_preview()
        p = self.pipeline
        if p is not None:
            try:
                p.stop()
            except Exception:
                logger.exception("pipeline stop failed")
        self.pipeline = None
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        if not silent:
            self.overlay.set_state_text("● 정지됨")
            self.overlay.set_status_text("정지했습니다.")
            self.live_status_label.setText("■ 정지됨")
            self.statusBar().showMessage("자막을 정지했습니다.", 4000)

    def _on_status(self, msg: str) -> None:
        self.live_status_label.setText("ℹ️ " + msg)
        self.overlay.set_status_text(msg)
        if "OCR" in msg and "캡처 중" in msg:
            self.overlay.set_state_text("● OCR 인식 중")
        elif "캡처 중" in msg:
            self.overlay.set_state_text("● 듣는 중")
        elif "정지" in msg:
            self.overlay.set_state_text("● 정지됨")
        elif "준비" in msg or "시작" in msg:
            self.overlay.set_state_text("● 준비 중…")
        elif "완료" in msg:
            self.overlay.set_state_text("● 듣는 중")

    def _on_error(self, msg: str) -> None:
        self.live_status_label.setText("⚠️ " + msg)
        self.statusBar().showMessage(msg, 9000)

    def _on_result(self, result: Dict[str, Any]) -> None:
        self.current_result = result
        english = result.get("english", "")
        korean = result.get("korean", "")
        is_ocr = result.get("mode") == "ocr"
        original = result["original"]
        direction = "한→영" if result["source_lang"] == "ko" else "영→한"
        self.overlay.set_sentence(english, korean, result["source_lang"], result["error"])
        self.overlay.set_state_text("● OCR 인식 중" if is_ocr else "● 듣는 중")
        short = original if len(original) <= 64 else original[:63] + "…"
        self.live_status_label.setText(("🖥 OCR 자막 — " if is_ocr else "🔊 자막 표시 중 — ") + short)
        engine = result.get("engine", "")
        txt = f"{direction} · 처리 {result['latency']:.1f}초 · " + ENGINE_LABELS.get(engine, engine or "—")
        if result.get("original_only"):
            txt = f"{direction} · 처리 {result['latency']:.1f}초"
        if result.get("ocr_backend"):
            txt += " · OCR: " + str(result["ocr_backend"])
        if result.get("error"):
            txt += " · " + str(result["error"])[:90]
        self.overlay.set_status_text(txt)
        saved = bool(result.get("saved"))
        if saved:
            self.overlay.set_saved(True)
            result["sentence_id"] = self._find_saved_id(english)

        item = QListWidgetItem(self._format_history_item(result, saved=saved))
        item.setData(Qt.ItemDataRole.UserRole, result)
        if saved and result.get("sentence_id"):
            item.setData(Qt.ItemDataRole.UserRole + 1, result["sentence_id"])
        self.history_list.insertItem(0, item)
        if result.get("error") and not result.get("original_only") and not self.history_list.currentItem():
            self.history_list.setCurrentItem(item)
        limit = int(self.cfg.history_limit)
        while self.history_list.count() > limit:
            self.history_list.takeItem(self.history_list.count() - 1)

    @staticmethod
    def _format_history_item(res: Dict[str, Any], saved: bool = False) -> str:
        original = res.get("original", "")
        translated = res.get("translation") or res.get("error") or "번역 없음"
        direction = "한→영" if res.get("source_lang") == "ko" else "영→한"
        suffix = "   ✔ 저장됨" if saved else ""
        return f"[{direction}] {original}\n    → {translated}{suffix}"

    # ------------------------------------------------------------------ 오버레이 액션
    @staticmethod
    def _result_source(res: Optional[Dict[str, Any]]) -> str:
        return "OCR" if (res or {}).get("mode") == "ocr" else "live"

    def _find_saved_id(self, english: str) -> Optional[int]:
        norm = normalize_english(english)
        if not norm:
            return None
        for row in self.store.list_sentences(query=english, limit=30):
            if normalize_english(row["english"]) == norm:
                return int(row["id"])
        return None

    def _on_overlay_save(self) -> None:
        cur = self.overlay.current
        english = (cur.get("english") or "").strip()
        korean = (cur.get("korean") or "").strip()
        if not english or korean == "… 번역 중":
            return
        existing = self._find_saved_id(english)
        if existing:
            self.overlay.set_saved(True)
            self.statusBar().showMessage("이미 학습장에 저장된 문장입니다.", 4000)
            return
        sid, _created = self.store.add_sentence(english, korean, source=self._result_source(self.current_result))
        analysis = self._analysis_by_text.get(normalize_english(english))
        if analysis:
            self.store.save_analysis(sid, analysis)
            self.store.save_vocab_items(sid, english, analysis.get("vocab", []))
        self.overlay.set_saved(True)
        self._mark_history_item_saved(english, sid)
        self.refresh_library(select_sentence_id=sid)
        self.statusBar().showMessage("⭐ 학습장에 저장했습니다." + (" 분석 결과·단어도 함께 저장했습니다." if analysis else ""), 5000)

    def _on_overlay_analyze(self) -> None:
        cur = self.overlay.current
        english = (cur.get("english") or "").strip()
        if not english:
            return
        korean = cur.get("korean") or ""
        if korean == "… 번역 중":
            korean = ""
        svc = self._analysis_service()
        if svc is None:
            return
        self.overlay.set_status_text("🔍 표현 분석 중… (무료 기본 분석기는 즉시 끝납니다)")

        self._run_task(
            lambda: svc.analyze(english, korean),
            lambda analysis: self._on_overlay_analysis_done(english, korean, analysis),
            lambda msg: self.overlay.set_status_text("⚠️ 분석 실패: " + msg),
        )

    def _on_overlay_analysis_done(self, english: str, korean: str, analysis: Dict[str, Any]) -> None:
        self._analysis_by_text[normalize_english(english)] = analysis
        if normalize_english(self.overlay.current.get("english", "")) == normalize_english(english):
            self.overlay.show_analysis(analysis)
        backend = str(analysis.get("backend", ""))
        txt = "표현 분석 완료 · " + BACKEND_LABELS.get(backend, backend)
        if analysis.get("fallback"):
            txt += " (무료 기본 분석기로 대체)"
        self.overlay.set_status_text(txt)
        sid = self._find_saved_id(english)
        if sid:
            self.store.save_analysis(sid, analysis)
            self.store.save_vocab_items(sid, english, analysis.get("vocab", []))
            self.overlay.set_saved(True)
            self.refresh_library(select_sentence_id=sid)
            self.statusBar().showMessage("표현 분석 결과를 저장된 문장에 반영했습니다.", 5000)
        else:
            self.statusBar().showMessage(
                "표현 분석 완료 — [⭐ 저장]을 누르면 분석 결과와 단어도 함께 저장됩니다.", 6000
            )

    def _on_pipeline_analysis(self, payload: Dict[str, Any]) -> None:
        self._on_overlay_analysis_done(payload.get("english", ""), payload.get("korean", ""),
                                       payload.get("analysis", {}))

    # ------------------------------------------------------------------ 실시간 히스토리 저장/분석
    def _selected_history_result(self) -> Optional[Dict[str, Any]]:
        item = self.history_list.currentItem()
        if item is None:
            if self.history_list.count() > 0:
                item = self.history_list.item(0)
                self.history_list.setCurrentItem(item)
            else:
                return None
        return item.data(Qt.ItemDataRole.UserRole)

    def _failed_local_line(self):
        item = self.history_list.currentItem()
        row = item.data(Qt.ItemDataRole.UserRole) if item else None
        if (row and row.get("engine") == ENGINE_OLLAMA and row.get("error")
                and not row.get("original_only") and not row.get("translation") and row.get("original")):
            return row
        return None

    def _update_manual_google(self):
        self.btn_manual_google.setEnabled(self._failed_local_line() is not None)

    def _show_manual_google(self):
        row = self._failed_local_line()
        if not row:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Google 번역 수동 안내")
        layout = QVBoxLayout(dialog)
        direction = "한국어 → 영어" if row["source_lang"] == "ko" else "영어 → 한국어"
        notice = QLabel(
            f"{direction} · https://translate.google.com/\\n"
            "이 창에서는 아무것도 전송하지 않습니다. 직접 웹사이트에 붙여넣으면 원문이 Google로 전송되며 "
            "기록에 남을 수 있습니다. 민감한 내용은 옮기지 마세요.\\n"
            "원하는 부분만 직접 복사해 별도 브라우저에서 사용하세요. 한 번에 최대 5,000자입니다. "
            "기기의 클립보드 동기화 설정도 확인하세요."
        )
        notice.setTextFormat(Qt.TextFormat.PlainText)
        notice.setWordWrap(True)
        notice.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(notice)
        original = QPlainTextEdit()
        original.setPlainText(row["original"])
        original.setReadOnly(True)
        layout.addWidget(original)
        close = QPushButton("닫기")
        close.clicked.connect(dialog.accept)
        layout.addWidget(close)
        dialog.resize(490, 300)
        dialog.exec()
        dialog.deleteLater()

    def _save_selected_history(self) -> None:
        res = self._selected_history_result()
        if not res:
            self.statusBar().showMessage("저장할 자막이 없습니다. 먼저 [▶ 자막 시작]으로 자막을 받아 보세요.", 4000)
            return
        english = res.get("english", "")
        korean = res.get("korean", "")
        if not english:
            return
        existing = self._find_saved_id(english)
        if existing:
            sid = existing
        else:
            sid, _ = self.store.add_sentence(english, korean, source=self._result_source(res))
        analysis = self._analysis_by_text.get(normalize_english(english))
        if analysis:
            self.store.save_analysis(sid, analysis)
            self.store.save_vocab_items(sid, english, analysis.get("vocab", []))
        self._mark_history_item_saved(english, sid)
        self.refresh_library(select_sentence_id=sid)
        self.statusBar().showMessage("⭐ 학습장에 저장했습니다.", 4000)

    def _mark_history_item_saved(self, english: str, sid: int) -> None:
        norm = normalize_english(english)
        for i in range(self.history_list.count()):
            it = self.history_list.item(i)
            res = it.data(Qt.ItemDataRole.UserRole) or {}
            if normalize_english(res.get("english", "")) == norm:
                it.setText(self._format_history_item(res, saved=True))
                it.setData(Qt.ItemDataRole.UserRole + 1, sid)
                if normalize_english(self.overlay.current.get("english", "")) == norm:
                    self.overlay.set_saved(True)

    def _analyze_selected_history(self) -> None:
        res = self._selected_history_result()
        if not res or not res.get("english"):
            self.statusBar().showMessage("분석할 자막이 없습니다.", 4000)
            return
        english = res.get("english", "")
        korean = res.get("korean", "")
        svc = self._analysis_service()
        if svc is None:
            return
        self.statusBar().showMessage("🔍 표현 분석 중…", 3000)

        self._run_task(
            lambda: svc.analyze(english, korean),
            lambda analysis: self._on_history_analysis_done(english, korean, analysis),
            lambda msg: self.statusBar().showMessage("분석 실패: " + msg, 8000),
        )

    def _on_history_analysis_done(self, english: str, korean: str, analysis: Dict[str, Any]) -> None:
        self._analysis_by_text[normalize_english(english)] = analysis
        if normalize_english(self.overlay.current.get("english", "")) == normalize_english(english):
            self.overlay.show_analysis(analysis)
        sid = self._find_saved_id(english)
        if sid:
            self.store.save_analysis(sid, analysis)
            self.store.save_vocab_items(sid, english, analysis.get("vocab", []))
            self.refresh_library(select_sentence_id=sid)
        backend = str(analysis.get("backend", ""))
        self.statusBar().showMessage(
            f"표현 분석 완료 · {BACKEND_LABELS.get(backend, backend)}" + (" (무료 기본 분석기로 대체)" if analysis.get("fallback") else ""),
            6000,
        )
        if not sid:
            self.tabs.setCurrentIndex(1)
            self._pending_analysis_detail = (english, korean, analysis)
            self.detail_browser.setHtml(analysis_to_html(analysis))
            self.detail_meta.setText(
                "위 히스토리의 문장은 아직 저장되지 않았습니다. [⭐ 선택 문장 저장]을 누르면 함께 저장됩니다."
            )

    # ------------------------------------------------------------------ 탭2: 문장·단어장
    def refresh_library(self, select_sentence_id: Optional[int] = None,
                        select_vocab_id: Optional[int] = None) -> None:
        if select_sentence_id is None:
            cur = self.sent_list.currentItem()
            if cur is not None:
                select_sentence_id = cur.data(Qt.ItemDataRole.UserRole)
        if select_vocab_id is None:
            cur = self.vocab_list.currentItem()
            if cur is not None:
                select_vocab_id = cur.data(Qt.ItemDataRole.UserRole)

        query = self.lib_search.text().strip()
        status = self.cb_lib_filter.currentData() or "all"

        sentences = self.store.list_sentences(query=query, status=status)
        self._sentence_rows = {int(r["id"]): r for r in sentences}
        self.sent_list.blockSignals(True)
        self.sent_list.clear()
        for r in sentences:
            vocab_n = len(r.get("vocab") or [])
            line1 = f"[{_status_label(r['status'])}] {r['english']}"
            line2 = f"      → {r['korean'] or '(번역 없음)'}"
            if vocab_n:
                line2 += f"   · 단어 {vocab_n}"
            if r.get("analysis"):
                line2 += "   · 분석✓"
            item = QListWidgetItem(f"{line1}\n{line2}")
            item.setData(Qt.ItemDataRole.UserRole, int(r["id"]))
            item.setToolTip(f"{r['english']}\n{r['korean']}\n\n출처: {r.get('source') or '-'} · 저장: {r.get('created_at')}")
            self.sent_list.addItem(item)
            if select_sentence_id is not None and int(r["id"]) == int(select_sentence_id):
                self.sent_list.setCurrentItem(item)
        self.sent_list.blockSignals(False)

        vocab = self.store.list_vocab(query=query, status=status)
        self._vocab_rows = {int(r["id"]): r for r in vocab}
        self.vocab_list.blockSignals(True)
        self.vocab_list.clear()
        for r in vocab:
            mark = "✔" if r["status"] == STATUS_DONE else "•"
            review = f" · 복습 {r['review_count']}회" if r.get("review_count") else ""
            text = f"{mark} {r['term']} — {r['meaning_ko'] or '(뜻 없음)'}"
            if r.get("part_of_speech"):
                text += f"  [{r['part_of_speech']}]"
            text += f"  ({_status_label(r['status'])}{review})"
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, int(r["id"]))
            tip = [r["term"], f"뜻: {r.get('meaning_ko') or '-'}"]
            if r.get("nuance_ko"):
                tip.append(f"뉘앙스: {r['nuance_ko']}")
            if r.get("example_en"):
                tip.append(f"예문: {r['example_en']} / {r.get('example_ko') or ''}")
            if r.get("source_sentence_en"):
                tip.append(f"출처 문장: {r['source_sentence_en']}")
            item.setToolTip("\n".join(tip))
            self.vocab_list.addItem(item)
            if select_vocab_id is not None and int(r["id"]) == int(select_vocab_id):
                self.vocab_list.setCurrentItem(item)
        self.vocab_list.blockSignals(False)

        stats = self.store.stats()
        self.lbl_sent_count.setText(
            f"📚 저장한 문장 ({stats['sentences_total']}) — 학습중 {stats['sentences_learning']} · 완료 {stats['sentences_done']}"
        )
        self.lbl_vocab_count.setText(
            f"🔤 단어·표현 ({stats['vocab_total']}) — 학습중 {stats['vocab_learning']} · 완료 {stats['vocab_done']}"
        )

        if select_sentence_id is not None and int(select_sentence_id) in self._sentence_rows:
            self._show_selected_sentence()
        elif not sentences:
            self.detail_meta.setText("표시할 문장이 없습니다. 실시간 자막에서 [⭐ 저장]으로 문장을 모아 보세요.")
            self.detail_browser.setHtml("")

    def _selected_sentence_row(self) -> Optional[Dict[str, Any]]:
        item = self.sent_list.currentItem()
        if item is None:
            return None
        sid = item.data(Qt.ItemDataRole.UserRole)
        if sid is None:
            return None
        row = self.store.get_sentence(int(sid))
        return row

    def _show_selected_sentence(self) -> None:
        row = self._selected_sentence_row()
        if not row:
            return
        backend = row.get("analysis_backend") or ""
        meta_bits = [
            f"[{_status_label(row['status'])}]",
            f"저장 {row.get('created_at', '')}",
        ]
        if row.get("source"):
            meta_bits.append(f"출처 {row['source']}")
        if row.get("review_count"):
            meta_bits.append(f"복습 {row['review_count']}회")
        if row.get("analysis"):
            meta_bits.append("분석: " + BACKEND_LABELS.get(backend, backend or "-"))
            if row.get("difficulty"):
                meta_bits.append("난이도 " + str(row["difficulty"]))
        self.detail_meta.setText(" · ".join(meta_bits))

        parts = [
            '<div style="font-size:15px; color:#FFFFFF;"><b>'
            + _html_escape(row["english"]) + "</b></div>",
            '<div style="font-size:14px; color:#FFD166; margin-bottom:6px;">'
            + _html_escape(row.get("korean") or "(번역 없음)") + "</div>",
        ]
        analysis = row.get("analysis")
        if analysis:
            parts.append(analysis_to_html(analysis))
        else:
            parts.append(
                '<div style="color:#94A3B8; margin-top:8px;">아직 표현 분석이 없습니다. '
                "[🔍 표현 분석]을 누르면 핵심 단어·표현을 뽑아 줍니다. "
                "기본값은 무료 오프라인 분석기라 키 없이 바로 동작합니다.</div>"
            )
        vocab = row.get("vocab") or []
        if vocab and not (analysis and analysis.get("vocab")):
            parts.append(analysis_to_html({"vocab": vocab}))
        if vocab:
            parts.append(
                '<div style="color:#94A3B8; font-size:11px; margin-top:6px;">'
                f"연결된 단어·표현 {len(vocab)}개 — 오른쪽 단어장에서 확인·편집할 수 있습니다.</div>"
            )
        self.detail_browser.setHtml("".join(parts))

    def _toggle_selected_sentence(self) -> None:
        row = self._selected_sentence_row()
        if not row:
            return
        new = self.store.toggle_sentence_status(row["id"])
        self.refresh_library(select_sentence_id=row["id"])
        self.statusBar().showMessage(f"상태를 '{_status_label(new)}'(으)로 바꿨습니다.", 3000)

    def _analyze_selected_sentence(self) -> None:
        row = self._selected_sentence_row()
        if not row:
            self.statusBar().showMessage("분석할 문장을 먼저 선택하세요.", 4000)
            return
        sid = int(row["id"])
        english = row["english"]
        korean = row.get("korean") or ""
        svc = self._analysis_service()
        if svc is None:
            return
        self.detail_meta.setText("🔍 표현 분석 중… (기본 무료 분석기는 즉시 끝납니다)")

        self._run_task(
            lambda: svc.analyze(english, korean),
            lambda analysis: self._on_sentence_analysis_done(sid, english, analysis),
            self._on_analysis_failed,
        )

    def _on_sentence_analysis_done(self, sid: int, english: str, analysis: Dict[str, Any]) -> None:
        self._analysis_by_text[normalize_english(english)] = analysis
        self.store.save_analysis(sid, analysis)
        self.store.save_vocab_items(sid, english, analysis.get("vocab", []))
        self.refresh_library(select_sentence_id=sid)
        backend = str(analysis.get("backend", ""))
        msg = f"표현 분석 완료 · {BACKEND_LABELS.get(backend, backend)}"
        if analysis.get("fallback"):
            msg += " (무료 기본 분석기로 대체)"
        self.statusBar().showMessage(msg, 7000)

    def _on_analysis_failed(self, msg: str) -> None:
        self.detail_meta.setText("⚠️ 분석 실패: " + msg)
        self.statusBar().showMessage("분석 실패: " + msg, 8000)

    def _delete_selected_sentence(self) -> None:
        row = self._selected_sentence_row()
        if not row:
            return
        ans = QMessageBox.question(
            self, "문장 삭제",
            f"이 문장을 삭제할까요?\n\n{row['english']}\n\n(연결된 단어 카드는 단어장에 남습니다)",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        self.store.delete_sentence(row["id"])
        self.refresh_library()
        self.detail_browser.setHtml("")
        self.detail_meta.setText("문장을 삭제했습니다.")
        self.statusBar().showMessage("문장을 삭제했습니다. (단어 카드는 유지)", 4000)

    # --- 단어장
    def _selected_vocab_row(self) -> Optional[Dict[str, Any]]:
        item = self.vocab_list.currentItem()
        if item is None:
            return None
        vid = item.data(Qt.ItemDataRole.UserRole)
        return self.store.get_vocab(int(vid)) if vid is not None else None

    def _add_vocab(self) -> None:
        dlg = VocabDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        data = dlg.get_data()
        try:
            vid, created = self.store.add_vocab(**data)
        except ValueError as exc:
            QMessageBox.warning(self, "오류", str(exc))
            return
        self.refresh_library(select_vocab_id=vid)
        self.statusBar().showMessage("단어·표현을 추가했습니다." if created else "이미 있는 단어라 빈 칸만 채웠습니다.", 4000)

    def _edit_selected_vocab(self) -> None:
        row = self._selected_vocab_row()
        if not row:
            self.statusBar().showMessage("편집할 단어를 선택하세요.", 3000)
            return
        dlg = VocabDialog(self, row)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        data = dlg.get_data()
        term = data.pop("term")
        # term 이 바뀌었으면 직접 UPDATE (UNIQUE 제약 주의)
        if normalize_english(term) != row.get("term_norm"):
            existing = self.store.add_vocab(term=term, **data)
            self.store.delete_vocab(row["id"])
            vid = existing[0]
        else:
            self.store.update_vocab(row["id"], **data)
            vid = row["id"]
        self.refresh_library(select_vocab_id=vid)
        self.statusBar().showMessage("단어·표현을 수정했습니다.", 3000)

    def _toggle_selected_vocab(self) -> None:
        row = self._selected_vocab_row()
        if not row:
            return
        new = STATUS_LEARNING if row["status"] == STATUS_DONE else STATUS_DONE
        self.store.update_vocab(row["id"], status=new)
        self.refresh_library(select_vocab_id=row["id"])
        self.statusBar().showMessage(f"단어 상태를 '{_status_label(new)}'(으)로 바꿨습니다.", 3000)

    def _delete_selected_vocab(self) -> None:
        row = self._selected_vocab_row()
        if not row:
            return
        ans = QMessageBox.question(
            self, "단어 삭제", f"'{row['term']}' 카드를 삭제할까요?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        self.store.delete_vocab(row["id"])
        self.refresh_library()
        self.statusBar().showMessage("단어 카드를 삭제했습니다.", 3000)

    # --- 내보내기
    def _export_csv(self) -> None:
        try:
            out_dir = exports_dir()
            paths = self.store.export_csv(out_dir)
        except Exception as exc:
            QMessageBox.warning(self, "내보내기 실패", str(exc))
            return
        self._export_done_message(paths, "CSV")

    def _export_json(self) -> None:
        try:
            path = self.store.export_json()
        except Exception as exc:
            QMessageBox.warning(self, "내보내기 실패", str(exc))
            return
        self._export_done_message({"JSON": path}, "JSON")

    def _export_done_message(self, paths: Dict[str, Path], kind: str) -> None:
        lines = [f"{k}: {p}" for k, p in paths.items()]
        text = f"{kind} 파일을 내보냈습니다.\n\n" + "\n".join(lines) + "\n\n폴더를 열까요?"
        ans = QMessageBox.question(
            self, f"{kind} 내보내기 완료", text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if ans == QMessageBox.StandardButton.Yes and paths:
            open_in_explorer(next(iter(paths.values())).parent)
        self.statusBar().showMessage(f"{kind} 내보내기 완료: {next(iter(paths.values()))}", 7000)

    # ------------------------------------------------------------------ 탭3: 복습 퀴즈
    def load_quiz(self) -> None:
        kind = self.cb_quiz_kind.currentData() or "all"
        include_done = bool(self.chk_quiz_done.isChecked())
        self.quiz_cards = self.store.quiz_cards(kind=kind, limit=60, shuffle=True, include_done=include_done)
        self.quiz_index = 0
        self._show_quiz_card()

    def _current_quiz_card(self) -> Optional[Dict[str, Any]]:
        if 0 <= self.quiz_index < len(self.quiz_cards):
            return self.quiz_cards[self.quiz_index]
        return None

    def _show_quiz_card(self) -> None:
        self.quiz_flipped = False
        total = len(self.quiz_cards)
        card = self._current_quiz_card()
        if card is None:
            self.lbl_quiz_progress.setText("0 / 0")
            self.lbl_quiz_kind.setText("복습 카드가 없습니다")
            self.lbl_quiz_front.setText("🎉 복습할 카드가 없어요\n\n[① 실시간 자막]에서 문장을 저장하거나 [② 내 문장·단어장]에서 단어를 추가해 보세요.")
            self.quiz_back_browser.setVisible(False)
            self.btn_quiz_flip.setVisible(False)
            self.btn_quiz_known.setVisible(False)
            self.btn_quiz_again.setVisible(False)
            return
        self.lbl_quiz_progress.setText(f"{self.quiz_index + 1} / {total}")
        kind_label = "문장 카드" if card["kind"] == "sentence" else "단어·표현 카드"
        self.lbl_quiz_kind.setText(f"{kind_label} · {_status_label(card['status'])} · 복습 {card['review_count']}회")
        self.lbl_quiz_front.setText(card["front"])
        self.quiz_back_browser.setVisible(False)
        self.quiz_back_browser.clear()
        self.btn_quiz_flip.setVisible(True)
        self.btn_quiz_flip.setEnabled(True)
        self.btn_quiz_known.setVisible(False)
        self.btn_quiz_again.setVisible(False)

    def flip_card(self) -> None:
        card = self._current_quiz_card()
        if card is None or self.quiz_flipped:
            return
        self.quiz_back_browser.setHtml(quiz_back_html(card))
        self.quiz_back_browser.setVisible(True)
        self.quiz_flipped = True
        self.btn_quiz_flip.setVisible(False)
        self.btn_quiz_known.setVisible(True)
        self.btn_quiz_again.setVisible(True)

    def answer_quiz(self, known: bool) -> None:
        card = self._current_quiz_card()
        if card is None:
            return
        if not self.quiz_flipped:
            self.flip_card()  # 아직 안 뒤집었으면 먼저 답을 보여 준다
            return
        updated = self.store.record_review(card["kind"], card["id"], known)
        if updated is not None:
            self.statusBar().showMessage(
                ("✔ 알고 있음 → 완료로 표시했습니다." if known else "↺ 다시 보기 → 학습중 유지, 복습 횟수 +1"),
                3000,
            )
        self.quiz_index += 1
        self._show_quiz_card()
        self.refresh_library()

    # ------------------------------------------------------------------ Ollama 연결 확인
    def _check_ollama_clicked(self) -> None:
        self.lbl_ollama_status.setText("🔌 Ollama 연결 확인 중…")
        self._run_task(
            lambda: check_ollama(LOCAL_URL, timeout=3.0),
            self._on_ollama_checked,
            lambda msg: self.lbl_ollama_status.setText("❌ 확인 실패: " + msg),
        )

    def _on_ollama_checked(self, res: Dict[str, Any]) -> None:
        self.lbl_ollama_status.setText(
            "로컬 qwen3.5:4b 확인 완료" if res.get("ok") else
            "로컬 Ollama와 qwen3.5:4b 버전을 확인하세요. 다른 서비스는 사용하지 않습니다."
        )

    # ------------------------------------------------------------------ 백그라운드 작업
    def _run_task(self, fn: Callable[[], Any], on_done: Callable[[Any], None],
                  on_error: Optional[Callable[[str], None]] = None) -> None:
        task = _FunctionTask(fn)
        self._active_tasks.add(task)

        def _cleanup(*_args: Any) -> None:
            self._active_tasks.discard(task)

        task.signals.finished.connect(on_done)
        task.signals.finished.connect(_cleanup)
        if on_error is not None:
            task.signals.failed.connect(on_error)
        else:
            task.signals.failed.connect(lambda msg: self.statusBar().showMessage("오류: " + msg, 8000))
        task.signals.failed.connect(_cleanup)
        self.pool.start(task)

    # ------------------------------------------------------------------ 트레이 / 종료
    def _setup_tray(self) -> None:
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        self.tray = QSystemTrayIcon(make_app_icon(), self)
        self.tray.setToolTip("DualSub Studio — 한영 동시 자막")
        menu = QMenu(self)
        act_show = QAction("컨트롤 창 열기", self)
        act_show.triggered.connect(self._show_main_window)
        act_overlay = QAction("자막 오버레이 보이기/숨기기", self)
        act_overlay.triggered.connect(self._toggle_overlay)
        act_start = QAction("자막 시작", self)
        act_start.triggered.connect(self.start_pipeline)
        act_stop = QAction("자막 정지", self)
        act_stop.triggered.connect(self.stop_pipeline)
        act_quit = QAction("종료", self)
        act_quit.triggered.connect(self._quit_app)
        menu.addAction(act_show)
        menu.addAction(act_overlay)
        menu.addSeparator()
        menu.addAction(act_start)
        menu.addAction(act_stop)
        menu.addSeparator()
        menu.addAction(act_quit)
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(self._tray_activated)
        self.tray.show()

    def _tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self._show_main_window()

    def _show_main_window(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _quit_app(self) -> None:
        self._really_quit = True
        self.close()
        QApplication.quit()

    def closeEvent(self, event) -> None:  # noqa: N802
        self._save_geometry_now()
        if self.tray is not None and not self._really_quit:
            event.ignore()
            self.hide()
            if not self._tray_notice_shown:
                self._tray_notice_shown = True
                self.tray.showMessage(
                    "DualSub Studio",
                    "트레이에서 계속 실행됩니다. 캡처와 로컬 번역은 트레이 메뉴의 자막 정지로 중단하세요.",
                    QSystemTrayIcon.MessageIcon.Information,
                    3000,
                )
            return
        try:
            self.stop_pipeline(silent=True)
        except Exception:
            pass
        try:
            self.overlay.hide()
            self.overlay.close()
        except Exception:
            pass
        if self.tray is not None:
            self.tray.hide()
        try:
            self.store.close()
        except Exception:
            pass
        event.accept()


def _html_escape(text: Any) -> str:
    import html

    return html.escape(str(text or ""))
