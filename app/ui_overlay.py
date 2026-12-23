"""항상 위 투명 한영 동시 자막 오버레이 (PyQt6).

- 테두리 없는 반투명 창 (드래그로 이동, 오른쪽 아래 모서리로 크기 조절)
- 원문 + 상대 언어 번역을 화면 위에 겹쳐 표시 (전체 화면은 운영체제에 따라 가려질 수 있음)
- 현재 문장에 대해 [⭐ 저장] · [🔍 표현 분석] 버튼 제공
- 표현 분석 결과는 오버레이 안에서 펼쳐 보여 주고, 사전·YouGlish 링크를 클릭해 열 수 있음
"""
from __future__ import annotations

import logging
import sys
from typing import Any, Dict, Optional

from PyQt6.QtCore import QPoint, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QGuiApplication, QPainter, QPen
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizeGrip,
    QSizePolicy,
    QSpacerItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .config import AppConfig
from .formatting import analysis_to_html

logger = logging.getLogger(__name__)

_BTN_STYLE = """
QPushButton {
    background-color: rgba(255, 255, 255, 28);
    border: 1px solid rgba(255, 255, 255, 60);
    border-radius: 8px;
    padding: 4px 10px;
    color: #F2F4F8;
    font-size: 12px;
}
QPushButton:hover { background-color: rgba(255, 255, 255, 60); }
QPushButton:disabled { color: rgba(255, 255, 255, 80); border-color: rgba(255, 255, 255, 30); }
"""


class SubtitleOverlay(QWidget):
    save_clicked = pyqtSignal()
    analyze_clicked = pyqtSignal()
    hidden_by_user = pyqtSignal()
    font_size_changed = pyqtSignal(int)
    geometry_changed = pyqtSignal(str)

    def __init__(self, config: AppConfig, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.cfg = config.copy()
        self._drag_offset: Optional[QPoint] = None
        self._font_size = int(self.cfg.overlay_font_size)
        self.current: Dict[str, str] = {"english": "", "korean": ""}
        self.previous: Dict[str, str] = {"english": "", "korean": ""}
        self._analysis_visible = False

        self.setWindowTitle("DualSub 자막")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        if sys.platform == "darwin":
            # Keep the tool window visible when the player application gains focus.
            self.setAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow, True)
        self.setMinimumSize(460, 150)

        self._build_ui()
        self._apply_window_flags()
        self.resize(940, 220)
        self._restore_geometry()
        self.apply_config(self.cfg)
        self.clear()

    # ------------------------------------------------------------------ UI 구성
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 10, 18, 10)
        root.setSpacing(4)

        top = QHBoxLayout()
        top.setSpacing(6)
        self.state_label = QLabel("● 대기 중")
        self.state_label.setStyleSheet("color: #9AA4B2; font-size: 11px; background: transparent;")
        top.addWidget(self.state_label)
        top.addStretch(1)
        self.btn_smaller = QPushButton("A−")
        self.btn_larger = QPushButton("A+")
        self.btn_hide = QPushButton("숨기기")
        for b in (self.btn_smaller, self.btn_larger, self.btn_hide):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setStyleSheet(_BTN_STYLE)
            b.setFixedHeight(24)
        self.btn_smaller.setToolTip("글자 작게")
        self.btn_larger.setToolTip("글자 크게")
        self.btn_hide.setToolTip("오버레이 숨기기 (컨트롤 창에서 다시 표시)")
        self.btn_smaller.clicked.connect(lambda: self.change_font_size(-2))
        self.btn_larger.clicked.connect(lambda: self.change_font_size(2))
        self.btn_hide.clicked.connect(self._hide_by_user)
        top.addWidget(self.btn_smaller)
        top.addWidget(self.btn_larger)
        top.addWidget(self.btn_hide)
        root.addLayout(top)

        self.prev_label = QLabel("")
        self.prev_label.setWordWrap(True)
        self.prev_label.setStyleSheet("color: rgba(220, 226, 238, 150); background: transparent;")
        root.addWidget(self.prev_label)

        self.en_label = QLabel("")
        self.en_label.setWordWrap(True)
        self.en_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.en_label.setStyleSheet("color: #FFFFFF; background: transparent;")
        root.addWidget(self.en_label)

        self.ko_label = QLabel("")
        self.ko_label.setWordWrap(True)
        self.ko_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.ko_label.setStyleSheet("color: #FFD166; background: transparent;")
        root.addWidget(self.ko_label)
        for label in (self.en_label, self.ko_label, self.prev_label):
            label.setTextFormat(Qt.TextFormat.PlainText)

        self.browser = QTextBrowser()
        self.browser.setOpenLinks(False)
        self.browser.setStyleSheet(
            "QTextBrowser { background: transparent; border: none; color: #E8ECF4; }"
        )
        self.browser.setMaximumHeight(380)
        self.browser.setMinimumHeight(120)
        self.browser.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.browser.setVisible(False)
        root.addWidget(self.browser, 1)

        self._bottom_spacer = QSpacerItem(0, 0, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)
        root.addItem(self._bottom_spacer)

        bottom = QHBoxLayout()
        bottom.setSpacing(6)
        self.status_label = QLabel("자막을 기다리는 중…")
        self.status_label.setTextFormat(Qt.TextFormat.PlainText)
        self.status_label.setStyleSheet("color: #9AA4B2; font-size: 11px; background: transparent;")
        bottom.addWidget(self.status_label)
        bottom.addStretch(1)
        self.btn_analyze = QPushButton("🔍 표현 분석")
        self.btn_save = QPushButton("⭐ 저장")
        for b in (self.btn_analyze, self.btn_save):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setStyleSheet(_BTN_STYLE)
            b.setFixedHeight(28)
        self.btn_analyze.setToolTip("현재 문장의 핵심 단어·표현을 분석합니다 (기본: 무료 오프라인 분석기)")
        self.btn_save.setToolTip("현재 문장을 학습장에 저장합니다")
        self.btn_analyze.clicked.connect(self.analyze_clicked.emit)
        self.btn_save.clicked.connect(self.save_clicked.emit)
        grip = QSizeGrip(self)
        grip.setFixedSize(18, 18)
        grip.setToolTip("크기 조절")
        bottom.addWidget(self.btn_analyze)
        bottom.addWidget(self.btn_save)
        bottom.addWidget(grip, 0, Qt.AlignmentFlag.AlignBottom)
        root.addLayout(bottom)

    # ------------------------------------------------------------------ 창 설정
    def _window_flags(self) -> Qt.WindowType:
        flags = Qt.WindowType.FramelessWindowHint | Qt.WindowType.Tool
        if self.cfg.overlay_always_on_top:
            flags |= Qt.WindowType.WindowStaysOnTopHint
        if self.cfg.overlay_click_through:
            flags |= Qt.WindowType.WindowTransparentForInput
        return flags

    def _apply_window_flags(self) -> None:
        was_visible = self.isVisible()
        self.setWindowFlags(self._window_flags())
        if was_visible:
            self.show()

    def apply_config(self, cfg: AppConfig) -> None:
        """설정 변경(글꼴·투명도·클릭 투과 등)을 오버레이에 반영한다."""
        self.cfg = cfg.copy()
        self._font_size = int(self.cfg.overlay_font_size)
        self.prev_label.setVisible(bool(self.cfg.show_previous_line))
        self._apply_window_flags()
        self._apply_fonts()
        self.update()

    def _apply_fonts(self) -> None:
        fam = self.cfg.overlay_font_family or "Malgun Gothic"

        def mk(size: int, bold: bool = False) -> QFont:
            f = QFont(fam)
            f.setPixelSize(max(10, int(size)))
            f.setBold(bold)
            return f

        self.en_label.setFont(mk(self._font_size, True))
        self.ko_label.setFont(mk(max(12, self._font_size - 1)))
        self.prev_label.setFont(mk(max(10, self._font_size - 10)))

    def change_font_size(self, delta: int) -> None:
        self._font_size = max(12, min(64, self._font_size + int(delta)))
        self.cfg.overlay_font_size = self._font_size
        self._apply_fonts()
        self.font_size_changed.emit(self._font_size)

    # ------------------------------------------------------------------ 자막 표시
    def clear(self) -> None:
        self.current = {"english": "", "korean": ""}
        self.previous = {"english": "", "korean": ""}
        self.prev_label.setText("")
        self.prev_label.setVisible(False)
        self.en_label.setText("자막 대기 중 — 넷플릭스·유튜브를 재생하고 [시작]을 누르세요")
        self.ko_label.setText("")
        self.hide_analysis()
        self.btn_save.setEnabled(False)
        self.btn_analyze.setEnabled(False)
        self.btn_save.setText("⭐ 저장")

    def set_state_text(self, text: str) -> None:
        self.state_label.setText(text)

    def set_status_text(self, text: str) -> None:
        self.status_label.setText(text)

    def cancel_preview(self) -> None:
        if self.ko_label.text() == "… 번역 중":
            self.ko_label.setText("번역 중단")

    def preview(self, original: str) -> None:
        self.en_label.setText(original)
        self.ko_label.setText("… 번역 중")
        self.btn_save.setEnabled(False)
        self.btn_analyze.setEnabled(False)
        self.hide_analysis()

    def set_sentence(self, english: str, korean: str, source_lang: str = "en",
                     error: str = "") -> None:
        original, translated = (korean, english) if source_lang == "ko" else (english, korean)
        if self.current.get("original") and self.current["original"] != original:
            self.previous = dict(self.current)
        self.current = {"english": english, "korean": korean,
                        "original": original, "translation": translated}
        if self.cfg.show_previous_line and self.previous.get("original"):
            text = "↳ " + self.previous["original"]
            if self.previous.get("translation"):
                text += "  —  " + self.previous["translation"]
            self.prev_label.setText(text)
            self.prev_label.setVisible(True)
        else:
            self.prev_label.setVisible(False)
        self.en_label.setText(original)
        self.ko_label.setText(translated or error or "번역 없음")
        self.btn_save.setEnabled(bool(english))
        self.btn_analyze.setEnabled(bool(english))
        self.btn_save.setText("⭐ 저장")
        self.hide_analysis()
        self.raise_()

    def set_saved(self, saved: bool) -> None:
        self.btn_save.setText("✔ 저장됨" if saved else "⭐ 저장")
        self.btn_save.setEnabled((not saved) and bool(self.current.get("english")))

    def _relayout(self) -> None:
        lay = self.layout()
        if lay is not None:
            lay.invalidate()
            lay.activate()

    def show_analysis(self, analysis: Dict[str, Any]) -> None:
        self.browser.setHtml(analysis_to_html(analysis))
        self.browser.setVisible(True)
        self._bottom_spacer.changeSize(0, 0, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self._analysis_visible = True
        # 분석 패널이 잘 보이도록 창을 키운다
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            new_h = min(avail.height() - 40, max(self.height(), 600))
            if new_h > self.height():
                self.resize(self.width(), new_h)
        self._relayout()

    def hide_analysis(self) -> None:
        self.browser.setVisible(False)
        self.browser.clear()
        self._bottom_spacer.changeSize(0, 0, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)
        self._analysis_visible = False
        self._relayout()

    # ------------------------------------------------------------------ 위치/크기
    def _default_geometry(self) -> tuple:
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is None:
            return (120, 600, 940, 220)
        avail = screen.availableGeometry()
        w = min(980, max(520, avail.width() - 120))
        h = 220
        x = avail.left() + (avail.width() - w) // 2
        y = avail.bottom() - h - 80
        return (x, max(avail.top(), y), w, h)

    def _restore_geometry(self) -> None:
        raw = (self.cfg.overlay_geometry or "").strip()
        if raw:
            try:
                x, y, w, h = [int(float(v)) for v in raw.split(",")]
                w = max(self.minimumWidth(), w)
                h = max(self.minimumHeight(), h)
                screen = QGuiApplication.primaryScreen()
                if screen is not None:
                    avail = screen.availableGeometry()
                    # 화면 밖으로 나갔으면 안쪽으로 끌어온다
                    x = min(max(x, avail.left() - w + 120), avail.right() - 120)
                    y = min(max(y, avail.top()), avail.bottom() - 80)
                self.setGeometry(x, y, w, h)
                return
            except Exception:
                logger.warning("overlay geometry parse failed: %r", raw)
        x, y, w, h = self._default_geometry()
        self.setGeometry(x, y, w, h)

    def reset_position(self) -> None:
        self.cfg.overlay_geometry = ""
        x, y, w, h = self._default_geometry()
        self.setGeometry(x, y, w, h)
        self.geometry_changed.emit(self.geometry_string())

    def geometry_string(self) -> str:
        g = self.geometry()
        return f"{g.x()},{g.y()},{g.width()},{g.height()}"

    # ------------------------------------------------------------------ 이벤트
    def paintEvent(self, event) -> None:  # noqa: N802 (Qt 이름)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        alpha = max(0, min(255, int(round(255 * float(self.cfg.overlay_opacity)))))
        painter.setBrush(QColor(10, 14, 24, alpha))
        painter.setPen(QPen(QColor(255, 255, 255, 46), 1))
        painter.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 16, 16)
        painter.end()

    def _hide_by_user(self) -> None:
        self.hide()
        self.hidden_by_user.emit()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            self._hide_by_user()
            return
        super().keyPressEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and not self.cfg.overlay_click_through:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._drag_offset is not None:
            self._drag_offset = None
            self.geometry_changed.emit(self.geometry_string())
        super().mouseReleaseEvent(event)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self.isVisible():
            self.geometry_changed.emit(self.geometry_string())

    def closeEvent(self, event) -> None:  # noqa: N802
        event.ignore()
        self._hide_by_user()
