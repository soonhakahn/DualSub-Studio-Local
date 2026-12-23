"""Manual macOS window smoke check. Run from the project root with -m tests.mac_window_smoke."""
import os
import sys
import tempfile
import traceback
from unittest.mock import patch

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication

from app import main
from app.ui_main import MainWindow


def run():
    if sys.platform != "darwin":
        raise SystemExit("macOS only")
    failures = []
    observed = []

    def inspect():
        windows = [w for w in QApplication.topLevelWidgets() if isinstance(w, MainWindow)]
        if len(windows) != 1:
            QApplication.exit(2)
            return
        win = windows[0]
        observed.append((QApplication.platformName(), win.isVisible(), win.overlay.isVisible(),
                         win.tabs.count(), win.pipeline is None))
        print("platform, main, overlay, tabs, idle:", observed[0])
        win._quit_app()

    def schedule(app):
        def report(kind, value, tb):
            failures.append(kind.__name__)
            traceback.print_exception(kind, value, tb)
            app.exit(4)

        # Leave QApplication.exec untouched. Schedule only after Qt has initialized.
        sys.excepthook = report
        QTimer.singleShot(900, inspect)
        QTimer.singleShot(5000, lambda: app.exit(3))

    with tempfile.TemporaryDirectory() as home, \
            patch.dict(os.environ, DUALSUB_HOME=home, QT_QPA_PLATFORM="cocoa", HF_HUB_OFFLINE="1"), \
            patch.object(main, "_install_excepthook", schedule), \
            patch.object(sys, "excepthook", sys.excepthook), \
            patch.object(MainWindow, "start_pipeline", side_effect=AssertionError("capture disabled")):
        code = main.main([])
    if failures or code or observed != [("cocoa", True, True, 4, True)]:
        raise SystemExit(f"Window check failed: {code}, {failures}, {observed}")
    print("Window check passed. Exit code 0.")


if __name__ == "__main__":
    run()
