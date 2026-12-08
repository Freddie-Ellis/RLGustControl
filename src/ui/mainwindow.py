import cProfile
from datetime import datetime

from qtpy.QtGui import QCloseEvent, QShortcut
from qtpy.QtWidgets import QCheckBox, QMainWindow, QTabWidget

from src.config import CONFIG
from src.ui import theme
from src.ui.tabs.analysis_tab import AnalysisTab
from src.ui.tabs.cfd_tab import CfdTab
from src.ui.tabs.compare_tab import CompareTab
from src.ui.tabs.data_tab import DataTab
from src.ui.tabs.run_check_tab import RunCheckTab
from src.ui.tabs.session_tab import SessionTab
from src.ui.tabs.tunnel_tab import TunnelTab


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("RL Gust Control")
        self.resize(1300, 820)

        self.session = SessionTab()
        self.compare = CompareTab()
        self.cfd = CfdTab()
        self.tunnel = TunnelTab()
        self.run_check = RunCheckTab()
        self.data = DataTab()
        self.analysis = AnalysisTab()
        self.profiler: cProfile.Profile | None = None  # a profile of the UI being taken now, if any

        self.profile_shortcut = QShortcut("Ctrl+Shift+P", self)
        self.profile_shortcut.activated.connect(self._launch_profiler)

        self.tabs = QTabWidget()
        self.tabs.addTab(self.session, "SAC Session")
        self.tabs.addTab(self.compare, "Compare")
        self.tabs.addTab(self.cfd, "CFD")
        self.tabs.addTab(self.tunnel, "Wind Tunnel Test")
        self.tabs.addTab(self.run_check, "Run Check")
        self.tabs.addTab(self.analysis, "Analysis")
        self.tabs.addTab(self.data, "Data")
        self.tabs.currentChanged.connect(lambda _: self.tabs.currentWidget() is self.run_check and self.run_check.refresh())
        self.setCentralWidget(self.tabs)

        # light or dark, for the whole UI (remembered); the Analysis tab's report look follows it
        self.light = QCheckBox("Light mode")
        self.light.setToolTip("the whole UI light (for daylight, and figures for a report) or dark")
        self.light.setChecked(theme.saved_light())
        self.light.toggled.connect(self._set_light)
        self.tabs.setCornerWidget(self.light)
        self._set_light(self.light.isChecked())

    def _set_light(self, light: bool) -> None:
        theme.apply(light)
        self.analysis.light.setChecked(light)

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self.session.shutdown() or not self.tunnel.shutdown():
            event.ignore()
            return
        self.analysis.remember()
        super().closeEvent(event)

    def _launch_profiler(self) -> None:
        """Ctrl+Shift+P: start profiling the UI; again: stop and write the profile. Each capture is a new one."""
        if self.profiler is None:
            self.profiler = cProfile.Profile()
            self.profiler.enable()
            self.statusBar().showMessage("Profiling the UI: Ctrl+Shift+P again to stop and save")
            return
        self.profiler.disable()
        CONFIG.profiles_dir.mkdir(parents=True, exist_ok=True)
        path = CONFIG.profiles_dir / f"ui_{datetime.now():%Y%m%d-%H%M%S}.prof"
        self.profiler.dump_stats(path)
        self.profiler = None
        self.statusBar().showMessage(f"Profile written to {path}", 10_000)
