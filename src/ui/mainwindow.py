import cProfile
from datetime import datetime
from pathlib import Path

from qtpy.QtGui import QCloseEvent, QShortcut
from qtpy.QtWidgets import QMainWindow, QTabWidget

from src.config import CONFIG
from src.ui.tabs.cfd_tab import CfdTab
from src.ui.tabs.compare_tab import CompareTab
from src.ui.tabs.rollout_tab import RolloutTab
from src.ui.tabs.run_check_tab import RunCheckTab
from src.ui.tabs.runs_tab import RunsTab
from src.ui.tabs.session_tab import SessionTab
from src.ui.tabs.train_tab import TrainTab
from src.ui.tabs.run_check_tab import RunCheckTab
from src.ui.tabs.tunnel_tab import TunnelTab


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("RL Gust Control")
        self.resize(1300, 820)

        self.runs = RunsTab()
        self.rollout = RolloutTab()
        self.train = TrainTab()
        self.session = SessionTab()
        self.compare = CompareTab()
        self.cfd = CfdTab()
        self.tunnel = TunnelTab()
        self.run_check = RunCheckTab()
        self.run_check = RunCheckTab()
        self.profiler: cProfile.Profile | None = None  # a profile of the UI being taken now, if any

        self.profile_shortcut = QShortcut("Ctrl+Shift+P", self)
        self.profile_shortcut.activated.connect(self._launch_profiler)

        self.tabs = QTabWidget()
        self.tabs.addTab(self.runs, "Runs")
        self.tabs.addTab(self.rollout, "Rollout")
        self.tabs.addTab(self.train, "Train")
        self.tabs.addTab(self.session, "SAC Session")
        self.tabs.addTab(self.compare, "Compare")
        self.tabs.addTab(self.cfd, "CFD")
        self.tabs.addTab(self.tunnel, "Wind Tunnel Test")
        self.tabs.addTab(self.run_check, "Run Check")
        self.tabs.addTab(self.run_check, "Run Check")
        self.tabs.currentChanged.connect(lambda _: self.tabs.currentWidget() is self.run_check and self.run_check.refresh())
        self.setCentralWidget(self.tabs)

        self.runs.replay_requested.connect(self._replay)
        self.runs.template_requested.connect(self._use_as_template)
        self.train.run_started.connect(lambda _: (self.runs.refresh(), self.compare.refresh()))
        self.train.run_finished.connect(self._on_run_finished)

    def _replay(self, path: Path) -> None:
        self.rollout.refresh_runs()
        self.rollout.select_run(path)
        self.tabs.setCurrentWidget(self.rollout)
        self.rollout.run_rollout()

    def _use_as_template(self, path: Path) -> None:
        self.train.load_from_run(path)
        self.tabs.setCurrentWidget(self.train)

    def _on_run_finished(self, _path: Path) -> None:
        self.runs.refresh()
        self.rollout.refresh_runs()
        self.compare.refresh()

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self.session.shutdown() or not self.tunnel.shutdown():
            event.ignore()
            return
        self.train.shutdown()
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
