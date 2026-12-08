"""Wind tunnel test: run the open-loop recorder (src/hw/tunnel/recorder.py) and see everything live.

Top: the day folder, the devices (mock, or a serial port) and Start / Stop recording. Recording runs all day; runs are
played on top. The day folder starts empty and must be chosen (Browse...) before recording: never the real day by
default, so a test is not recorded into it by accident.
Left: the day's Run matrix with what has been recorded, the run's on-the-day inputs, the run controls (Start run,
Pause, Resume, Next, Abort, NEUTRAL, which Esc also triggers, HOME) and the stand's manual controls; then the state of the
run and of every device.
Right: the last 30 s live: alpha (measured, target, and the steady windows shaded), the surface commands, the forces
(with lift and drag) and moments on axes of their own, and the mean tap pressure (with its rolling mean) and q, against
session time; beside them the live pressures (tap_view.py: a contour of each skin on the planform, and Zero taps). Bottom: the recorder's messages and the stand's
own output.

Only display and launching here: the recorder holds the logic.
"""

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from qtpy.QtCore import Qt, QTimer
from qtpy.QtGui import QColor, QKeySequence, QShortcut
from qtpy.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.config import CONFIG
from src.data.tunnel import meta
from src.hw.tunnel import schedule, wing_model
from src.hw.tunnel.day import DAYS_DIR, DayPaths
from src.hw.tunnel.devices import MOCK, NI, OFF, ni_present, serial_ports
from src.hw.tunnel.loadcell import ABORT_FRACTION, BRIDGE_COLUMNS, LOAD_COLUMNS, read_setup, tare_from_run
from src.hw.tunnel.taps import day_tap_map
from src.hw.tunnel.plan import load_run_matrix
from src.hw.tunnel.recorder import PLOT_WINDOW_S, Recorder, RunInputs, Snapshot
from src.ui.plotting import corner_legend, series_pen
from src.ui.tabs.tap_view import TapView
from src.ui.tabs.wing_view3d import WingView3D

POLL_MS = 100
PLOT_EVERY = 2  # the live plots are redrawn every this many polls (5 Hz): 30 s of moving lines look the same
GOOD, BAD, WARN, IDLE = "#4caf50", "#e57373", "#ffb74d", "#9e9e9e"
STEADY_BRUSH = (80, 200, 120, 60)
TABLE_COLUMNS = ("Run", "Priority", "Test", "Speed", "Alpha", "Points", "~min", "Recorded")
TEST_COLUMN_PX = 220


def _dot(colour: str, text: str) -> str:
    return f'<span style="color:{colour}">●</span> {text}'


class TunnelTab(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.paths: DayPaths | None = None  # chosen by hand: no default, so tests never land in the real day
        self.recorder: Recorder | None = None
        self._shown_messages: list[str] = []
        self._last_run = ""  # the run shown at the last poll, to notice one ending

        # --- top: devices and recording ---
        self.day = QLineEdit()
        self.day.setPlaceholderText("choose the day folder (Browse...): a test folder when testing")
        self.day.editingFinished.connect(self._day_changed)
        self.browse = QPushButton("Browse...")
        self.browse.clicked.connect(self._browse_day)
        self.stand_port = QComboBox()
        self.pcb_port = QComboBox()
        self.daq_port = QComboBox()
        self._refresh_ports()
        refresh_ports = QPushButton("↻")
        refresh_ports.setToolTip("Look for serial ports again")
        refresh_ports.clicked.connect(self._refresh_ports)
        self.record_btn = QPushButton("Start recording")
        self.record_btn.clicked.connect(self._toggle_recording)
        self.session_label = QLabel(_dot(IDLE, "not recording"))
        top = QHBoxLayout()
        for label, widget in (("Day", self.day), ("Stand", self.stand_port), ("PCB", self.pcb_port),
                              ("DAQ", self.daq_port)):
            top.addWidget(QLabel(label))
            top.addWidget(widget, stretch=3 if widget is self.day else 1)
            if widget is self.day:
                top.addWidget(self.browse)
        top.addWidget(refresh_ports)
        top.addWidget(self.record_btn)
        top.addWidget(self.session_label, stretch=2)

        # --- left: plan, inputs, controls, state ---
        self.table = QTableWidget(0, len(TABLE_COLUMNS))
        self.table.setHorizontalHeaderLabels(TABLE_COLUMNS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.setWordWrap(False)
        self.table.doubleClicked.connect(lambda _: self._start_run())
        reload_plan = QPushButton("Reload plan")
        reload_plan.clicked.connect(self._load_plan)
        generate = QPushButton("Write missing schedules")
        generate.setToolTip("Actuator CSVs for runs without one (python -m src.hw.tunnel.schedule)")
        generate.clicked.connect(self._generate)
        plan_buttons = QHBoxLayout()
        plan_buttons.addWidget(reload_plan)
        plan_buttons.addWidget(generate)

        self.temp = QDoubleSpinBox(minimum=-10, maximum=50, decimals=1, value=20.0, suffix=" °C")
        self.p_atm = QDoubleSpinBox(minimum=80000, maximum=110000, decimals=0, value=101325, suffix=" Pa")
        self.q_pa = QDoubleSpinBox(minimum=0, maximum=2000, decimals=0, value=0, suffix=" Pa")
        self.q_pa.setSpecialValueText("from the DAQ (or none)")  # 0: no typed q
        self.q_pa.setToolTip("The tunnel's q read off its gauge, for the coefficients when no q signal is wired into "
                             "the DAQ. Leave at 'from the DAQ' for wind-off runs (no coefficients)")
        self.notes = QLineEdit()
        self.notes.setPlaceholderText("anything odd: goes into the run's meta.json")
        inputs = QFormLayout()
        inputs.addRow("Air temperature", self.temp)
        inputs.addRow("Atmospheric pressure", self.p_atm)
        inputs.addRow("Tunnel q (gauge)", self.q_pa)
        inputs.addRow("Notes", self.notes)

        self.start_btn = QPushButton("Start run")
        self.pause_btn = QPushButton("Pause")
        self.resume_btn = QPushButton("Resume")
        self.next_btn = QPushButton("Next")
        self.next_btn.setToolTip("End an operator hold, or skip the current segment")
        self.abort_btn = QPushButton("Abort run")
        self.neutral_btn = QPushButton("NEUTRAL (Esc)")
        self.neutral_btn.setStyleSheet("background:#b71c1c; color:white; font-weight:bold")
        self.home_btn = QPushButton("HOME")
        self.home_btn.setToolTip("Surfaces to their power-up positions (splitters part open, clear of the stops) and "
                                 "pause any run. Stop recording also leaves them here.")
        self.start_btn.clicked.connect(self._start_run)
        self.pause_btn.clicked.connect(lambda: self._call(lambda r: r.pause()))
        self.resume_btn.clicked.connect(lambda: self._call(lambda r: r.resume()))
        self.next_btn.clicked.connect(lambda: self._call(lambda r: r.next_segment()))
        self.abort_btn.clicked.connect(self._abort)
        self.neutral_btn.clicked.connect(lambda: self._call(lambda r: r.neutral()))
        self.home_btn.clicked.connect(lambda: self._call(lambda r: r.home_surfaces()))
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, activated=lambda: self._call(lambda r: r.neutral()))
        controls = QGridLayout()
        for i, b in enumerate((self.start_btn, self.pause_btn, self.resume_btn, self.next_btn, self.abort_btn)):
            controls.addWidget(b, 0, i)
        controls.addWidget(self.neutral_btn, 1, 0, 1, 4)
        controls.addWidget(self.home_btn, 1, 4)

        self.stand_angle = QDoubleSpinBox(minimum=-10, maximum=25, decimals=2, singleStep=0.5, suffix=" °")
        stand_go = QPushButton("Stand to")
        stand_go.clicked.connect(lambda: self._call(lambda r: r.stand_to(self.stand_angle.value())))
        stand_home = QPushButton("Home stand")
        stand_home.clicked.connect(lambda: self._call(lambda r: r.home_stand()))
        stand_row = QHBoxLayout()
        stand_row.addWidget(stand_go)
        stand_row.addWidget(self.stand_angle)
        stand_row.addWidget(stand_home)
        pcb_reset = QPushButton("Reset PCB")
        pcb_reset.setToolTip("Reset the ESP32 (servos go to neutral) and reconnect: use if the PCB goes silent")
        pcb_reset.clicked.connect(lambda: self._call(lambda r: r.reset_pcb()))
        stand_row.addWidget(pcb_reset)
        tare = QPushButton("Load cell tare from a run...")
        tare.setToolTip("After a wind-off tare run: its steady points (volts against alpha) become the load cell's tare "
                        "from now on (kept with the day; every run's meta records the one it used)")
        tare.clicked.connect(self._tare_from_run)
        reload_daq = QPushButton("Reload daq.json")
        reload_daq.setToolTip("Re-read the day's DAQ and load cell setup after editing it (calibration, axes, centre, "
                              "alpha offset). The inputs and rate need a restart of recording")
        reload_daq.clicked.connect(lambda: self._call(lambda r: r.reload_loadcell()))
        loadcell_row = QHBoxLayout()
        loadcell_row.addWidget(tare)
        loadcell_row.addWidget(reload_daq)

        self.state_label = QLabel("—")
        self.state_label.setWordWrap(True)
        self.state_label.setTextFormat(Qt.TextFormat.RichText)
        self.state_label.setStyleSheet("font-size: 13pt")
        self.devices_label = QLabel("—")
        self.devices_label.setTextFormat(Qt.TextFormat.RichText)

        run_box = QGroupBox("Run")
        run_layout = QVBoxLayout(run_box)
        run_layout.addLayout(inputs)
        run_layout.addLayout(controls)
        run_layout.addLayout(stand_row)
        run_layout.addLayout(loadcell_row)
        run_layout.addWidget(self.state_label)
        run_layout.addWidget(self.devices_label)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(self.table, stretch=1)
        left_layout.addLayout(plan_buttons)
        left_layout.addWidget(run_box)

        # --- right: live plots ---
        self.plots = pg.GraphicsLayoutWidget()
        self.p_alpha = self._plot(0, "alpha [deg]")
        self.p_cmd = self._plot(1, "surface cmd [deg]")
        self.p_force = self._plot(2, "forces [N]")  # forces and moments apart: each axis scales to its own
        self.p_moment = self._plot(3, "moments [N m]")
        self.p_volts = self._plot(4, "load cell [V]")  # its raw gauge volts: live with or without a calibration
        self.p_taps = self._plot(5, "taps mean, q [Pa]", times=True)
        self.steady_curve = self.p_alpha.plot(pen=None, fillLevel=0, brush=STEADY_BRUSH)
        self.alpha_curve = self.p_alpha.plot(pen=series_pen(0, 2), name="measured")
        self.alpha_target_curve = self.p_alpha.plot(pen=series_pen(0, 1, dashed=True), name="target")
        names = CONFIG.rig.surface_names
        self.p_cmd.legend.setColumnCount(2)  # twelve surfaces: two short columns of six (set before they are added)
        self.cmd_curves = [self.p_cmd.plot(pen=series_pen(k), name=names[k].replace("_flap", ""))  # short: it fits
                           for k in range(CONFIG.rig.n_surfaces)]
        # model axes, moments about the load cell's centre; lift and drag across and along the freestream (dashed)
        self.load_curves = {
            **{c: self.p_force.plot(pen=series_pen(k), name=c) for k, c in enumerate(("fx", "fy", "fz"))},
            "lift": self.p_force.plot(pen=series_pen(6, 2, dashed=True), name="lift"),
            "drag": self.p_force.plot(pen=series_pen(8, 2, dashed=True), name="drag"),
            **{c: self.p_moment.plot(pen=series_pen(k), name=c) for k, c in enumerate(("mx", "my", "mz"))},
            **{c: self.p_volts.plot(pen=series_pen(k), name=f"{c} (ai{k})") for k, c in enumerate(BRIDGE_COLUMNS)},
        }
        self.p_volts.legend.setColumnCount(2)
        self.limit_lines: list[pg.InfiniteLine] = []  # the load cell's rating (red dashed) and the abort level (dotted)
        self.drawn_rating: list[float] | None = None
        self.titles: dict[int, tuple[str, tuple[int, int, int]]] = {}  # each load plot's title as shown
        self.polls = 0
        self.taps_curve = self.p_taps.plot(pen=pg.mkPen((120, 170, 230, 90)), name="mean tap")
        self.taps_rolling_curve = self.p_taps.plot(pen=series_pen(5, 2), name="mean tap, 0.5 s rolling")
        self.q_curve = self.p_taps.plot(pen=series_pen(7, 2), name="q")
        self.p_taps.setLabel("bottom", "session time [s]")

        # --- bottom: messages ---
        self.messages = QPlainTextEdit(readOnly=True)
        self.stand_log = QPlainTextEdit(readOnly=True)
        self.pcb_log = QPlainTextEdit(readOnly=True)
        logs = QTabWidget()
        logs.addTab(self.messages, "Recorder")
        logs.addTab(self.stand_log, "Stand")
        logs.addTab(self.pcb_log, "PCB")

        self.tap_view = TapView(zero_taps=lambda: self._call(lambda r: r.zero_taps()))
        live = QSplitter(Qt.Orientation.Horizontal)
        self.wing = WingView3D()  # the surfaces in 3D, as commanded (the lines are in the plots)
        self.wing.set_model(wing_model.build())
        views = QSplitter(Qt.Orientation.Vertical)
        views.addWidget(self.wing)
        views.addWidget(self.tap_view)
        views.setSizes([300, 500])
        live.addWidget(self.plots)
        live.addWidget(views)
        live.setSizes([450, 700])

        right = QSplitter(Qt.Orientation.Vertical)
        right.addWidget(live)
        right.addWidget(logs)
        right.setSizes([600, 200])
        body = QSplitter(Qt.Orientation.Horizontal)
        body.addWidget(left)
        body.addWidget(right)
        left.setMinimumWidth(420)
        body.setStretchFactor(0, 2)
        body.setStretchFactor(1, 5)
        body.setSizes([480, 1100])

        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(body, stretch=1)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._poll)
        self._timer.start(POLL_MS)
        self._load_plan()
        if ni_present(read_setup(DayPaths()).device):  # the NI DAQ plugged in: read it
            self.daq_port.setCurrentText(NI)
        self._set_enabled(None)

    def _plot(self, row: int, label: str, times: bool = False) -> pg.PlotItem:
        plot = self.plots.addPlot(row=row, col=0)
        plot.setLabel("left", label)
        plot.getAxis("left").enableAutoSIPrefix(False)  # no "(x0.001)" rescaling of a flat trace
        # No mouse zoom: time follows the last PLOT_WINDOW_S, and y always fits the data. A wheel over a plot used to
        # zoom its y and switch auto-range off, leaving the traces off-screen with only noise spikes poking in as dots
        plot.setMouseEnabled(x=False, y=False)
        plot.hideButtons()  # the "A" (auto-range) button: nothing can switch it off now
        plot.enableAutoRange(y=True)
        corner_legend(plot)
        # About one point per pixel, not all PLOT_WINDOW_S x 100 Hz of them: the same picture, a fraction of the
        # drawing (the live plots redraw 10 times a second, beside the recorder)
        plot.setDownsampling(auto=True, mode="peak")
        plot.setClipToView(True)
        if not times:  # the times once, under the bottom plot: the others keep their height for data, and the hidden
            plot.hideAxis("bottom")  # axes are not drawn at all (redrawing them was a third of the plots' cost)
        if row:
            plot.setXLink(self.p_alpha)
        return plot

    # ---- devices and recording --------------------------------------------------------------------------------------

    def _refresh_ports(self) -> None:
        ports = serial_ports()
        for box in (self.stand_port, self.pcb_port, self.daq_port):
            current = box.currentText()
            box.clear()
            choices = [OFF, MOCK, NI] if box is self.daq_port else [OFF, MOCK, *ports]  # the DAQ is NI's, not serial
            box.addItems(choices)
            box.setCurrentText(current if current in choices else OFF)

    def _tare_from_run(self) -> None:
        """Pick a recorded wind-off run; its steady points become the load cell tare (and the recorder reloads it)."""
        if self.paths is None:
            QMessageBox.information(self, "No day folder", "Choose the day folder first (Browse...).")
            return
        runs = sorted(self.paths.recorded_runs(), reverse=True,
                      key=lambda r: (self.paths.run_dir(r) / "meta.json").stat().st_mtime)  # type: ignore[union-attr]
        if not runs:
            QMessageBox.information(self, "No runs", "No recorded runs in this day folder yet.")
            return
        run, ok = QInputDialog.getItem(self, "Load cell tare", "Wind-off run to tare from (newest first):", runs, 0,
                                       False)
        if not ok:
            return
        try:
            tare = tare_from_run(self.paths, run)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "No tare", str(error))
            return
        self.messages.appendPlainText(f"load cell tare from {run}: {len(tare.alpha_deg)} alphas "
                                      f"({min(tare.alpha_deg):g} to {max(tare.alpha_deg):g} deg)")
        if self.recorder is not None:
            self.recorder.reload_loadcell()

    def _browse_day(self) -> None:
        start = self.paths.root if self.paths is not None else DAYS_DIR
        folder = QFileDialog.getExistingDirectory(self, "Day folder to record into", str(start))
        if folder:
            self.day.setText(folder)
            self._day_changed()

    def _day_changed(self) -> None:
        if self.recorder is not None:
            assert self.paths is not None
            self.day.setText(str(self.paths.root))  # the day is fixed while recording
            return
        text = self.day.text().strip()
        self.paths = DayPaths(Path(text)) if text else None
        self._load_plan()
        self._load_tap_map()

    def _load_tap_map(self) -> None:
        """The live contour's taps: the day workbook's Tap map tab (what the recorder reads too)."""
        if self.paths is None:
            self.tap_view.set_map(None, "choose the day folder")
            return
        try:
            self.tap_view.set_map(day_tap_map(self.paths))
        except (OSError, ValueError, KeyError) as error:
            self.tap_view.set_map(None, str(error))

    def _toggle_recording(self) -> None:
        if self.recorder is None:
            if self.paths is None:
                QMessageBox.information(self, "No day folder", "Choose the day folder to record into first "
                                        "(Browse...): a test folder when testing, the day's folder on the day.")
                return
            recorder = Recorder(self.paths, self.stand_port.currentText(), self.pcb_port.currentText(),
                                self.daq_port.currentText())
            try:
                recorder.start()
            except Exception as error:
                QMessageBox.critical(self, "Cannot start recording", str(error))
                recorder.stop()
                return
            self.recorder = recorder
            self.record_btn.setText("Stop recording")
        else:
            self.shutdown()
        self._set_enabled(self.recorder.snapshot() if self.recorder else None)

    def shutdown(self) -> bool:
        """Stop recording (on Stop or when the window closes). Asks first if a run is going. False if cancelled."""
        if self.recorder is None:
            return True
        snap = self.recorder.snapshot()
        if snap is not None and snap.run:
            answer = QMessageBox.question(self, "Run in progress",
                                          f"Run {snap.run} is going. Abort it and stop recording?")
            if answer != QMessageBox.StandardButton.Yes:
                return False
        self.recorder.stop()
        self.recorder = None
        self.record_btn.setText("Start recording")
        self.session_label.setText(_dot(IDLE, "not recording"))
        self._load_plan()
        return True

    def _call(self, action: Callable[[Recorder], None]) -> None:
        if self.recorder is None:
            QMessageBox.information(self, "Not recording", "Start recording first.")
            return
        action(self.recorder)

    # ---- plan -------------------------------------------------------------------------------------------------------

    def _load_plan(self) -> None:
        self.table.setRowCount(0)
        if self.paths is None:
            return
        try:
            matrix = load_run_matrix(self.paths.plan_file)
        except (OSError, ValueError) as error:
            self.messages.appendPlainText(f"cannot read the plan {self.paths.plan_file}: {error}")
            return
        recorded: dict[str, list[str]] = {}
        for run in self.paths.recorded_runs():
            m = meta(self.paths, run)
            recorded.setdefault(str(m["plan_id"]), []).append(f"{run} {m['status']}")
        for row in matrix.iter_rows(named=True):
            plan_id = str(row["plan_id"])
            minutes = ""
            try:
                minutes = f"{schedule.duration_s(schedule.read_schedule(self.paths.schedule_file(plan_id))) / 60:.1f}"
            except (OSError, ValueError):
                minutes = "no CSV"
            done = recorded.get(plan_id, [])
            cells = (plan_id, row["priority"], row["test"], row["speed_m_s"], row["alpha"], row["points"], minutes,
                     ", ".join(done))
            i = self.table.rowCount()
            self.table.insertRow(i)
            for j, value in enumerate(cells):
                item = QTableWidgetItem("" if value is None else f"{value:g}" if isinstance(value, float) else str(value))
                if done and any(d.endswith("complete") for d in done):
                    item.setForeground(QColor(GOOD))
                self.table.setItem(i, j, item)
        self.table.resizeColumnsToContents()
        self.table.setColumnWidth(2, min(self.table.columnWidth(2), TEST_COLUMN_PX))  # the Test text is long
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)

    def _generate(self) -> None:
        if self.paths is None:
            QMessageBox.information(self, "No day folder", "Choose the day folder first (Browse...).")
            return
        schedule.generate(self.paths)
        self._load_plan()
        self.messages.appendPlainText("schedules written for runs that had none (see the console for details)")

    def _selected_plan(self) -> str | None:
        rows = self.table.selectionModel().selectedRows()
        return self.table.item(rows[0].row(), 0).text() if rows else None

    def _start_run(self) -> None:
        plan_id = self._selected_plan()
        if plan_id is None:
            QMessageBox.information(self, "No run", "Pick a run in the table.")
            return
        speed = self.table.item(self.table.currentRow(), 3).text()
        inputs = RunInputs(temp_c=self.temp.value(), p_atm_pa=self.p_atm.value(), q_pa=self.q_pa.value() or None,
                           notes=self.notes.text())
        self._call(lambda r: r.start_run(plan_id, inputs))
        self.messages.appendPlainText(f"asked to start {plan_id}: the tunnel should be at {speed} m/s")

    def _abort(self) -> None:
        snap = self.recorder.snapshot() if self.recorder else None
        if snap is None or not snap.run:
            return
        if QMessageBox.question(self, "Abort", f"Abort run {snap.run}?") == QMessageBox.StandardButton.Yes:
            self._call(lambda r: r.abort())

    # ---- live view --------------------------------------------------------------------------------------------------

    def _set_enabled(self, snap: Snapshot | None) -> None:
        recording = snap is not None
        in_run = recording and bool(snap.run)  # type: ignore[union-attr]
        paused = in_run and snap.paused  # type: ignore[union-attr]
        self.start_btn.setEnabled(recording and not in_run)
        self.pause_btn.setEnabled(in_run and not paused)
        self.resume_btn.setEnabled(paused)
        self.next_btn.setEnabled(in_run)
        self.abort_btn.setEnabled(in_run)
        self.neutral_btn.setEnabled(recording)
        self.home_btn.setEnabled(recording)
        for box in (self.stand_port, self.pcb_port, self.daq_port):
            box.setEnabled(not recording)
        self.day.setEnabled(not recording)
        self.browse.setEnabled(not recording)

    def _poll(self) -> None:
        if self.recorder is None:
            return
        snap = self.recorder.snapshot()
        if snap is None:
            return
        self._set_enabled(snap)
        if self._last_run and not snap.run:
            self._load_plan()  # a run just ended: show it as recorded
        self._last_run = snap.run
        folder = self.paths.root.name if self.paths is not None else "?"
        self.session_label.setText(_dot(GOOD, f"recording into <b>{folder}</b>: {snap.session}  t = {snap.t:,.0f} s  "
                                              f"late ticks {snap.late_ticks}"))
        self._show_state(snap)
        self._show_devices(snap)
        self.polls += 1
        if self.polls % PLOT_EVERY == 0:  # the plots less often than the numbers: they cost most to draw
            self._show_plots(snap)
        self.tap_view.show_snapshot(snap)
        self.wing.show_angles(snap.cmd)
        if snap.messages != self._shown_messages:
            new = snap.messages[len(self._shown_messages):] if snap.messages[:len(self._shown_messages)] == \
                self._shown_messages else snap.messages
            for line in new:
                self.messages.appendPlainText(line)
            self._shown_messages = list(snap.messages)
        for view, lines in ((self.stand_log, snap.stand_log), (self.pcb_log, snap.pcb_log)):
            log = "\n".join(lines[-100:])
            if log != view.toPlainText():
                view.setPlainText(log)
                view.verticalScrollBar().setValue(view.verticalScrollBar().maximum())

    def _show_state(self, snap: Snapshot) -> None:
        stand = snap.stand
        stand_text = "no status yet" if stand is None else (
            f"{stand.aoa_deg:.2f}° ({stand.state}{'' if stand.homed else ', not homed'})")
        if not snap.run:
            self.state_label.setText(f"<b>{snap.phase}</b> between runs<br>stand {stand_text}")
            return
        colour = BAD if snap.paused else GOOD if snap.phase in ("hold", "operator") else WARN
        left = "" if math.isnan(snap.phase_left_s) else f", {snap.phase_left_s:.1f} s left"
        pause = f"<br><span style='color:{BAD}'><b>PAUSED</b>: {snap.pause_reason}</span>" if snap.paused else ""
        operator = "<br><b>Operator hold: press Next when ready</b>" if snap.phase == "operator" else ""
        run_left = "" if math.isnan(snap.run_left_s) else             f"   ~{int(snap.run_left_s // 60)}:{int(snap.run_left_s % 60):02d} left in the run"
        self.state_label.setText(
            f"<b>{snap.run}</b> segment {snap.segment + 1}/{snap.n_segments}: {snap.label}{run_left}<br>"
            f"<span style='color:{colour}'><b>{snap.phase}</b></span>{left}{pause}{operator}<br>"
            f"alpha target {snap.alpha_target:.2f}°, stand {stand_text}")

    def _show_devices(self, snap: Snapshot) -> None:
        parts = []
        for name, h in snap.health.items():
            colour = GOOD if h.ok else BAD
            age = "never" if math.isinf(h.age_s) else f"{h.age_s:.2f} s ago"
            parts.append(_dot(colour, f"{name} {h.rate_hz:.0f}/s, last {age}"))
        q = "" if math.isnan(snap.q) else f"   q {snap.q:.0f} Pa"
        loadcell = f"<br>load cell: {snap.loadcell_status}" if snap.loadcell_status else ""
        self.devices_label.setText("   ".join(parts) + q + loadcell)

    def _show_load_limits(self, snap: Snapshot) -> None:
        """Red dashed lines at each load's rating, dotted at the abort level, drawn when the rating changes; the axes
        still scale to the loads (the lines show once a load nears them). Each plot's title: its worst load's share."""
        if snap.load_rating != self.drawn_rating:
            for line in self.limit_lines:
                line.getViewBox().removeItem(line)
            self.limit_lines = []
            for k, (column, rating) in enumerate(zip(LOAD_COLUMNS, snap.load_rating or [], strict=False)):
                plot = self.p_force if k < 3 else self.p_moment
                for level, style, label in ((rating, Qt.PenStyle.DashLine, f"{column} rating"),
                                            (ABORT_FRACTION * rating, Qt.PenStyle.DotLine, f"{column} abort")):
                    for sign in (1, -1):
                        line = pg.InfiniteLine(pos=sign * level, angle=0, label=label if sign > 0 else None,
                                               pen=pg.mkPen((230, 60, 60), width=1.5, style=style),
                                               labelOpts={"position": 0.4, "color": (230, 60, 60)})
                        plot.addItem(line, ignoreBounds=True)
                        self.limit_lines.append(line)
            self.drawn_rating = snap.load_rating
        for plot, columns in ((self.p_force, LOAD_COLUMNS[:3]), (self.p_moment, LOAD_COLUMNS[3:])):
            if snap.load_rating is None:
                title = ("load cell rating: TODO in daq.json", (150, 150, 150))
            else:
                use = {c: snap.load_use[c] for c in columns if c in snap.load_use}
                worst = max(use, key=lambda c: use[c]) if use else ""
                title = ("", (200, 200, 200)) if not use else (
                    f"{worst} {100 * use[worst]:.0f} % of rating",
                    (230, 60, 60) if use[worst] >= ABORT_FRACTION else (200, 200, 200))
            if self.titles.get(id(plot)) != title:  # set only on a change: a new title re-lays out every plot
                self.titles[id(plot)] = title
                plot.setTitle(title[0], size="8pt", color=title[1])

    def _show_plots(self, snap: Snapshot) -> None:
        self._show_load_limits(snap)
        p = snap.plot
        if len(p["t"]) < 2:
            return
        t = p["t"]  # session time: the axis scrolls with it
        self.p_alpha.setXRange(t[-1] - PLOT_WINDOW_S, t[-1], padding=0)  # every plot is x-linked to this one
        self.alpha_curve.setData(t, p["alpha"], connect="finite")
        self.alpha_target_curve.setData(t, p["alpha_target"], connect="finite")
        finite = p["alpha"][np.isfinite(p["alpha"])]
        top = float(finite.max()) + 1 if len(finite) else 1.0
        self.steady_curve.setData(t, p["steady"] * top)
        for k, curve in enumerate(self.cmd_curves):
            curve.setData(t, p["cmd"][:, k])
        for column, curve in self.load_curves.items():
            # the DAQ's blocks land on about every other tick (it is read every NI_READ_S): join the ticks that
            # have loads, or the line breaks at every empty tick and shows as dots
            has = np.isfinite(p[column])
            curve.setData(t[has], p[column][has])
        self.taps_curve.setData(t, p["taps_mean"], connect="finite")
        self.taps_rolling_curve.setData(t, p["taps_rolling"], connect="finite")
        self.q_curve.setData(t, p["q"], connect="finite")
