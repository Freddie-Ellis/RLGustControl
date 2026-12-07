"""Run Check: look over a recorded tunnel run straight after it, to decide whether it needs a retake.

Left: pick the day and the run; the checks (src/data/tunnel_check.py) as ok / FAIL / n/a; the steady points (one row
per schedule point: its status, re-settles and the means over its hold). Right, against time from the run's start, with
every hold window shaded green: alpha and its target; the surface commands; the pulses the PCB really output; the load
cell; the taps (every channel faint, their mean bold); and the control tick's lateness. A plot with nothing recorded
says so.

Display only: the checks and the data come from src/data.
"""

from pathlib import Path

import numpy as np
import polars as pl
import pyqtgraph as pg
from qtpy.QtCore import Qt
from qtpy.QtGui import QColor
from qtpy.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.config import CONFIG
from src.data.tunnel_check import RunCheck, check_run
from src.hw.tunnel.day import DayPaths
from src.hw.tunnel.taps import TAP_COLUMNS
from src.ui.plotting import series_pen

GOOD, BAD, NA = "#4caf50", "#e57373", "#9e9e9e"
HOLD_BRUSH = (80, 200, 120, 45)
STEADY_COLUMNS = ("segment", "label", "status", "resettles", "n", "alpha", "q", "fx", "fy", "fz", "mx", "my", "mz")
LOADS = ("fx", "fy", "fz", "mx", "my", "mz")


class RunCheckTab(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.paths = DayPaths()
        self._shown: tuple[str, Path, float] | None = None  # the run on screen and its meta.json's time
        self.day = QLineEdit(str(self.paths.root))
        self.day.editingFinished.connect(self.refresh)
        self.run_box = QComboBox()
        self.run_box.currentTextChanged.connect(self._show_run)
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self.refresh)
        top = QHBoxLayout()
        top.addWidget(QLabel("Day"))
        top.addWidget(self.day, stretch=3)
        top.addWidget(QLabel("Run"))
        top.addWidget(self.run_box, stretch=1)
        top.addWidget(refresh)

        self.summary = QLabel("—")
        self.summary.setTextFormat(Qt.TextFormat.RichText)
        self.summary.setWordWrap(True)
        self.checks = QTableWidget(0, 3)
        self.checks.setHorizontalHeaderLabels(("", "Check", "Detail"))
        self.checks.verticalHeader().setVisible(False)
        self.checks.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.checks.horizontalHeader().setStretchLastSection(True)
        self.steady = QTableWidget(0, 0)
        self.steady.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.steady.verticalHeader().setVisible(False)
        left = QSplitter(Qt.Orientation.Vertical)
        head = QWidget()
        head_layout = QVBoxLayout(head)
        head_layout.setContentsMargins(0, 0, 0, 0)
        head_layout.addWidget(self.summary)
        head_layout.addWidget(self.checks)
        left.addWidget(head)
        left.addWidget(self.steady)
        left.setSizes([420, 380])

        self.plots = pg.GraphicsLayoutWidget()
        titles = ("alpha [deg]", "surface cmd [deg]", "PCB output [us]", "load cell [N, N m]", "taps [Pa]",
                  "tick late [ms]")
        self.panels: list[pg.PlotItem] = []
        for row, title in enumerate(titles):
            plot = self.plots.addPlot(row=row, col=0)
            plot.setLabel("left", title)
            plot.showGrid(x=True, y=True, alpha=0.3)
            plot.addLegend(offset=(5, 5), labelTextSize="7pt")
            # Draw about one point per pixel, not every sample: drawing long curves holds Python's lock, and the
            # recorder's 100 Hz tick (another thread of this process) waited up to 2 s behind it (6 Dec 2026)
            plot.setDownsampling(auto=True, mode="peak")
            plot.setClipToView(True)
            if row:
                plot.setXLink(self.panels[0])
            self.panels.append(plot)
        self.panels[-1].setLabel("bottom", "time from the run's start [s]")

        body = QSplitter(Qt.Orientation.Horizontal)
        body.addWidget(left)
        body.addWidget(self.plots)
        body.setSizes([560, 840])
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(body, stretch=1)
        self.refresh()

    def refresh(self) -> None:
        """Reread the day's recorded runs; keep the selected run if it is still there (newest first). The shown run
        is only redrawn if its meta.json changed since (it ended, or a new run is selected): flicking between tabs
        costs nothing."""
        self.paths = DayPaths(Path(self.day.text()))
        current = self.run_box.currentText()
        runs = sorted(self.paths.recorded_runs(), key=lambda r: (self.paths.run_dir(r) / "meta.json").stat().st_mtime,
                      reverse=True)
        self.run_box.blockSignals(True)
        self.run_box.clear()
        self.run_box.addItems(runs)
        self.run_box.blockSignals(False)
        if current in runs:
            self.run_box.setCurrentText(current)
        run = self.run_box.currentText()
        if not run or self._version(run) != self._shown:
            self._show_run(run)

    def _version(self, run: str) -> tuple[str, Path, float]:
        return run, self.paths.root, (self.paths.run_dir(run) / "meta.json").stat().st_mtime

    def _show_run(self, run: str) -> None:
        self._shown = self._version(run) if run else None
        for plot in self.panels:
            plot.clear()
        if not run:
            self.summary.setText("no recorded runs in this day folder")
            return
        try:
            result = check_run(self.paths, run)
        except Exception as error:  # a half-written run (still recording) or an old layout: say so, do not crash
            self.summary.setText(f"<span style='color:{BAD}'>cannot read {run}: {error}</span>")
            return
        self._show_checks(result)
        self._show_steady(result.steady)
        self._show_plots(result)

    def _show_checks(self, result: RunCheck) -> None:
        m = result.meta
        fails = sum(c.ok is False for c in result.checks)
        colour = GOOD if fails == 0 else BAD
        self.summary.setText(
            f"<b>{result.run}</b> ({m['plan_id']}, attempt {m['attempt']}), {m['status']}, started {m['start_time']}"
            f"<br><span style='color:{colour}'><b>{'all checks ok' if fails == 0 else f'{fails} checks failed'}"
            f"</b></span>   notes: {m.get('operator_notes') or '—'}")
        self.checks.setRowCount(len(result.checks))
        for i, check in enumerate(result.checks):
            mark, colour = ("n/a", NA) if check.ok is None else ("ok", GOOD) if check.ok else ("FAIL", BAD)
            for j, text in enumerate((mark, check.name, check.detail)):
                item = QTableWidgetItem(text)
                if j == 0:
                    item.setForeground(QColor(colour))
                self.checks.setItem(i, j, item)
        self.checks.resizeColumnsToContents()

    def _show_steady(self, steady: pl.DataFrame) -> None:
        columns = [c for c in STEADY_COLUMNS if c in steady.columns]
        self.steady.setColumnCount(len(columns))
        self.steady.setHorizontalHeaderLabels(columns)
        self.steady.setRowCount(steady.height)
        for i, row in enumerate(steady.select(columns).iter_rows()):
            for j, value in enumerate(row):
                text = "" if value is None else f"{value:.4g}" if isinstance(value, float) else str(value)
                self.steady.setItem(i, j, QTableWidgetItem(text))
        self.steady.resizeColumnsToContents()

    def _show_plots(self, result: RunCheck) -> None:
        t0 = result.t0
        alpha, cmd, pcb, loads, taps, late = self.panels
        holds = result.segments.filter(pl.col("t_hold_start").is_not_null(), pl.col("t_hold_end").is_not_null())
        for plot in self.panels:
            for start, end in holds.select("t_hold_start", "t_hold_end").iter_rows():
                region = pg.LinearRegionItem((start - t0, end - t0), movable=False, brush=HOLD_BRUSH,
                                             pen=pg.mkPen(None))
                region.setZValue(-10)
                plot.addItem(region)

        tick = result.streams.get("tick")
        if tick is not None:
            t = (tick["t"] - t0).to_numpy()
            if tick["alpha"].is_not_null().any():
                alpha.plot(t, tick["alpha"].to_numpy(), pen=series_pen(0, 2), name="measured", connect="finite")
            else:
                _note(alpha, "stand off: no measured alpha")
            alpha.plot(t, tick["alpha_target"].to_numpy(), pen=series_pen(0, 1, dashed=True), name="target",
                       connect="finite")
            names = CONFIG.rig.surface_names
            for k in range(CONFIG.rig.n_surfaces):
                values = tick[f"cmd_{k:02d}"].to_numpy()
                if np.nanmax(np.abs(values)) > 0:  # only surfaces that moved, so the legend stays readable
                    cmd.plot(t, values, pen=series_pen(k), name=names[k])
            late.plot(t, tick["late_ms"].to_numpy(), pen=series_pen(6))
        else:
            for plot in (alpha, cmd, late):
                _note(plot, "no tick data")

        frame = result.streams.get("pcb")
        servo = [c for c in frame.columns if c.startswith("us_")] if frame is not None else []
        if frame is not None and servo:
            t = (frame["t"] - t0).to_numpy()
            for k, column in enumerate(servo):
                values = frame[column].to_numpy()
                if values.min() != values.max():
                    pcb.plot(t, values, pen=series_pen(k), name=f"S{k + 1}")
        else:
            _note(pcb, "no PCB status (PCB off or mock)")

        frame = result.streams.get("daq")
        present = [c for c in LOADS if frame is not None and c in frame.columns]
        if frame is not None and present:
            t = (frame["t"] - t0).to_numpy()
            for k, column in enumerate(present):
                loads.plot(t, frame[column].to_numpy(), pen=series_pen(k), name=column)
        else:
            _note(loads, "no load cell data (DAQ off)")

        frame = result.streams.get("tick")  # the taps in Pa, per tick (the taps stream holds the raw 500 Hz frames)
        dead = {TAP_COLUMNS[i] for i in result.dead_taps}  # off-scale sensors would set the scale: left out
        tap_columns = [c for c in frame.columns if c.startswith("tap_") and c not in dead] if frame is not None else []
        values = frame.select(tap_columns).cast(pl.Float64).to_numpy() if frame is not None and tap_columns else None
        if frame is not None and values is not None and np.isfinite(values).any():
            t = (frame["t"] - t0).to_numpy()
            for k in range(values.shape[1]):
                taps.plot(t, values[:, k], pen=pg.mkPen((150, 150, 150, 60)), connect="finite")
            counts = np.isfinite(values).sum(axis=1)
            mean = np.where(counts > 0, np.nansum(values, axis=1) / np.maximum(counts, 1), np.nan)
            taps.plot(t, mean, pen=series_pen(4, 2), name="mean" + (f" ({len(dead)} off-scale left out)" if dead else ""),
                      connect="finite")
        else:
            _note(taps, "no tap pressures (PCB off, or the taps were not zeroed)")


def _note(plot: pg.PlotItem, text: str) -> None:
    label = pg.TextItem(text, color=(160, 160, 160), anchor=(0, 0))
    plot.addItem(label)
    label.setPos(0, 0)
