"""Run Check's Taps page: every tap of one recorded run against time, one small plot each.

Tap n is the tap numbered n on the model (odd left, even right), two to a row so each right tap sits beside its left
mirror twin (1 | 2, 3 | 4, ...): wide plots, ROW_PX tall, on a page that scrolls (the wheel scrolls; Ctrl + wheel
zooms a plot, drag pans it, double-click fits it again). Each plot is the tap's per-tick pressure (100 Hz, the tick stream's tap_nn) against
time from the run's start; its title names where the tap is and its sensor channel. A tap that read off-scale in the
run (broken or unplugged sensor) is drawn grey and says so. The time range follows Run Check's whole-run band; the y
axes fit each tap, or share one fixed range (the box at the top).

Display only, and light (the recorder may be running on the same laptop): a run is drawn once, when this page is first
shown for it, with 1 px lines, no grid, and only the points in view, downsampled to the plot's width. A new time
range is drawn once it stops changing (SETTLE_MS), not at every step of a drag: 48 plots take ~100 ms.
"""

import numpy as np
import pyqtgraph as pg
from qtpy.QtCore import QTimer
from qtpy.QtGui import QPen, QShowEvent
from qtpy.QtWidgets import QCheckBox, QDoubleSpinBox, QHBoxLayout, QLabel, QScrollArea, QVBoxLayout, QWidget

from src.config import CONFIG
from src.hw.tunnel import tap_field
from src.hw.tunnel.taps import TAP_COLUMNS
from src.ui.plotting import ScrollingPlots, series_pen

COLUMNS = 2  # plots per row: each mirror pair (2k - 1, 2k) side by side, wide enough to read
ROW_PX = 130  # each row of plots this tall: the page scrolls rather than squash them
DEAD_PEN = pg.mkPen((110, 110, 110))
BAD = "#e57373"
SETTLE_MS = 150  # a time range is applied once it has stopped changing this long


def _pen(i: int) -> QPen:
    """Left (odd) taps one colour, right (even) another: tap n is plot i = n - 1."""
    return series_pen(0 if i % 2 == 0 else 4, 1)


class RunTapsView(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.labels: tuple[str, ...] = ("",) * CONFIG.rig.n_taps  # where each tap is and is read (set_labels)
        self._pending: tuple[np.ndarray, np.ndarray, set[int]] | None = None  # a run not drawn yet: t, values, dead
        self._x: tuple[float, float] | None = None  # the time range to show
        self._x_timer = QTimer(self)
        self._x_timer.setSingleShot(True)
        self._x_timer.setInterval(SETTLE_MS)
        self._x_timer.timeout.connect(self._apply_x)

        self.note = QLabel("")
        self.fixed = QCheckBox("Same scale for every tap")
        self.range_pa = QDoubleSpinBox()
        self.range_pa.setRange(1.0, 10_000.0)
        self.range_pa.setDecimals(0)
        self.range_pa.setSingleStep(10.0)
        self.range_pa.setPrefix("± ")
        self.range_pa.setSuffix(" Pa")
        self.range_pa.setValue(tap_field.COLOUR_RANGE_PA)
        self.range_pa.setEnabled(False)
        self.fixed.toggled.connect(self.range_pa.setEnabled)
        self.fixed.toggled.connect(self._set_y)
        self.range_pa.valueChanged.connect(self._set_y)
        header = QHBoxLayout()
        header.addWidget(self.note, stretch=1)
        header.addWidget(QLabel("x: time from the run's start [s]"))  # named once here, not under every plot
        header.addWidget(self.fixed)
        header.addWidget(self.range_pa)

        self.graphics = ScrollingPlots()
        self.plots: list[pg.PlotItem] = []
        self.curves: list[pg.PlotDataItem] = []
        rows = -(-CONFIG.rig.n_taps // COLUMNS)
        self.graphics.setMinimumHeight(ROW_PX * rows)
        for col in range(COLUMNS):  # equal widths, left taps and right
            self.graphics.ci.layout.setColumnStretchFactor(col, 1)
        for i in range(CONFIG.rig.n_taps):
            row, col = divmod(i, COLUMNS)
            plot = self.graphics.addPlot(row=row, col=col)
            # Ctrl + wheel zooms (the wheel alone scrolls the page), drag pans, double-click fits again; the time
            # range follows the whole-run band again when it moves
            plot.hideButtons()
            plot.getAxis("left").setWidth(34)
            plot.getAxis("left").enableAutoSIPrefix(False)
            plot.setDownsampling(auto=True, mode="peak")
            plot.setClipToView(True)
            if i:
                plot.setXLink(self.plots[0])
            self.curves.append(plot.plot(pen=_pen(i), connect="finite"))
            self.plots.append(plot)
            self._title(i, dead=False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(header)
        page = QScrollArea()
        page.setWidgetResizable(True)
        page.setWidget(self.graphics)
        layout.addWidget(page, stretch=1)

    def set_labels(self, labels: tuple[str, ...]) -> None:
        """Each tap's place and channel, from the day's tap map (taps.py TapMap.labels)."""
        self.labels = labels
        for i in range(len(self.plots)):
            self._title(i, dead=False)

    def show_run(self, t: np.ndarray | None, values: np.ndarray | None, dead: set[int], note: str = "") -> None:
        """A run's taps: t (T,) from its start [s], values (T, 48) [Pa] (None: nothing to show, `note` says why),
        `dead` the taps (index n - 1) that read off-scale. Drawn now if on screen, else when next shown."""
        self.note.setText(note)
        for curve in self.curves:
            curve.clear()
        self._pending = None if t is None or values is None else (t, values, dead)
        if self.isVisible():
            self._draw()

    def set_x(self, start: float, end: float) -> None:
        """Show this time range once it stops changing (and only while on screen: else when next shown)."""
        self._x = (start, end)
        self._x_timer.start()

    def _apply_x(self) -> None:
        if self._x is not None and self.isVisible():
            self.plots[0].setXRange(*self._x, padding=0)

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._draw()
        self._apply_x()

    def _draw(self) -> None:
        if self._pending is None:
            return
        t, values, dead = self._pending
        self._pending = None
        for i, (plot, curve) in enumerate(zip(self.plots, self.curves, strict=True)):
            curve.setData(t, values[:, i])
            curve.setPen(DEAD_PEN if i in dead else _pen(i))
            self._title(i, dead=i in dead)
            if not self.fixed.isChecked():
                plot.enableAutoRange(axis="y")

    def _title(self, i: int, dead: bool) -> None:
        flag = f" <span style='color:{BAD}'>OFF-SCALE</span>" if dead else ""
        self.plots[i].setTitle(f"<span style='font-size:8pt'><b>{TAP_COLUMNS[i]}</b>{flag} {self.labels[i]}</span>")

    def _set_y(self) -> None:
        for plot in self.plots:
            if self.fixed.isChecked():
                plot.setYRange(-self.range_pa.value(), self.range_pa.value(), padding=0)
            else:
                plot.enableAutoRange(axis="y")
