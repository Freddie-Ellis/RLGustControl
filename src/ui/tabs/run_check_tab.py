"""Run Check: look over a recorded tunnel run straight after it, to decide whether it needs a retake; or over the
whole day.

Top: the day folder and what to look at: "(whole day)", or a run (in plan order: A2 before A10, each retake after its
first take; it opens on the newest).

A run. Left: the checks (src/data/tunnel_check.py) as ok / FAIL / n/a; the steady points (one row per schedule point:
its status, re-settles and the means over its hold). Click a steady point to look at it, from its start (the
transient) to its hold's end. Right, against time from the run's start: a strip of the whole run (the median tap) with
its holds green and any pauses orange.

The whole day. Left: everything that happened, in time order: every run (green complete, red aborted), every pause
with its reason, and the recorder's events (zeros, errors, ...); click one to look at it. Right, against the time of
day: a strip of the whole day (the median tap) with each run a labelled block, its pauses orange; the plots below load
the stretch the band picks from every session that recorded it.

Either way, drag the band on the strip, or its edges, to pick the stretch the plots below show: they follow it when
it is let go, not while it moves (zooming a plot moves the band). Double click the strip to go back to the whole run
or day. Scroll on the strip to zoom it (a busy stretch of the day, to read its run labels). Below, two pages: Run
(alpha and its target; the surface commands; the pulses the PCB really output; the
load cell's forces (with lift and drag) and its moments, on axes of their own (tared, in model axes, moments about the
load cell's centre); the coefficients; the median tap; the control
tick's lateness) and Taps (every tap on its own, run_taps_view.py). A plot with
nothing recorded says so.

Display only: the checks, the timeline and the data come from src/data. Kept light, as the recorder may be running on
the same laptop: a run is drawn once when picked (the Taps page when first opened), the day's stretches load once the
band stops moving, and only the points in view are drawn, about one per pixel.
"""

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pyqtgraph as pg
from qtpy.QtCore import Qt, QTimer
from qtpy.QtGui import QColor, QPen
from qtpy.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.config import CONFIG
from src.data.tunnel import (
    DayTimeline,
    day_items,
    day_steady_points,
    day_stream,
    day_timeline,
    paused_spans,
    tap_means,
    tap_median,
)
from src.data import analysis
from src.data.tunnel_check import RunCheck, check_run
from src.hw.tunnel.day import DayPaths
from src.hw.tunnel.taps import TAP_COLUMNS, day_tap_map
from src.ui.plotting import ScrollingPlots, corner_legend, series_pen
from src.ui.tabs.run_taps_view import RunTapsView
from src.ui.tabs.tap_view import TapView

GOOD, BAD, NA, WARN = "#4caf50", "#e57373", "#9e9e9e", "#ffb74d"
HOLD_BRUSH = (80, 200, 120, 45)
PAUSE_BRUSH = (255, 170, 60, 70)
RUN_BRUSH = {"complete": (80, 200, 120, 55), "aborted": (229, 115, 115, 70)}  # any other status: OTHER_RUN_BRUSH
OTHER_RUN_BRUSH = (160, 160, 160, 55)
BAND_BRUSH = (100, 160, 255, 50)
STEADY_COLUMNS = ("run", "segment", "label", "status", "resettles", "n", "alpha", "q", "lift", "drag", "C_L", "C_D", "C_m",
                  "C_l", "fx", "fy", "fz", "mx", "my", "mz")
FORCES = ("fx", "fy", "fz")  # with lift and drag (FREESTREAM, dashed) on the forces panel
FREESTREAM = ("lift", "drag")
FREESTREAM_COLOURS = (6, 8)  # series_pen colours: blue and magenta, apart from fx, fy, fz
MOMENTS = ("mx", "my", "mz")
COEFFICIENTS = ("C_L", "C_D", "C_m", "C_l", "C_Y", "C_n")
LOOK_MARGIN_S = 1.0  # a steady point or run clicked: shown from this before it to this after it
EVENT_MARGIN_S = 30.0  # an event clicked: shown this either side
WHOLE_DAY = "(whole day)"
DAY_LOAD_MS = 300  # the whole day: a stretch is loaded once a zoom or pan of the plots has stopped this long
DAY_STREAMS = ("tick", "pcb")  # the loads are in the tick rows (the daq stream holds the raw volts)
RUN_AXIS = "time from the run's start [s]"
# Loads (and their coefficients) are only on the ticks that got a DAQ block, about every other one: join those, but
# break the line over a gap longer than this (the DAQ really stopped)
LOAD_GAP_S = 0.25
PANEL_MIN_PX = 140  # each Run page plot at least this tall (the page scrolls): small plots are hard to read


class ClockAxis(pg.AxisItem):
    """A time axis in seconds since `origin`, labelled with the time of day (and the weekday over long spans)."""

    def __init__(self, origin: datetime) -> None:
        super().__init__("bottom")
        self.origin = origin

    def tickStrings(self, values: list[float], scale: float, spacing: float) -> list[str]:
        form = "%a %H:%M" if spacing >= 3600 else "%H:%M" if spacing >= 60 else "%H:%M:%S"
        return [(self.origin + timedelta(seconds=v)).strftime(form) for v in values]


class RunCheckTab(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.paths = DayPaths()
        self._shown: tuple[str, Path, float] | None = None  # what is on screen and its meta.json's time
        self.timeline: DayTimeline | None = None  # the whole day, while it is shown
        self._items: list[tuple[float, float]] = []  # the whole day: each listed item's stretch to look at
        self._steady_times: list[tuple[float, float]] = []  # a run: per steady row, its start and hold end
        self._syncing = False  # the band and the plots' range set each other: not back again

        self.day = QLineEdit(str(self.paths.root))
        self.day.editingFinished.connect(self.refresh)
        self.run_box = QComboBox()
        self.run_box.currentIndexChanged.connect(lambda _: self._show(self._current()))
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self.refresh)
        top = QHBoxLayout()
        top.addWidget(QLabel("Day"))
        top.addWidget(self.day, stretch=3)
        top.addWidget(QLabel("Look at"))
        top.addWidget(self.run_box, stretch=1)
        top.addWidget(refresh)

        self.summary = QLabel("—")
        self.summary.setTextFormat(Qt.TextFormat.RichText)
        self.summary.setWordWrap(True)
        self.checks = QTableWidget(0, 3)  # a run's checks, or the whole day's list
        self.checks.verticalHeader().setVisible(False)
        self.checks.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.checks.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.checks.horizontalHeader().setStretchLastSection(True)
        self.checks.cellClicked.connect(self._look_at_item)
        self.steady = QTableWidget(0, 0)
        self.steady.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.steady.verticalHeader().setVisible(False)
        self.steady.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.steady.cellClicked.connect(self._look_at_point)
        left = QSplitter(Qt.Orientation.Vertical)
        head = QWidget()
        head_layout = QVBoxLayout(head)
        head_layout.setContentsMargins(0, 0, 0, 0)
        head_layout.addWidget(self.summary)
        head_layout.addWidget(self.checks)
        # below: the steady points of a run, and the taps' mean pressures over the band (the whole day opens on these)
        self.pressures = TapView(zero_taps=None)
        self._map_source: tuple[Path, float] | None = None  # the workbook the pressures' tap map came from, and when
        self._tick: pl.DataFrame | None = None  # the tick rows drawn now (x column), for the pressures over the band
        self._dead: frozenset[int] = frozenset()
        self.lower = QTabWidget()
        self.lower.addTab(self.steady, "Steady points")
        self.lower.addTab(self.pressures, "Pressures")
        self.lower.currentChanged.connect(lambda _: self._day_steady())
        self._day_steady_shown = False  # the whole day's steady points are read once, when first looked at
        left.addWidget(head)
        left.addWidget(self.lower)
        left.setSizes([420, 380])

        # the page scrolls: the wheel scrolls it; the band above picks the time, or a middle-button drag on a plot
        self.plots = ScrollingPlots(middle_pan=True)
        titles = ("alpha [deg]", "surface cmd [deg]", "PCB output [us]", "forces [N]", "moments [N m]",
                  "coefficients",
                  "taps [Pa]", "tick late [ms]")
        self.panels: list[pg.PlotItem] = []
        for row, title in enumerate(titles):
            plot = self.plots.addPlot(row=row, col=0)
            plot.setLabel("left", title)
            plot.getAxis("left").enableAutoSIPrefix(False)  # no "(x0.001)" over the label of a small trace
            plot.showGrid(x=True, y=True, alpha=0.3)
            # on a scrolling page: Ctrl + wheel zooms (the wheel alone scrolls), drag pans, double-click fits again;
            # zooming or panning time moves the band above
            plot.hideButtons()
            corner_legend(plot)
            # Draw about one point per pixel, not every sample: drawing long curves holds Python's lock, and the
            # recorder's 100 Hz tick (another thread of this process) waited up to 2 s behind it (6 Dec 2026)
            plot.setDownsampling(auto=True, mode="peak")
            plot.setClipToView(True)
            if row:
                plot.setXLink(self.panels[0])
            self.panels.append(plot)
        self.panels[0].sigXRangeChanged.connect(self._panels_moved)
        for plot in self.panels[1:3]:  # up to twelve surfaces or servos: two short columns of six
            plot.legend.setColumnCount(2)
        self.plots.setMinimumHeight(PANEL_MIN_PX * len(titles))
        run_page = QScrollArea()
        run_page.setWidgetResizable(True)
        run_page.setWidget(self.plots)

        self.overview = pg.PlotWidget()
        self.overview.setFixedHeight(130)
        self.overview.setMouseEnabled(x=True, y=False)  # scroll to zoom the strip, drag empty space to pan it
        self.overview.hideButtons()
        self.overview.setMenuEnabled(False)
        self.overview.setLabel("left", "median tap [Pa]")
        self.overview.getPlotItem().setDownsampling(auto=True, mode="peak")
        self.overview.getPlotItem().getViewBox().sigYRangeChanged.connect(
            lambda *_: self._place_labels(self.overview.getPlotItem()))
        self.band = pg.LinearRegionItem((0.0, 1.0), brush=BAND_BRUSH)
        self.band.setZValue(10)
        # the plots follow the band only when it is let go: redrawing them while it is dragged is slow on the laptop
        # that is also recording
        self.band.sigRegionChangeFinished.connect(self._band_released)
        self._band_full = (0.0, 1.0)  # the whole run (or day): what a double click on the strip goes back to
        self.overview.scene().sigMouseClicked.connect(self._strip_clicked)
        self._day_timer = QTimer(self)  # the whole day, a plot zoomed: load the stretch once the zooming stops
        self._day_timer.setSingleShot(True)
        self._day_timer.setInterval(DAY_LOAD_MS)
        self._day_timer.timeout.connect(lambda: self._load_day_stretch() if self.timeline is not None
                                        else self._show_pressures())
        self.taps_view = RunTapsView()
        pages = QTabWidget()
        pages.addTab(run_page, "Run")
        pages.addTab(self.taps_view, "Taps")
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addWidget(self.overview)
        right_layout.addWidget(pages, stretch=1)

        body = QSplitter(Qt.Orientation.Horizontal)
        body.addWidget(left)
        body.addWidget(right)
        body.setSizes([560, 840])
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(body, stretch=1)
        self.refresh()

    # ---- what is shown ----------------------------------------------------------------------------------------------

    def refresh(self) -> None:
        """Reread the day's recorded runs, in plan order; keep the selection if it is still there, else pick the
        newest run. A run is only redrawn if its meta.json changed since (it ended, or a new run is selected):
        flicking between tabs costs nothing. The whole day is reread on Refresh."""
        self.paths = DayPaths(Path(self.day.text()))
        try:
            tap_map = day_tap_map(self.paths)  # the day workbook's Tap map
            self.taps_view.set_labels(tap_map.labels)
            source = (self.paths.plan_file, self.paths.plan_file.stat().st_mtime)
            if source != self._map_source:  # draw the skins again only when the workbook changed
                self.pressures.set_map(tap_map)
                self._map_source = source
        except (OSError, ValueError, KeyError) as error:
            self.taps_view.set_labels(("(no tap map in the day workbook)",) * len(TAP_COLUMNS))
            self.pressures.set_map(None, str(error))
            self._map_source = None
        current = self._current()
        runs = self.paths.recorded_runs()
        self.run_box.blockSignals(True)
        self.run_box.clear()
        self.run_box.addItem(WHOLE_DAY, WHOLE_DAY)
        for run in runs:  # shown with what it was (the plan's test); the item's data is the run ID
            self.run_box.addItem(analysis.run_title(self.paths, run), run)
        if current == WHOLE_DAY or current in runs:
            self.run_box.setCurrentIndex(self.run_box.findData(current))
        elif runs:
            newest = max(runs, key=lambda r: (self.paths.run_dir(r) / "meta.json").stat().st_mtime)
            self.run_box.setCurrentIndex(self.run_box.findData(newest))
        self.run_box.blockSignals(False)
        shown = self._current()
        if shown == WHOLE_DAY or not runs or self._version(shown) != self._shown:
            self._show(shown)

    def _current(self) -> str:
        """The run (or WHOLE_DAY) the Look at box is on."""
        return str(self.run_box.currentData() or "")

    def _version(self, run: str) -> tuple[str, Path, float]:
        return run, self.paths.root, (self.paths.run_dir(run) / "meta.json").stat().st_mtime

    def _show(self, what: str) -> None:
        self._shown = self._version(what) if what and what != WHOLE_DAY else None
        self.timeline = None
        self._day_timer.stop()
        self._items, self._steady_times = [], []
        for plot in self.panels:
            plot.clear()
        self.overview.clear()
        self.steady.setRowCount(0)
        self.checks.setRowCount(0)
        self.lower.setCurrentWidget(self.pressures if what == WHOLE_DAY else self.steady)
        if what == WHOLE_DAY:
            self._show_day()
        elif not what:
            self.summary.setText("no recorded runs in this day folder")
        else:
            self._show_run(what)

    # ---- one run ----------------------------------------------------------------------------------------------------

    def _show_run(self, run: str) -> None:
        self._set_time_axes(None)
        try:
            result = check_run(self.paths, run)
        except Exception as error:  # a half-written run (still recording) or an old layout: say so, do not crash
            self.summary.setText(f"<span style='color:{BAD}'>cannot read {run}: {error}</span>")
            return
        self._show_checks(result)
        self._show_steady(result.steady, result.t0)
        t0 = result.t0
        frames = {name: frame.with_columns(x=pl.col("t") - t0) for name, frame in result.streams.items()
                  if name in DAY_STREAMS}
        holds = [(a - t0, b - t0) for a, b in result.segments.filter(
            pl.col("t_hold_start").is_not_null(), pl.col("t_hold_end").is_not_null()).select(
            "t_hold_start", "t_hold_end").iter_rows()]
        tick = frames.get("tick")
        pauses = [] if tick is None else [(a, b) for a, b in paused_spans(tick, "x").select("start_s", "end_s").iter_rows()]
        self._draw_panels(frames, holds, pauses)
        start, end = 0.0, float(result.meta["t_end"]) - t0  # type: ignore[arg-type]
        if tick is not None:
            self.overview.plot(tick["x"].to_numpy(), tap_median(tick).to_numpy(), pen=series_pen(4, 1),
                               connect="finite")
            start, end = float(tick["x"].min()), float(tick["x"].max())  # type: ignore[arg-type]
        for spans, brush in ((holds, HOLD_BRUSH), (pauses, PAUSE_BRUSH)):
            for a, b in spans:
                self._shade(self.overview.getPlotItem(), a, b, brush)
        self.overview.setTitle("<span style='font-size:8pt'>the whole run (holds green, pauses orange): drag the "
                               "band, or its edges, to pick what the plots below show</span>")
        self._show_taps(tick, set(result.dead_taps))
        self._set_band(start, end)

    def _show_checks(self, result: RunCheck) -> None:
        m = result.meta
        fails = sum(c.ok is False for c in result.checks)
        colour = GOOD if fails == 0 else BAD
        self.summary.setText(
            f"<b>{result.run}</b> ({m['plan_id']}, attempt {m['attempt']}), {m['status']}, started {m['start_time']}"
            f"<br><span style='color:{colour}'><b>{'all checks ok' if fails == 0 else f'{fails} checks failed'}"
            f"</b></span>   notes: {m.get('operator_notes') or '—'}")
        self.checks.setHorizontalHeaderLabels(("", "Check", "Detail"))
        self.checks.setRowCount(len(result.checks))
        for i, check in enumerate(result.checks):
            mark, colour = ("n/a", NA) if check.ok is None else ("ok", GOOD) if check.ok else ("FAIL", BAD)
            for j, text in enumerate((mark, check.name, check.detail)):
                item = QTableWidgetItem(text)
                if j == 0:
                    item.setForeground(QColor(colour))
                self.checks.setItem(i, j, item)
        self.checks.resizeColumnsToContents()

    def _show_steady(self, steady: pl.DataFrame, t0: float) -> None:
        if {"t_start", "t_hold_end"} <= set(steady.columns):
            self._steady_times = [(a - t0, b - t0) for a, b in steady.select("t_start", "t_hold_end").iter_rows()]
        columns = [c for c in STEADY_COLUMNS if c in steady.columns]
        self.steady.setColumnCount(len(columns))
        self.steady.setHorizontalHeaderLabels(columns)
        self.steady.setRowCount(steady.height)
        for i, row in enumerate(steady.select(columns).iter_rows()):
            for j, value in enumerate(row):
                text = "" if value is None else f"{value:.4g}" if isinstance(value, float) else str(value)
                self.steady.setItem(i, j, QTableWidgetItem(text))
        self.steady.resizeColumnsToContents()

    # ---- the whole day ----------------------------------------------------------------------------------------------

    def _show_day(self) -> None:
        try:
            timeline = day_timeline(self.paths)
        except Exception as error:  # no sessions yet, or a half-written file: say so, do not crash
            self.summary.setText(f"<span style='color:{BAD}'>cannot read the day: {error}</span>")
            return
        self.timeline = timeline
        self._day_steady_shown = False
        self._day_steady()
        self._set_time_axes(timeline.origin)
        runs = timeline.runs
        counts = {s: int((runs["status"] == s).sum()) for s in ("complete", "aborted")}
        self.summary.setText(
            f"<b>whole day</b> from {timeline.origin:%a %d %b %H:%M}: {runs.height} runs "
            f"(<span style='color:{GOOD}'>{counts['complete']} complete</span>, "
            f"<span style='color:{BAD}'>{counts['aborted']} aborted</span>), {timeline.pauses.height} pauses, "
            f"{timeline.sessions.height} recording sessions. Click a line to look at it.")
        items = day_items(timeline)
        self._items = list(zip(items["start_s"].to_list(), items["end_s"].to_list(), strict=True))
        self.checks.setHorizontalHeaderLabels(("Time", "What", "Detail"))
        self.checks.setRowCount(items.height)
        colours = {"complete": GOOD, "aborted": BAD, "pause": WARN}
        for i, item in enumerate(items.iter_rows(named=True)):
            when = timeline.origin + timedelta(seconds=item["start_s"])
            colour = colours.get(item["status"] or item["kind"], NA if item["kind"] == "event" else "")
            for j, text in enumerate((f"{when:%a %H:%M:%S}", item["what"], item["detail"])):
                cell = QTableWidgetItem(text)
                if colour and j == 1:
                    cell.setForeground(QColor(colour))
                self.checks.setItem(i, j, cell)
        self.checks.resizeColumnsToContents()

        overview = timeline.overview
        if overview.height:
            self.overview.plot(overview["day_s"].to_numpy(), overview["taps_median"].to_numpy(),
                               pen=series_pen(4, 1), connect=overview["joined"].to_numpy())
        plot = self.overview.getPlotItem()
        for run in runs.iter_rows(named=True):
            self._shade(plot, run["start_s"], run["end_s"], RUN_BRUSH.get(run["status"], OTHER_RUN_BRUSH))
            label = pg.TextItem(run["run"], color=GOOD if run["status"] == "complete" else BAD
                                if run["status"] == "aborted" else NA, anchor=(0, 0))
            label.setZValue(20)  # above the band
            label.setPos(run["start_s"], 0)
            plot.addItem(label, ignoreBounds=True)
        for start, end in timeline.pauses.select("start_s", "end_s").iter_rows():
            self._shade(plot, start, end, PAUSE_BRUSH)
        self.overview.setTitle("<span style='font-size:8pt'>the whole day (runs green when complete, red when "
                               "aborted; pauses orange): drag the band, or its edges, to load a stretch below</span>")
        self._set_band(0.0, timeline.end_s)
        self._place_labels(plot)

    def _place_labels(self, plot: pg.PlotItem) -> None:
        """Run labels along the top of the whole-day strip."""
        top = plot.getViewBox().viewRange()[1][1]
        for item in plot.items:
            if isinstance(item, pg.TextItem):
                item.setPos(item.pos().x(), top)

    def _load_day_stretch(self) -> None:
        """The whole day: read the band's stretch of every stream, across sessions, and draw it."""
        if self.timeline is None:
            return
        start, end = self.band.getRegion()
        frames = {}
        for name in DAY_STREAMS:
            frame = day_stream(self.paths, self.timeline, name, start, end)
            if frame is not None:
                frames[name] = frame.with_columns(x=pl.col("day_s"))
        runs = self.timeline.runs.filter(pl.col("end_s") >= start, pl.col("start_s") <= end)
        pauses = self.timeline.pauses.filter(pl.col("end_s") >= start, pl.col("start_s") <= end)
        for plot in self.panels:
            plot.clear()
        self._draw_panels(frames, [], [(a, b) for a, b in pauses.select("start_s", "end_s").iter_rows()],
                          runs=[(r["start_s"], r["end_s"], r["status"]) for r in runs.iter_rows(named=True)])
        self._show_taps(frames.get("tick"), set())
        self._syncing = True
        self.panels[0].setXRange(start, end, padding=0)
        self._syncing = False

    # ---- drawing ----------------------------------------------------------------------------------------------------

    def _set_time_axes(self, origin: datetime | None) -> None:
        """Time from the run's start (None), or the time of day since `origin` (the whole day)."""
        for plot in (*self.panels, self.overview.getPlotItem()):
            plot.setAxisItems({"bottom": pg.AxisItem("bottom") if origin is None else ClockAxis(origin)})
        for plot in self.panels[:-1]:  # the times once, under the bottom plot: the others keep their height for data
            plot.getAxis("bottom").setStyle(showValues=False)
            plot.getAxis("bottom").setHeight(4)
        self.panels[-1].setLabel("bottom", RUN_AXIS if origin is None else "time of day")

    def _shade(self, plot: pg.PlotItem, start: float, end: float, brush: tuple[int, int, int, int]) -> None:
        region = pg.LinearRegionItem((start, end), movable=False, brush=brush, pen=pg.mkPen(None))
        region.setZValue(-10)
        plot.addItem(region)

    def _draw_panels(self, frames: dict[str, pl.DataFrame], holds: list[tuple[float, float]],
                     pauses: list[tuple[float, float]],
                     runs: list[tuple[float, float, str]] | None = None) -> None:
        """The Run page: every stream in `frames` against its x column, with the holds green, the pauses orange and
        (the whole day) the runs shaded by status."""
        alpha, cmd, pcb, forces, moments, coefs, taps, late = self.panels
        for plot in self.panels:
            for spans, brush in ((holds, HOLD_BRUSH), (pauses, PAUSE_BRUSH)):
                for a, b in spans:
                    self._shade(plot, a, b, brush)
            for a, b, status in runs or []:
                self._shade(plot, a, b, RUN_BRUSH.get(status, OTHER_RUN_BRUSH))

        tick = frames.get("tick")
        if tick is not None:
            x = tick["x"].to_numpy()
            if tick["alpha"].is_not_null().any():
                alpha.plot(x, tick["alpha"].to_numpy(), pen=series_pen(0, 2), name="measured", connect="finite")
            else:
                _note(alpha, "stand off: no measured alpha")
            alpha.plot(x, tick["alpha_target"].to_numpy(), pen=series_pen(0, 1, dashed=True), name="target",
                       connect="finite")
            names = CONFIG.rig.surface_names
            for k in range(CONFIG.rig.n_surfaces):
                values = tick[f"cmd_{k:02d}"].to_numpy()
                if np.nanmax(np.abs(values)) > 0:  # only surfaces that moved, so the legend stays readable
                    cmd.plot(x, values, pen=series_pen(k), name=names[k].replace("_flap", ""))
            late.plot(x, tick["late_ms"].to_numpy(), pen=series_pen(6))
            self._draw_loads(tick, forces, moments)
            present = [c for c in COEFFICIENTS if c in tick.columns and tick[c].is_not_null().any()]
            for k, column in enumerate(present):
                _plot_sparse(coefs, x, tick[column], pen=series_pen(k), name=column)
            if not present:
                _note(coefs, "no coefficients (no loads, or q below the minimum: wind off)")
            median = tap_median(tick).to_numpy()
            if np.isfinite(median.astype(float)).any():
                taps.plot(x, median, pen=series_pen(4, 2), name="median tap: each on the Taps page", connect="finite")
            else:
                _note(taps, "no tap pressures (PCB off, the taps not zeroed, or the old tap numbers)")
        else:
            for plot in (alpha, cmd, forces, moments, late, taps, coefs):
                _note(plot, "no tick data")

        frame = frames.get("pcb")
        servo = [c for c in frame.columns if c.startswith("us_")] if frame is not None else []
        if frame is not None and servo:
            x = frame["x"].to_numpy()
            for k, column in enumerate(servo):
                values = frame[column].to_numpy()
                if values.min() != values.max():
                    pcb.plot(x, values, pen=series_pen(k), name=f"S{k + 1}")
        else:
            _note(pcb, "no PCB status (PCB off or mock)")

    @staticmethod
    def _draw_loads(tick: pl.DataFrame, forces: pg.PlotItem, moments: pg.PlotItem) -> None:
        """The load cell's forces (and lift and drag, dashed) and moments, per tick, each on its own axis."""
        x = tick["x"].to_numpy()
        recorded = [c for c in (*FORCES, *FREESTREAM, *MOMENTS) if c in tick.columns and tick[c].is_not_null().any()]
        for k, column in enumerate(c for c in FORCES if c in recorded):
            _plot_sparse(forces, x, tick[column], pen=series_pen(k), name=column)
        for k, column in enumerate(c for c in FREESTREAM if c in recorded):
            _plot_sparse(forces, x, tick[column], pen=series_pen(FREESTREAM_COLOURS[k], 2, dashed=True), name=column)
        for k, column in enumerate(c for c in MOMENTS if c in recorded):
            _plot_sparse(moments, x, tick[column], pen=series_pen(k), name=column)
        for plot, columns in ((forces, FORCES), (moments, MOMENTS)):
            if not any(c in recorded for c in columns):
                _note(plot, "no loads (DAQ off, or the load cell not set up: daq.json, a tare)")

    def _show_taps(self, tick: pl.DataFrame | None, dead: set[int]) -> None:
        """The Taps page: every tap's per-tick pressure against the tick's x (and the pressures over the band)."""
        self._tick, self._dead = tick, frozenset(dead)
        if tick is None or not any(c in tick.columns for c in TAP_COLUMNS):
            note = "no tick data" if tick is None else (
                "recorded before 7 Dec 2026, when the taps were renumbered as on the model: its tap_xx are the old "
                "numbers, so they are not shown here (the raw frames are kept)")
            self.taps_view.show_run(None, None, set(), note)
            return
        values = tick.select(pl.col(c) if c in tick.columns else pl.lit(None, pl.Float64).alias(c)
                             for c in TAP_COLUMNS).cast(pl.Float64).to_numpy()
        note = "" if np.isfinite(values).any() else "no tap pressures: the taps were not zeroed (the raw frames are kept)"
        self.taps_view.show_run(tick["x"].to_numpy(), values, dead, note)
        self.taps_view.set_x(*self.band.getRegion())
        self._show_pressures()

    def _show_pressures(self) -> None:
        """The Pressures tab: each tap's mean over the band's stretch, on the skins."""
        start, end = self.band.getRegion()
        means = None if self._tick is None else tap_means(self._tick, start, end, dead=self._dead)
        if means is None:
            self.pressures.show_pressures(None, None)
            self.pressures.show_note("no tap pressures in this stretch (PCB off, the taps not zeroed, or the old tap "
                                     "numbers)")
            return
        pa, working = means
        off = len(TAP_COLUMNS) - int(working.sum())
        self.pressures.show_pressures(pa, working)
        self.pressures.show_note(f"each tap's mean over the band ({end - start:.1f} s)"
                                 + (f"; {off} off-scale, hollow" if off else ""))

    # ---- the band ---------------------------------------------------------------------------------------------------

    def _set_band(self, start: float, end: float) -> None:
        self._band_full = (start, end)
        self.overview.addItem(self.band)
        self.overview.setXRange(start, end, padding=0.01)
        self.band.setBounds((start, end))
        self.band.setRegion((start, end))  # fires _band_released

    def _strip_clicked(self, event: object) -> None:
        """A double click on the strip (the band or around it): back to the whole run or day."""
        if getattr(event, "double", lambda: False)():
            start, end = self._band_full
            self.overview.setXRange(start, end, padding=0.01)
            self.band.setRegion((start, end))  # fires _band_released

    def _band_released(self) -> None:
        """The band was let go (or set): the plots below show its stretch; the whole day loads it now."""
        if self._syncing:
            return
        self._syncing = True
        start, end = self.band.getRegion()
        self.panels[0].setXRange(start, end, padding=0)
        self.taps_view.set_x(start, end)
        self._syncing = False
        if self.timeline is not None:
            self._day_timer.stop()
            self._load_day_stretch()  # draws the pressures too
        else:
            self._show_pressures()

    def _band_settled(self) -> None:
        """A plot zoomed or panned (it fires many times): once it stops, the whole day loads the stretch (a run: the
        pressures follow)."""
        self._day_timer.start()

    def _panels_moved(self) -> None:
        """A plot was zoomed or panned: the band follows."""
        if self._syncing:
            return
        self._syncing = True
        start, end = self.panels[0].viewRange()[0]
        self.band.setRegion((start, end))
        self.taps_view.set_x(start, end)
        self._syncing = False
        self._band_settled()

    def _day_steady(self) -> None:
        """The whole day: every run's steady points, on the day clock (read when the tab is first shown)."""
        if self.timeline is None or self._day_steady_shown or self.lower.currentWidget() is not self.steady:
            return
        self._day_steady_shown = True
        try:
            steady = day_steady_points(self.paths, self.timeline)
        except Exception as error:  # a half-written run or an old layout: say so in the table, do not crash
            steady = pl.DataFrame({"run": [f"cannot read the steady points: {error}"]})
        if steady.is_empty():
            steady = pl.DataFrame({"run": ["no steady points yet: no run has finished a hold"]})
        self._show_steady(steady, 0.0)

    def _look_at_point(self, row: int, _column: int) -> None:
        """A steady point clicked: show it from just before its start (the transient) to just after its hold."""
        if row < len(self._steady_times):
            start, end = self._steady_times[row]
            self.band.setRegion((start - LOOK_MARGIN_S, end + LOOK_MARGIN_S))  # fires _band_released

    def _look_at_item(self, row: int, _column: int) -> None:
        """The whole day: a run, pause or event clicked: show it (an event with some time either side)."""
        if self.timeline is None or row >= len(self._items):
            return
        start, end = self._items[row]
        margin = EVENT_MARGIN_S if end == start else LOOK_MARGIN_S
        self.band.setRegion((start - margin, end + margin))  # fires _band_released


def _plot_sparse(plot: pg.PlotItem, x: np.ndarray, values: pl.Series, pen: QPen, name: str) -> None:
    """A column that is empty on some ticks (the loads: only ticks with a DAQ block): its values joined up, broken only
    over a gap longer than LOAD_GAP_S. connect="finite" over every tick would leave each value alone, drawn as a dot."""
    y = values.cast(pl.Float64).fill_null(np.nan).to_numpy()
    has = np.isfinite(y)
    xs, ys = x[has].astype(float), y[has]
    joined = np.append(np.diff(xs) <= LOAD_GAP_S, False)  # 1: joined to the next point
    plot.plot(xs, ys, pen=pen, name=name, connect=joined.astype(np.int32))


def _note(plot: pg.PlotItem, text: str) -> None:
    label = pg.TextItem(text, color=(160, 160, 160), anchor=(0, 0))
    plot.addItem(label)
    label.setPos(0, 0)
