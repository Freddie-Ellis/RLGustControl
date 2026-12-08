"""The Analysis tab: look through a tunnel day's data freely.

Left: the day, the source (src/data/analysis.py SOURCES: per tick, steady holds, or the load cell's full-rate volts),
steady rows only, and the runs: tick as many as you like to overlay them (type to filter the list; "All shown" ticks
every run the filter shows). Right: any number of plots, stacked; drag the bars between them to resize.

Each plot has one header line: what it shows, its settings (the cog: a popup, closed by clicking outside it) and a
close button. Two kinds:
    lines     y columns against x (time from the run's start, or any column: alpha for a polar), as lines, points,
              or by x (auto: lines over time, points otherwise); each run its own colour, or all runs as one series
    contour   a column z over two others (x, y): a 2D map of the points (analysis.contour_grid: empty away from them)
"Light (report)" draws every plot white with serif text and colour-blind-safe colours (report_style.py), and each
plot's Export saves it as a high-resolution PNG, a PDF or SVG (vector), or copies it; "Export all" saves every plot. Axes and
legends name the columns as symbols with units.
The plots are free: wheel to zoom, drag to pan, right-click for axis ranges, log axes, grid, invert and export, "A"
(bottom left) to fit the data again. "Link x" ties the plots that share an x together.

Display only: src/data/analysis.py reads the data, pairs it up and grids it.
"""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pyqtgraph as pg
from pydantic import BaseModel, ValidationError
from qtpy.QtCore import QPoint, QSettings, Qt, QTimer, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMenu,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src.config import CONFIG
from src.data import analysis
from src.hw.tunnel.day import DayPaths
from src.ui import report_style
from src.ui.plotting import corner_legend
from src.ui.report_style import DARK, LIGHT, Theme

LOAD_MS = 300  # the runs are loaded once the ticking has stopped this long
DEFAULT_PLOTS: list[tuple[str, list[str]]] = [(analysis.TIME, ["alpha"]), (analysis.TIME, ["C_L", "C_D", "C_m"])]
STYLES = ("auto", "lines", "points")
GROUPS = ("auto", "each run apart", "runs together", "by surface moved")  # auto: apart over time, else together
BY_SURFACE = GROUPS[3]  # one series per surface_moved (analysis.with_moved): x = deg_moved for control authority
CONTOUR_MAP = pg.colormap.get("viridis")
MUTED = "color: grey"
POPUP_MARGIN_PX = 8  # the settings popup keeps this far from the screen's edge
REMEMBER_MS = 1000  # the view is remembered once it has stopped changing this long
SETTINGS = ("RLGustControl", "analysis")  # where the view is remembered between starts (this computer only)
VIEWS_DIR = "analysis_views"  # in the day folder: views saved by name (Save view...)


class PanelState(BaseModel):
    """One plot's choices: what it shows and how (to remember it, or save it in a view)."""
    kind: str = "lines"
    x: str = analysis.TIME
    ys: list[str] = []  # lines: the y columns; contour: [y, z]
    style: str = "auto"
    group: str = "auto"
    points: bool = True


class ViewState(BaseModel):
    """The whole tab: the day, source, runs and every plot; remembered between starts and saved by Save view."""
    day: str = ""
    source: str = "tick"
    steady_only: bool = False
    run_filter: str = ""
    runs: list[str] = []
    link_x: bool = True
    light: bool = False
    panels: list[PanelState] = [PanelState(x=x, ys=ys) for x, ys in DEFAULT_PLOTS]
    heights: list[int] = []  # each plot's height [px] (the bars between them)


class ColumnList(QWidget):
    """Tickable columns with a filter box; the ticks are kept by name across new column sets."""
    changed = Signal()

    def __init__(self, ticked: list[str]) -> None:
        super().__init__()
        self.ticked = list(ticked)
        self.search = QLineEdit()
        self.search.setPlaceholderText("filter columns")
        self.list = QListWidget()
        self.list.setMinimumHeight(120)  # shrinks, and scrolls, when the settings popup has little room
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.search)
        layout.addWidget(self.list)
        self.search.textChanged.connect(self._filter)
        self.list.itemChanged.connect(self._ticked)

    def set_columns(self, columns: list[str]) -> None:
        self.list.blockSignals(True)
        self.list.clear()
        for column in columns:
            item = QListWidgetItem(column)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if column in self.ticked else Qt.CheckState.Unchecked)
            self.list.addItem(item)
        self.list.blockSignals(False)
        self._filter(self.search.text())

    def chosen(self, columns: list[str]) -> list[str]:
        return [c for c in self.ticked if c in columns]

    def _ticked(self, item: QListWidgetItem) -> None:
        name = item.text()
        if item.checkState() == Qt.CheckState.Checked and name not in self.ticked:
            self.ticked.append(name)
        elif item.checkState() != Qt.CheckState.Checked and name in self.ticked:
            self.ticked.remove(name)
        self.changed.emit()

    def _filter(self, text: str) -> None:
        for k in range(self.list.count()):
            item = self.list.item(k)
            item.setHidden(bool(text) and text.lower() not in item.text().lower()
                           and item.checkState() != Qt.CheckState.Checked)


class PickColumn(QComboBox):
    """One column, kept by name across new column sets."""

    def __init__(self, wanted: str) -> None:
        super().__init__()
        self.wanted = wanted
        self.setMinimumWidth(180)
        self.activated.connect(lambda _: setattr(self, "wanted", self.currentText()))

    def set_columns(self, columns: list[str]) -> None:
        self.blockSignals(True)
        self.clear()
        self.addItems(columns)
        if self.wanted in columns:
            self.setCurrentText(self.wanted)
        elif columns:
            self.setCurrentIndex(0)
        self.blockSignals(False)


class PlotPanel(QWidget):
    """One plot: a header line (what it shows, settings, close) over the plot."""
    changed = Signal()
    removed = Signal(object)

    def __init__(self, kind: str, x: str, ys: list[str]) -> None:
        super().__init__()
        self.kind = kind
        self.theme: Theme = DARK
        self.columns: list[str] = []
        self.summary = QLabel("")
        self.summary.setStyleSheet(MUTED)
        settings = QToolButton()
        settings.setText("⚙ settings")
        settings.setToolTip("what this plot shows")
        export = QToolButton()
        export.setText("Export")
        export.setToolTip("save this plot for a report (as it looks now: Light for a white figure)")
        export.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(export)
        menu.addAction("PNG, high resolution...", lambda: self.export("png"))
        menu.addAction("PDF, vector (LaTeX)...", lambda: self.export("pdf"))
        menu.addAction("SVG, vector (Word)...", lambda: self.export("svg"))
        menu.addAction("Copy to clipboard", lambda: report_style.copy_image(self.plot_widget, self.theme))
        export.setMenu(menu)
        close = QToolButton()
        close.setText("✕")
        close.setToolTip("remove this plot")
        header = QHBoxLayout()
        header.setContentsMargins(4, 0, 4, 0)
        header.addWidget(self.summary, stretch=1)
        header.addWidget(settings)
        header.addWidget(export)
        header.addWidget(close)

        # the settings popup (closes on a click outside it)
        self.popup = QFrame(self, Qt.WindowType.Popup)
        self.popup.setFrameShape(QFrame.Shape.StyledPanel)
        form = QFormLayout(self.popup)
        self.x = PickColumn(x)
        self.x.setToolTip("time from the run's start, or any column (alpha for a polar)")
        form.addRow("x", self.x)
        self.ys = ColumnList(ys)
        self.style = QComboBox()
        self.style.addItems(STYLES)
        self.style.setToolTip("auto: lines over time, points against anything else")
        self.group = QComboBox()
        self.group.addItems(GROUPS)
        self.group.setToolTip("each run its own colour, or all the runs as one series per column (a polar of many "
                              "runs), or one series per surface moved (x = deg_moved: every single-surface sweep "
                              "on one axis, left and right of a pair in one colour, left dashed). auto: apart over "
                              "time, together against anything else")
        self.y = PickColumn(ys[0] if kind == "contour" and ys else "")
        self.z = PickColumn(ys[1] if kind == "contour" and len(ys) > 1 else "")
        self.points = QCheckBox("show the points")
        self.points.setChecked(True)
        if kind == "lines":
            form.addRow("y", self.ys)
            form.addRow("style", self.style)
            form.addRow("runs", self.group)
        else:
            form.addRow("y", self.y)
            form.addRow("colour (z)", self.z)
            form.addRow("", self.points)

        self.plot_widget = pg.PlotWidget()
        self.plot: pg.PlotItem = self.plot_widget.getPlotItem()
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.plot.getAxis("left").enableAutoSIPrefix(False)
        self.plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.legend = corner_legend(self.plot)
        self.colour_bar: pg.ColorBarItem | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(header)
        layout.addWidget(self.plot_widget, stretch=1)

        settings.clicked.connect(lambda: self._show_popup(settings))
        close.clicked.connect(lambda: self.removed.emit(self))
        for combo in (self.x, self.y, self.z, self.style, self.group):
            combo.activated.connect(lambda _: self.changed.emit())
        self.ys.changed.connect(self.changed.emit)
        self.points.toggled.connect(lambda _: self.changed.emit())

    def _show_popup(self, button: QToolButton) -> None:
        """Under the button, right-aligned to it; above it if there is more room there; never off the screen (the
        column list shrinks, and scrolls, to fit)."""
        self.popup.setMaximumHeight(16_777_215)
        self.popup.adjustSize()
        screen = (button.screen() or self.screen()).availableGeometry()
        top_left = button.mapToGlobal(QPoint(0, 0))
        below = screen.bottom() - (top_left.y() + button.height()) - POPUP_MARGIN_PX
        above = top_left.y() - screen.top() - POPUP_MARGIN_PX
        room = below if below >= self.popup.height() or below >= above else above
        height = min(self.popup.height(), room)
        self.popup.setMaximumHeight(height)
        self.popup.resize(self.popup.width(), height)
        x = min(max(top_left.x() + button.width() - self.popup.width(), screen.left()),
                screen.right() - self.popup.width())
        y = top_left.y() + button.height() if room == below else top_left.y() - height
        self.popup.move(QPoint(x, y))
        self.popup.show()

    def set_columns(self, columns: list[str]) -> None:
        self.columns = columns
        for pick in (self.x, self.y, self.z):
            pick.set_columns(columns)
        self.ys.set_columns(columns)

    def set_theme(self, theme: Theme) -> None:
        self.theme = theme
        self.changed.emit()

    def state(self) -> PanelState:
        ys = list(self.ys.ticked) if self.kind == "lines" else [self.y.wanted, self.z.wanted]
        return PanelState(kind=self.kind, x=self.x.wanted, ys=ys, style=self.style.currentText(),
                          group=self.group.currentText(), points=self.points.isChecked())

    @staticmethod
    def from_state(state: PanelState) -> "PlotPanel":
        panel = PlotPanel(state.kind, state.x, state.ys)
        if state.style in STYLES:
            panel.style.setCurrentText(state.style)
        if state.group in GROUPS:
            panel.group.setCurrentText(state.group)
        panel.points.setChecked(state.points)
        return panel

    def export(self, kind: str, path: Path | None = None) -> None:
        """Save the plot as it looks (PNG at report_style.EXPORT_WIDTH_PX wide, or SVG); asks where if no path."""
        if path is None:
            filters = {"png": "PNG image (*.png)", "pdf": "PDF vector (*.pdf)", "svg": "SVG vector (*.svg)"}
            text, _ = QFileDialog.getSaveFileName(self, "Export plot", f"plot.{kind}", filters[kind])
            if not text:
                return
            path = Path(text)
        {"png": report_style.export_png, "pdf": report_style.export_pdf,
         "svg": report_style.export_svg}[kind](self.plot_widget, path, self.theme)

    def draw(self, frame: pl.DataFrame) -> None:
        self.plot.clear()
        self.legend.clear()
        self.legend.setColumnCount(1)
        report_style.style_plot(self.plot, self.plot_widget, self.legend, self.theme)
        if self.colour_bar is not None:
            self.plot.layout.removeItem(self.colour_bar)
            self.colour_bar.setParentItem(None)
            self.colour_bar = None
        x = self.x.currentText()
        if self.kind == "contour":
            self._draw_contour(frame, x)
        else:
            self._draw_lines(frame, x)
        self.legend.setVisible(bool(self.legend.items))  # no empty box (a contour has no legend)

    def _draw_lines(self, frame: pl.DataFrame, x: str) -> None:
        ys = self.ys.chosen(self.columns)
        self.summary.setText(f"{', '.join(ys) or 'nothing ticked: open settings'}   against   {x}")
        if frame.is_empty() or not x or not ys:
            return
        over_time = x in (analysis.TIME, "t")
        style = self.style.currentText()
        points = style == "points" or (style == "auto" and not over_time)
        self.plot.setDownsampling(auto=over_time and not points, mode="peak")  # both need x in order: time only
        self.plot.setClipToView(over_time and not points)
        style = report_style.label_style(self.theme)
        self.plot.setLabel("bottom", report_style.label(x), **style)
        self.plot.setLabel("left", report_style.axis_label(ys), **style)
        group = self.group.currentText()
        if group == BY_SURFACE and "surface_moved" in frame.columns:
            self._draw_by_surface(frame, x, ys, points)
            return
        apart = group == "each run apart" or (group == "auto" and over_time)
        runs = frame["run"].unique(maintain_order=True).to_list()
        sets = [(run, frame.filter(pl.col("run") == run)) for run in runs] if apart else [("", frame)]
        k = 0
        for run, rows in sets:
            if not apart and not over_time:
                rows = rows.sort(x)  # all runs as one line: in x order
            for y in ys:
                xs, values, joined = analysis.xy(rows, x, y)
                name = f"{run} {report_style.label(y)}" if apart and len(runs) > 1 else report_style.label(y)
                k += 1
                if not len(xs):
                    continue
                pen = report_style.pen(self.theme, k - 1)
                if points:
                    self.plot.plot(xs, values, pen=None, symbol="o", symbolSize=6 if self.theme.light else 5,
                                   symbolPen=None, symbolBrush=pen.color(), name=name)
                else:
                    self.plot.plot(xs, values, pen=pen, connect=joined, name=name)

    def _draw_by_surface(self, frame: pl.DataFrame, x: str, ys: list[str], points: bool) -> None:
        """One series per surface moved (and per y): a left/right pair in one colour, the left dashed (lines) or
        hollow (points). Each surface's series includes its runs' neutral holds (its sweep goes through them); all the
        neutral holds also show as grey points; holds with several surfaces moved are left out."""
        names = CONFIG.rig.surface_names
        pairs = list(dict.fromkeys(n.removesuffix("_r").removesuffix("_l") for n in names))
        neutral_colour = (120, 120, 120) if self.theme.light else (160, 160, 160)
        present = set(frame["surface_moved"].unique().to_list())
        neutral = frame.filter(pl.col("surface_moved") == analysis.NEUTRAL)
        self.legend.setColumnCount(2)
        for y in ys:
            for surface in (s for s in names if s in present):
                rows = frame.filter(pl.col("surface_moved") == surface)
                rows = pl.concat([rows, neutral.filter(pl.col("run").is_in(rows["run"].unique().implode()))],
                                 how="diagonal_relaxed").sort(x)
                xs, values, joined = analysis.xy(rows, x, y)
                if not len(xs):
                    continue
                left = surface.endswith("_l")
                pen = report_style.pen(self.theme, pairs.index(surface[:-2]) + ys.index(y) * len(pairs))
                name = report_style.surface_name(surface)
                name = name if len(ys) == 1 else f"{name}, {report_style.label(y)}"
                if points:
                    self.plot.plot(xs, values, pen=None, symbol="o", symbolSize=7 if self.theme.light else 6,
                                   symbolPen=pg.mkPen(pen.color(), width=1.5),
                                   symbolBrush=None if left else pen.color(), name=name)
                else:
                    if left:
                        pen.setStyle(Qt.PenStyle.DashLine)
                    self.plot.plot(xs, values, pen=pen, symbol="o", symbolSize=5, symbolPen=None,
                                   symbolBrush=pen.color(), name=name)
            xs, values, _ = analysis.xy(neutral, x, y)
            if len(xs):
                self.plot.plot(xs, values, pen=None, symbol="o", symbolSize=6, symbolPen=None,
                               symbolBrush=neutral_colour, name="neutral" if ys.index(y) == 0 else None)

    def _draw_contour(self, frame: pl.DataFrame, x: str) -> None:
        y, z = self.y.currentText(), self.z.currentText()
        self.summary.setText(f"{z}   over   {x}  ×  {y}   (contour)")
        self.plot.setDownsampling(auto=False)
        self.plot.setClipToView(False)
        if frame.is_empty() or not (x and y and z) or not all(c in frame.columns for c in (x, y, z)):
            return
        pts = frame.select(*(pl.col(c).cast(pl.Float64) for c in (x, y, z))).drop_nulls().drop_nans()
        if pts.height < 3:
            self.summary.setText(self.summary.text() + "   — fewer than 3 points")
            return
        xs, ys, zs = (pts[c].to_numpy() for c in (x, y, z))
        if np.ptp(xs) == 0 or np.ptp(ys) == 0:
            self.summary.setText(self.summary.text() + f"   — {x if np.ptp(xs) == 0 else y} does not vary")
            return
        xe, ye, grid = analysis.contour_grid(xs, ys, zs)
        image = pg.ImageItem(grid)
        image.setRect(float(xe[0]), float(ye[0]), float(xe[-1] - xe[0]), float(ye[-1] - ye[0]))
        self.plot.addItem(image)
        low, high = float(np.nanmin(grid)), float(np.nanmax(grid))
        self.colour_bar = pg.ColorBarItem(values=(low, high), colorMap=CONTOUR_MAP,
                                          interactive=not self.theme.light)  # no drag handles in a figure
        report_style.style_colour_bar(self.colour_bar, self.theme)
        self.colour_bar.axis.setLabel(report_style.label(z), **report_style.label_style(self.theme))
        self.colour_bar.setImageItem(image, insert_in=self.plot)  # no contour lines: they would cross the empty cells
        if self.points.isChecked():
            dots = (0, 0, 0, 170) if self.theme.light else (255, 255, 255, 150)
            self.plot.plot(xs, ys, pen=None, symbol="o", symbolSize=4, symbolPen=None, symbolBrush=dots)
        style = report_style.label_style(self.theme)
        self.plot.setLabel("bottom", report_style.label(x), **style)
        self.plot.setLabel("left", report_style.label(y), **style)


class AnalysisTab(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.paths = DayPaths()
        self.frame = pl.DataFrame()
        self.panels: list[PlotPanel] = []
        self._load_timer = QTimer(self)
        self._load_timer.setSingleShot(True)
        self._load_timer.setInterval(LOAD_MS)
        self._load_timer.timeout.connect(self._load)
        self._remember_timer = QTimer(self)
        self._remember_timer.setSingleShot(True)
        self._remember_timer.setInterval(REMEMBER_MS)
        self._remember_timer.timeout.connect(self.remember)

        self.day = QLineEdit(str(self.paths.root))
        self.day.editingFinished.connect(self.refresh)
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self.refresh)
        self.source = QComboBox()
        for name, text in analysis.SOURCES.items():
            self.source.addItem(text, name)
        self.source.activated.connect(lambda _: self._load())
        self.steady_only = QCheckBox("Steady holds only")
        self.steady_only.setToolTip("per tick / full rate: only the rows inside a steady hold")
        self.steady_only.toggled.connect(lambda _: self._load())
        self.run_filter = QLineEdit()
        self.run_filter.setPlaceholderText("filter runs (e.g. B, D15, complete)")
        self.run_filter.textChanged.connect(self._filter_runs)
        self.runs = QListWidget()
        self.runs.setToolTip("tick the runs to plot: as many as you like")
        self.runs.itemChanged.connect(lambda _: self._load_timer.start())
        every = QPushButton("All shown")
        every.setToolTip("tick every run the filter shows, except those marked ✗ (excluded by the day's Log)")
        every.clicked.connect(lambda: self._tick_shown(True))
        none = QPushButton("None")
        none.clicked.connect(lambda: self._tick_shown(False, every_run=True))
        self.note = QLabel("")
        self.note.setWordWrap(True)
        self.note.setStyleSheet(MUTED)

        left = QWidget()
        side = QVBoxLayout(left)
        side.setContentsMargins(0, 0, 0, 0)
        side.addWidget(self.source)
        side.addWidget(self.steady_only)
        side.addWidget(self.run_filter)
        side.addWidget(self.runs, stretch=1)
        buttons = QHBoxLayout()
        buttons.addWidget(every)
        buttons.addWidget(none)
        side.addLayout(buttons)
        side.addWidget(self.note)

        add = QPushButton("+ Lines")
        add.setToolTip("a plot of columns against x")
        add.clicked.connect(lambda: self._add_panel("lines", analysis.TIME, []))
        add_contour = QPushButton("+ Contour")
        add_contour.setToolTip("a 2D map of one column over two others (e.g. C_m over alpha and a flap)")
        add_contour.clicked.connect(lambda: self._add_panel("contour", "alpha_model", ["deg_le_flap_r", "C_m"]))
        self.light = QCheckBox("Light (report)")
        self.light.setToolTip("white plots, serif text, colour-blind-safe colours: for figures in a report")
        self.light.toggled.connect(self._set_theme)
        export_all = QPushButton("Export all...")
        export_all.setToolTip("every plot as PNG, PDF and SVG into a folder (plot_1.png, plot_1.pdf, ...)")
        export_all.clicked.connect(self._export_all)
        self.link_x = QCheckBox("Link x")
        self.link_x.setChecked(True)
        self.link_x.setToolTip("plots with the same x zoom and pan together")
        self.link_x.toggled.connect(lambda _: self._link())
        save_view = QPushButton("Save view...")
        save_view.setToolTip("save this whole setup (runs, plots, columns) under a name, to open again later; the "
                             "tab also remembers its last setup by itself between starts")
        save_view.clicked.connect(self._save_view)
        open_view = QPushButton("Open view...")
        open_view.setToolTip("open a saved setup")
        open_view.clicked.connect(self._open_view)
        hint = QLabel("wheel: zoom   drag: pan   right-click: axes, log, export   A: fit")
        hint.setStyleSheet(MUTED)
        tools = QHBoxLayout()
        tools.addWidget(add)
        tools.addWidget(add_contour)
        tools.addWidget(self.link_x)
        tools.addWidget(self.light)
        tools.addWidget(export_all)
        tools.addWidget(save_view)
        tools.addWidget(open_view)
        tools.addStretch(1)
        tools.addWidget(hint)
        self.stack = QSplitter(Qt.Orientation.Vertical)
        self.stack.setChildrenCollapsible(False)
        self.stack.splitterMoved.connect(lambda *_: self._remember_timer.start())
        right = QWidget()
        main = QVBoxLayout(right)
        main.setContentsMargins(0, 0, 0, 0)
        main.addLayout(tools)
        main.addWidget(self.stack, stretch=1)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([220, 1200])
        top = QHBoxLayout()
        top.addWidget(QLabel("Day"))
        top.addWidget(self.day, stretch=1)
        top.addWidget(browse)
        top.addWidget(refresh)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(split, stretch=1)

        self.run_filter.textChanged.connect(lambda _: self._remember_timer.start())
        self.link_x.toggled.connect(lambda _: self._remember_timer.start())
        self.restore(self.remembered(), light=False)  # the light look follows the whole UI's (mainwindow) at start

    def refresh(self, chosen_runs: list[str] | None = None) -> None:
        """Re-read the day's runs (keeping the ticks, or ticking `chosen_runs`)."""
        self.paths = DayPaths(Path(self.day.text()))
        chosen = set(self._chosen() if chosen_runs is None else chosen_runs)
        self.runs.blockSignals(True)
        self.runs.clear()
        for run in self.paths.recorded_runs():
            item = QListWidgetItem(analysis.run_label(self.paths, run))
            item.setData(Qt.ItemDataRole.UserRole, run)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if run in chosen else Qt.CheckState.Unchecked)
            self.runs.addItem(item)
        self.runs.blockSignals(False)
        self._filter_runs(self.run_filter.text())
        self._load()

    def _browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Tunnel day folder", self.day.text())
        if folder:
            self.day.setText(folder)
            self.refresh()

    def _chosen(self) -> list[str]:
        return [self.runs.item(k).data(Qt.ItemDataRole.UserRole) for k in range(self.runs.count())
                if self.runs.item(k).checkState() == Qt.CheckState.Checked]

    def _tick_shown(self, on: bool, every_run: bool = False) -> None:
        self.runs.blockSignals(True)
        for k in range(self.runs.count()):
            item = self.runs.item(k)
            excluded = "  ✗ " in item.text()  # the day's Log says leave it out (run_flags.json): tick it by hand
            if every_run or (not item.isHidden() and not (on and excluded)):
                item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
        self.runs.blockSignals(False)
        self._load()

    def _filter_runs(self, text: str) -> None:
        """Show the runs whose ID starts with any of the words (B, D15) or whose status is one (complete)."""
        words = [w for w in text.replace(",", " ").lower().split() if w]
        for k in range(self.runs.count()):
            item = self.runs.item(k)
            run = str(item.data(Qt.ItemDataRole.UserRole)).lower()
            status = item.text().lower().split("(")[-1].split(",")[0].strip(" )")
            match = not words or any(run.startswith(w) or status == w for w in words)
            item.setHidden(not match and item.checkState() != Qt.CheckState.Checked)

    def _load(self) -> None:
        runs = self._chosen()
        source = str(self.source.currentData())
        try:
            self.frame = analysis.load(self.paths, source, runs, self.steady_only.isChecked()) if runs else pl.DataFrame()
        except (OSError, ValueError, pl.exceptions.PolarsError) as error:
            self.frame = pl.DataFrame()
            self.note.setText(f"could not read: {error}")
        else:
            missing = source == "steady" and runs and self.frame.is_empty()
            self.note.setText("no steady table: run python -m src.hw.tunnel.postpro" if missing else
                              f"{self.frame.height:,} rows from {len(runs)} run(s)" if runs else "tick some runs")
        columns = analysis.numeric_columns(self.frame) if self.frame.width else []
        for panel in self.panels:
            panel.set_columns(columns)
        self._draw_all()
        for panel in self.panels:  # new data (runs ticked or unticked, another source): fit it, past any zoom
            panel.plot.enableAutoRange()
        self._remember_timer.start()

    def _theme(self) -> Theme:
        return LIGHT if self.light.isChecked() else DARK

    def _set_theme(self, _: bool) -> None:
        for panel in self.panels:
            panel.theme = self._theme()
        self._draw_all()

    def _export_all(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Export every plot into", str(self.paths.root))
        if not folder:
            return
        for k, panel in enumerate(self.panels, start=1):
            for kind in ("png", "pdf", "svg"):
                panel.export(kind, Path(folder) / f"plot_{k}.{kind}")
        self.note.setText(f"{len(self.panels)} plot(s) saved to {folder}")

    def _add_panel(self, kind: str, x: str, ys: list[str], state: PanelState | None = None) -> None:
        panel = PlotPanel(kind, x, ys) if state is None else PlotPanel.from_state(state)
        panel.theme = self._theme()
        panel.changed.connect(lambda: self._draw(panel))
        panel.removed.connect(self._remove_panel)
        self.panels.append(panel)
        self.stack.addWidget(panel)
        panel.set_columns(analysis.numeric_columns(self.frame) if self.frame.width else [])
        self._draw(panel)

    def _remove_panel(self, panel: PlotPanel) -> None:
        self.panels.remove(panel)
        panel.setParent(None)
        panel.deleteLater()
        self._link()
        self._remember_timer.start()

    def _draw(self, panel: PlotPanel) -> None:
        panel.draw(self.frame)
        self._link()
        self._remember_timer.start()

    def _draw_all(self) -> None:
        for panel in self.panels:
            panel.draw(self.frame)
        self._link()

    def _link(self) -> None:
        """Tie each line plot's x to the first line plot with the same x column (if Link x is on)."""
        first: dict[str, pg.PlotItem] = {}
        for panel in self.panels:
            if panel.kind != "lines":
                panel.plot.setXLink(None)
                continue
            lead = first.setdefault(panel.x.currentText(), panel.plot)
            panel.plot.setXLink(lead if self.link_x.isChecked() and lead is not panel.plot else None)

    # ---- remembering and saving the view ---------------------------------------------------------------------------

    def state(self) -> ViewState:
        return ViewState(day=self.day.text(), source=str(self.source.currentData()),
                         steady_only=self.steady_only.isChecked(), run_filter=self.run_filter.text(),
                         runs=self._chosen(), link_x=self.link_x.isChecked(), light=self.light.isChecked(),
                         panels=[p.state() for p in self.panels], heights=self.stack.sizes())

    def restore(self, state: ViewState, light: bool = True) -> None:
        """Set the tab to a view: its day, source, runs and plots (and its light look, if `light`)."""
        for panel in list(self.panels):
            self.panels.remove(panel)
            panel.setParent(None)
            panel.deleteLater()
        for widget, on in ((self.steady_only, state.steady_only), (self.link_x, state.link_x)):
            widget.blockSignals(True)
            widget.setChecked(on)
            widget.blockSignals(False)
        if state.day:
            self.day.setText(state.day)
        index = self.source.findData(state.source)
        self.source.setCurrentIndex(max(index, 0))
        self.run_filter.blockSignals(True)
        self.run_filter.setText(state.run_filter)
        self.run_filter.blockSignals(False)
        if light:
            self.light.blockSignals(True)
            self.light.setChecked(state.light)
            self.light.blockSignals(False)
        for panel_state in state.panels:
            self._add_panel(panel_state.kind, panel_state.x, panel_state.ys, panel_state)
        self.refresh(state.runs)
        if len(state.heights) == len(self.panels):
            QTimer.singleShot(0, lambda: self.stack.setSizes(state.heights))  # once laid out

    @staticmethod
    def remembered() -> ViewState:
        """The view the tab had when last used (the defaults the first time, or if it cannot be read)."""
        text = QSettings(*SETTINGS).value("view", "")
        try:
            return ViewState.model_validate_json(str(text)) if text else ViewState()
        except ValidationError:
            return ViewState()

    def remember(self) -> None:
        """Keep the view for the next start (it is kept as it changes; the main window also calls this on close)."""
        QSettings(*SETTINGS).setValue("view", self.state().model_dump_json())

    def _views_dir(self) -> Path:
        return self.paths.root / VIEWS_DIR

    def _save_view(self) -> None:
        folder = self._views_dir()
        folder.mkdir(parents=True, exist_ok=True)
        text, _ = QFileDialog.getSaveFileName(self, "Save view", str(folder / "view.json"), "Analysis view (*.json)")
        if text:
            Path(text).write_text(json.dumps(self.state().model_dump(), indent=1))
            self.note.setText(f"view saved: {Path(text).name}")

    def _open_view(self) -> None:
        folder = self._views_dir() if self._views_dir().is_dir() else self.paths.root
        text, _ = QFileDialog.getOpenFileName(self, "Open view", str(folder), "Analysis view (*.json)")
        if not text:
            return
        try:
            state = ViewState.model_validate_json(Path(text).read_text())
        except (OSError, ValidationError) as error:
            self.note.setText(f"could not open {Path(text).name}: {error}")
            return
        self.restore(state)
        self.note.setText(f"view opened: {Path(text).name}")
