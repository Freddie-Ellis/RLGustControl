"""The Data tab: any parquet dataset under runs/ as a table: a file, or a recording (one device's stream for one
session, saved in chunks a few seconds long and read as one table).

Pick a dataset; tick the columns to load (search to find them); pick the rows: a run, a phase, steady holds only, and
a condition (column, comparison, value), with an SQL condition for anything else; click a header to sort. Highlight
rows by a second condition, colour numeric cells by value (heat map; empty cells grey), select cells in some columns
and plot them against X (the plot follows every Apply), see each column's statistics, copy cells (Ctrl+C:
tab-separated, pastes into Excel) or save the rows shown as CSV.

Display only: src/data/table_browser.py reads, filters, sorts and summarises.
"""

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyqtgraph as pg
from qtpy.QtCore import QAbstractTableModel, QModelIndex, QPersistentModelIndex, Qt
from qtpy.QtGui import QColor, QKeySequence, QShortcut
from qtpy.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from src.data import table_browser
from src.ui.plotting import series_pen

HEAT = pg.colormap.get("CET-L17")  # light to dark, numeric cells by value
HEAT_LOOKUP = HEAT.getLookupTable(nPts=256)
HIGHLIGHT = QColor(255, 183, 77, 110)
NULL_CELL = QColor(90, 90, 90, 90)
HEAT_ALPHA = 120
DEFAULT_COLUMNS = 40  # a dataset with more columns opens with only these ticked (tick more to load them)
MAX_PLOT_SERIES = 12
CellIndex = QModelIndex | QPersistentModelIndex


def _text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return "nan" if value != value else f"{value:.6g}"
    return str(value)


class FrameModel(QAbstractTableModel):
    """A polars DataFrame as a table: each column turned into Python values only when first drawn."""

    def __init__(self) -> None:
        super().__init__()
        self.frame = pl.DataFrame()
        self.cache: dict[int, list[Any]] = {}
        self.highlight = np.zeros(0, dtype=bool)
        self.ranges: dict[str, tuple[float, float]] = {}
        self.heat = False
        self.sort_by: tuple[str, bool] | None = None
        self.on_sort = lambda: None  # the tab reloads with the new sort

    def set_frame(self, frame: pl.DataFrame, highlight: np.ndarray, ranges: dict[str, tuple[float, float]]) -> None:
        self.beginResetModel()
        self.frame, self.cache, self.highlight, self.ranges = frame, {}, highlight, ranges
        self.endResetModel()

    def set_colours(self, highlight: np.ndarray, heat: bool) -> None:
        self.highlight, self.heat = highlight, heat
        if self.frame.height:
            self.dataChanged.emit(self.index(0, 0), self.index(self.frame.height - 1, self.frame.width - 1))

    def _column(self, c: int) -> list[Any]:
        if c not in self.cache:
            self.cache[c] = self.frame.to_series(c).to_list()
        return self.cache[c]

    def rowCount(self, parent: CellIndex = QModelIndex()) -> int:  # noqa: B008, N802
        return self.frame.height

    def columnCount(self, parent: CellIndex = QModelIndex()) -> int:  # noqa: B008, N802
        return self.frame.width

    def data(self, index: CellIndex, role: int = Qt.ItemDataRole.DisplayRole) -> object:
        if not index.isValid():
            return None
        value = self._column(index.column())[index.row()]
        if role == Qt.ItemDataRole.DisplayRole:
            return _text(value)
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return Qt.AlignmentFlag.AlignRight if isinstance(value, int | float) else Qt.AlignmentFlag.AlignLeft
        if role == Qt.ItemDataRole.BackgroundRole:
            if self.highlight.size and self.highlight[index.row()]:
                return HIGHLIGHT
            if value is None:
                return NULL_CELL
            span = self.ranges.get(self.frame.columns[index.column()])
            if self.heat and span is not None and isinstance(value, int | float):
                shade = int(np.clip((value - span[0]) / (span[1] - span[0]) * 255, 0, 255))
                r, g, b = HEAT_LOOKUP[shade][:3]
                return QColor(int(r), int(g), int(b), HEAT_ALPHA)
        return None

    def headerData(self, section: int, orientation: Qt.Orientation,  # noqa: N802
                   role: int = Qt.ItemDataRole.DisplayRole) -> object:
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Vertical:
            return str(section)
        name = self.frame.columns[section]
        arrow = "" if self.sort_by is None or self.sort_by[0] != name else (" ▼" if self.sort_by[1] else " ▲")
        return name + arrow

    def sort(self, column: int, order: Qt.SortOrder = Qt.SortOrder.AscendingOrder) -> None:
        if 0 <= column < self.frame.width:
            self.sort_by = (self.frame.columns[column], order == Qt.SortOrder.DescendingOrder)
            self.on_sort()


class ConditionRow(QWidget):
    """A condition picked, not typed: column, comparison, value."""

    def __init__(self, on_enter: Any) -> None:
        super().__init__()
        self.column = QComboBox()
        self.column.setMinimumContentsLength(10)
        self.operator = QComboBox()
        self.operator.addItems(table_browser.OPERATORS)
        self.value = QLineEdit()
        self.value.setPlaceholderText("value")
        self.value.setMaximumWidth(110)
        self.value.returnPressed.connect(on_enter)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        for widget in (self.column, self.operator, self.value):
            layout.addWidget(widget)

    def set_columns(self, columns: list[str]) -> None:
        self.column.clear()
        self.column.addItems(["", *columns])

    def condition(self) -> table_browser.Condition:
        return table_browser.Condition(self.column.currentText(), self.operator.currentText(), self.value.text())


class DataTab(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.path: Path | None = None
        self.view: table_browser.TableView | None = None

        self.plotted: list[str] = []  # the columns on the plot: drawn again after every Apply
        self.dataset = QComboBox()
        self.dataset.setMinimumContentsLength(60)
        self.dataset.setToolTip("Every dataset under runs/: files, and recordings (one device's stream for one "
                                "session, read as one table)")
        self.dataset.activated.connect(lambda _: self._open(Path(self.dataset.currentData())))
        rescan = QPushButton("Rescan")
        rescan.setToolTip(f"List every dataset under {table_browser.DATA_ROOT} again")
        rescan.clicked.connect(self._list_datasets)
        browse = QPushButton("File...")
        browse.clicked.connect(self._browse_file)
        folder = QPushButton("Recording folder...")
        folder.setToolTip("One device's recording for one session (data/continuous/<session>/daq, tick, ...): its "
                          "chunk files part-00000.parquet, part-00001 ... read as one table")
        folder.clicked.connect(self._browse_folder)
        top = QHBoxLayout()
        top.addWidget(QLabel("Dataset"))
        top.addWidget(self.dataset, stretch=1)
        for button in (rescan, browse, folder):
            top.addWidget(button)

        self.run = QComboBox()
        self.run.setMinimumContentsLength(8)
        self.phase = QComboBox()
        self.steady = QCheckBox("Steady holds only")
        self.condition = ConditionRow(self._load)
        self.where = QLineEdit()
        self.where.setPlaceholderText("more, in SQL (optional): abs(fz) > 20 OR q < 50")
        self.where.returnPressed.connect(self._load)
        self.mark = ConditionRow(self._load)
        self.heat = QCheckBox("Heat map")
        self.heat.setToolTip("Colour each numeric cell by its value within its column (light low, dark high)")
        self.heat.toggled.connect(lambda on: self.model.set_colours(self.model.highlight, on))
        self.max_rows = QSpinBox()
        self.max_rows.setRange(1_000, 5_000_000)
        self.max_rows.setSingleStep(50_000)
        self.max_rows.setValue(table_browser.MAX_ROWS)
        self.max_rows.setPrefix("max rows ")
        apply = QPushButton("Apply")
        apply.clicked.connect(self._load)
        filters = QHBoxLayout()
        for text, widget in (("Run", self.run), ("Phase", self.phase)):
            filters.addWidget(QLabel(text))
            filters.addWidget(widget)
        filters.addWidget(self.steady)
        filters.addWidget(QLabel("  where"))
        filters.addWidget(self.condition)
        filters.addWidget(self.where, stretch=1)
        filters.addWidget(apply)
        looks = QHBoxLayout()
        looks.addWidget(QLabel("Highlight rows where"))
        looks.addWidget(self.mark)
        looks.addWidget(self.heat)
        looks.addStretch(1)
        looks.addWidget(self.max_rows)

        self.search = QLineEdit()
        self.search.setPlaceholderText("find columns")
        self.search.textChanged.connect(self._filter_columns)
        self.column_list = QListWidget()
        every = QPushButton("All")
        every.clicked.connect(lambda: self._tick_all(True))
        none = QPushButton("None")
        none.clicked.connect(lambda: self._tick_all(False))
        load_columns = QPushButton("Load ticked columns")
        load_columns.clicked.connect(self._load)
        picks = QHBoxLayout()
        picks.addWidget(every)
        picks.addWidget(none)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(self.search)
        left_layout.addWidget(self.column_list, stretch=1)
        left_layout.addLayout(picks)
        left_layout.addWidget(load_columns)

        self.model = FrameModel()
        self.model.on_sort = self._load
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QTableView.SelectionBehavior.SelectItems)
        self.table.horizontalHeader().setSortIndicatorShown(False)
        self.table.verticalHeader().setDefaultSectionSize(20)
        QShortcut(QKeySequence.StandardKey.Copy, self.table, activated=self._copy)

        self.x_column = QComboBox()
        self.x_column.activated.connect(lambda _: self._draw_plot())
        plot = QPushButton("Plot selected columns")
        plot.setToolTip("Select cells in the columns to plot (Ctrl+click headers for several), then plot them "
                        "against X")
        plot.clicked.connect(self._plot)
        stats = QPushButton("Column stats")
        stats.clicked.connect(self._stats)
        save = QPushButton("Save CSV...")
        save.clicked.connect(self._save)
        self.status = QLabel("pick a dataset")
        actions = QHBoxLayout()
        actions.addWidget(self.status, stretch=1)
        actions.addWidget(QLabel("X"))
        actions.addWidget(self.x_column)
        for button in (plot, stats, save):
            actions.addWidget(button)
        self.plot = pg.PlotWidget()
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.plot.addLegend(offset=(5, 2), labelTextSize="8pt")
        self.plot.getPlotItem().setDownsampling(auto=True, mode="peak")
        self.plot.getPlotItem().setClipToView(True)

        centre = QSplitter(Qt.Orientation.Vertical)
        centre.addWidget(self.table)
        centre.addWidget(self.plot)
        centre.setSizes([600, 250])
        body = QSplitter(Qt.Orientation.Horizontal)
        body.addWidget(left)
        body.addWidget(centre)
        body.setSizes([230, 1200])
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addLayout(filters)
        layout.addLayout(looks)
        layout.addLayout(actions)
        layout.addWidget(body, stretch=1)
        self._list_datasets()

    # ---- choosing what to load --------------------------------------------------------------------------------------

    def _list_datasets(self) -> None:
        current = self.dataset.currentData()
        self.dataset.blockSignals(True)
        self.dataset.clear()
        for path in table_browser.datasets():
            self.dataset.addItem(table_browser.label(path), str(path))
        self.dataset.setCurrentIndex(max(self.dataset.findData(current), 0) if current else -1)
        self.dataset.blockSignals(False)

    def _pick(self, path: Path) -> None:
        """A browsed dataset: shown in the list (added if new), then opened."""
        index = self.dataset.findData(str(path))
        if index < 0:
            self.dataset.addItem(table_browser.label(path), str(path))
            index = self.dataset.count() - 1
        self.dataset.setCurrentIndex(index)
        self._open(path)

    def _browse_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open a parquet file", str(table_browser.DATA_ROOT),
                                              "Parquet (*.parquet)")
        if path:
            self._pick(Path(path))

    def _browse_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Open a recording folder (its chunk files as one table)",
                                                str(table_browser.DATA_ROOT))
        if path:
            self._pick(Path(path))

    def _open(self, path: Path) -> None:
        """A new dataset: list its columns (the first DEFAULT_COLUMNS ticked), clear the sort, load."""
        if not path.exists():
            self.status.setText(f"<span style='color:#e57373'>no such dataset: {path}</span>")
            return
        self.path = path
        self.model.sort_by = None
        try:
            schema = table_browser.scan(path).collect_schema()
        except Exception as error:  # an unreadable file: say so, keep the tab working
            self.status.setText(f"<span style='color:#e57373'>cannot read {path.name}: {error}</span>")
            return
        self.column_list.clear()
        for k, (name, dtype) in enumerate(schema.items()):
            item = QListWidgetItem(name)
            item.setToolTip(str(dtype))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if k < DEFAULT_COLUMNS else Qt.CheckState.Unchecked)
            self.column_list.addItem(item)
        self.x_column.clear()
        self.x_column.addItems(["(row)", *schema.keys()])
        if "t" in schema:
            self.x_column.setCurrentText("t")
        for box, column in ((self.run, "run"), (self.phase, "phase")):
            box.clear()
            box.addItems([table_browser.ANY, *table_browser.values(path, column)])
            box.setEnabled(column in schema)
        self.steady.setEnabled("steady" in schema)
        self.condition.set_columns(list(schema))
        self.mark.set_columns(list(schema))
        self.plotted = [c for c in self.plotted if c in schema]
        self._load()

    def _ticked(self) -> list[str]:
        items = (self.column_list.item(i) for i in range(self.column_list.count()))
        return [item.text() for item in items if item is not None and item.checkState() == Qt.CheckState.Checked]

    def _tick_all(self, on: bool) -> None:
        for i in range(self.column_list.count()):
            item = self.column_list.item(i)
            if item is not None and not item.isHidden():
                item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)

    def _filter_columns(self, text: str) -> None:
        for i in range(self.column_list.count()):
            item = self.column_list.item(i)
            if item is not None:
                item.setHidden(text.lower() not in item.text().lower())

    # ---- loading and colouring --------------------------------------------------------------------------------------

    def _load(self) -> None:
        if self.path is None:
            return
        try:
            filters = table_browser.Filters(run=self.run.currentText() or table_browser.ANY,
                                            phase=self.phase.currentText() or table_browser.ANY,
                                            steady_only=self.steady.isChecked(),
                                            conditions=(self.condition.condition(),), sql=self.where.text())
            highlight = table_browser.where(self.path, table_browser.Filters(conditions=(self.mark.condition(),)))
            view = table_browser.query(self.path, table_browser.where(self.path, filters), self._ticked(),
                                       self.model.sort_by, self.max_rows.value(), highlight)
        except ValueError as error:
            self.status.setText(f"<span style='color:#e57373'>{error}</span>")
            return
        self.view = view
        self.model.heat = self.heat.isChecked()
        highlight = view.highlight
        self.model.set_frame(view.frame, highlight, table_browser.numeric_ranges(view.frame))
        shown = f"{view.frame.height:,} rows shown" + (f" (the first {view.frame.height:,})" if view.truncated else "")
        self.status.setText(f"<b>{self.path.name}</b>: {view.matched:,} of {view.total:,} rows match; {shown}; "
                            f"{view.frame.width} of {len(view.columns)} columns; {int(highlight.sum()):,} highlighted")
        self._draw_plot()

    # ---- actions ----------------------------------------------------------------------------------------------------

    def _selected_columns(self) -> list[int]:
        return sorted({index.column() for index in self.table.selectionModel().selectedIndexes()})

    def _plot(self) -> None:
        """Plot the columns with selected cells (they stay on the plot through every Apply)."""
        if self.view is not None:
            self.plotted = [self.view.frame.columns[c] for c in self._selected_columns()[:MAX_PLOT_SERIES]]
        self._draw_plot()

    def _draw_plot(self) -> None:
        self.plot.clear()
        if self.view is None:
            return
        frame = self.view.frame
        x_name = self.x_column.currentText()
        names = [c for c in self.plotted if c in frame.columns]
        x, ys = table_browser.plot_series(frame, x_name if x_name in frame.columns else None, names)
        for k, (name, y) in enumerate(ys.items()):
            self.plot.plot(x, y, pen=series_pen(k), name=name, connect="finite")
        self.plot.setLabel("bottom", x_name if x_name in frame.columns else "row")

    def _stats(self) -> None:
        if self.view is None:
            return
        stats = FrameModel()
        stats.set_frame(table_browser.column_stats(self.view.frame), np.zeros(0, dtype=bool), {})
        dialog = QDialog(self)
        dialog.setWindowTitle(f"{self.path.name if self.path else ''}: the rows shown, column by column")
        table = QTableView()
        table.setModel(stats)
        layout = QVBoxLayout(dialog)
        layout.addWidget(table)
        dialog.resize(900, 600)
        dialog.exec()

    def _copy(self) -> None:
        """The selected cells as tab-separated text (pastes into Excel), with the column names."""
        indexes = self.table.selectionModel().selectedIndexes()
        if not indexes:
            return
        rows = sorted({i.row() for i in indexes})
        columns = sorted({i.column() for i in indexes})
        picked = {(i.row(), i.column()) for i in indexes}
        lines = ["\t".join(self.model.frame.columns[c] for c in columns)]
        lines += ["\t".join(_text(self.model._column(c)[r]) if (r, c) in picked else "" for c in columns)
                  for r in rows]
        QApplication.clipboard().setText("\n".join(lines))

    def _save(self) -> None:
        if self.view is None or self.path is None:
            return
        name = (self.path.stem if self.path.is_file() else self.path.name) + ".csv"
        path, _ = QFileDialog.getSaveFileName(self, "Save the rows shown as CSV", str(Path.home() / name),
                                              "CSV (*.csv)")
        if path:
            table_browser.save_csv(self.view.frame, Path(path))
            self.status.setText(f"saved {self.view.frame.height:,} rows to {path}")
