"""Small pyqtgraph helpers shared by the tabs."""

from typing import Any

import numpy as np
import pyqtgraph as pg
from qtpy.QtCore import Qt
from qtpy.QtGui import QMouseEvent, QPen, QWheelEvent
from torch import Tensor

pg.setConfigOptions(antialias=True)

_view_click = pg.ViewBox.mouseClickEvent


def _double_click_fits(view: pg.ViewBox, ev: Any) -> None:
    """Every plot in the UI: a left double-click fits it to its data again (auto-range on, past any zoom or pan)."""
    if ev.double() and ev.button() == Qt.MouseButton.LeftButton:
        ev.accept()
        view.enableAutoRange()
        return
    _view_click(view, ev)


pg.ViewBox.mouseClickEvent = _double_click_fits  # every tab imports this module: one place for the whole UI


class ScrollingPlots(pg.GraphicsLayoutWidget):
    """Plots on a page that scrolls (in a QScrollArea): the mouse wheel scrolls the page; Ctrl + wheel zooms the plot
    under the cursor (if its mouse is enabled), drag pans it, double-click fits it again.
    With `middle_pan`, a middle-button drag across a plot pans the time (x) axis: plots x-linked to it follow, and so
    does anything listening to its range (Run Check's band)."""

    def __init__(self, middle_pan: bool = False) -> None:
        super().__init__()
        self.middle_pan = middle_pan
        self._pan: tuple[pg.ViewBox, float] | None = None  # the plot being dragged, the cursor's last x in its data

    def wheelEvent(self, ev: QWheelEvent | None) -> None:
        if ev is None:
            return
        if ev.modifiers() & Qt.KeyboardModifier.ControlModifier:
            super().wheelEvent(ev)  # zoom the plot under the cursor
        else:
            ev.ignore()  # passed up to the scroll area

    def _view_x(self, ev: QMouseEvent) -> tuple[pg.ViewBox, float] | None:
        """The plot under the cursor and the cursor's x in its data, if over one."""
        scene_pos = self.mapToScene(ev.position().toPoint())
        for item in self.scene().items(scene_pos):
            if isinstance(item, pg.ViewBox):
                return item, item.mapSceneToView(scene_pos).x()
        return None

    def mousePressEvent(self, ev: QMouseEvent | None) -> None:
        if ev is not None and self.middle_pan and ev.button() == Qt.MouseButton.MiddleButton:
            self._pan = self._view_x(ev)
            if self._pan is not None:
                ev.accept()
                return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev: QMouseEvent | None) -> None:
        if ev is not None and self._pan is not None:
            view, last_x = self._pan
            x = view.mapSceneToView(self.mapToScene(ev.position().toPoint())).x()
            (x0, x1), shift = view.viewRange()[0], last_x - x  # drag right: earlier times come into view
            view.setXRange(x0 + shift, x1 + shift, padding=0)
            # the range moved under the cursor: its x in the data is now last_x again
            ev.accept()
            return
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev: QMouseEvent | None) -> None:
        if ev is not None and self._pan is not None and ev.button() == Qt.MouseButton.MiddleButton:
            self._pan = None
            ev.accept()
            return
        super().mouseReleaseEvent(ev)


PRESSURE_COLORMAP = pg.colormap.get("CET-D1")  # diverging, for tap pressures: suction blue, pressure red
PRESSURE_LOOKUP = PRESSURE_COLORMAP.getLookupTable(nPts=256)
BLANK_WING = (55, 55, 60)  # the wing where no pressure is drawn (the fuselage, out of the taps' reach)


def series_pen(i: int, width: float = 1.5, dashed: bool = False) -> QPen:
    """A distinct colour for the i-th series (e.g. the i-th run on an overlay plot)."""
    style = Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine
    return pg.mkPen(pg.intColor(i, hues=9), width=width, style=style)


def corner_legend(plot: pg.PlotItem) -> pg.LegendItem:
    """A compact legend in the plot's top left corner, on a see-through dark backing so it reads over traces."""
    from src.ui import theme  # here: theme imports this module's neighbours, not the other way round at load

    light = theme.is_light()
    return plot.addLegend(offset=(5, 2), labelTextSize="7pt", verSpacing=-5, horSpacing=6,
                          brush=theme.legend_brush(light), labelTextColor=theme.LEGEND_TEXT[light])


def plot_batch(plot: pg.PlotItem, t: Tensor, y: Tensor, pen: QPen, name: str | None = None) -> None:
    """Plot every column of y [T, N] against t [T] as ONE curve item (NaN-separated), which stays fast for many envs."""
    y_np = y.detach().cpu().numpy()
    if y_np.ndim == 1:
        y_np = y_np[:, None]
    t_np = np.append(t.detach().cpu().numpy(), np.nan)
    xs = np.tile(t_np, y_np.shape[1])
    ys = np.vstack([y_np, np.full((1, y_np.shape[1]), np.nan)]).T.ravel()
    plot.plot(xs, ys, pen=pen, name=name, connect="finite")
