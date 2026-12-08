"""The Wind Tunnel tab's live pressures: a contour of each skin on the real planform.

The upper and lower skins seen from above (nose up, right wing on the right), over the wing's outline with its
control surfaces drawn in. Each tap is a dot coloured by its pressure; hover one for its number, where it is read
(board, ADC, channel) and its value, which is also how the tap -> channel table is checked (press a tap, see which
dot moves). A tap whose sensor reads off-scale (broken) is left out of the fill and drawn as a black X; its raw
channel is still recorded. The colour
scale is fixed, +-the range in the box beside Zero (tap_field.COLOUR_RANGE_PA to start): pressures beyond it show at
the end colour.

Display only: the recorder's snapshot gives the numbers, tap_field the geometry and the fill.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from qtpy.QtCore import QRectF, Qt
from qtpy.QtWidgets import QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from src.hw.tunnel import tap_field
from src.hw.tunnel.recorder import Snapshot
from src.hw.tunnel.taps import TAP_COLUMNS, TapMap
from src.ui.plotting import BLANK_WING, PRESSURE_COLORMAP, PRESSURE_LOOKUP

COLORMAP = PRESSURE_COLORMAP
LOOKUP = PRESSURE_LOOKUP
WING = BLANK_WING  # the planform where nothing is filled (fuselage, out of the taps' reach)
OUTLINE = pg.mkPen((200, 200, 200), width=1.5)
SURFACE_OUTLINE = pg.mkPen((150, 150, 150), width=1, style=Qt.PenStyle.DashLine)
NO_DATA = (90, 90, 90)
DOT_SIZE = 10
BROKEN_BRUSH = pg.mkBrush("k")  # a tap whose sensor reads off-scale: a black X edged white, larger than a dot
BROKEN_PEN = pg.mkPen("w", width=1)
BROKEN_SIZE = 16
CP_RANGE = 1.5  # the colour range (+-) when showing Cp: the leading-edge vortex suction reaches about -1.5


def _mask_image(mask: np.ndarray, colour: tuple[int, int, int], rect: QRectF) -> pg.ImageItem:
    """A boolean mask as a flat-coloured image (transparent where False), placed on `rect`."""
    rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
    rgba[mask] = (*colour, 255)
    image = pg.ImageItem()
    image.setImage(rgba, rect=rect)
    return image


class TapView(QWidget):
    def __init__(self, zero_taps: Callable[[], None] | None) -> None:
        """zero_taps: what the Zero taps button does (None: no button, a view of recorded pressures: Run Check, the
        Analysis tab's wing plot)."""
        super().__init__()
        self.field: tap_field.TapField | None = None  # drawn once the day's tap map is set (set_map)
        self.tap_names: dict[int, str] = {}
        self.rect = QRectF()
        self.images: list[pg.ImageItem] = []
        self.dots: list[pg.ScatterPlotItem] = []
        self.bar: pg.ColorBarItem | None = None
        self.marked: list[list[bool] | None] = []  # each skin's working taps as drawn (symbols changed only on change)
        self.unit = "Pa"  # the values shown: pressure [Pa], or Cp (set_cp)

        self.status = QLabel("choose the day folder: its workbook's Tap map says where each tap is")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.RichText)
        self.range_pa = QDoubleSpinBox()
        self.range_pa.setRange(1.0, 10_000.0)
        self.range_pa.setDecimals(0)
        self.range_pa.setSingleStep(10.0)
        self.range_pa.setPrefix("± ")
        self.range_pa.setSuffix(" Pa")
        self.range_pa.setValue(tap_field.COLOUR_RANGE_PA)
        self.range_pa.setToolTip("The colour scale: pressures beyond it show at the end colour")
        self.range_pa.valueChanged.connect(self._set_levels)
        header = QHBoxLayout()
        header.addWidget(self.status, stretch=1)
        header.addWidget(self.range_pa, alignment=Qt.AlignmentFlag.AlignTop)
        if zero_taps is not None:
            zero = QPushButton("Zero taps (wind off)")
            zero.setToolTip("Average every channel for 2 s with the tunnel OFF and use it as the zero from now on "
                            "(saved with the day)")
            zero.clicked.connect(zero_taps)
            header.addWidget(zero, alignment=Qt.AlignmentFlag.AlignTop)

        self.graphics = pg.GraphicsLayoutWidget()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(header)
        layout.addWidget(self.graphics, stretch=1)

    def set_map(self, tap_map: TapMap | None, problem: str = "") -> None:
        """Draw the skins with the taps where `tap_map` (the day's) puts them; None: nothing, `problem` says why."""
        self.graphics.clear()
        self.images, self.dots, self.bar, self.field, self.marked = [], [], None, None, []
        if tap_map is None:
            self.status.setText(f"<b style='color:#e57373'>no tap map</b>: {problem}")
            return
        self.field = tap_field.build(tap_map)
        self.tap_names = {i: f"{TAP_COLUMNS[i]}  {'right' if y > 0 else 'left'}  {tap_map.channels[i]}"
                          for skin in self.field.skins for i, y in zip(skin.taps.tolist(), skin.y.tolist(), strict=True)}
        # the planform in metres, y across and x aft. Given with every setImage: a rect set before the first image
        # has nothing to scale and leaves the item's transform broken
        self.rect = QRectF(self.field.y0, self.field.x0, self.field.width, self.field.height)
        self.status.setText(f"taps from {Path(tap_map.source).name}, tab Tap map")
        for row, skin in enumerate(self.field.skins):
            plot = self.graphics.addPlot(row=row, col=0, title=f"{skin.name} skin" +
                                         (", seen from above" if skin.name == "lower" else ""))
            plot.setAspectLocked(True)
            plot.invertY(True)  # nose up: x runs aft, down the screen
            plot.hideAxis("left")
            plot.hideAxis("bottom")
            plot.setMouseEnabled(False, False)
            plot.hideButtons()
            plot.addItem(_mask_image(self.field.planform, WING, self.rect))
            image = pg.ImageItem()
            image.setColorMap(COLORMAP)
            plot.addItem(image)
            for mask, pen in ((self.field.surfaces, SURFACE_OUTLINE), (self.field.planform, OUTLINE)):
                holder = _mask_image(mask, (0, 0, 0), self.rect)  # gives the outline the image's transform
                holder.setOpacity(0.0)
                plot.addItem(holder)
                outline = pg.IsocurveItem(data=mask.astype(np.float64), level=0.5, pen=pen)
                outline.setParentItem(holder)
                outline.setOpacity(1.0)
                outline.setFlag(outline.GraphicsItemFlag.ItemIgnoresParentOpacity, True)
            dots = pg.ScatterPlotItem(x=skin.y, y=skin.x, size=DOT_SIZE, pen=pg.mkPen("k"), hoverable=True,
                                      hoverPen=pg.mkPen("w", width=2), data=self._labels(skin.taps, None, None),
                                      tip=lambda x, y, data: str(data))
            dots.setZValue(10)
            plot.addItem(dots)
            plot.setRange(xRange=(self.field.y0, self.field.y0 + self.field.width),
                          yRange=(self.field.x0, self.field.x0 + self.field.height), padding=0.01)
            self.images.append(image)
            self.dots.append(dots)
            self.marked.append(None)
        self.bar = pg.ColorBarItem(values=self._levels(), colorMap=COLORMAP, interactive=False, label=self._bar_label())
        self.bar.setImageItem(self.images)
        self.graphics.addItem(self.bar, row=0, col=1, rowspan=2)

    def set_cp(self, cp: bool) -> None:
        """Show pressure coefficients (p / q) instead of pressures: the colour range box and bar follow."""
        if cp == (self.unit == "Cp"):
            return
        self.unit = "Cp" if cp else "Pa"
        self.range_pa.blockSignals(True)
        if cp:
            self.range_pa.setRange(0.05, 20.0)
            self.range_pa.setDecimals(2)
            self.range_pa.setSingleStep(0.1)
            self.range_pa.setSuffix("")
            self.range_pa.setValue(CP_RANGE)
        else:
            self.range_pa.setRange(1.0, 10_000.0)
            self.range_pa.setDecimals(0)
            self.range_pa.setSingleStep(10.0)
            self.range_pa.setSuffix(" Pa")
            self.range_pa.setValue(tap_field.COLOUR_RANGE_PA)
        self.range_pa.blockSignals(False)
        if self.bar is not None:
            self.bar.getAxis("left").setLabel(self._bar_label())  # where ColorBarItem puts a vertical bar's label
        self._set_levels()

    def _bar_label(self) -> str:
        return "<i>C</i><sub>p</sub>" if self.unit == "Cp" else "pressure [Pa]"

    def _levels(self) -> tuple[float, float]:
        return -self.range_pa.value(), self.range_pa.value()

    def _set_levels(self) -> None:
        """A new range: the bar now, the contour and dots from the next frame."""
        if self.bar is not None:
            self.bar.setLevels(self._levels())

    def _labels(self, taps: np.ndarray, pa: np.ndarray | None, working: np.ndarray | None) -> list[str]:
        """Each tap's hover text: which tap, where it is read, which side, its value now."""
        out = []
        for i in taps.tolist():
            shown = f"{pa[i]:+.3f}" if self.unit == "Cp" and pa is not None else                 f"{pa[i]:+.1f} Pa" if pa is not None else ""
            value = ("no data" if pa is None or working is None else shown if working[i]
                     else "BROKEN: off-scale (unplugged), or marked broken in the Tap map")
            out.append(f"{self.tap_names[i]}\n{value}")
        return out

    def show_snapshot(self, snap: Snapshot) -> None:
        zero = f"zeroed {snap.tap_zero.replace('T', ' ')}" if snap.tap_zero else \
            "<b style='color:#e57373'>NOT ZEROED</b>: the sensor offsets (kPa) swamp the reading"
        if snap.tap_zeroing:
            zero = "<b>zeroing ... (wind must be off)</b>"
        pressed = f"<br><b style='color:#ffb74d'>{snap.tap_pressed}</b>" if snap.tap_pressed else ""
        self.status.setText(f"{zero}<br>{snap.tap_status}{pressed}")
        self.show_pressures(snap.taps_pa, snap.taps_working)

    def show_note(self, text: str) -> None:
        self.status.setText(text)

    def show_pressures(self, pa: np.ndarray | None, working: np.ndarray | None) -> None:
        """The contour and dots of these pressures (n_taps, Pa) and which taps work; None: the bare wing."""
        if self.field is None:
            return
        if pa is None or working is None:  # no frames lately: show the bare wing, not an old frame
            for image, dots, skin in zip(self.images, self.dots, self.field.skins, strict=True):
                image.clear()
                dots.setBrush(pg.mkBrush(NO_DATA))
                dots.data["data"] = self._labels(skin.taps, None, None)
            return
        levels = self._levels()
        for k, (image, dots, skin, values) in enumerate(zip(self.images, self.dots, self.field.skins,
                                                            self.field.images(pa, working), strict=True)):
            image.setImage(values, levels=levels, autoLevels=False, rect=self.rect)
            shade = np.clip((pa[skin.taps] - levels[0]) / (levels[1] - levels[0]) * 255, 0, 255).astype(int)
            ok = working[skin.taps]
            dots.setBrush([pg.mkBrush(*LOOKUP[s]) if w else BROKEN_BRUSH for s, w in zip(shade, ok, strict=True)])
            if self.marked[k] != ok.tolist():  # a tap broke or came back: circle <-> X
                self.marked[k] = ok.tolist()
                dots.setSymbol(["o" if w else "x" for w in ok])
                dots.setPen([pg.mkPen("k") if w else BROKEN_PEN for w in ok])
                dots.setSize([DOT_SIZE if w else BROKEN_SIZE for w in ok])
            dots.data["data"] = self._labels(skin.taps, pa, working)
