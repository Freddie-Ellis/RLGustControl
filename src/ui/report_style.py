"""Plot looks for reading on screen (dark) and for reports (light), axis labels as symbols with units, and exporting.

The light look is for figures in a report: white, black serif text, thin black axes, a faint grid, and the Okabe-Ito
colours (told apart with colour blindness, and in greyscale once the dashes start: after the colours run out, the
series repeat them dashed). `label` turns a column name into its symbol and unit (alpha_model -> α [°], C_L -> C_L
with a subscript), for the axes and the legend.

Export: PNG at EXPORT_WIDTH_PX wide (the plot's shape kept; about 8 in at 300 dpi), PDF (vector: LaTeX's
includegraphics), SVG (vector: Word, Inkscape), or the clipboard.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import pyqtgraph as pg
from qtpy.QtCore import QBuffer, QIODevice, QMarginsF, QRectF, QSize, QSizeF, Qt
from qtpy.QtGui import (
    QColor,
    QFont,
    QGuiApplication,
    QImage,
    QPageSize,
    QPaintDevice,
    QPainter,
    QPdfWriter,
    QPen,
)
from qtpy.QtPdf import QPdfDocument
from qtpy.QtSvg import QSvgGenerator

from src.config import CONFIG
from src.ui.plotting import series_pen

EXPORT_WIDTH_PX = 2400
PNG_DPI = 300  # written into the PNG: EXPORT_WIDTH_PX is then 8 in wide
SCREEN_DPI = 96  # the vector files are painted at 1:1 in screen pixels at this resolution


@dataclass(frozen=True)
class Theme:
    light: bool
    background: str
    foreground: str
    grid_alpha: float
    font_family: str
    font_pt: int
    line_width: float
    legend_brush: tuple[int, int, int, int]


DARK = Theme(light=False, background="#000000", foreground="#c8c8c8", grid_alpha=0.3, font_family="Segoe UI",
             font_pt=8, line_width=1.5, legend_brush=(0, 0, 0, 140))
LIGHT = Theme(light=True, background="#ffffff", foreground="#000000", grid_alpha=0.15, font_family="Times New Roman",
              font_pt=11, line_width=1.6, legend_brush=(255, 255, 255, 0))  # a report's legend: no box, no fill
# Okabe & Ito (2008): blue, vermillion, bluish green, reddish purple, orange, sky blue, black
OKABE_ITO = [(0, 114, 178), (213, 94, 0), (0, 158, 115), (204, 121, 167), (230, 159, 0), (86, 180, 233), (0, 0, 0)]
DASHES = [Qt.PenStyle.SolidLine, Qt.PenStyle.DashLine, Qt.PenStyle.DotLine, Qt.PenStyle.DashDotLine]


def pen(theme: Theme, k: int) -> QPen:
    """The k-th series' pen: dark, the tabs' usual colours; light, Okabe-Ito, dashed once the colours repeat."""
    if not theme.light:
        return series_pen(k, theme.line_width)
    colour = OKABE_ITO[k % len(OKABE_ITO)]
    return pg.mkPen(colour, width=theme.line_width, style=DASHES[(k // len(OKABE_ITO)) % len(DASHES)])


def colour(theme: Theme, k: int) -> QColor:
    return pen(theme, k).color()


# column -> symbol [unit] (HTML: the axes and legends render it)
_LABELS: dict[str, str] = {
    "t_run": "<i>t</i> [s]", "t": "session time [s]",
    "alpha": "<i>α</i> [°]", "alpha_model": "<i>α</i> [°]", "alpha_target": "<i>α</i> target [°]",
    "alpha_deg": "<i>α</i> set [°]",
    "q": "<i>q</i> [Pa]", "tunnel_q_pa": "<i>q</i> (tunnel) [Pa]", "tunnel_speed_m_s": "<i>U</i><sub>∞</sub> [m/s]",
    "tunnel_temp_c": "<i>T</i> [°C]", "tunnel_p_pa": "<i>p</i> [Pa]", "tunnel_rh_pct": "RH [%]",
    "tunnel_rpm": "fan [rpm]",
    "fx": "<i>F</i><sub>x</sub> [N]", "fy": "<i>F</i><sub>y</sub> [N]", "fz": "<i>F</i><sub>z</sub> [N]",
    "mx": "<i>M</i><sub>x</sub> [N m]", "my": "<i>M</i><sub>y</sub> [N m]", "mz": "<i>M</i><sub>z</sub> [N m]",
    "lift": "<i>L</i> [N]", "drag": "<i>D</i> [N]", "weight_n": "<i>W</i> [N]",
    "fx_tunnel": "<i>F</i><sub>x,tunnel</sub> [N]", "fy_tunnel": "<i>F</i><sub>y,tunnel</sub> [N]",
    "fz_tunnel": "<i>F</i><sub>z,tunnel</sub> [N]",    "C_L": "<i>C</i><sub>L</sub>", "C_D": "<i>C</i><sub>D</sub>", "C_Y": "<i>C</i><sub>Y</sub>",
    "C_l": "<i>C</i><sub>l</sub>", "C_m": "<i>C</i><sub>m</sub>", "C_n": "<i>C</i><sub>n</sub>",
    "late_ms": "tick late [ms]",
    "deg_moved": "<i>δ</i> [°]",
}


SURFACE_NAMES: dict[str, str] = {"wingtip": "wingtip", "le_flap": "LE flap", "obte_flap": "OB TE flap",
                                 "ibte_flap": "IB TE flap", "upr_splitter_flap": "upper splitter",
                                 "lwr_splitter_flap": "lower splitter"}


def surface_name(surface: str) -> str:
    """A surface as a report names it: "obte_flap_l" -> "OB TE flap left"."""
    side = {"_l": " left", "_r": " right"}.get(surface[-2:], "")
    base = surface[:-2] if side else surface
    return SURFACE_NAMES.get(base, base.replace("_", " ")) + side


def label(column: str) -> str:
    """A column as its symbol and unit (as written in a report); the name itself if it has none."""
    if column in _LABELS:
        return _LABELS[column]
    surface = re.fullmatch(r"(cmd|target|deg)_(.+)", column)
    if surface and surface.group(2) in CONFIG.rig.surface_names:
        name = surface.group(2).replace("_flap", "").replace("_", " ")
        kind = {"cmd": "command", "target": "target", "deg": "set"}[surface.group(1)]
        return f"<i>δ</i> {name} {kind} [°]"
    tap = re.fullmatch(r"tap_(\d+)", column)
    if tap:
        return f"<i>p</i><sub>{int(tap.group(1))}</sub> [Pa]"
    gauge = re.fullmatch(r"lc_(\d)", column)
    if gauge:
        return f"gauge {gauge.group(1)} [V]"
    return column


def axis_label(columns: list[str]) -> str:
    """One axis' label for several columns: theirs joined if they share a unit (or few), else none."""
    labels = [label(c) for c in columns]
    units = {re.search(r"\[(.*)\]", text).group(1) if "[" in text else "" for text in labels}  # type: ignore[union-attr]
    if len(labels) == 1:
        return labels[0]
    if len(units) == 1 and units != {""}:
        names = ", ".join(re.sub(r"\s*\[.*\]", "", text) for text in labels)
        return f"{names} [{units.pop()}]" if len(labels) <= 4 else f"[{next(iter(units), '')}]"
    return ", ".join(labels) if len(labels) <= 3 else ""


def label_style(theme: Theme) -> dict[str, str]:
    return {"color": theme.foreground, "font-family": theme.font_family, "font-size": f"{theme.font_pt + 1}pt"}


def style_plot(plot: pg.PlotItem, widget: pg.GraphicsView, legend: pg.LegendItem, theme: Theme) -> None:
    """Background, axes, grid, fonts and legend in the theme (before drawing: the legend takes its colours as
    entries are added)."""
    widget.setBackground(theme.background)
    font = QFont(theme.font_family, theme.font_pt)
    for side in ("left", "bottom"):
        axis = plot.getAxis(side)
        axis.setPen(pg.mkPen(theme.foreground, width=1))
        axis.setTextPen(pg.mkPen(theme.foreground))
        axis.setTickFont(font)
        axis.setStyle(tickLength=-6 if theme.light else -5)  # ticks inward, as journals draw them
    plot.showGrid(x=True, y=True, alpha=theme.grid_alpha)
    plot.showAxis("top", theme.light)  # a box round the plot in a report
    plot.showAxis("right", theme.light)
    for side in ("top", "right"):
        axis = plot.getAxis(side)
        axis.setStyle(showValues=False, tickLength=-6)
        axis.setPen(pg.mkPen(theme.foreground, width=1))
    legend.setBrush(pg.mkBrush(*theme.legend_brush))
    legend.setPen(None)  # no border: just the entries
    legend.setLabelTextColor(theme.foreground)
    legend.setLabelTextSize(f"{theme.font_pt}pt")


def style_colour_bar(bar: pg.ColorBarItem, theme: Theme) -> None:
    axis = bar.axis
    axis.enableAutoSIPrefix(False)  # the values as they are, no "(x0.001)"
    axis.setPen(pg.mkPen(theme.foreground))
    axis.setTextPen(pg.mkPen(theme.foreground))
    axis.setTickFont(QFont(theme.font_family, theme.font_pt))


def _render(widget: pg.GraphicsView, device: QPaintDevice, theme: Theme) -> None:
    """Draw the plot widget onto `device` at 1:1 in its own pixels (axes, labels, legend, colour bar). Never through a
    scaled painter: pyqtgraph's axes undo the painter's scale for their text, so a scaled render misplaces it. In
    pyqtgraph's export mode, so the point markers are drawn as shapes (vector), not its cached bitmaps."""
    items = [item for item in widget.scene().items() if hasattr(item, "setExportMode")]
    options = {"antialias": True, "background": QColor(theme.background), "painter": None, "resolutionScale": 1.0}
    for item in items:
        item.setExportMode(True, options)
    try:
        painter = QPainter(device)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        painter.fillRect(QRectF(0, 0, widget.width(), widget.height()), QColor(theme.background))
        widget.render(painter)
        painter.end()
    finally:
        for item in items:
            item.setExportMode(False)


def _image(widget: pg.GraphicsView, theme: Theme, width: int) -> QImage:
    """The plot `width` px wide, its shape kept: the vector PDF (export_pdf, in memory) rasterised, so the text, lines
    and markers all scale alike (a scaled render, or a recording played back scaled, misplaces pyqtgraph's axes)."""
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    _write_pdf(widget, buffer, theme, "")
    buffer.close()
    buffer.open(QIODevice.OpenModeFlag.ReadOnly)
    document = QPdfDocument()
    document.load(buffer)
    height = round(width * widget.height() / widget.width())
    image = document.render(0, QSize(width, height)).convertToFormat(QImage.Format.Format_ARGB32)
    document.close()
    image.setDotsPerMeterX(round(PNG_DPI / 0.0254))
    image.setDotsPerMeterY(round(PNG_DPI / 0.0254))
    return image


def export_png(widget: pg.GraphicsView, path: Path, theme: Theme, width: int = EXPORT_WIDTH_PX) -> None:
    _image(widget, theme, width).save(str(path))


def export_svg(widget: pg.GraphicsView, path: Path, theme: Theme) -> None:
    """Vector SVG through Qt's own writer (pyqtgraph's SVG exporter fails on point markers' paths)."""
    generator = QSvgGenerator()
    generator.setFileName(str(path))
    generator.setResolution(SCREEN_DPI)
    generator.setSize(QSize(widget.width(), widget.height()))
    generator.setViewBox(QRectF(0, 0, widget.width(), widget.height()))
    generator.setTitle(path.stem)
    _render(widget, generator, theme)


def _write_pdf(widget: pg.GraphicsView, target: str | QIODevice, theme: Theme, title: str) -> None:
    writer = QPdfWriter(target)
    writer.setResolution(SCREEN_DPI)
    points = 72 / SCREEN_DPI
    writer.setPageSize(QPageSize(QSizeF(widget.width() * points, widget.height() * points), QPageSize.Unit.Point))
    writer.setPageMargins(QMarginsF(0, 0, 0, 0))
    writer.setTitle(title)
    _render(widget, writer, theme)


def export_pdf(widget: pg.GraphicsView, path: Path, theme: Theme) -> None:
    """Vector PDF, the page the plot's own size and shape (for LaTeX's includegraphics); painted at 1:1 (the writer's
    resolution that of the screen), so nothing is scaled."""
    _write_pdf(widget, str(path), theme, path.stem)


def copy_image(widget: pg.GraphicsView, theme: Theme, width: int = EXPORT_WIDTH_PX) -> None:
    QGuiApplication.clipboard().setImage(_image(widget, theme, width))
