"""The whole UI light or dark: Qt's colour scheme for the widgets, and every pyqtgraph plot's background and axes.

`apply` switches a running UI (no restart): widgets, plot backgrounds, axes and legends, and any view with a
`set_light(light)` of its own (the 3D wing); the choice is remembered for the next start (QSettings, this computer
only). The Analysis tab's "Light (report)" is the report look on top (serif, colour-blind-safe; report_style.py): the
light UI turns it on.
"""

import pyqtgraph as pg
from qtpy.QtCore import QSettings, Qt
from qtpy.QtWidgets import QApplication

SETTINGS = ("RLGustControl", "ui")
LIGHT_KEY = "light"


def saved_light() -> bool:
    return str(QSettings(*SETTINGS).value(LIGHT_KEY, "false")).lower() == "true"


def apply(light: bool) -> None:
    """Switch the running UI (and the plots made from now on) to light or dark, and remember it."""
    QSettings(*SETTINGS).setValue(LIGHT_KEY, "true" if light else "false")
    app = QApplication.instance()
    assert isinstance(app, QApplication)
    app.styleHints().setColorScheme(Qt.ColorScheme.Light if light else Qt.ColorScheme.Dark)
    background, foreground = ("w", "k") if light else ("k", "d")
    pg.setConfigOption("background", background)
    pg.setConfigOption("foreground", foreground)
    for widget in app.allWidgets():
        if hasattr(widget, "set_light"):  # a view with its own look (the 3D wing)
            widget.set_light(light)
        if not isinstance(widget, pg.GraphicsView):
            continue
        widget.setBackground(background)
        for item in widget.scene().items():
            if isinstance(item, pg.AxisItem):
                item.setPen()  # back to the (new) foreground: line, ticks and title (the Analysis tab restyles its own)
                item.setTextPen()
            elif isinstance(item, pg.LegendItem):
                item.setBrush(pg.mkBrush(*legend_brush(light)))
                item.setLabelTextColor(LEGEND_TEXT[light])
                for _, label in item.items:  # setLabelTextColor only stores the colour: draw the text again
                    label.setText(label.text)


LEGEND_TEXT = {True: (20, 20, 20), False: (200, 200, 200)}


def legend_brush(light: bool) -> tuple[int, int, int, int]:
    """A legend's see-through backing: it reads over the traces on either background."""
    return (255, 255, 255, 200) if light else (0, 0, 0, 140)


def is_light() -> bool:
    """Whether plots made now are light (pyqtgraph's background, as `apply` set it)."""
    return pg.getConfigOption("background") == "w"
