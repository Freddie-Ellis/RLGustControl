"""The Wind Tunnel tab's actuator view: the 3D wing with every control surface turned about its hinge to its commanded
angle, live, and coloured by it (blue negative, red positive, white neutral; full colour at the travel limit). A table
in the corner gives every angle, left and right side by side. Seen from behind and above (right wing on the right);
drag to turn it, scroll to zoom.

Display only: wing_model gives the meshes and the hinge rotations.
"""

import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from qtpy.QtGui import QShowEvent
from qtpy.QtWidgets import QVBoxLayout, QWidget

from src.config import CONFIG
from src.hw.tunnel.wing_model import Part
from src.ui.plotting import BLANK_WING, PRESSURE_LOOKUP

BACKGROUND = {False: "#101014", True: "#e9e9ee"}  # dark and light UI (theme.py)
TABLE_TEXT = {False: "white", True: "black"}
UPPER_LEFT = 2  # vtkCornerAnnotation corner for the angle table
CAMERA_ZOOM = 1.6  # past the fit-everything view: the wing fills the panel, the table fits beside it
CAMERA_FROM = np.array([0.6, 0.0, 0.35])  # the camera's direction from the wing's middle: behind, 30 deg above, so the
CAMERA_UP = (-0.504, 0.0, 0.864)  # surfaces' angles show (at right angles to CAMERA_FROM: nose up on the screen)
PAIRS: tuple[tuple[str, int, int], ...] = (  # the corner table's rows: name, left surface, right surface
    ("wingtip", 1, 0), ("LE flap", 3, 2), ("OB TE flap", 5, 4), ("IB TE flap", 7, 6), ("upper split", 9, 8),
    ("lower split", 11, 10))


class WingView3D(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.plotter = QtInteractor(self)
        self.light = False
        self.plotter.set_background(BACKGROUND[self.light])
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.plotter.interactor)
        lower, upper = CONFIG.rig.travel_deg()
        self.limit = max(max(abs(v) for v in lower), max(abs(v) for v in upper))  # full colour at the travel limit
        self.parts: tuple[Part, ...] = ()
        self.actors: list[pv.Actor] = []
        self.drawn: list[float] = []  # each part's angle as drawn
        self.table: pv.CornerAnnotation | None = None
        self.shown_once = False

    def set_model(self, parts: tuple[Part, ...]) -> None:
        """Draw the wing's parts (wing_model.build), every surface neutral."""
        self.plotter.clear()
        self.parts, self.actors = parts, []
        for part in parts:
            colour = np.array(BLANK_WING) / 255.0 * 2.2 if part.surface is None else self._colour(0.0)
            self.actors.append(self.plotter.add_mesh(pv.PolyData(part.points, part.faces), color=colour,
                                                     smooth_shading=True))
        self.table = self.plotter.add_text("", position="upper_left", font_size=9, font="courier",
                                           color=TABLE_TEXT[self.light])
        self.drawn = [float("nan")] * len(parts)  # the first show_angles draws everything
        self.show_angles([0.0] * CONFIG.rig.n_surfaces)
        self._place_camera()

    def set_light(self, light: bool) -> None:
        """The light or dark UI (theme.apply calls it)."""
        self.light = light
        self.plotter.set_background(BACKGROUND[light])
        if self.table is not None:
            self.table.GetTextProperty().SetColor(pv.Color(TABLE_TEXT[light]).float_rgb)
        self.plotter.render()

    def _colour(self, deg: float) -> tuple[float, float, float]:
        shade = int(np.clip((deg + self.limit) / (2 * self.limit) * 255, 0, 255))
        r, g, b = PRESSURE_LOOKUP[shade][:3] / 255.0
        return float(r), float(g), float(b)

    def _place_camera(self) -> None:
        """Behind and above the wing (CAMERA_FROM), zoomed to fit it all."""
        if not self.parts:
            return
        centre = np.mean([p.points.mean(axis=0) for p in self.parts], axis=0)
        self.plotter.camera_position = [tuple(centre + CAMERA_FROM), tuple(centre), CAMERA_UP]
        self.plotter.reset_camera()  # keeps the direction, moves back until the whole wing fits
        self.plotter.camera.zoom(CAMERA_ZOOM)
        self.plotter.render()

    def showEvent(self, event: QShowEvent) -> None:
        """Placed again when first shown: the render window may reset the camera when it first opens."""
        super().showEvent(event)
        if not self.shown_once:
            self.shown_once = True
            self._place_camera()

    def show_angles(self, deg: list[float]) -> None:
        """Turn and colour every surface to its angle [deg], surface order; redrawn only when one changed."""
        angles = [0.0 if p.surface is None else round(float(deg[p.surface]), 1) for p in self.parts]
        if angles == self.drawn:
            return
        for part, actor, angle, drawn in zip(self.parts, self.actors, angles, self.drawn, strict=True):
            if part.surface is not None and angle != drawn:
                actor.user_matrix = part.rotation(angle)
                actor.prop.color = self._colour(angle)
        self.drawn = angles
        if self.table is not None:
            rows = [f"{'':12s}{'left':>6s}{'right':>7s}"] + [
                f"{name:12s}{deg[left]:+6.0f}{deg[right]:+7.0f}" for name, left, right in PAIRS]
            self.table.SetText(UPPER_LEFT, "\n".join(rows))
        self.plotter.render()
