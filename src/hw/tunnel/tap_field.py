"""The live pressure contour of the Wind Tunnel tab: the 48 tap pressures spread over each skin of the real planform.

The planform and its control surfaces come from the CAD (cad/uav/geometry.toml: the same STLs the CFD meshes, in the
frame of the tap layout), projected onto x-y and rasterised to a grid seen from above (x aft, y right). Each skin
(upper, lower) is filled from its own taps by a Gaussian-weighted mean (width SMOOTH_M): smooth, never beyond the
taps' own range, no bullseyes. A picture to read the flow from live, not a measurement: cells farther than REACH_M
from every tap of the skin, and the fuselage strip (no taps there), stay blank. Off-scale taps (a broken or unplugged
sensor) are left out of the fill, and their neighbours fill their patch: the blank area is set by the layout, so it does
not change while a sensor drops in and out.

The weights depend only on the layout, so they are built once; each frame is one matrix product.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from src.cfd.deflect import load_body
from src.cfd.geometry import GeometryConfig
from src.config import CONFIG, ROOT
from src.hw.tunnel.taps import TAP_LAYOUT_FILE

WING_GEOMETRY: Path = ROOT / "cad" / "uav" / "geometry.toml"
GRID_STEP_M: float = 0.003
SMOOTH_M: float = 0.025  # Gaussian width: about the spacing of neighbouring taps
REACH_M: float = 0.1  # blank beyond this from the nearest tap of the skin: no extrapolating far
MARGIN_M: float = 0.01  # grid border around the planform
COLOUR_RANGE_PA: float = 100.0  # the contour's colour scale, +-this (the Wind Tunnel tab can change it live)
SKINS: dict[int, str] = {0: "upper", 1: "lower"}  # cfd_taps UPPER, LOWER
MAX_SAMPLES_PER_EDGE: int = 400  # rasterising: a triangle is sampled this finely at most


@dataclass(frozen=True)
class SkinField:
    name: str
    taps: NDArray[np.int64]  # the layout indices (tap_xx) on this skin
    x: NDArray[np.float64]  # their positions [m]
    y: NDArray[np.float64]
    cells: NDArray[np.int64]  # the grid cells (flat index) filled: on the wing, off the fuselage, within REACH_M of a tap
    kernel: NDArray[np.float64]  # (len(cells), len(taps)) Gaussian weight of each tap at each cell


@dataclass(frozen=True)
class TapField:
    skins: tuple[SkinField, ...]
    planform: NDArray[np.bool_]  # (ny, nx) the whole wing seen from above; first axis y (span), second x (aft)
    surfaces: NDArray[np.bool_]  # (ny, nx) the control surfaces
    y0: float  # the grid's corner and size [m]: y across, x aft
    x0: float
    width: float
    height: float

    @property
    def shape(self) -> tuple[int, int]:
        return self.planform.shape  # type: ignore[return-value]

    def images(self, pa: NDArray[np.float64], working: NDArray[np.bool_]) -> list[NDArray[np.float64]]:
        """Each skin's image for the 48 tap pressures `pa` (layout order), using only the `working` taps; NaN where
        blank (and over a whole skin with no working tap)."""
        out = []
        for skin in self.skins:
            use = working[skin.taps].astype(np.float64)
            p = np.where(use > 0, pa[skin.taps], 0.0)
            total = skin.kernel @ use
            image = np.full(self.planform.size, np.nan)
            with np.errstate(invalid="ignore", divide="ignore"):
                image[skin.cells] = np.where(total > 0, skin.kernel @ p / total, np.nan)
            out.append(image.reshape(self.shape))
        return out


def _footprint(triangles: NDArray[np.float64], xs: NDArray[np.float64], ys: NDArray[np.float64]) -> NDArray[np.bool_]:
    """The cells (ny, nx) any of the triangles (n, 3, 3) [m] covers seen from above: each triangle is sampled at
    about the grid step (big flat skin triangles get many samples, the fine curved ones a few)."""
    mask = np.zeros((len(ys), len(xs)), dtype=bool)
    # Only the upward-facing triangles: together they are the view from above (the rest are the lower skin, edges)
    up = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])[:, 2] > 0
    a, b, c = (triangles[up, i, :2] for i in range(3))
    longest = np.max([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - a, axis=1), np.linalg.norm(c - b, axis=1)],
                     axis=0)
    samples = np.clip(np.ceil(longest / GRID_STEP_M).astype(int) + 1, 2, MAX_SAMPLES_PER_EDGE)
    for k in np.unique(samples):
        pick = samples == k
        u, v = np.meshgrid(np.linspace(0, 1, k), np.linspace(0, 1, k))
        inside = u + v <= 1
        u, v = u[inside], v[inside]
        pa, pb, pc = a[pick], b[pick], c[pick]
        points = pa[:, None, :] + u[None, :, None] * (pb - pa)[:, None, :] + v[None, :, None] * (pc - pa)[:, None, :]
        ix = np.round((points[..., 0] - xs[0]) / GRID_STEP_M).astype(int).ravel()
        iy = np.round((points[..., 1] - ys[0]) / GRID_STEP_M).astype(int).ravel()
        ok = (ix >= 0) & (ix < len(xs)) & (iy >= 0) & (iy < len(ys))
        mask[iy[ok], ix[ok]] = True
    return mask


def build(layout: Path = TAP_LAYOUT_FILE, geometry_file: Path = WING_GEOMETRY) -> TapField:
    taps = pl.read_parquet(layout).sort("order")
    if taps.height != CONFIG.rig.n_taps:
        raise ValueError(f"{layout} has {taps.height} taps, the rig {CONFIG.rig.n_taps}")
    geometry = GeometryConfig.from_toml(geometry_file)
    bodies = {body.name: load_body(geometry, body).numpy() * geometry.scale_to_m for body in geometry.bodies}
    every = np.concatenate(list(bodies.values()))
    xs = np.arange(every[..., 0].min() - MARGIN_M, every[..., 0].max() + MARGIN_M, GRID_STEP_M)
    ys = np.arange(every[..., 1].min() - MARGIN_M, every[..., 1].max() + MARGIN_M, GRID_STEP_M)
    planform = _footprint(every, xs, ys)
    surfaces = _footprint(np.concatenate([bodies[s.name] for s in geometry.control_surfaces]), xs, ys)

    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    centres = np.column_stack([gx.ravel(), gy.ravel()])
    filled = np.flatnonzero(planform.ravel() & (np.abs(centres[:, 1]) >= CONFIG.rig.fuselage_half_width_m))
    x_all, y_all = taps["x"].to_numpy().astype(np.float64), taps["y"].to_numpy().astype(np.float64)
    skins = []
    for surface, name in SKINS.items():
        index = np.flatnonzero(taps["surface"].to_numpy() == surface)
        points = np.column_stack([x_all[index], y_all[index]])
        distance = np.linalg.norm(centres[filled, None, :] - points[None, :, :], axis=2)
        reached = (distance <= REACH_M).any(axis=1)
        skins.append(SkinField(name=name, taps=index, x=x_all[index], y=y_all[index], cells=filled[reached],
                               kernel=np.exp(-0.5 * (distance[reached] / SMOOTH_M) ** 2)))
    return TapField(skins=tuple(skins), planform=planform, surfaces=surfaces, y0=float(ys[0]), x0=float(xs[0]),
                    width=float(ys[-1] - ys[0] + GRID_STEP_M), height=float(xs[-1] - xs[0] + GRID_STEP_M))
