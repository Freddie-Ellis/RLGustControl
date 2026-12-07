"""The 3D wing of the Wind Tunnel tab's actuator view: the model's meshes for display and each control surface's
rotation about its hinge.

From the CAD (cad/uav/geometry.toml: the STLs the CFD meshes, the hinge axes it deflects them about), in metres, in
the CFD frame (x aft, y right, z up). The bodies are simplified for drawing (DISPLAY_CELLS triangles for the main body,
SURFACE_CELLS for each surface); the result is cached in CACHE_FILE, rebuilt when the geometry file changes.

Deflections follow the CFD's sign (cad/uav/geometry.toml, src/cfd/deflect.py): a right-hand rotation about the hinge
axis from p1 to p2, which is how the recorder's commands are given.
"""

import json
import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import pyvista as pv
from numpy.typing import NDArray

from src.cfd.deflect import load_body
from src.cfd.geometry import GeometryConfig
from src.config import CONFIG
from src.hw.tunnel.tap_field import WING_GEOMETRY

DISPLAY_CELLS: int = 20_000  # the main body is simplified to about this many triangles for drawing
SURFACE_CELLS: int = 4_000  # each control surface to at most this many
CACHE_FILE: Path = CONFIG.runs_dir / "cache" / "wing_display.npz"
CACHE_VERSION: int = 3  # bump when the way the meshes are made changes: the cache is rebuilt


@dataclass(frozen=True)
class Part:
    name: str  # "main_body", or the control surface's name
    surface: int | None  # its index in CONFIG.rig.surface_names; None for the fixed body
    points: NDArray[np.float64]  # (n, 3) [m]
    faces: NDArray[np.int64]  # VTK layout: 3, i, j, k, 3, ...
    hinge_origin: NDArray[np.float64]  # (3,) a point on the hinge [m] (zeros for the fixed body)
    hinge_axis: NDArray[np.float64]  # (3,) unit vector p1 -> p2

    def rotation(self, deg: float) -> NDArray[np.float64]:
        """The 4x4 transform turning the part by `deg` about its hinge (identity for the fixed body)."""
        out = np.eye(4)
        if self.surface is None or deg == 0.0:
            return out
        a = math.radians(deg)
        k = np.array([[0, -self.hinge_axis[2], self.hinge_axis[1]], [self.hinge_axis[2], 0, -self.hinge_axis[0]],
                      [-self.hinge_axis[1], self.hinge_axis[0], 0]])
        r = np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k  # Rodrigues
        out[:3, :3] = r
        out[:3, 3] = self.hinge_origin - r @ self.hinge_origin
        return out


def _mesh(triangles: NDArray[np.float64], cells: int) -> pv.PolyData:
    """A triangle soup (n, 3, 3) [m] as a cleaned mesh of about `cells` triangles at most."""
    flat = triangles.reshape(-1, 3)
    faces = np.column_stack([np.full(len(triangles), 3), np.arange(len(flat)).reshape(-1, 3)]).ravel()
    mesh = pv.PolyData(flat, faces).clean()
    if mesh.n_cells > cells:
        mesh = mesh.decimate(1.0 - cells / mesh.n_cells)
    return mesh


def _display_meshes(geometry_file: Path) -> dict[str, tuple[NDArray[np.float64], NDArray[np.int64]]]:
    """Every body's simplified mesh: points [m] and VTK faces. Cached in CACHE_FILE."""
    key = f"{geometry_file.resolve()}|{geometry_file.stat().st_mtime}|{DISPLAY_CELLS}|{SURFACE_CELLS}|{CACHE_VERSION}"
    if CACHE_FILE.is_file():
        cached = np.load(CACHE_FILE, allow_pickle=False)
        if str(cached["key"]) == key:
            names = json.loads(str(cached["names"]))
            return {n: (cached[f"{n}_points"], cached[f"{n}_faces"]) for n in names}
    geometry = GeometryConfig.from_toml(geometry_file)
    out = {}
    for body in geometry.bodies:
        triangles = load_body(geometry, body).numpy() * geometry.scale_to_m
        mesh = _mesh(triangles, DISPLAY_CELLS if body in geometry.fixed_bodies else SURFACE_CELLS)
        out[body.name] = (np.asarray(mesh.points, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64))
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE_FILE, key=key, names=json.dumps(list(out)),
                        **{f"{n}_{part}": v for n, arrays in out.items()
                           for part, v in zip(("points", "faces"), arrays, strict=True)})
    return out


@cache
def build(geometry_file: Path = WING_GEOMETRY) -> tuple[Part, ...]:
    """The wing's parts: the fixed body first, then the control surfaces."""
    geometry = GeometryConfig.from_toml(geometry_file)
    meshes = _display_meshes(geometry_file)
    names = list(CONFIG.rig.surface_names)
    parts = []
    for body in geometry.bodies:
        points, faces = meshes[body.name]
        hinge = getattr(body, "hinge", None)
        origin = np.zeros(3) if hinge is None else np.asarray(hinge.p1, dtype=np.float64) * geometry.scale_to_m
        axis = np.array([1.0, 0.0, 0.0]) if hinge is None else np.asarray(hinge.direction, dtype=np.float64)
        parts.append(Part(name=body.name, surface=names.index(body.name) if body.name in names else None,
                          points=points, faces=faces, hinge_origin=origin, hinge_axis=axis))
    return tuple(parts)
