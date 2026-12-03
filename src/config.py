from functools import cache
from pathlib import Path
from typing import Any, Literal, Self

import torch
from pydantic import BaseModel, ConfigDict, model_validator
from torch import Tensor

ROOT = Path(__file__).resolve().parent.parent


class RigParams(BaseModel):
    """The wing and its rig: the ONE place these are defined. The tunnel env, the mock rig, the CFD case design and
    the tap selection all read them from `CONFIG.rig`. A run's config.json records the copy it ran with."""
    model_config = ConfigDict(extra="forbid")

    n_taps: int = 48
    n_surfaces: int = 12
    # Control surfaces in command order (index k = actuator k = cmd_k), as the CFD and cad/uav/geometry.toml name them.
    surface_names: tuple[str, ...] = (
        "wingtip_r", "wingtip_l", "le_flap_r", "le_flap_l", "obte_flap_r", "obte_flap_l", "ibte_flap_r",
        "ibte_flap_l", "upr_splitter_flap_r", "upr_splitter_flap_l", "lwr_splitter_flap_r", "lwr_splitter_flap_l",
    )
    # Travel of every control surface. 0 deg is neutral (flush with the wing): the safe state, and where the
    # surfaces sit in a baseline episode. The policy's action -1..1 maps linearly onto min..max.
    actuator_min_deg: float = -50
    actuator_max_deg: float = 50
    # The splitter surfaces only open one way, from 0 deg (closed) up to their own maximum.
    splitter_surfaces: tuple[int, ...] = (8, 9, 10, 11)  
    splitter_max_deg: float = 70  
    leading_edge_surfaces: tuple[int, ...] = (2, 3)
    # No pressure taps on the fuselage: |y| below this. The fuselage is part of the main-body mesh, so the tap
    # selection excludes it by span. The fuselage is 100 mm wide, treated as constant width along its length.
    fuselage_half_width_m: float = 0.05
    # No taps at the apex either side of the fuselage, out to the leading edge, from the nose back to this x.
    apex_no_tap_x_m: float = 0.12
    # Behind the split flaps (both skins), taps go no further aft than this past the flaps' trailing edge.
    # Span and trailing edge from the splitter STLs (cad/uav, x 347-372 mm, |y| 50-230 mm).
    splitter_span_m: tuple[float, float] = (0.05, 0.23)  # |y| range
    splitter_trailing_edge_x_m: float = 0.372
    max_tap_behind_splitter_m: float = 0.035
    # The main CAD's origin is the forward tip of the fuselage, this far ahead of the CFD origin: CAD x = CFD x + this.
    # y and z are the same in both. Used to read tap positions back from the CAD (src/ml/taps/confirmed_taps.py).
    cad_origin_ahead_of_cfd_m: float = 0.0197  # TODO: confirm; the tap sheet converts back with 19.97 mm in places
    # Reference geometry: the 6-axis load cell's forces and moments -> coefficients, as the CFD defines them
    # (src/cfd/solve_report.py): forces over q S, pitch over q S c, roll and yaw over q S b. The dynamic pressure q
    # and the angle of attack change as the tunnel runs, so they are not constants here: the wind tunnel gives them
    # with every read (src/hw/io.py, SensorBlock).
    area: float = 0.12  # TODO: the CFD's is 0.1689 (cad/uav/geometry.toml). Reference area [m^2]
    mac: float = 0.35  # TODO: the CFD's is 0.3274 (cad/uav/geometry.toml). Mean aerodynamic chord [m]
    span: float = 0.65  # wing span b [m], for the rolling and yawing moments (cad/uav/geometry.toml)

    @model_validator(mode="before")
    @classmethod
    def _drop_measured(cls, data: Any) -> Any:
        """q_inf and alpha_deg were constants here before the tunnel gave them live: dropped from old configs."""
        if isinstance(data, dict) and ("q_inf" in data or "alpha_deg" in data):
            data = {k: v for k, v in data.items() if k not in ("q_inf", "alpha_deg")}
        return data

    # MG90S-class servos on the Kestrel master board (firmware src/hw/pcb), per surface in surface order:
    # pulse width = neutral_us + us_per_deg * deflection. A negative us_per_deg turns a servo mounted the other way
    # round. Nominal (board guide): 1500 us centre, 1000 / 2000 us = -+90 deg. TODO: trim each neutral and measure each
    # scale on the model, through its linkage.
    servo_neutral_us: tuple[int, ...] = (1500,) * 12
    servo_us_per_deg: tuple[float, ...] = (500 / 90,) * 12
    # Header (1 = S1 ... 12 = S12) each surface's servo is plugged into. TODO: the wings are not wired yet.
    servo_headers: tuple[int, ...] = tuple(range(1, 13))
    servo_min_us: int = 1000  # the firmware's hard limits too: no command outside them reaches a servo
    servo_max_us: int = 2000

    def servo_us(self, deg: list[float]) -> list[int]:
        """Surface deflections [deg], surface order -> servo pulse widths [us] in HEADER order (S1..S12), clamped to
        the servo limits: what the PCB firmware's U command takes."""
        by_surface = [min(max(round(n + s * d), self.servo_min_us), self.servo_max_us)
                      for n, s, d in zip(self.servo_neutral_us, self.servo_us_per_deg, deg, strict=True)]
        by_header = [0] * len(by_surface)
        for surface, header in enumerate(self.servo_headers):
            by_header[header - 1] = by_surface[surface]
        return by_header

    @model_validator(mode="after")
    def _check_surfaces(self) -> Self:
        if len(self.surface_names) != self.n_surfaces:
            raise ValueError(f"{len(self.surface_names)} surface_names for {self.n_surfaces} surfaces")
        for name in ("servo_neutral_us", "servo_us_per_deg", "servo_headers"):
            if len(getattr(self, name)) != self.n_surfaces:
                raise ValueError(f"{name} needs one value per surface ({self.n_surfaces})")
        if sorted(self.servo_headers) != list(range(1, self.n_surfaces + 1)):
            raise ValueError(f"servo_headers must use each header 1..{self.n_surfaces} once")
        for name in ("splitter_surfaces", "leading_edge_surfaces"):
            if bad := [k for k in getattr(self, name) if not 0 <= k < self.n_surfaces]:
                raise ValueError(f"{name} {bad} are not surfaces 0..{self.n_surfaces - 1}")
        if both := set(self.splitter_surfaces) & set(self.leading_edge_surfaces):
            raise ValueError(f"surfaces {sorted(both)} are listed as both splitters and leading-edge flaps")
        return self

    @property
    def min_deg(self) -> Tensor:
        """Lower stop of each surface [deg], shape (n_surfaces,): splitters stop at 0 (closed)."""
        bottom = torch.full((self.n_surfaces,), self.actuator_min_deg, dtype=torch.float32)
        bottom[list(self.splitter_surfaces)] = 0.0
        return bottom

    @property
    def max_deg(self) -> Tensor:
        """Full opening of each surface [deg], shape (n_surfaces,): splitters have their own maximum."""
        top = torch.full((self.n_surfaces,), self.actuator_max_deg, dtype=torch.float32)
        top[list(self.splitter_surfaces)] = self.splitter_max_deg
        return top

    @property
    def neutral_action(self) -> Tensor:
        """The action that gives 0 deg on each surface, shape (n_surfaces,): -1 for one-sided travel (0..20), 0 for
        symmetric travel (-15..15)."""
        bottom = self.min_deg
        return (-1.0 - 2.0 * bottom / (self.max_deg - bottom)).clamp(-1.0, 1.0)

    def to_deg(self, action: Tensor) -> Tensor:
        """Action in [-1, 1] per surface [..., n_surfaces] -> deflection [deg]."""
        bottom = self.min_deg
        return bottom + 0.5 * (action + 1.0) * (self.max_deg - bottom)

    def deflection_fraction(self, action: Tensor) -> Tensor:
        """How far from neutral, as a fraction of the longest travel either way: 0 at neutral, +-1 at the far stop."""
        neutral = self.neutral_action
        return (action - neutral) / torch.maximum(1.0 - neutral, 1.0 + neutral)


@cache
def _cuda_available() -> bool:
    """Asked once, on first use: the CUDA device query takes over a second, too slow to pay on every import."""
    return torch.cuda.is_available()


class Config(BaseModel):
    model_config = ConfigDict(frozen=True)   # read-only after creation

    # paths
    runs_dir: Path = ROOT / "runs"
    configs_dir: Path = ROOT / "configs"
    profiles_dir: Path = ROOT / "profiles"

    # the wing and its rig
    rig: RigParams = RigParams()

    # compute
    device: Literal["auto", "cpu", "cuda"] = "auto"  # auto = cuda if available

    @property
    def torch_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if _cuda_available() else "cpu")
        return torch.device(self.device)


CONFIG = Config()
