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
    # Where each tap's sensor is read: tap i (layout order, tap_xx) -> PCB ADC channel 8 * adc + channel (adc 0-3 =
    # sensor board A ADC 1-4, 4-7 = board B ADC 1-4; firmware src/hw/pcb). Channels 1-6 of each ADC carry a sensor:
    # on 6 Dec 2026 they read the few-mV offsets of a bridge, while channels 0 and 7 read -5 to -17 mV or off-scale
    # (nothing attached; the guide: 6 of 8 channels used). TODO: the real tap -> channel table from the sensor-board
    # schematic and the tubing (press each tap, see which channel moves: the Wind Tunnel tab's channel grid). Until
    # then tap i is just the i-th wired channel, so the live contour is scrambled.
    tap_channels: tuple[int, ...] = tuple(8 * (i // 6) + 1 + i % 6 for i in range(48))
    # GZP160-010S sensitivity: about 25 mV over its 10 kPa at the board's 2.5 V excitation (board guide, from the
    # datasheet's 50 mV at 5 V). TODO: calibrate each sensor, and its sign (p = (V - V0) / S).
    tap_sensitivity_v_per_pa: float = 0.025 / 10_000
    n_surfaces: int = 12
    # Control surfaces in command order (index k = actuator k = cmd_k), as the CFD and cad/uav/geometry.toml name them.
    surface_names: tuple[str, ...] = (
        "wingtip_r", "wingtip_l", "le_flap_r", "le_flap_l", "obte_flap_r", "obte_flap_l", "ibte_flap_r",
        "ibte_flap_l", "upr_splitter_flap_r", "upr_splitter_flap_l", "lwr_splitter_flap_r", "lwr_splitter_flap_l",
    )
    # Travel of every control surface on the rig: the servo limits, not the CFD mesh's (those are in
    # src/ml/taps/latin_hyper.py). 0 deg is neutral (flush with the wing): the safe state, and where the surfaces sit
    # in a baseline episode. The policy's action -1..1 maps linearly onto min..max, and servo_us never sends more.
    # TODO: +-90 deg is the servo's own travel (500-2500 us at the nominal scale); cut it to each surface's wall once
    # measured on the model.
    actuator_min_deg: float = -90
    actuator_max_deg: float = 90
    # The splitter surfaces only open one way, from 0 deg (closed) to their own maximum: the upper splitters open
    # upwards and the lower ones downwards (positive deg = open; servo_us_per_deg's sign turns each servo the right
    # way). TODO: each splitter's real limit, measured on the model.
    splitter_surfaces: tuple[int, ...] = (8, 9, 10, 11)
    splitter_max_deg: float = 90
    # Measured travel of single surfaces on the model [deg], surface -> (min, max): replaces the defaults above for
    # that surface. Measured 6 Dec 2026 with the PCB console:
    #   8 upr_splitter_flap_r: flush 1500 us, fully open 750 us, about 80 deg (opens as the pulse falls)
    #   9 upr_splitter_flap_l: flush 1500 us, fully open 2250 us (mirrored: opens as the pulse RISES). TODO: its open
    #     angle; 80 deg is surface 8's, used so the measured 2250 us stop holds
    #  10 lwr_splitter_flap_r: flush 1500 us, fully open 750 us (opens as the pulse falls). TODO: its open angle; 80 deg
    #     is surface 8's, used so the measured 750 us stop holds
    #  11 lwr_splitter_flap_l: mirror of 10: flush 1500 us, fully open 2250 us (opens as the pulse RISES). TODO: its
    #     open angle (80 deg assumed, as surface 8)
    surface_travel_deg: dict[int, tuple[float, float]] = {8: (0.0, 80.0), 9: (0.0, 80.0), 10: (0.0, 80.0),
                                                          11: (0.0, 80.0)}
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
    # round. Nominal (servo spec sheet): 1500 us centre, 500 / 2500 us = -+90 deg; on the bench 1000-2000 us gave only
    # about 90 deg (6 Dec 2026), as the spec says. TODO: trim each neutral and measure each scale on the model, through
    # its linkage.
    servo_neutral_us: tuple[int, ...] = (1500,) * 12
    # Surface 8: -750 us over its measured 80 deg (surface degrees, through the linkage). Surfaces 9 and 11 (+750 us,
    # left servos mirrored) and 10 (-750 us) over TODO: their angles (80 deg assumed, as surface 8).
    servo_us_per_deg: tuple[float, ...] = (*(1000 / 90,) * 8, -750 / 80, 750 / 80, -750 / 80, 750 / 80)
    # Header (1 = S1 ... 12 = S12) each surface's servo is plugged into. Checked on the model 6 Dec 2026: surface 2
    # le_flap_r on S3, 7 ibte_flap_l on S8, 8 upr_splitter_flap_r on S9. TODO: confirm the other nine.
    servo_headers: tuple[int, ...] = tuple(range(1, 13))
    # The firmware's hard limits (spec sheet range): no command outside them reaches a servo. TODO: per-surface limits
    # short of each wall once each surface is swept on the model.
    servo_min_us: int = 500
    servo_max_us: int = 2500
    # Where a servo sits when its power comes on and after a watchdog trip (the PCB's saved neutral, its N command),
    # if not at 0 deg (flush), surface -> pulse [us]. The MG90S kicks for a moment as its power comes on; a surface
    # parked against a stop at flush jams on that kick and collapses the servo supply. Running, 0 deg is still flush.
    #  8-11, all four splitters: parked nearly fully open, 50 us short of the open stop (6 Dec 2026): at 1500 us their
    #     kick hit the closed stop, and at 1000 / 2000 us it still sometimes did. The left ones (9, 11) are mirrored.
    power_up_us: dict[int, int] = {8: 800, 9: 2200, 10: 800, 11: 2200}

    def servo_us(self, deg: list[float]) -> list[int]:
        """Surface deflections [deg], surface order -> servo pulse widths [us] in HEADER order (S1..S12): each
        deflection clamped to its surface's travel (min_deg..max_deg), then to the servo limits. What the PCB
        firmware's U command takes."""
        lower, upper = self.travel_deg()
        by_surface = [min(max(round(n + s * min(max(d, lo), hi)), self.servo_min_us), self.servo_max_us)
                      for n, s, d, lo, hi in zip(self.servo_neutral_us, self.servo_us_per_deg, deg, lower, upper,
                                                 strict=True)]
        by_header = [0] * len(by_surface)
        for surface, header in enumerate(self.servo_headers):
            by_header[header - 1] = by_surface[surface]
        return by_header

    def power_up_pulses(self) -> list[int]:
        """Each servo's power-up (and watchdog) pulse [us] in HEADER order: 0 deg, or the surface's power_up_us."""
        pulses = self.servo_us([0.0] * self.n_surfaces)
        for surface, us in self.power_up_us.items():
            pulses[self.servo_headers[surface] - 1] = us
        return pulses

    def power_up_deg(self) -> list[float]:
        """Each surface's power-up (home) position [deg], surface order: its power_up_us through the calibration, or 0
        (flush). Where the recorder's Home button sends the surfaces."""
        deg = [0.0] * self.n_surfaces
        for surface, us in self.power_up_us.items():
            deg[surface] = (us - self.servo_neutral_us[surface]) / self.servo_us_per_deg[surface]
        return deg

    def servo_limits_us(self) -> list[tuple[int, int]]:
        """Each servo's (min, max) pulse [us] in HEADER order: its surface's travel (min_deg..max_deg) through the
        calibration, within the servo limits. The recorder writes them to the PCB (its L command) on connecting, so
        the board itself never sends a servo past its surface's stops, whoever commands it."""
        by_surface = []
        for n, s, lo, hi in zip(self.servo_neutral_us, self.servo_us_per_deg, *self.travel_deg(), strict=True):
            a, b = sorted((round(n + s * lo), round(n + s * hi)))
            by_surface.append((max(a, self.servo_min_us), min(b, self.servo_max_us)))
        by_header = [(0, 0)] * len(by_surface)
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
        limits = self.servo_limits_us()
        for k, us in self.power_up_us.items():
            if not 0 <= k < self.n_surfaces:
                raise ValueError(f"power_up_us: {k} is not a surface 0..{self.n_surfaces - 1}")
            lo, hi = limits[self.servo_headers[k] - 1]
            if not lo <= us <= hi:
                raise ValueError(f"power_up_us[{k}] = {us} us is outside its limits {lo}-{hi} us")
        for k, (lo, hi) in self.surface_travel_deg.items():
            if not 0 <= k < self.n_surfaces:
                raise ValueError(f"surface_travel_deg: {k} is not a surface 0..{self.n_surfaces - 1}")
            if not lo <= 0.0 <= hi:
                raise ValueError(f"surface_travel_deg[{k}] = ({lo}, {hi}) must include 0 deg (neutral)")
        return self

    def travel_deg(self) -> tuple[list[float], list[float]]:
        """Each surface's (min, max) [deg] as plain lists: splitters 0 .. splitter_max_deg, measured surfaces
        (surface_travel_deg) their own, the rest actuator_min_deg .. actuator_max_deg. Plain Python, as servo_us runs
        every control tick."""
        lower = [0.0 if k in self.splitter_surfaces else float(self.actuator_min_deg) for k in range(self.n_surfaces)]
        upper = [float(self.splitter_max_deg if k in self.splitter_surfaces else self.actuator_max_deg)
                 for k in range(self.n_surfaces)]
        for k, (lo, hi) in self.surface_travel_deg.items():
            lower[k], upper[k] = lo, hi
        return lower, upper

    @property
    def min_deg(self) -> Tensor:
        """Lower stop of each surface [deg], shape (n_surfaces,): splitters stop at 0 (closed); measured surfaces
        (surface_travel_deg) at their own."""
        return torch.tensor(self.travel_deg()[0], dtype=torch.float32)

    @property
    def max_deg(self) -> Tensor:
        """Full opening of each surface [deg], shape (n_surfaces,): splitters have their own maximum; measured
        surfaces (surface_travel_deg) their own."""
        return torch.tensor(self.travel_deg()[1], dtype=torch.float32)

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
