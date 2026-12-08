from functools import cache
from pathlib import Path
from typing import Any, Literal, Self

import torch
from pydantic import BaseModel, ConfigDict, model_validator
from torch import Tensor

ROOT = Path(__file__).resolve().parent.parent


WALL_MARGIN_DEG: float = 2.0  # each surface's range stops this far short of where it hit something on the model


class RigParams(BaseModel):
    """The wing and its rig: the ONE place these are defined. The tunnel env, the mock rig, the CFD case design and
    the tap selection all read them from `CONFIG.rig`. A run's config.json records the copy it ran with."""
    model_config = ConfigDict(extra="forbid")

    n_taps: int = 48
    # Where each tap's sensor is read (board, ADC, channel) is in the tap map, src/ml/taps/selections/Tap map.xlsx
    # (src/hw/tunnel/taps.py tap_channels). Channels 1-6 of each ADC carry a sensor: on 6 Dec 2026 they read the
    # few-mV offsets of a bridge, while channels 0 and 7 read -5 to -17 mV or off-scale (nothing attached).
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
    # +-90 deg is the servo's own travel (500-2500 us); every surface has its own, shorter range in
    # surface_travel_deg.
    actuator_min_deg: float = -90
    actuator_max_deg: float = 90
    # The splitter surfaces only open one way, from 0 deg (closed) to their own maximum: the upper splitters open
    # upwards and the lower ones downwards (positive deg = open; servo_us_per_deg's sign turns each servo the right
    # way). Their measured opening is in surface_travel_deg.
    splitter_surfaces: tuple[int, ...] = (8, 9, 10, 11)
    splitter_max_deg: float = 90
    # Travel of single surfaces on the model [deg], surface -> (min, max): replaces the defaults above for that
    # surface. From the actuator test on the model, 7 Dec 2026: each surface's angle read at 500 / 1000 / 1500 / 2000 /
    # 2500 us from the PCB console, and the pulses where it hit something (the readings are copied below and into
    # servo_us_per_deg's note; the test's spreadsheet is not kept). Each left / right pair is given the same range
    # (the readings have a wide error band; a mirrored pair differing is taken as reading error). Where a surface hit
    # something, its range stops WALL_MARGIN_DEG short of that wall, so no servo is ever held stalled against it:
    #   0, 1   wingtips:        no wall (90 deg at 500 and 2500 us): +-75 deg, chosen, as further an all-moving tip is
    #                           only an air brake
    #   2, 3   LE flaps:        wall at 850 .. 2150 us (+-650 us)  = +-58.5 deg -> +-56.5 deg
    #   4, 5   OB TE flaps:     wall at 700 .. 2300 us (+-800 us)  = +-72 deg   -> +-70 deg
    #   6, 7   IB TE flaps:     wall at 750 .. 2250 us (+-750 us)  = +-67.5 deg -> +-65.5 deg
    #   8 - 11 splitters:       flush 1500 us, the open stop at 750 / 2250 us (6 Dec 2026) = 64 - 66 deg, taken as
    #                           65 deg -> 0 .. 63 deg (the right ones open as the pulse falls, the left as it rises)
    surface_travel_deg: dict[int, tuple[float, float]] = {
        0: (-75.0, 75.0), 1: (-75.0, 75.0),
        2: (-58.5 + WALL_MARGIN_DEG, 58.5 - WALL_MARGIN_DEG), 3: (-58.5 + WALL_MARGIN_DEG, 58.5 - WALL_MARGIN_DEG),
        4: (-72.0 + WALL_MARGIN_DEG, 72.0 - WALL_MARGIN_DEG), 5: (-72.0 + WALL_MARGIN_DEG, 72.0 - WALL_MARGIN_DEG),
        6: (-67.5 + WALL_MARGIN_DEG, 67.5 - WALL_MARGIN_DEG), 7: (-67.5 + WALL_MARGIN_DEG, 67.5 - WALL_MARGIN_DEG),
        8: (0.0, 65.0 - WALL_MARGIN_DEG), 9: (0.0, 65.0 - WALL_MARGIN_DEG), 10: (0.0, 65.0 - WALL_MARGIN_DEG),
        11: (0.0, 65.0 - WALL_MARGIN_DEG)}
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
    # The CFD's own (cad/uav/geometry.toml [reference]), so tunnel and CFD coefficients compare directly (7 Dec 2026)
    area: float = 0.168899  # reference area S [m^2]
    mac: float = 0.32735  # mean aerodynamic chord c [m], for the pitching moment
    span: float = 0.65  # wing span b [m], for the rolling and yawing moments
    # The moment reference point in the CFD frame (x aft from the CFD origin, y right, z up) [m]: the aerodynamic
    # centre on the wing's mid-plane. The CFD's moments are about it; the tunnel's stay about the load cell's centre
    # (src/hw/tunnel/loadcell.py), moved here in post-processing to compare
    moment_ref_m: tuple[float, float, float] = (0.23532, 0.0, -0.01233)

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
    # about 90 deg (6 Dec 2026), as the spec says. Neutral: every surface set up on the model so 1500 us is flush
    # (7 Dec 2026).
    servo_neutral_us: tuple[int, ...] = (1500,) * 12
    # Scale and direction, from the actuator test on the model (7 Dec 2026, above). Through every linkage
    # a surface turns about 90 deg per 1000 us (wingtips 87 - 90 deg at +-1000 us; 40 - 48 deg at +-500 us), so the
    # flaps take the servo's 1000 / 90 us per deg; the splitters open 64 - 66 deg over the 750 us to their stop, so
    # 750 / 65. The sign makes a positive command the CFD's positive (cad/uav/geometry.toml): wingtips and TE flaps
    # trailing edge up, LE flaps leading edge down, splitters open. Each pair's servos are mirrored, so the right and
    # left of a pair have opposite signs. Measured: le_flap_l, obte_flap_l, ibte_flap_l and wingtip_l move that way as
    # the pulse rises; le_flap_r, obte_flap_r, ibte_flap_r and wingtip_r as it falls. The wingtips were the other way
    # round until 8 Dec 2026, when they were seen moving the wrong way on the model (the test's wingtip "up" was not
    # its trailing edge): flipped
    servo_us_per_deg: tuple[float, ...] = (
        -1000 / 90, 1000 / 90,  # wingtip r, l
        -1000 / 90, 1000 / 90,  # LE flap r, l
        -1000 / 90, 1000 / 90,  # OB TE flap r, l
        -1000 / 90, 1000 / 90,  # IB TE flap r, l
        -750 / 65, 750 / 65,  # upper splitter r, l
        -750 / 65, 750 / 65)  # lower splitter r, l
    # Header (1 = S1 ... 12 = S12) each surface's servo is plugged into: surface k on S(k+1). All twelve checked on
    # the model (2, 7, 8 on 6 Dec 2026, the rest by 7 Dec 2026).
    servo_headers: tuple[int, ...] = tuple(range(1, 13))
    # The firmware's hard limits (spec sheet range): no command outside them reaches a servo. TODO: per-surface limits
    # short of each wall once each surface is swept on the model.
    servo_min_us: int = 500
    servo_max_us: int = 2500
    # Where a servo sits when its power comes on (the PCB's saved neutral, its N command), if not at 0 deg (flush),
    # surface -> pulse [us]. A watchdog trip sends every surface flush (0 deg, the W command), not here. The MG90S kicks for a moment as its power comes on; a surface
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
