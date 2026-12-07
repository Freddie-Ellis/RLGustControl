"""The 48 tap pressures: the PCB's pressure frames, as recorded, and their calibration to pascals.

The PCB (firmware src/hw/pcb) streams every ADC conversion as a line

    P,<frame>,<us>,<adcs_ok>,<crc_errors>,<missed>,<dropped>,<n0>,...,<n63>

with the raw 24-bit codes of all 64 ADC channels (8 ADS131M08, 8 channels each). They are recorded raw, in the taps
stream (RAW_COLUMNS), and calibrated on the PC, where calibration is easy to change (board guide, section 6):

    V = n * ADC_VREF_V / (ADC_GAIN * 2^23)            the bridge voltage
    p = (V - V0) / S                                    V0 the channel's wind-off zero, S = tap_sensitivity_v_per_pa

The 48 taps are the channels the tap map (TAP_MAP_FILE) gives them. Tap n (tap_nn, n = 1..48) is the tap with n written
next to it on the model; arrays of taps hold tap n at index n - 1 (TAP_COLUMNS). V0 comes from a wind-off zero
(TapZero, the Wind Tunnel tab's Zero taps), saved with the day so a restarted recorder keeps it.
"""

import json
from dataclasses import dataclass
from datetime import datetime
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from src.config import CONFIG, ROOT
from src.data.xlsx import read_sheet
from src.ml.atomic import atomic_write_text

# The tap layout in use: the confirmed one the model is built to (src/ml/taps/confirmed_taps.py --adopt); tap_nn is
# its tap of order nn. Its hash goes in each run's meta.json
TAP_LAYOUT_FILE: Path = ROOT / "src" / "ml" / "taps" / "selections" / "taps.parquet"
# The tap map, the master of the layout: every tap's position (the layout above is adopted from it) and where its
# sensor is read: columns board (A, B), ADC (1-4 on the board), channel (0-7) and mapping ("provisional" until
# checked by pressing the tap). Its order is the number written on the model (1..48): left wing odd, right wing even,
# 2k on the right mirroring 2k - 1 on the left. Its "old order" is the tap's number in the CFD selection it came from.
TAP_MAP_FILE: Path = TAP_LAYOUT_FILE.parent / "Tap map.xlsx"
TAP_MAP_SHEET: str = "Confirm Tap locations"
N_ADCS: int = 8
ADC_CHANNELS: int = 8
N_RAW: int = N_ADCS * ADC_CHANNELS
ADC_GAIN: int = 32  # set in the firmware (GAIN_32_ALL): +-39 mV input range
ADC_VREF_V: float = 1.25  # the sensor boards' external reference, half the 2.5 V excitation
ADC_FULL_SCALE: int = 2**23 - 1  # a channel at +-this is off-scale (nothing attached, or a broken sensor)
OFF_SCALE_FRACTION: float = 0.99  # a mean beyond this fraction of full scale counts as off-scale
VOLTS_PER_CODE: float = ADC_VREF_V / (ADC_GAIN * 2**23)
TAP_RATE_HZ: int = 500  # the firmware's 'P <hz>': the ADCs' data rate (250 or 500; 1000 is too fast for its loop)
ZERO_S: float = 2.0  # how long a wind-off zero averages

RAW_COLUMNS: list[str] = [f"adc{a}_ch{c}" for a in range(N_ADCS) for c in range(ADC_CHANNELS)]
TAP_COLUMNS: list[str] = [f"tap_{n:02d}" for n in range(1, CONFIG.rig.n_taps + 1)]  # tap n at index n - 1
HEADER_SCHEMA: dict[str, Any] = {"t": pl.Float64, "frame": pl.UInt32, "us": pl.UInt64, "adcs_ok": pl.UInt8,
                                 "crc_errors": pl.UInt32, "missed": pl.UInt32, "dropped": pl.UInt32}
TAPS_SCHEMA: dict[str, Any] = {**HEADER_SCHEMA, **dict.fromkeys(RAW_COLUMNS, pl.Int32)}
N_FIELDS: int = 7 + N_RAW


def parse_frame(line: str, t: float) -> tuple[Any, ...] | None:
    """A 'P,...' line -> a TAPS_SCHEMA row, or None if it is not a whole one."""
    parts = line.split(",")
    if len(parts) != N_FIELDS or parts[0] != "P":
        return None
    try:
        return (t, *(int(p) for p in parts[1:]))
    except ValueError:
        return None


@dataclass(frozen=True)
class TapChannel:
    board: str  # A or B
    adc: int  # 1-4 on the board
    channel: int  # 0-7
    confirmed: bool  # the tap map's mapping column says it was checked

    @property
    def raw(self) -> int:
        """Its column among the 64 raw channels (RAW_COLUMNS): 8 * (board B: 4, + adc - 1) + channel."""
        return ADC_CHANNELS * ((4 if self.board == "B" else 0) + self.adc - 1) + self.channel

    def __str__(self) -> str:
        return f"{self.board}{self.adc} ch{self.channel}" + ("" if self.confirmed else " (provisional)")


@cache
def tap_channels(path: Path = TAP_MAP_FILE) -> tuple[TapChannel, ...]:
    """Where each tap is read (tap n at index n - 1), from the tap map's board, ADC, channel and mapping columns."""
    headers, rows = read_sheet(path, TAP_MAP_SHEET)
    at = {name: headers.index(name) for name in ("order", "board", "ADC", "channel", "mapping")}
    by_tap = {int(float(r[at["order"]])): r for r in rows if r[at["order"]] not in (None, "")}
    numbers = range(1, CONFIG.rig.n_taps + 1)
    if sorted(by_tap) != list(numbers):
        raise ValueError(f"{path.name} must number its taps 1..{CONFIG.rig.n_taps}, as on the model")
    out = tuple(TapChannel(board=str(r[at["board"]]).strip(), adc=int(float(r[at["ADC"]])),
                           channel=int(float(r[at["channel"]])),
                           confirmed=str(r[at["mapping"]] or "").strip().lower() == "confirmed")
                for r in (by_tap[n] for n in numbers))
    bad = [TAP_COLUMNS[i] for i, c in enumerate(out) if c.board not in "AB" or not 1 <= c.adc <= 4 or not 0 <= c.channel < ADC_CHANNELS]
    if bad:
        raise ValueError(f"{path.name}: board (A, B), ADC (1-4) or channel (0-7) out of range for {', '.join(bad)}")
    on_channel: dict[int, list[int]] = {}
    for i, c in enumerate(out):
        on_channel.setdefault(c.raw, []).append(i)
    shared = [f"{out[taps[0]].board}{out[taps[0]].adc} ch{out[taps[0]].channel}: "
              + " and ".join(TAP_COLUMNS[i] for i in taps) for taps in on_channel.values() if len(taps) > 1]
    if shared:
        raise ValueError(f"{path.name}: two taps on one sensor channel ({'; '.join(shared)})")
    return out


def tap_index() -> NDArray[np.int64]:
    """Column of each tap among the 64 raw channels, from the tap map."""
    return np.array([c.raw for c in tap_channels()], dtype=np.int64)


def raw_means(frame: pl.DataFrame | None) -> NDArray[np.float64] | None:
    """The mean raw code of every channel over a taps frame (None if empty)."""
    if frame is None or frame.is_empty():
        return None
    return frame.select(RAW_COLUMNS).to_numpy().astype(np.float64).mean(axis=0)


@dataclass(frozen=True)
class TapZero:
    """A wind-off zero: every channel's mean voltage over ZERO_S with the tunnel off."""
    volts: tuple[float, ...]  # N_RAW
    time: str  # local time it was taken, ISO
    frames: int

    def save(self, path: Path) -> None:
        atomic_write_text(path, json.dumps({"time": self.time, "frames": self.frames, "volts": list(self.volts)},
                                           indent=1))

    @staticmethod
    def load(path: Path) -> TapZero | None:
        if not path.is_file():
            return None
        data = json.loads(path.read_text())
        if len(data["volts"]) != N_RAW:
            return None
        return TapZero(volts=tuple(float(v) for v in data["volts"]), time=str(data["time"]), frames=int(data["frames"]))

    @staticmethod
    def from_raw(raw: NDArray[np.float64]) -> TapZero:
        """From raw frames (n, N_RAW)."""
        return TapZero(volts=tuple((raw.mean(axis=0) * VOLTS_PER_CODE).tolist()),
                       time=datetime.now().isoformat(timespec="seconds"), frames=len(raw))


class TapCalibration:
    """Raw codes -> volts above the zero -> tap pressures [Pa]."""

    def __init__(self, zero: TapZero | None) -> None:
        self.zero = zero
        self._zero_v = np.zeros(N_RAW) if zero is None else np.asarray(zero.volts)
        self._taps = tap_index()

    def volts(self, raw: NDArray[np.float64]) -> NDArray[np.float64]:
        """Every channel's voltage above its zero (the raw voltage while there is none) [V]; raw (..., N_RAW)."""
        return raw * VOLTS_PER_CODE - self._zero_v

    def working(self, raw: NDArray[np.float64]) -> NDArray[np.bool_]:
        """Which taps read on-scale (n_taps,): an off-scale channel is a broken or unplugged sensor. raw (N_RAW,)."""
        return np.abs(raw[self._taps]) < OFF_SCALE_FRACTION * ADC_FULL_SCALE

    def pascals(self, raw: NDArray[np.float64]) -> NDArray[np.float64]:
        """The taps in layout order [Pa]; raw (..., N_RAW) -> (..., n_taps). Without a zero the sensor offsets
        (several mV, kPa) swamp the reading."""
        return self.volts(raw)[..., self._taps] / CONFIG.rig.tap_sensitivity_v_per_pa


def raw_from_pascals(p: NDArray[np.float64]) -> NDArray[np.int32]:
    """The codes a perfect, zero-offset sensor would give: the mock PCB's frames. p (n, n_taps) -> (n, N_RAW)."""
    raw = np.zeros((len(p), N_RAW), dtype=np.float64)
    raw[:, tap_index()] = p * CONFIG.rig.tap_sensitivity_v_per_pa / VOLTS_PER_CODE
    return np.clip(np.round(raw), -ADC_FULL_SCALE - 1, ADC_FULL_SCALE).astype(np.int32)
