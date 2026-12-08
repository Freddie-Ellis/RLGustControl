"""The 48 tap pressures: the PCB's pressure frames, as recorded, and their calibration to pascals.

The PCB (firmware src/hw/pcb) streams every ADC conversion as a line

    P,<frame>,<us>,<adcs_ok>,<crc_errors>,<missed>,<dropped>,<n0>,...,<n63>

with the raw 24-bit codes of all 64 ADC channels (8 ADS131M08, 8 channels each). They are recorded raw, in the taps
stream (RAW_COLUMNS), and calibrated on the PC, where calibration is easy to change (board guide, section 6):

    V = n * ADC_VREF_V / (ADC_GAIN * 2^23)            the bridge voltage
    p = s (V - V0) / S                                  V0 the channel's wind-off zero, S = tap_sensitivity_v_per_pa,
                                                        s = -1 on the even channels (REVERSED_CHANNELS), else +1

The 48 taps are the channels the day's tap map gives them: the Tap map tab of the day workbook (<day>/<day>.xlsx,
`day_tap_map`), which the recorder, the live contour and Run Check all read, so a channel changed there on the day is
followed everywhere (each run's meta.json keeps the map it was recorded with). That tab is written from the design
master, TAP_MAP_FILE (src/hw/tunnel/tap_map.py --write). Tap n (tap_nn, n = 1..48) is the tap with n written next to
it on the model; arrays of taps hold tap n at index n - 1 (TAP_COLUMNS). V0 comes from a wind-off zero (TapZero, the
Wind Tunnel tab's Zero taps), saved with the day so a restarted recorder keeps it.
"""

import json
import re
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
from src.hw.tunnel.day import DayPaths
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
DAY_TAP_SHEET: str = "Tap map"  # the day workbook's tab the recorder and the UI read the taps from
SKINS: dict[str, int] = {"upper": 0, "lower": 1}  # cfd_taps UPPER, LOWER
N_ADCS: int = 8
ADC_CHANNELS: int = 8
N_RAW: int = N_ADCS * ADC_CHANNELS
ADC_GAIN: int = 32  # set in the firmware (GAIN_32_ALL): +-39 mV input range
ADC_VREF_V: float = 1.25  # the sensor boards' external reference, half the 2.5 V excitation
ADC_FULL_SCALE: int = 2**23 - 1  # a channel at +-this is off-scale (nothing attached, or a broken sensor)
OFF_SCALE_FRACTION: float = 0.99  # a mean beyond this fraction of full scale counts as off-scale
# A tap marked broken by hand: its Responds cell in the day workbook's Tap map tab (a tap that drifts, say). It is
# drawn as broken and left out of the mean, like an off-scale one; its raw channel is still recorded
BROKEN_MARKS: frozenset[str] = frozenset({"no", "broken", "x", "✗", "✘", "☒"})
VOLTS_PER_CODE: float = ADC_VREF_V / (ADC_GAIN * 2**23)
# Channels whose bridge reaches the ADC the other way round (its + and - outputs swapped), on every ADC of both
# boards: a pressure rise reads negative there. Seen in the wind-off offsets (alternating + - + - + - over
# channels 1-6, 6 Dec 2026) and wind on (8 Dec 2026, runs B4-B8: every mirror pair read equal and opposite, the
# even channel the wrong way for upper-skin suction and lower-skin pressure; with these flipped, 20 of 24 pairs
# agree, the other four under 10 Pa). TODO: confirm by blowing on an odd and an even channel's tap (both read +)
REVERSED_CHANNELS: frozenset[int] = frozenset({2, 4, 6})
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
    def sign(self) -> int:
        """-1 where the bridge is wired the other way round (REVERSED_CHANNELS), else +1."""
        return -1 if self.channel in REVERSED_CHANNELS else 1

    @property
    def raw(self) -> int:
        """Its column among the 64 raw channels (RAW_COLUMNS): 8 * (board B: 4, + adc - 1) + channel."""
        return ADC_CHANNELS * ((4 if self.board == "B" else 0) + self.adc - 1) + self.channel

    def __str__(self) -> str:
        return f"{self.board}{self.adc} ch{self.channel}" + ("" if self.confirmed else " (provisional)")

    @staticmethod
    def parse(text: str) -> TapChannel:
        """From the way it is written, e.g. "A1 ch6" (board, ADC, channel)."""
        found = re.fullmatch(r"\s*([AB])\s*(\d)\s*ch\s*(\d)\s*(\(provisional\))?\s*", text or "", flags=re.I)
        if found is None:
            raise ValueError(f"{text!r} is not a sensor channel (written like 'A1 ch6')")
        return TapChannel(board=found.group(1).upper(), adc=int(found.group(2)), channel=int(found.group(3)),
                          confirmed=found.group(4) is None)


def _check_channels(channels: tuple[TapChannel, ...], source: str) -> None:
    """Every board, ADC and channel in range, and no two taps on one channel."""
    bad = [TAP_COLUMNS[i] for i, c in enumerate(channels)
           if c.board not in "AB" or not 1 <= c.adc <= 4 or not 0 <= c.channel < ADC_CHANNELS]
    if bad:
        raise ValueError(f"{source}: board (A, B), ADC (1-4) or channel (0-7) out of range for {', '.join(bad)}")
    on_channel: dict[int, list[int]] = {}
    for i, c in enumerate(channels):
        on_channel.setdefault(c.raw, []).append(i)
    shared = [f"{channels[taps[0]]}: " + " and ".join(TAP_COLUMNS[i] for i in taps)
              for taps in on_channel.values() if len(taps) > 1]
    if shared:
        raise ValueError(f"{source}: two taps on one sensor channel ({'; '.join(shared)})")


def _by_number(rows: list[list[str | None]], at: int, source: str) -> list[list[str | None]]:
    """The rows of taps 1..n_taps in order, from a sheet's tap number column."""
    by_tap = {int(float(str(r[at]))): r for r in rows if r[at] not in (None, "")}
    numbers = list(range(1, CONFIG.rig.n_taps + 1))
    if sorted(by_tap) != numbers:
        raise ValueError(f"{source} must number its taps 1..{CONFIG.rig.n_taps}, as on the model")
    return [by_tap[n] for n in numbers]


@cache
def tap_channels(path: Path = TAP_MAP_FILE) -> tuple[TapChannel, ...]:
    """The design master's channels (tap n at index n - 1): TAP_MAP_FILE's board, ADC, channel and mapping columns.
    What a day workbook's Tap map is written from; the recorder and the UI read the day's (`day_tap_map`)."""
    headers, rows = read_sheet(path, TAP_MAP_SHEET)
    at = {name: headers.index(name) for name in ("order", "board", "ADC", "channel", "mapping")}
    out = tuple(TapChannel(board=str(r[at["board"]]).strip(), adc=int(float(str(r[at["ADC"]]))),
                           channel=int(float(str(r[at["channel"]]))),
                           confirmed=str(r[at["mapping"]] or "").strip().lower() == "confirmed")
                for r in _by_number(rows, at["order"], path.name))
    _check_channels(out, path.name)
    return out


def tap_index() -> NDArray[np.int64]:
    """Column of each tap among the 64 raw channels, from the design master (the mock PCB writes its frames so)."""
    return np.array([c.raw for c in tap_channels()], dtype=np.int64)


@dataclass(frozen=True)
class TapMap:
    """The taps as a day workbook's Tap map tab gives them, tap n at index n - 1: where each is read, where it is (CFD
    axes [m]: x aft, y right), its skin (SKINS) and group."""
    source: str  # the workbook it was read from
    channels: tuple[TapChannel, ...]
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    surface: NDArray[np.int64]
    group: tuple[str, ...]
    broken: tuple[bool, ...] = ()  # marked broken by hand (the Responds column); empty: none

    @property
    def index(self) -> NDArray[np.int64]:
        """Column of each tap among the 64 raw channels."""
        return np.array([c.raw for c in self.channels], dtype=np.int64)

    @property
    def labels(self) -> tuple[str, ...]:
        """Each tap's short label: wing, skin, group and where it is read, e.g. "left upper LEV, A1 ch6"."""
        skin = {v: k for k, v in SKINS.items()}
        return tuple(f"{'left' if y < 0 else 'right'} {skin[int(s)]} {g}, {c.board}{c.adc} ch{c.channel}"
                     for y, s, g, c in zip(self.y, self.surface, self.group, self.channels, strict=True))

    @property
    def signs(self) -> NDArray[np.float64]:
        """Each tap's sign (n_taps,): -1 on a reversed channel (REVERSED_CHANNELS)."""
        return np.array([c.sign for c in self.channels], dtype=np.float64)

    @property
    def marked_ok(self) -> NDArray[np.bool_]:
        """False for a tap marked broken by hand (n_taps,)."""
        return np.array([not b for b in self.broken] if self.broken else [True] * len(self.channels))

    def summary(self) -> dict[str, Any]:
        """What a run's meta.json keeps: where it came from, each tap's channel and the taps marked broken."""
        return {"source": self.source, "channels": [str(c) for c in self.channels],
                "raw": self.index.tolist(), "broken": [n + 1 for n, b in enumerate(self.broken) if b]}


@cache
def _read_tap_map(workbook: Path, _modified: float) -> TapMap:
    headers, rows = read_sheet(workbook, DAY_TAP_SHEET)
    names = ("Tap (order)", "Group", "Skin", "x CFD (mm)", "y CFD (mm)", "DAQ channel")
    missing = [n for n in names if n not in headers]
    if missing:
        raise ValueError(f"{workbook.name}, tab {DAY_TAP_SHEET!r}, has no column {', '.join(missing)}: write it with "
                         f"python -m src.hw.tunnel.tap_map --write")
    at = {n: headers.index(n) for n in names}
    taps = _by_number(rows, at["Tap (order)"], f"{workbook.name} ({DAY_TAP_SHEET})")
    try:
        channels = tuple(TapChannel.parse(str(r[at["DAQ channel"]] or "")) for r in taps)
    except ValueError as error:
        raise ValueError(f"{workbook.name} ({DAY_TAP_SHEET}): {error}") from None
    _check_channels(channels, f"{workbook.name} ({DAY_TAP_SHEET})")
    return TapMap(source=str(workbook), channels=channels,
                  x=np.array([float(str(r[at["x CFD (mm)"]])) / 1e3 for r in taps]),
                  y=np.array([float(str(r[at["y CFD (mm)"]])) / 1e3 for r in taps]),
                  surface=np.array([SKINS[str(r[at["Skin"]]).strip().lower()] for r in taps], dtype=np.int64),
                  group=tuple(str(r[at["Group"]] or "").strip() for r in taps),
                  broken=tuple(str(r[headers.index("Responds")] or "").strip().lower() in BROKEN_MARKS
                               if "Responds" in headers else False for r in taps))


def read_tap_map(workbook: Path) -> TapMap:
    """The Tap map tab of a day workbook (read again whenever the file changes)."""
    return _read_tap_map(workbook, workbook.stat().st_mtime)


def day_tap_map(paths: DayPaths) -> TapMap:
    """The day's tap map: the Tap map tab of <day>/<day>.xlsx."""
    return read_tap_map(paths.plan_file)


@cache
def design_tap_map(layout: Path = TAP_LAYOUT_FILE) -> TapMap:
    """The design master's map (TAP_MAP_FILE's channels, the layout in use's positions): what a day workbook's Tap
    map is written from; only used directly when a day has none."""
    taps = pl.read_parquet(layout).sort("order")
    return TapMap(source=str(TAP_MAP_FILE), channels=tap_channels(), x=taps["x"].to_numpy().astype(np.float64),
                  y=taps["y"].to_numpy().astype(np.float64), surface=taps["surface"].to_numpy().astype(np.int64),
                  group=tuple(taps["group"].to_list()))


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
    """Raw codes -> volts above the zero -> tap pressures [Pa], the taps read where `tap_map` says."""

    def __init__(self, zero: TapZero | None, tap_map: TapMap) -> None:
        self.zero, self.tap_map = zero, tap_map
        self._zero_v = np.zeros(N_RAW) if zero is None else np.asarray(zero.volts)
        self._taps = tap_map.index

    def volts(self, raw: NDArray[np.float64]) -> NDArray[np.float64]:
        """Every channel's voltage above its zero (the raw voltage while there is none) [V]; raw (..., N_RAW)."""
        return raw * VOLTS_PER_CODE - self._zero_v

    def working(self, raw: NDArray[np.float64]) -> NDArray[np.bool_]:
        """Which taps are working (n_taps,): on-scale (an off-scale channel is a broken or unplugged sensor) and not
        marked broken in the Tap map tab (e.g. one that drifts). raw (N_RAW,)."""
        return (np.abs(raw[self._taps]) < OFF_SCALE_FRACTION * ADC_FULL_SCALE) & self.tap_map.marked_ok

    def pascals(self, raw: NDArray[np.float64]) -> NDArray[np.float64]:
        """The taps in layout order [Pa]; raw (..., N_RAW) -> (..., n_taps). Without a zero the sensor offsets
        (several mV, kPa) swamp the reading."""
        return self.volts(raw)[..., self._taps] * self.tap_map.signs / CONFIG.rig.tap_sensitivity_v_per_pa


def raw_from_pascals(p: NDArray[np.float64]) -> NDArray[np.int32]:
    """The codes a perfect, zero-offset sensor would give: the mock PCB's frames. p (n, n_taps) -> (n, N_RAW)."""
    raw = np.zeros((len(p), N_RAW), dtype=np.float64)
    signs = np.array([c.sign for c in tap_channels()], dtype=np.float64)  # wired as the real boards are
    raw[:, tap_index()] = p * signs * CONFIG.rig.tap_sensitivity_v_per_pa / VOLTS_PER_CODE
    return np.clip(np.round(raw), -ADC_FULL_SCALE - 1, ADC_FULL_SCALE).astype(np.int32)
