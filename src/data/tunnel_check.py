"""Quick checks of one recorded tunnel run: is the data good enough to keep, or does the run need a retake?

    python -m src.data.tunnel_check B13         print the checks of B13 (the Run Check tab shows them with plots)

Everything comes from the run's slice of the continuous streams (src/data/tunnel.py). A check is ok (True), a
problem (False), or not applicable (None: e.g. no stand with the stand off). Thresholds are module constants.
"""

import argparse
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from src.config import CONFIG, RigParams
from src.data.tunnel import meta, run_stream, segments, steady_points
from src.hw.tunnel.day import DayPaths
from src.hw.tunnel.loadcell import BRIDGE_COLUMNS, LOAD_COLUMNS
from src.hw.tunnel.taps import ADC_FULL_SCALE, RAW_COLUMNS, TAP_COLUMNS, day_tap_map, design_tap_map

MARGIN_S: float = 2.0  # stream data kept either side of the run, to see its start and end
STREAM_GAP_S: dict[str, float] = {"pcb": 0.1, "taps": 0.1, "daq": 0.05, "stand": 0.25}  # longer silences are reported
TICK_LATE_MS: float = 1.0  # a tick served later than this counts as late
PULSE_TOL_US: int = 2  # the PCB's output pulse may differ from the commanded one by rounding only
ALPHA_TOL_DEG: float = 0.2  # measured alpha within this of its target during holds
FLAT_STD: float = 1e-6  # a channel with less spread than this over the run is stuck
ZERO_MAX_AGE_MIN: float = 30.0  # a tap zero older than this at the run's start: re-zero (offsets drift)


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool | None  # None: not applicable
    detail: str


@dataclass
class RunCheck:
    run: str
    meta: dict[str, Any]
    segments: pl.DataFrame
    steady: pl.DataFrame
    t0: float  # run start on the session clock: plots use t - t0
    streams: dict[str, pl.DataFrame] = field(default_factory=dict)  # tick, pcb, taps, daq, stand (those recorded)
    dead_taps: list[int] = field(default_factory=list)  # taps off-scale during the run (index into TAP_COLUMNS)
    checks: list[Check] = field(default_factory=list)


def _max_gap(t: pl.Series) -> float:
    return float(t.diff().max() or 0.0) if t.len() > 1 else math.inf  # type: ignore[arg-type]


def _rig(m: dict[str, Any]) -> RigParams:
    """The rig as the run was recorded (its meta), so the pulse check uses the calibration of the day."""
    try:
        return RigParams.model_validate(m["rig_params"])
    except Exception:
        return CONFIG.rig


def check_run(paths: DayPaths, run: str) -> RunCheck:
    m = meta(paths, run)
    result = RunCheck(run=run, meta=m, segments=segments(paths, run), steady=steady_points(paths, run),
                      t0=float(m["t_start"]))
    for name in ("tick", "pcb", "taps", "daq", "stand"):
        try:
            frame = run_stream(paths, run, name, MARGIN_S).collect().sort("t")
        except Exception:  # no files of that stream in the session: the device was off
            continue
        if frame.height:
            result.streams[name] = frame
    add = result.checks.append
    segs = result.segments
    duration = float(m["t_end"]) - float(m["t_start"])  # type: ignore[arg-type]

    # --- the run itself ---
    add(Check("Run finished", m["status"] == "complete", f"{m['status']}, {duration:.0f} s"))
    complete = segs.filter(pl.col("status") == "complete").height
    skipped = segs.filter(pl.col("status") == "skipped").height
    add(Check("Points complete", complete == m["n_segments"],
              f"{complete} of {m['n_segments']} ({skipped} skipped)"))
    resettles = int(segs["resettles"].sum() or 0)
    add(Check("Re-settles", resettles == 0,
              f"{resettles} (a hold was broken by movement or a dropout and restarted)" if resettles else "none"))

    # --- timing ---
    tick = result.streams.get("tick")
    if tick is not None:
        inside = tick.filter(pl.col("run") == run)
        dt = inside["t"].diff().drop_nulls()
        rate = 1 / float(dt.mean()) if dt.len() else 0.0  # type: ignore[arg-type]
        late = int((inside["late_ms"] > TICK_LATE_MS).sum())
        gap = float(dt.max() or 0.0) * 1000  # type: ignore[arg-type]
        add(Check("Control tick", rate > 95 and gap < 50,
                  f"{rate:.1f} Hz, worst gap {gap:.0f} ms, {late} ticks late (> {TICK_LATE_MS:g} ms)"))
    for name, limit in STREAM_GAP_S.items():
        frame = result.streams.get(name)
        if frame is None:
            add(Check(f"{name} stream", None, "not recorded (off)"))
            continue
        inside = frame.filter(pl.col("t").is_between(result.t0, result.t0 + duration))
        gap = _max_gap(inside["t"])
        add(Check(f"{name} stream", gap <= limit,
                  f"{inside.height / max(duration, 1e-9):.0f} rows/s, worst gap {gap * 1000:.0f} ms"))

    # --- PCB: watchdog and the pulses it really output ---
    pcb = result.streams.get("pcb")
    if pcb is not None and "watchdog_trips" in pcb.columns:
        inside = pcb.filter(pl.col("run") == run)
        trips = int(inside["watchdog_trips"].max() - inside["watchdog_trips"].min()) if inside.height else 0
        off = int((~inside["enabled"]).sum()) if inside.height else 0
        expect_trips = bool((segs["mode"] == "stop_commands").any()) if "mode" in segs.columns else False
        add(Check("PCB watchdog", trips == 0 or expect_trips,
                  f"{trips} trips during the run{' (expected: this run tests it)' if expect_trips else ''}"
                  f"{f', outputs off in {off} status lines' if off else ''}"))
        if tick is not None:
            add(_pulse_check(tick, inside, _rig(m)))

    # --- alpha ---
    if tick is not None and tick["alpha"].is_not_null().any():
        held = tick.filter(pl.col("steady"), pl.col("run") == run)
        error = (held["alpha"] - held["alpha_target"]).abs().max() if held.height else None
        add(Check("Alpha in holds", error is not None and float(error) <= ALPHA_TOL_DEG,  # type: ignore[arg-type]
                  "no holds" if error is None else f"worst {float(error):.2f} deg from target"))  # type: ignore[arg-type]
    else:
        add(Check("Alpha in holds", None, "stand off: alpha set by hand"))

    # --- sensor channels ---
    taps = result.streams.get("taps")
    if taps is not None:
        check, result.dead_taps = _taps_check(taps.filter(pl.col("run") == run), *_run_tap_map(paths, m))
        add(check)
        add(_zero_check(m))
    else:
        add(Check("Taps", None, "no pressure frames recorded"))
    daq = result.streams.get("daq")
    if daq is not None:
        # the real DAQ records the bridges' volts (lc_*), the mock its loads straight away
        columns = [c for c in (*BRIDGE_COLUMNS, *LOAD_COLUMNS) if c in daq.columns]
        inside = daq.filter(pl.col("run") == run).select(columns)
        bad_values = [c for c in columns if inside[c].is_null().any() or inside[c].is_nan().any()]
        flat = [c for c in columns if float(inside[c].std() or 0.0) < FLAT_STD]  # type: ignore[arg-type]
        problems = ([f"empty or NaN: {', '.join(bad_values)}"] if bad_values else []) + \
                   ([f"flat (stuck?): {', '.join(flat)}"] if flat else [])
        add(Check("Load cell outputs", not problems, "; ".join(problems) or f"{len(columns)} outputs all live"))
        if any(c in daq.columns for c in BRIDGE_COLUMNS):
            add(_loadcell_check(m))
    return result


def _loadcell_check(m: dict[str, Any]) -> Check:
    """The run's loads could be worked out: the day's setup had the calibration and centre, and a tare was in use
    (taken before the run; ZERO_MAX_AGE_MIN old at most, as the bridges drift too)."""
    loadcell = m.get("loadcell") or {}
    setup, tare = loadcell.get("setup") or {}, loadcell.get("tare")
    missing = [what for what, ok in (("the calibration matrix", setup.get("calibration")),
                                     ("the load cell's centre", setup.get("centre_m")), ("a tare", tare)) if not ok]
    if missing:
        return Check("Load cell tare", False, f"no loads: {', '.join(missing)} (daq.json, a tare run; the volts are "
                                              "kept: work them out after)")
    taken = datetime.fromisoformat(str(tare["time"]))
    age_min = (datetime.fromisoformat(str(m["start_time"])) - taken).total_seconds() / 60
    return Check("Load cell tare", 0 <= age_min <= ZERO_MAX_AGE_MIN,
                 f"from {tare['run']}, {age_min:.0f} min before the run, over {len(tare['alpha_deg'])} alphas"
                 + (f" (over {ZERO_MAX_AGE_MIN:g} min: tare again)" if age_min > ZERO_MAX_AGE_MIN else ""))


def _run_tap_map(paths: DayPaths, m: dict[str, Any]) -> tuple[list[int], list[str]]:
    """Where each tap was read in the run (its raw channel, and how it is written): the map in its meta.json, else
    (runs recorded before it was kept) the day's, else the design master's."""
    kept = m.get("tap_map")
    if kept:
        return list(kept["raw"]), list(kept["channels"])
    try:
        tap_map = day_tap_map(paths)
    except (OSError, ValueError, KeyError):
        tap_map = design_tap_map()
    return tap_map.index.tolist(), [str(c) for c in tap_map.channels]


def _taps_check(taps: pl.DataFrame, raw_channels: list[int], channels: list[str]) -> tuple[Check, list[int]]:
    """The 48 tap channels over the run: none off-scale or stuck, no frames lost, no CRC errors. Also returns the
    taps that read off-scale (a broken or unplugged sensor: plots leave them out)."""
    if taps.is_empty():
        return Check("Taps", False, "no pressure frames during the run"), []
    columns = [RAW_COLUMNS[c] for c in raw_channels]
    raw = taps.select(columns)
    off_scale = [i for i, c in enumerate(columns) if int(raw[c].abs().max() or 0) >= ADC_FULL_SCALE]  # type: ignore[arg-type]
    flat = [i for i, c in enumerate(columns) if float(raw[c].std() or 0.0) == 0.0 and i not in off_scale]  # type: ignore[arg-type]
    lost = int((taps["frame"].cast(pl.Int64).diff().drop_nulls() - 1).sum())
    crc = int(taps["crc_errors"].max() - taps["crc_errors"].min())  # type: ignore[operator]

    def names(taps: list[int]) -> str:
        return ", ".join(f"{TAP_COLUMNS[i]} ({channels[i]})" for i in taps)

    problems = ([f"off-scale: {names(off_scale)}"] if off_scale else []) + \
               ([f"stuck: {names(flat)}"] if flat else []) + \
               ([f"{lost} frames lost"] if lost else []) + ([f"{crc} CRC errors"] if crc else [])
    return Check("Taps", not problems, "; ".join(problems) or f"{len(columns)} taps live, no frames lost"), off_scale


def _zero_check(m: dict[str, Any]) -> Check:
    """The run had a wind-off zero (else its tick pressures are empty), taken at most ZERO_MAX_AGE_MIN before it
    (sensor offsets drift with temperature)."""
    zero = m.get("tap_zero")
    if not zero:
        return Check("Tap zero", False, "not zeroed: no tick pressures (the raw frames are kept: zero in post)")
    taken = datetime.fromisoformat(zero["time"]).astimezone()  # local time, as the recorder wrote it
    age_min = (datetime.fromisoformat(str(m["start_time"])) - taken).total_seconds() / 60
    return Check("Tap zero", age_min <= ZERO_MAX_AGE_MIN,
                 f"taken {age_min:.0f} min before the run" + (f" (over {ZERO_MAX_AGE_MIN:g}: zero again between runs)"
                                                              if age_min > ZERO_MAX_AGE_MIN else ""))


def _pulse_check(tick: pl.DataFrame, pcb: pl.DataFrame, rig: RigParams) -> Check:
    """In steady holds, the pulse the PCB reported on each header against the one the tick's commands map to."""
    # A status line carries a command sent a tick or two before it arrived: only compare lines whose last few ticks
    # were all steady, so the edges of a hold (the next ramp already sent) do not count.
    settled = pl.col("steady") & pl.col("steady").shift(1) & pl.col("steady").shift(2) & pl.col("steady").shift(3)
    ticks = tick.select("t", settled.fill_null(False).alias("settled"), *[f"cmd_{k:02d}" for k in range(rig.n_surfaces)])
    if not ticks["settled"].any() or pcb.is_empty():
        return Check("PCB output = command", None, "no steady holds to compare")
    joined = (pcb.join_asof(ticks, on="t", strategy="backward", tolerance=0.05)
              .filter(pl.col("settled").fill_null(False)))
    if joined.is_empty():
        return Check("PCB output = command", None, "no PCB status lines inside the holds")
    rows = joined.select(f"cmd_{k:02d}" for k in range(rig.n_surfaces)).rows()
    pulses = {row: rig.servo_us(list(row)) for row in set(rows)}  # holds repeat one command: map each once
    commanded = np.array([pulses[row] for row in rows])
    reported = joined.select(f"us_{k:02d}" for k in range(rig.n_surfaces)).to_numpy().astype(float)
    error = np.abs(reported - commanded).max(axis=0)
    worst = int(error.argmax())
    return Check("PCB output = command", float(error.max()) <= PULSE_TOL_US,
                 f"worst {error.max():.0f} us on header S{worst + 1} over {len(joined)} status lines in holds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quick checks of a recorded tunnel run.")
    parser.add_argument("run")
    parser.add_argument("--day", type=Path, default=DayPaths().root)
    args = parser.parse_args()
    result = check_run(DayPaths(args.day), args.run)
    for c in result.checks:
        mark = "  -  " if c.ok is None else " ok  " if c.ok else "FAIL "
        print(f"{mark}{c.name:24} {c.detail}")
