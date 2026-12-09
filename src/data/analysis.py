"""What the Analysis tab plots: any recorded runs of a tunnel day as one table, from one of SOURCES.

    tick     every 100 Hz tick of each run (alpha, commands, q, loads, coefficients, tap pressures, ...), with the
             post-processed loads (src/hw/tunnel/postpro.py: the tunnel log's q, the time-blended tare) and tap
             pressures (one sign convention for every run) in place of the live ones wherever a run has them
             (data/<run>/loads_tick.parquet, taps_tick.parquet), and the tunnel log's columns
    steady   one row per steady hold (data/steady_coefficients.parquet, from postpro): polars, coefficient curves
    daq      the load cell's raw volts at the DAQ's full rate (1 kHz)

Every table has a `run` column; the time sources also t_run, seconds from the run's start (the natural x). The
`deg_moved` and `surface_moved` (with_moved) give each row's one deflected surface and its angle: every
single-surface sweep on one x axis, for control authority (the Analysis tab groups by surface_moved).
The per-surface columns are named by surface (cmd_00 -> cmd_wingtip_r; also target_ and deg_), and a surface stuck
that day (<day>/stuck_surfaces.json, postpro.apply_stuck) reads as the angle it held.

`contour_grid` puts scattered points (x, y, z: a coefficient against alpha and a deflection, say) on a grid for a 2D
contour: a Gaussian-weighted mean of the points near each cell, and empty where no point is near (nothing is made up
away from the data).
"""

import re
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from src.config import CONFIG
from src.data.tunnel import meta, run_stream
from src.hw.tunnel.day import DayPaths
from src.hw.tunnel.plan import load_run_matrix
from src.hw.tunnel.taps import (
    ADC_FULL_SCALE,
    OFF_SCALE_FRACTION,
    TAP_COLUMNS,
    VOLTS_PER_CODE,
    TapZero,
    day_tap_map,
)
from src.hw.tunnel.postpro import STEADY_FILE, TAPS_FILE, apply_stuck, read_flags, read_stuck

SOURCES: dict[str, str] = {
    "tick": "per tick, 100 Hz (post-processed loads where the run has them)",
    "steady": "steady holds (post-processed: run postpro first)",
    "daq": "load cell volts, full rate",
}
TIME: str = "t_run"  # seconds from the run's start
POST_FILE: str = "loads_tick.parquet"  # a run's post-processed loads (in data/<run>/)
CONTOUR_CELLS: int = 80  # contour_grid: cells along each axis
CONTOUR_MAX_POINTS: int = 3000  # ... more than this are averaged in bins first (memory: cells^2 x points)
CONTOUR_REACH: float = 0.08  # ... a cell is filled only if a point is within this share of each axis's span
MOVED_DEG: float = 0.5  # with_moved: a surface deflected by more than this counts as moved
NEUTRAL, SEVERAL = "neutral", "several"  # with_moved's surface_moved when none or more than one moved
NAME_CHARS: int = 42  # a run's test name in the run lists, cut to this
GAP_S: float = 0.25  # a line over time breaks where consecutive points are further apart than this (a real gap)


def load(paths: DayPaths, source: str, runs: list[str], steady_only: bool = False) -> pl.DataFrame:
    """The runs' rows from `source` as one table (columns a run lacks are null); `steady_only` keeps the steady hold
    rows of the time sources."""
    if source == "steady":
        file = paths.data_dir / STEADY_FILE
        if not file.is_file():
            return pl.DataFrame()
        return _named(with_moved(pl.read_parquet(file).filter(pl.col("run").is_in(runs)), "deg"))
    frames = [_run_rows(paths, source, run, steady_only) for run in runs]
    frames = [f for f in frames if f.height]
    if not frames:
        return pl.DataFrame()
    return _named(with_moved(apply_stuck(pl.concat(frames, how="diagonal_relaxed"), read_stuck(paths)), "cmd"))


def with_moved(frame: pl.DataFrame, prefix: str) -> pl.DataFrame:
    """Two columns for control authority: `surface_moved`, the one surface deflected in the row (its `prefix`_kk
    column: deg_ for the steady holds' set angles, cmd_ for the ticks' commands) and `deg_moved`, its angle.
    No surface deflected: "neutral" at 0 (every surface's sweep goes through it); more than one: "several", null."""
    names = CONFIG.rig.surface_names
    columns = [f"{prefix}_{k:02d}" for k in range(len(names)) if f"{prefix}_{k:02d}" in frame.columns]
    if not columns:
        return frame
    moved = [pl.col(c).abs() > MOVED_DEG for c in columns]
    count = pl.sum_horizontal(moved)
    which = pl.coalesce([pl.when(m).then(pl.lit(names[int(c[-2:])])) for m, c in zip(moved, columns, strict=True)])
    angle = pl.coalesce([pl.when(m).then(pl.col(c)) for m, c in zip(moved, columns, strict=True)])
    return frame.with_columns(
        surface_moved=pl.when(count == 0).then(pl.lit(NEUTRAL)).when(count == 1).then(which)
        .otherwise(pl.lit(SEVERAL)),
        deg_moved=pl.when(count == 0).then(0.0).when(count == 1).then(angle).otherwise(None).cast(pl.Float64),
    )


def _named(frame: pl.DataFrame) -> pl.DataFrame:
    """cmd_00, target_00, deg_00 ... named by surface: cmd_wingtip_r, ..."""
    names = CONFIG.rig.surface_names
    rename = {}
    for c in frame.columns:
        match = re.fullmatch(r"(cmd|target|deg)_(\d\d)", c)
        if match and int(match.group(2)) < len(names):
            rename[c] = f"{match.group(1)}_{names[int(match.group(2))]}"
    return frame.rename(rename)


def _run_rows(paths: DayPaths, source: str, run: str, steady_only: bool) -> pl.DataFrame:
    m = meta(paths, run)
    rows = run_stream(paths, run, source, margin_s=0.0).collect()
    if steady_only and "steady" in rows.columns:
        rows = rows.filter(pl.col("steady"))
    if rows.is_empty():
        return rows
    if source == "tick":  # the post-processed loads and tap pressures replace the live ones
        for post in (paths.run_dir(run) / POST_FILE, paths.run_dir(run) / TAPS_FILE):
            if post.is_file():
                fixed = pl.read_parquet(post)
                rows = rows.drop([c for c in fixed.columns if c != "t" and c in rows.columns]).join(fixed, on="t",
                                                                                                     how="left")
    return rows.with_columns(run=pl.lit(run), t_run=pl.col("t") - float(m["t_start"]))  # type: ignore[arg-type]


# the column pickers' groups, in order: (name, test on the column name); a column goes in the first that matches
COLUMN_GROUPS: list[tuple[str, re.Pattern[str]]] = [
    ("Coefficients", re.compile(r"C_[A-Za-z]+")),
    ("Loads", re.compile(r"(f[xyz]|m[xyz]|lift|drag|weight_n)")),
    ("Forces in tunnel axes, untared", re.compile(r"f[xyz]_tunnel")),
    ("Time and alpha", re.compile(r"(t_run|t|tick|alpha.*|segment|steady|late_ms|n)")),
    ("Surface moved", re.compile(r"(deg_moved)")),
    ("Tunnel and air", re.compile(r"(q|tunnel_.*|temp_c)")),
    ("Surface commands", re.compile(r"cmd_.*")),
    ("Surface targets and set angles", re.compile(r"(target|deg)_.*")),
    ("Tap pressures", re.compile(r"tap_\d+")),
    ("Load cell volts", re.compile(r"lc_\d")),
]
OTHER_GROUP = "Other"


def column_group(column: str) -> str:
    """The picker group a column goes in (COLUMN_GROUPS; OTHER_GROUP if none)."""
    return next((name for name, test in COLUMN_GROUPS if test.fullmatch(column)), OTHER_GROUP)


def grouped_columns(columns: list[str]) -> list[tuple[str, list[str]]]:
    """The columns by picker group, in COLUMN_GROUPS order (then Other), each keeping the columns' order; empty
    groups left out."""
    order = [name for name, _ in COLUMN_GROUPS] + [OTHER_GROUP]
    groups: dict[str, list[str]] = {name: [] for name in order}
    for column in columns:
        groups[column_group(column)].append(column)
    return [(name, groups[name]) for name in order if groups[name]]


def numeric_columns(frame: pl.DataFrame) -> list[str]:
    """The columns that can go on an axis, the time first."""
    columns = [c for c, dtype in frame.schema.items() if dtype.is_numeric() or dtype == pl.Boolean]
    return sorted(columns, key=lambda c: (c != TIME, c not in ("t", "alpha", "alpha_model"), columns.index(c)))


def xy(frame: pl.DataFrame, x: str, y: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One run's (x, y) where both are known, in x order for time, and `joined` (1: draw a line to the next point):
    over time, broken only by a gap longer than GAP_S (the loads are only on ticks with a DAQ block, about every
    other one: drawn alone, each would be a dot)."""
    pair = frame.select(pl.col(x).cast(pl.Float64).alias("x"), pl.col(y).cast(pl.Float64).alias("y")).drop_nulls()
    xs, ys = pair["x"].to_numpy(), pair["y"].to_numpy()
    keep = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[keep], ys[keep]
    if x in (TIME, "t"):
        joined = np.append(np.diff(xs) <= GAP_S, False)
    else:
        joined = np.append(np.ones(max(len(xs) - 1, 0), bool), False)
    return xs, ys, joined.astype(np.int32)


@cache
def _plan_tests(plan_file: Path, _modified: float) -> dict[str, str]:
    """plan ID -> its test, shortened for a list: the planned speed left out unless the test is about speed (8 Dec
    2026 ran at 10 m/s, not the planned 20: the tunnel log has the real speed), a trailing surface index dropped,
    and cut to NAME_CHARS."""
    plan = load_run_matrix(plan_file)
    names = {}
    for plan_id, test in zip(plan["plan_id"].to_list(), plan["test"].to_list(), strict=True):
        text = re.sub(r"\s*\(\d+\)$", "", str(test or "").strip())  # "sweep, le_flap_r (2)": the index goes
        if "speed" not in text.lower():  # a speed test keeps its speed: that is what it varied
            text = re.sub(r"\s*\d+(\.\d+)?\s*m/s,?", "", text).strip(" ,")
        names[str(plan_id)] = text if len(text) <= NAME_CHARS else text[:NAME_CHARS - 1].rstrip() + "…"
    return names


def run_title(paths: DayPaths, run: str) -> str:
    """A run's ID and what it was, from the day's plan: "B18  Clean polar 10 deg" (the ID alone if the plan lacks it)."""
    try:
        tests = _plan_tests(paths.plan_file, paths.plan_file.stat().st_mtime)
    except (OSError, ValueError, KeyError):
        tests = {}
    plan_id = str(meta(paths, run).get("plan_id") or re.sub(r"_r\d+$", "", run))
    name = tests.get(plan_id, "")
    return f"{run}  {name}" if name else run


def run_label(paths: DayPaths, run: str) -> str:
    """A run for the run list: its ID, what it was, status, length, and its flags from the day's Log
    (run_flags.json)."""
    m = meta(paths, run)
    t0, t1 = m.get("t_start"), m.get("t_end")
    length = "" if t1 is None or t0 is None else f", {float(t1) - float(t0):.0f} s"  # type: ignore[arg-type]
    flag = read_flags(paths).runs.get(run)
    marks = "" if flag is None else ("  ✗ " if flag.exclude else "  ⚑ ") + ", ".join(flag.flags)
    return f"{run_title(paths, run)}  ({m.get('status')}{length}){marks}"


def contour_grid(x: np.ndarray, y: np.ndarray, z: np.ndarray, cells: int = CONTOUR_CELLS,
                 reach: float = CONTOUR_REACH) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scattered (x, y, z) -> (x edges, y edges, grid (cells, cells), index [i_x, i_y]): each cell the Gaussian-weighted
    mean of z (width `reach` of each axis's span, the axes scaled alike), NaN where no point is within `reach`."""
    keep = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x, y, z = x[keep], y[keep], z[keep]
    if len(x) > CONTOUR_MAX_POINTS:  # many points (100 Hz ticks): their means in small bins first
        x, y, z = _bin_means(x, y, z, cells * 2)
    span_x, span_y = max(float(np.ptp(x)), 1e-9), max(float(np.ptp(y)), 1e-9)
    xe = np.linspace(x.min(), x.max(), cells + 1)
    ye = np.linspace(y.min(), y.max(), cells + 1)
    cx, cy = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2
    dx = (cx[:, None, None] - x[None, None, :]) / span_x  # (cells, 1, n)
    dy = (cy[None, :, None] - y[None, None, :]) / span_y  # (1, cells, n)
    d2 = dx ** 2 + dy ** 2  # (cells, cells, n)
    weight = np.exp(-d2 / (2 * (reach / 2) ** 2))
    grid = (weight * z).sum(axis=2) / np.maximum(weight.sum(axis=2), 1e-300)
    grid[d2.min(axis=2) > reach ** 2] = np.nan
    return xe, ye, grid


def _bin_means(x: np.ndarray, y: np.ndarray, z: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The points' mean (x, y, z) in each of bins x bins cells that has any."""
    ix = np.minimum(((x - x.min()) / max(float(np.ptp(x)), 1e-9) * bins).astype(np.int64), bins - 1)
    iy = np.minimum(((y - y.min()) / max(float(np.ptp(y)), 1e-9) * bins).astype(np.int64), bins - 1)
    means = (pl.DataFrame({"cell": ix * bins + iy, "x": x, "y": y, "z": z})
             .group_by("cell").agg(pl.col("x", "y", "z").mean()))
    return means["x"].to_numpy(), means["y"].to_numpy(), means["z"].to_numpy()


# ---- The wing plot: tap pressures on the planform, per steady hold -------------------------------------------------

ALL_ROWS: str = "mean of every row loaded"  # wing plot: the mean over the whole table instead of one hold


def holds(frame: pl.DataFrame) -> list[tuple[str, str, int]]:
    """The steady holds in the table, in order, as (label, run, segment): one per row of the steady table; per run and
    segment of the steady tick rows. The label: run, the hold's label, and its alpha."""
    if frame.is_empty() or "segment" not in frame.columns:
        return []
    rows = frame if "steady" not in frame.columns else frame.filter(pl.col("steady"))
    alpha = "alpha_model" if "alpha_model" in rows.columns else "alpha"
    keys = (rows.group_by("run", "segment", maintain_order=True)
            .agg(pl.col("label").first() if "label" in rows.columns else pl.lit("").alias("label"),
                 pl.col(alpha).mean().alias("alpha")).drop_nulls("segment"))
    return [(f"{r}  {label or ''}  (α {a:.1f}°)".replace("  (", " (") if a is not None else f"{r}  {label}", r, int(seg))
            for r, seg, label, a in keys.select("run", "segment", "label", "alpha").iter_rows()]


def working_taps(paths: DayPaths) -> NDArray[np.bool_]:
    """Which taps give real pressures: not marked broken in the day's Tap map, and not off-scale at the day's wind-off
    zero (an unplugged or broken sensor sits at the ADC's full scale)."""
    tap_map = day_tap_map(paths)
    ok = tap_map.marked_ok.copy()
    zero = TapZero.load(paths.tap_zero_file)
    if zero is not None:
        full_scale_v = ADC_FULL_SCALE * VOLTS_PER_CODE
        ok &= np.abs(np.asarray(zero.volts)[tap_map.index]) < OFF_SCALE_FRACTION * full_scale_v
    return ok


def tap_values(frame: pl.DataFrame, run: str | None, segment: int | None, cp: bool) -> NDArray[np.float64] | None:
    """The 48 taps' mean pressure [Pa] (or Cp = p / q, row by row) over one hold (run, segment), or over every row if
    run is None; None if there are no tap columns or no rows."""
    if not all(c in frame.columns for c in TAP_COLUMNS):
        return None
    rows = frame if run is None else frame.filter(pl.col("run") == run, pl.col("segment") == segment)
    if "steady" in rows.columns and run is not None:
        rows = rows.filter(pl.col("steady"))
    if rows.is_empty():
        return None
    taps = rows.select(pl.col(TAP_COLUMNS).cast(pl.Float64))
    if cp:
        if "q" not in rows.columns:
            return None
        taps = taps.with_columns(pl.all() / rows["q"].cast(pl.Float64).replace(0.0, None))
    return taps.mean().to_numpy()[0].astype(np.float64)
