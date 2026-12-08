"""Reading the wind tunnel recordings (layout: src/hw/tunnel/day.py; written by src/hw/tunnel/recorder.py).

    python -m src.data.tunnel                       build <day>/data/runs.parquet from every run's meta.json
    python -m src.data.tunnel B13 D3                also print each run's steady points

Every row of every stream carries run, segment, phase and steady, so most questions are a filter:

    stream(day, "tick").filter(pl.col("steady"), pl.col("plan_id") == "D3")      steady 100 Hz rows of D3
    stream(day, "taps").filter(pl.col("run").is_null())                          raw taps between runs (transients)
    run_stream(day, "B13", "daq")                                                B13's DAQ rows, with margins

`steady_points` gives one row per segment: the means of the tick columns over its hold window, which is what
comparing with CFD or training the autoencoder on static points needs.

`day_timeline` puts the whole day on one clock (seconds since its first session started; every session has its own
clock): every run with its status, every pause with its reason, the recorder's events, and a 1 s overview.
`day_stream` reads any stretch of a stream on that clock, across sessions.
"""

import argparse
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from src.hw.tunnel.day import EVENTS_FILE, DayPaths
from src.hw.tunnel.taps import TAP_COLUMNS

RUN_MARGIN_S: float = 2.0  # run_stream's default: this much before and after the run, for its start and end transients
OVERVIEW_STEP_S: float = 1.0  # day_timeline's overview: one row per this
PAUSE_REASON_S: float = 1.0  # a pause's reason: the PAUSED event within this of its start
DAY_STREAM_ROWS: int = 20_000  # day_stream thins a long stretch to about this many rows (every k-th row)


def stream(paths: DayPaths, name: str, session: str | None = None) -> pl.LazyFrame:
    """Every chunk of one stream (daq, pcb, taps, stand, tick) over all sessions (or one), with a `session` column.
    The taps stream is raw ADC codes: src/hw/tunnel/taps.py TapCalibration turns them into pressures."""
    pattern = paths.continuous_dir / (session or "*") / name / "*.parquet"
    return pl.scan_parquet(pattern, include_file_paths="path", missing_columns="insert",
                           extra_columns="ignore").with_columns(
        session=pl.col("path").str.extract(r"continuous[/\\]([^/\\]+)[/\\]"),
    ).drop("path")


def session_info(paths: DayPaths, session: str) -> dict[str, object]:
    """A recording session's session.json (its start_time is the wall time of its t = 0)."""
    return json.loads((paths.continuous_dir / session / "session.json").read_text())


def meta(paths: DayPaths, run: str) -> dict[str, object]:
    return json.loads((paths.run_dir(run) / "meta.json").read_text())


def segments(paths: DayPaths, run: str) -> pl.DataFrame:
    """The run's segments: targets, times on the session clock (t_hold_start .. t_hold_end is the steady window)."""
    return pl.read_parquet(paths.run_dir(run) / "segments.parquet")


def run_stream(paths: DayPaths, run: str, name: str, margin_s: float = RUN_MARGIN_S) -> pl.LazyFrame:
    """One stream over the run's time range plus `margin_s` either side, from its session's continuous files."""
    m = meta(paths, run)
    t0, t1 = float(m["t_start"]) - margin_s, float(m["t_end"]) + margin_s  # type: ignore[arg-type]
    return stream(paths, name, str(m["session"])).filter(pl.col("t").is_between(t0, t1))


def steady_points(paths: DayPaths, run: str, name: str = "tick") -> pl.DataFrame:
    """Per completed segment: its targets and the means (and stds) of the stream's numeric columns over its hold
    window. For the tick stream that is alpha, q, the loads and the tap pressures at 100 Hz."""
    segs = segments(paths, run).filter(pl.col("t_hold_start").is_not_null(), pl.col("t_hold_end").is_not_null())
    data = run_stream(paths, run, name, margin_s=0.0).collect()
    numeric = [c for c, dtype in data.schema.items() if dtype.is_numeric() and c not in ("tick", "t", "segment")]
    rows = []
    for seg in segs.iter_rows(named=True):
        window = data.filter(pl.col("t").is_between(seg["t_hold_start"], seg["t_hold_end"]))
        stats = window.select(
            pl.len().alias("n"),
            *[pl.col(c).mean().alias(c) for c in numeric],
            *[pl.col(c).std().alias(f"{c}_std") for c in numeric],
        )
        rows.append(pl.DataFrame([seg]).hstack(stats))
    return pl.concat(rows, how="diagonal_relaxed") if rows else pl.DataFrame()


def build_runs(paths: DayPaths) -> pl.DataFrame:
    """<day>/data/runs.parquet: one row per recorded run, from the meta.json files (nested fields as JSON text)."""
    rows = []
    for run in paths.recorded_runs():
        m = meta(paths, run)
        rows.append({k: json.dumps(v) if isinstance(v, dict | list) else v for k, v in m.items()})
    table = pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()
    if rows:
        table.write_parquet(paths.data_dir / "runs.parquet")
    return table


# ---- The whole day on one clock -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class DayTimeline:
    """A day's sessions, runs, pauses and events on one clock: day_s, seconds since `origin`."""
    origin: datetime  # when the day's first session started (local time)
    sessions: pl.DataFrame  # session, offset_s (its t = 0 on the day clock): day_s = offset_s + t
    runs: pl.DataFrame  # run, plan_id, attempt, status, start_s, end_s
    pauses: pl.DataFrame  # run, start_s, end_s, reason
    events: pl.DataFrame  # day_s, time (wall clock), text: every recorder message (sessions recorded since 7 Dec)
    # day_s, alpha, taps_median: OVERVIEW_STEP_S means (the median tap: dead sensors ignored); joined: False where the
    # next row is not the next step (no recording in between), so a plot leaves the gap empty
    overview: pl.DataFrame

    @property
    def end_s(self) -> float:
        return float(self.overview["day_s"].max() or 0.0) if self.overview.height else 0.0  # type: ignore[arg-type]


def _sessions(paths: DayPaths) -> tuple[datetime, pl.DataFrame]:
    rows = []
    for folder in sorted(paths.continuous_dir.glob("*/session.json")):
        info = json.loads(folder.read_text())
        rows.append((info["session"], datetime.fromisoformat(info["start_time"]).astimezone()))
    if not rows:
        raise FileNotFoundError(f"no recording sessions in {paths.continuous_dir}")
    origin = min(start for _, start in rows)
    return origin, pl.DataFrame({"session": [r[0] for r in rows],
                                 "offset_s": [(start - origin).total_seconds() for _, start in rows]})


def _events(paths: DayPaths, sessions: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for session, offset in sessions.iter_rows():
        file = paths.continuous_dir / session / EVENTS_FILE
        if file.is_file():
            for line in file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    event = json.loads(line)
                    rows.append({"day_s": offset + float(event["t"]), "time": event["time"], "text": event["text"]})
    schema = {"day_s": pl.Float64, "time": pl.String, "text": pl.String}
    return pl.DataFrame(rows, schema=schema).sort("day_s") if rows else pl.DataFrame(schema=schema)


def paused_spans(tick: pl.DataFrame, time: str = "t") -> pl.DataFrame:
    """The stretches of `tick` (sorted by `time`) whose phase is "paused": run, start_s, end_s (on `time`'s clock)."""
    paused = pl.col("phase") == "paused"
    return (tick.select("run", time, paused.alias("paused"))
            .with_columns(block=(pl.col("paused") != pl.col("paused").shift(1)).fill_null(True).cum_sum())
            .filter(pl.col("paused"))
            .group_by("block").agg(pl.col("run").first(), pl.col(time).min().alias("start_s"),
                                   pl.col(time).max().alias("end_s"))
            .drop("block").sort("start_s"))


def day_timeline(paths: DayPaths) -> DayTimeline:
    """The whole day on one clock (see DayTimeline). Reads every session's tick stream once (a few columns)."""
    origin, sessions = _sessions(paths)
    offsets = sessions.lazy()
    tick = (stream(paths, "tick").join(offsets, on="session")
            .select("session", "run", "phase", "alpha", (pl.col("offset_s") + pl.col("t")).alias("day_s"),
                    pl.col("^tap_.*$"))
            .sort("day_s").collect())
    # each tap's mean per step, then the median tap: a dead sensor (-15 kPa) does not drag it
    overview = (tick.group_by((pl.col("day_s") // OVERVIEW_STEP_S * OVERVIEW_STEP_S).alias("bucket"))
                .agg(pl.col("alpha").mean(), pl.col("^tap_.*$").mean())
                .select(pl.col("bucket").alias("day_s"), "alpha",
                        pl.concat_list(pl.col("^tap_.*$")).list.median().alias("taps_median"))
                .sort("day_s")
                .with_columns(joined=(pl.col("day_s").shift(-1) - pl.col("day_s") <= 1.5 * OVERVIEW_STEP_S)
                              .fill_null(False)))
    pauses = paused_spans(tick, "day_s")
    events = _events(paths, sessions)
    said = events.filter(pl.col("text").str.contains("PAUSED: "))
    reasons = []
    for start in pauses["start_s"]:
        near = said.filter((pl.col("day_s") - start).abs() <= PAUSE_REASON_S)
        reasons.append(near["text"][0].split("PAUSED: ", 1)[1] if near.height else "")
    pauses = pauses.with_columns(reason=pl.Series(reasons, dtype=pl.String))
    runs = []
    offset_of = dict(sessions.iter_rows())
    for run in paths.recorded_runs():
        m = meta(paths, run)
        offset = offset_of.get(str(m["session"]))
        if offset is None:
            continue
        runs.append({"run": run, "plan_id": str(m["plan_id"]), "attempt": int(m["attempt"]),  # type: ignore[call-overload]
                     "status": str(m["status"]), "start_s": offset + float(m["t_start"]),  # type: ignore[arg-type]
                     "end_s": offset + float(m["t_end"])})  # type: ignore[arg-type]
    run_schema = {"run": pl.String, "plan_id": pl.String, "attempt": pl.Int64, "status": pl.String,
                  "start_s": pl.Float64, "end_s": pl.Float64}
    return DayTimeline(origin=origin, sessions=sessions,
                       runs=pl.DataFrame(runs, schema=run_schema).sort("start_s"), pauses=pauses, events=events,
                       overview=overview)


def day_stream(paths: DayPaths, timeline: DayTimeline, name: str, start_s: float, end_s: float,
               max_rows: int = DAY_STREAM_ROWS) -> pl.DataFrame | None:
    """One stream (tick, pcb, daq, stand: not the raw taps) from start_s to end_s on the day clock, with a day_s
    column, across sessions; thinned to about max_rows (every k-th row) over a long stretch. None if nothing.

    Tick rows of sessions recorded before 7 Dec 2026 lose their tap_xx: those are the old tap numbers (tap_00 ..
    tap_47), which would read as the wrong taps beside the new ones (tap_01 .. tap_48, the numbers on the model)."""
    parts = []
    for session, offset in timeline.sessions.iter_rows():
        try:
            part = (stream(paths, name, session)
                    .filter(pl.col("t").is_between(start_s - offset, end_s - offset))
                    .with_columns(day_s=pl.col("t") + offset).collect())
        except (FileNotFoundError, pl.exceptions.ComputeError):  # this session did not record that stream
            continue
        if "tap_00" in part.columns:  # the old tap numbers: see above
            part = part.drop(pl.col("^tap_.*$"))
        if part.height:
            parts.append(part)
    if not parts:
        return None
    frame = pl.concat(parts, how="diagonal_relaxed").sort("day_s")
    every = math.ceil(frame.height / max_rows)
    return frame.gather_every(every) if every > 1 else frame


def day_items(timeline: DayTimeline) -> pl.DataFrame:
    """Everything that happened on the day, in time order, for a list to pick from: start_s, end_s, kind ("run",
    "pause", "event"), what (the run ID, "pause" or "event"), detail, status (a run's; "" else)."""
    runs = timeline.runs.select(
        "start_s", "end_s", pl.lit("run").alias("kind"), pl.col("run").alias("what"),
        pl.format("{}, {} s (plan {}, attempt {})", "status", (pl.col("end_s") - pl.col("start_s")).round(0).cast(pl.Int64),
                  "plan_id", "attempt").alias("detail"), "status")
    pauses = timeline.pauses.select(
        "start_s", "end_s", pl.lit("pause").alias("kind"), pl.lit("pause").alias("what"),
        pl.format("{} paused {} s: {}", "run", (pl.col("end_s") - pl.col("start_s")).round(0).cast(pl.Int64),
                  pl.when(pl.col("reason") != "").then("reason").otherwise(pl.lit("reason not logged"))
                  ).alias("detail"), pl.lit("").alias("status"))
    events = timeline.events.filter(~pl.col("text").str.contains("PAUSED: ")).select(  # pauses are listed above
        pl.col("day_s").alias("start_s"), pl.col("day_s").alias("end_s"), pl.lit("event").alias("kind"),
        pl.lit("event").alias("what"), pl.col("text").alias("detail"), pl.lit("").alias("status"))
    return pl.concat([runs, pauses, events]).sort("start_s")


TAP_RANGE_PA: float = 10_000.0  # the taps' sensors (GZP160-010S) read +-10 kPa: a mean beyond is an off-scale sensor


def day_steady_points(paths: DayPaths, timeline: DayTimeline) -> pl.DataFrame:
    """Every recorded run's steady points in one table, as steady_points gives them per run (the segment's targets
    and times, and the mean and std of every numeric tick column over its hold) with a `run` column, in time order;
    t_start, t_hold_start and t_hold_end on the day clock (day_s), so a row can be found on the timeline. One read of
    the day's tick rows, not one per run."""
    offsets = dict(timeline.sessions.iter_rows())
    holds = []
    for run in timeline.runs["run"].to_list():
        try:
            m = meta(paths, run)
            segs = segments(paths, run).filter(pl.col("t_hold_start").is_not_null(), pl.col("t_hold_end").is_not_null())
        except (OSError, pl.exceptions.PolarsError):  # a half-written run: leave it out, the rest still show
            continue
        offset = offsets.get(str(m["session"]))
        if segs.is_empty() or offset is None:
            continue
        times = [c for c in ("t_start", "t_alpha_done", "t_ramp_done", "t_hold_start", "t_hold_end") if c in segs.columns]
        holds.append(segs.with_columns(pl.lit(run).alias("run"), *[(pl.col(c) + offset).alias(c) for c in times]))
    if not holds:
        return pl.DataFrame()
    table = pl.concat(holds, how="diagonal_relaxed").sort("t_hold_start")
    windows = table.select(pl.col("run").alias("hold_run"), pl.col("segment").alias("hold_segment"),
                           "t_hold_start", "t_hold_end").lazy()
    tick = stream(paths, "tick").join(timeline.sessions.lazy(), on="session").with_columns(
        day_s=pl.col("offset_s") + pl.col("t"))
    numeric = [c for c, t in tick.collect_schema().items()
               if t.is_numeric() and c not in ("tick", "t", "segment", "offset_s", "day_s")]
    # each tick to the last hold that started before it, kept only inside that hold's final window (holds never
    # overlap): exactly steady_points' rows, with the holds a resettle cut short left out
    held = (tick.sort("day_s")
            .join_asof(windows, left_on="day_s", right_on="t_hold_start", strategy="backward")
            .filter(pl.col("day_s").is_between(pl.col("t_hold_start"), pl.col("t_hold_end"))))
    stats = (held.group_by("hold_run", "hold_segment")
             .agg(pl.len().alias("n"), *[pl.col(c).mean().alias(c) for c in numeric],
                  *[pl.col(c).std().alias(f"{c}_std") for c in numeric])
             .rename({"hold_run": "run", "hold_segment": "segment"})
             .collect())
    return table.join(stats, on=["run", "segment"], how="left", suffix="_held").sort("t_start")


def tap_means(tick: pl.DataFrame, start: float, end: float, x: str = "x", dead: frozenset[int] = frozenset()
              ) -> tuple[NDArray[np.float64], NDArray[np.bool_]] | None:
    """Every tap's mean pressure [Pa] over the rows with `x` in start..end (TAP_COLUMNS order), and which taps are
    working: not in `dead` (off-scale in a run's check), a mean inside the sensors' range. None if no row there
    has a tap pressure (the PCB off, the taps not zeroed, or a stretch recorded with the old tap numbers)."""
    window = tick.filter(pl.col(x).is_between(start, end))
    if window.is_empty() or not any(c in window.columns for c in TAP_COLUMNS):
        return None
    pa = window.select(pl.col(c).cast(pl.Float64).mean() if c in window.columns else pl.lit(None, pl.Float64).alias(c)
                       for c in TAP_COLUMNS).to_numpy()[0].astype(np.float64)
    if not np.isfinite(pa).any():
        return None
    working = np.isfinite(pa) & (np.abs(pa) < TAP_RANGE_PA)
    working[list(dead)] = False
    return np.nan_to_num(pa), working


def tap_median(tick: pl.DataFrame) -> pl.Series:
    """The median of every tap_xx per row [Pa] (null where there is none): one line for all the taps that a dead
    sensor (-15 kPa) cannot drag."""
    taps = [c for c in tick.columns if c.startswith("tap_")]
    if not taps:
        return pl.Series("tap_median", [None] * tick.height, dtype=pl.Float64)
    return tick.select(pl.concat_list(taps).list.median().alias("tap_median")).to_series()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build runs.parquet for a tunnel day; print runs' steady points.")
    parser.add_argument("runs", nargs="*", help="runs to print the steady points of")
    parser.add_argument("--day", type=Path, default=DayPaths().root)
    args = parser.parse_args()
    day = DayPaths(args.day)
    runs = build_runs(day)
    print(f"{runs.height} runs -> {day.data_dir / 'runs.parquet'}")
    if runs.height:
        print(runs.select("run", "plan_id", "status", "n_complete", "n_segments", "q_mean_pa", "alpha_mean_deg"))
    for run in args.runs:
        with pl.Config(tbl_cols=12):
            print(run, steady_points(day, run).select("segment", "label", "n", "alpha", "q", "fz", "my"))
