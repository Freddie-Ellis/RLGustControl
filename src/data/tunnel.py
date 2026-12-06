"""Reading the wind tunnel recordings (layout: src/hw/tunnel/day.py; written by src/hw/tunnel/recorder.py).

    python -m src.data.tunnel                       build <day>/data/runs.parquet from every run's meta.json
    python -m src.data.tunnel B13 D3                also print each run's steady points

Every row of every stream carries run, segment, phase and steady, so most questions are a filter:

    stream(day, "tick").filter(pl.col("steady"), pl.col("plan_id") == "D3")      steady 100 Hz rows of D3
    stream(day, "taps").filter(pl.col("run").is_null())                          raw taps between runs (transients)
    run_stream(day, "B13", "daq")                                                B13's DAQ rows, with margins

`steady_points` gives one row per segment: the means of the tick columns over its hold window, which is what
comparing with CFD or training the autoencoder on static points needs.
"""

import argparse
import json
from pathlib import Path

import polars as pl

from src.hw.tunnel.day import DayPaths

RUN_MARGIN_S: float = 2.0  # run_stream's default: this much before and after the run, for its start and end transients


def stream(paths: DayPaths, name: str, session: str | None = None) -> pl.LazyFrame:
    """Every chunk of one stream (daq, pcb, taps, stand, tick) over all sessions (or one), with a `session` column.
    The taps stream is raw ADC codes: src/hw/tunnel/taps.py TapCalibration turns them into pressures."""
    pattern = paths.continuous_dir / (session or "*") / name / "*.parquet"
    return pl.scan_parquet(pattern, include_file_paths="path", missing_columns="insert",
                           extra_columns="ignore").with_columns(
        session=pl.col("path").str.extract(r"continuous[/\\]([^/\\]+)[/\\]"),
    ).drop("path")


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
