"""A tunnel day's loads and coefficients after the fact, with the tunnel's own log for q (src/data/tunnel_log.py)
and the day's tare runs for the zero.

Per run (wind-on in the plan: it names a tare run):
    q        from the tunnel log at each tick (its pitot), not the recorder's (none was wired in)
    tare     the plan's tare run for it ("Tare run" column, e.g. A2): every complete attempt of it that day (A2, A2_r5,
             ...) and not skipped, blended linearly in time to the run's middle (the zero drifts: loadcell.tare_at_time)
then loadcell.recompute writes data/<run>/loads_tick.parquet (+ .json: the tare and setup it used), and every run's
steady holds go into data/steady_coefficients.parquet (one row per hold: its targets (alpha, each surface's deflection),
the measured alpha, q, the tunnel's speed and air, the loads and coefficients, and the tare used). The recordings themselves are never changed.

Wind-off runs (no tare run in the plan: A1, the tares A2.., E3) are not tared: they are the tare, with nothing
aerodynamic in them. Their fx .. mz are the load cell's reading (weight and gauge offsets in), with no lift, drag or
coefficients, and tare WIND_OFF in the steady table. Every run, wind on or off, also has the untared forces resolved
to the tunnel's axes (fx_tunnel along the wind, fy_tunnel, fz_tunnel up). An alpha sweep among them also gives the model's weight (weight_n, loadcell.weight_from_tare: 8 Dec 2026, 20.2 N). A
single wind-off reading cannot: untared it is the weight plus the gauges' unknown offsets.

    python -m src.hw.tunnel.postpro --day runs/windtunnel/08-12-2026 [--skip-tare A2] [--add-tare E3] [--run B18 D3]

Tap pressures (`recompute_taps`): every run's 48 tap pressures again from its raw ADC codes (the taps stream), per
tick as the recorder averaged them, through its own wind-off zero (meta.json) and today's channel signs (taps.py
REVERSED_CHANNELS: the runs recorded before that fix have their even channels' signs backwards in the tick stream).
The nominal sensor sensitivity (CONFIG.rig.tap_sensitivity_v_per_pa) until the sensors are calibrated: rerun then.
Into data/<run>/taps_tick.parquet (t, tap_01 .. tap_48 [Pa]; .json: the zero, signs and sensitivity used); the
steady table gains each hold's mean tap pressures.

Stuck surfaces (<day>/stuck_surfaces.json, `StuckSurfaces`): a surface that did not move that day held one angle
whatever was commanded (8 Dec 2026: both left splitters broken, at 0 all day). Its commands, targets and set angles
(cmd_, target_, deg_) read as that angle in the steady table and the Analysis tab (`apply_stuck`); the recordings
keep what was commanded.

Run flags (<day>/run_flags.json, `RunFlags`): what the day's Log says about runs, e.g. superseded by a retake, wind
off, stand lost home, tufts on. The steady table carries each run's flags and `excluded` (true: leave it out of results;
it stays in the table); the Analysis tab shows them in its run list.

--add-tare adds wind-off tare runs the plan does not name as its tare run (8 Dec 2026: E3, the end-of-day repeat of A2,
which closes the runs after A2_r7).
--skip-tare leaves out a tare attempt that no longer matches the rig (8 Dec 2026: A2, taken at 11:58, before the zero
stepped by ~2.7 N in fx between 12:02 and 12:14; A2_r5, r6, r7 agree to ~0.7 N).
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import polars as pl
from pydantic import BaseModel, Field

from src.config import CONFIG
from src.data.tunnel import meta, run_stream, segments
from src.data.tunnel_log import TUNNEL_COLUMNS, read_day_log
from src.hw.tunnel.day import DayPaths
from src.hw.tunnel.loadcell import (
    COEFFICIENT_COLUMNS,
    FREESTREAM_COLUMNS,
    LOAD_COLUMNS,
    DaqSetup,
    Tare,
    load_setup,
    TUNNEL_FORCE_COLUMNS,
    recompute,
    tare_at_time,
    tare_of_run,
    weight_from_tare,
)
from src.hw.tunnel.plan import load_run_matrix
from src.hw.tunnel.taps import RAW_COLUMNS, TAP_COLUMNS, TapCalibration, TapZero, day_tap_map
from src.ml.atomic import atomic_write_text

STEADY_FILE: str = "steady_coefficients.parquet"  # in <day>/data
TAPS_FILE: str = "taps_tick.parquet"  # a run's recomputed tap pressures, in data/<run>/
# each hold's targets, from its segments.parquet: the alpha set and every surface's deflection [deg] (deg_00 ..)
TARGET_COLUMNS: list[str] = ["mode", "alpha_deg", *[f"deg_{k:02d}" for k in range(CONFIG.rig.n_surfaces)]]
WIND_OFF: str = "none (wind off)"  # a wind-off run's tare column: untared, it is a tare itself
STEADY_COLUMNS: list[str] = ["alpha_model", "q", *TUNNEL_COLUMNS, *LOAD_COLUMNS, *FREESTREAM_COLUMNS,
                             *COEFFICIENT_COLUMNS, *TUNNEL_FORCE_COLUMNS]


class StuckSurfaces(BaseModel):
    """<day>/stuck_surfaces.json: surfaces that did not move that day, and the angle each held [deg]."""
    surfaces: dict[str, float] = Field(default_factory=dict, description="surface name (CONFIG.rig.surface_names) -> "
                                                                          "the angle it held all day [deg]")
    note: str = ""


def read_stuck(paths: DayPaths) -> StuckSurfaces:
    file = paths.stuck_surfaces_file
    stuck = StuckSurfaces.model_validate_json(file.read_text()) if file.is_file() else StuckSurfaces()
    unknown = set(stuck.surfaces) - set(CONFIG.rig.surface_names)
    if unknown:
        raise ValueError(f"{file}: no such surface {sorted(unknown)} (CONFIG.rig.surface_names)")
    return stuck


def write_stuck(paths: DayPaths, stuck: StuckSurfaces) -> None:
    atomic_write_text(paths.stuck_surfaces_file, stuck.model_dump_json(indent=1))


def apply_stuck(frame: pl.DataFrame, stuck: StuckSurfaces) -> pl.DataFrame:
    """Every stuck surface's cmd_kk, target_kk and deg_kk columns set to the angle it held."""
    overrides = []
    for name, angle in stuck.surfaces.items():
        k = CONFIG.rig.surface_names.index(name)
        overrides += [pl.lit(angle, frame.schema[c]).alias(c) for c in (f"cmd_{k:02d}", f"target_{k:02d}",
                                                                         f"deg_{k:02d}") if c in frame.columns]
    return frame.with_columns(overrides) if overrides else frame


class RunFlag(BaseModel):
    flags: list[str] = Field(default_factory=list, description="short tags: superseded, wind off, tufts, ...")
    exclude: bool = Field(False, description="leave the run out of results (it stays in the tables)")
    note: str = Field("", description="why: the day's Log, quoted")


class RunFlags(BaseModel):
    """<day>/run_flags.json: run ID -> its flags."""
    runs: dict[str, RunFlag] = Field(default_factory=dict)


def read_flags(paths: DayPaths) -> RunFlags:
    file = paths.run_flags_file
    return RunFlags.model_validate_json(file.read_text()) if file.is_file() else RunFlags()


def write_flags(paths: DayPaths, flags: RunFlags) -> None:
    atomic_write_text(paths.run_flags_file, flags.model_dump_json(indent=1))


def recompute_taps(paths: DayPaths, run: str) -> Path | None:
    """A run's tap pressures [Pa] per tick from its raw codes (see the module docstring); None if it has no frames or
    no zero."""
    m = meta(paths, run)
    zero_info = m.get("tap_zero")
    if not isinstance(zero_info, dict):
        return None
    zero = TapZero(volts=tuple(float(v) for v in zero_info["volts"]), time=str(zero_info["time"]),
                   frames=int(zero_info["frames"]))
    tap_map = day_tap_map(paths)
    recorded = m.get("tap_map")
    if isinstance(recorded, dict) and recorded.get("raw") != tap_map.index.tolist():
        raise ValueError(f"{run}: recorded with other tap channels than the day's Tap map has now")
    frames = run_stream(paths, run, "taps").select("t", *RAW_COLUMNS).collect().sort("t")
    ticks = run_stream(paths, run, "tick").select("t").collect().sort("t")
    if frames.is_empty() or ticks.is_empty():
        return None
    # each frame to the tick after it: the recorder averages a tick's frames when it ticks (checked: per tick to 1e-6 Pa)
    grouped = (frames.join_asof(ticks.select(pl.col("t").alias("tick_t"), pl.col("t").alias("key")),
                                left_on="t", right_on="key", strategy="forward")
               .drop_nulls("tick_t").group_by("tick_t").agg(pl.col(RAW_COLUMNS).cast(pl.Float64).mean())
               .sort("tick_t"))
    pressures = TapCalibration(zero, tap_map).pascals(grouped.select(RAW_COLUMNS).to_numpy())
    out = pl.DataFrame({"t": grouped["tick_t"], **{c: pressures[:, k] for k, c in enumerate(TAP_COLUMNS)}})
    path = paths.run_dir(run) / TAPS_FILE
    out.write_parquet(path)
    atomic_write_text(path.with_suffix(".json"), json.dumps({
        "time": datetime.now().isoformat(timespec="seconds"), "zero_time": zero.time,
        "signs": tap_map.signs.tolist(), "sensitivity_v_per_pa": CONFIG.rig.tap_sensitivity_v_per_pa,
        "sensitivity": "nominal (not calibrated)", "broken": [n + 1 for n, b in enumerate(tap_map.broken) if b]},
        indent=1))
    return path


def run_middle(m: dict[str, object]) -> datetime:
    """The wall time halfway through a run (its start if it never ended)."""
    start = datetime.fromisoformat(str(m["start_time"]))
    end = datetime.fromisoformat(str(m["end_time"])) if m.get("end_time") else start
    return start + (end - start) / 2


def day_tares(paths: DayPaths, plan_id: str, skip: set[str], add: set[str]) -> list[Tare]:
    """Every complete recorded attempt of tare run `plan_id`, and the runs in `add`, less `skip`."""
    runs = [r for r in paths.recorded_runs()
            if (r in add or meta(paths, r).get("plan_id") == plan_id) and meta(paths, r).get("status") == "complete"
            and r not in skip]
    return [tare_of_run(paths, r) for r in runs]


def steady_rows(paths: DayPaths, run: str, loads: pl.DataFrame, tare: str, taps: pl.DataFrame | None) -> pl.DataFrame:
    """One row per completed hold of the run: the means of the recomputed loads (and the log's columns) and of the
    recomputed tap pressures over it."""
    m = meta(paths, run)
    if not (paths.run_dir(run) / "segments.parquet").is_file():  # the run never finished (the recorder stopped)
        return pl.DataFrame()
    holds = segments(paths, run).filter(pl.col("t_hold_start").is_not_null(), pl.col("t_hold_end").is_not_null())
    present = [c for c in STEADY_COLUMNS if c in loads.columns]
    rows = []
    for seg in holds.iter_rows(named=True):
        window = loads.filter(pl.col("t").is_between(seg["t_hold_start"], seg["t_hold_end"]))
        row = window.select(
            pl.lit(run).alias("run"), pl.lit(m.get("plan_id")).alias("plan_id"),
            pl.lit(seg["segment"]).alias("segment"), pl.lit(seg["label"]).alias("label"),
            pl.lit(seg["status"]).alias("status"), pl.len().alias("n"),
            *[pl.lit(seg[c]).alias(c) for c in TARGET_COLUMNS if c in seg],  # what the hold asked for
            *[pl.col(c).mean() for c in present], pl.lit(tare).alias("tare"),
        )
        if taps is not None:
            row = row.hstack(taps.filter(pl.col("t").is_between(seg["t_hold_start"], seg["t_hold_end"]))
                             .select(pl.col(TAP_COLUMNS).mean()))
        rows.append(row)
    return apply_stuck(pl.concat(rows, how="diagonal_relaxed"), read_stuck(paths)) if rows else pl.DataFrame()


def sweep_weight(paths: DayPaths, run: str, setup: DaqSetup) -> float | None:
    """The model's weight [N] from a wind-off run that sweeps alpha (weight_from_tare); None for any other run."""
    try:
        return weight_from_tare(tare_of_run(paths, run), setup)
    except ValueError:  # no holds with the load cell's volts
        return None


def postprocess(paths: DayPaths, runs: list[str] | None = None, skip_tares: set[str] | None = None,
                add_tares: set[str] | None = None) -> pl.DataFrame:
    """Recompute every run's taps (recompute_taps) and every run's loads (or `runs`') with the log's q and the
    time-blended tare (wind-off runs: untared, plus weight_n from a sweep); writes and returns the
    steady table. Prints what each run used, or why it was left out."""
    log = read_day_log(paths.root)
    if log is None:
        raise FileNotFoundError(f"no tunnel log (WT-Log-*.txt) in {paths.root}")
    plan = load_run_matrix(paths.plan_file)
    tare_of = dict(zip(plan["plan_id"].to_list(), plan["tare_run"].to_list(), strict=True))
    setup = load_setup(paths)
    tares: dict[str, list[Tare]] = {}
    steady = []
    for run in runs or paths.recorded_runs():
        m = meta(paths, run)
        try:  # the taps for every run, wind on or off
            taps_path = recompute_taps(paths, run)
        except ValueError as error:
            print(f"{run}: taps left out ({error})")
            taps_path = None
        tare_id = tare_of.get(str(m.get("plan_id")))
        wind_off = not tare_id
        tare: Tare | None = None
        if not wind_off:
            if tare_id not in tares:
                tares[tare_id] = day_tares(paths, tare_id, skip_tares or set(), add_tares or set())
            if not tares[tare_id]:
                print(f"{run}: left out (no complete attempt of its tare run {tare_id})")
                continue
            tare = tare_at_time(tares[tare_id], run_middle(m))
        try:
            path = recompute(paths, run, setup=setup, tare=tare, log=log, wind_off=wind_off)
        except ValueError as error:
            print(f"{run}: left out ({error})")
            continue
        loads = pl.read_parquet(path)
        taps = pl.read_parquet(taps_path) if taps_path is not None else None
        rows = steady_rows(paths, run, loads, WIND_OFF if tare is None else tare.run, taps)
        if tare is None:
            weight = sweep_weight(paths, run, setup)
            print(f"{run}: wind off, untared" + ("" if weight is None else f"; weight {weight:.2f} N"))
            rows = rows.with_columns(weight_n=pl.lit(weight, pl.Float64)) if rows.height else rows
        else:
            covered = loads["tunnel_q_pa"].is_not_null().mean() or 0.0
            print(f"{run}: tare {tare.run}; tunnel log covers {100 * covered:.0f} % of it")
        steady.append(rows)
    table = pl.concat([s for s in steady if s.height], how="diagonal_relaxed") if steady else pl.DataFrame()
    if table.height:
        flags = read_flags(paths).runs
        table = table.with_columns(
            flags=pl.col("run").map_elements(lambda r: ", ".join(flags[r].flags) if r in flags else "",
                                             return_dtype=pl.String),
            excluded=pl.col("run").map_elements(lambda r: r in flags and flags[r].exclude, return_dtype=pl.Boolean),
        )
        table.write_parquet(paths.data_dir / STEADY_FILE)
        (paths.data_dir / STEADY_FILE).with_suffix(".json").write_text(json.dumps({
            "time": datetime.now().isoformat(timespec="seconds"), "skipped_tares": sorted(skip_tares or set()),
            "added_tares": sorted(add_tares or set()), "run_flags": read_flags(paths).model_dump(),
            "stuck_surfaces": read_stuck(paths).model_dump(),
            "q": "the tunnel log", "runs": table["run"].unique(maintain_order=True).to_list()}, indent=1))
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A tunnel day's loads and coefficients, with the tunnel log's q.")
    parser.add_argument("--day", type=Path, default=DayPaths().root, help="the day folder")
    parser.add_argument("--run", nargs="+", default=None, help="only these runs (default: every recorded run)")
    parser.add_argument("--skip-tare", nargs="+", default=[], help="tare attempts to leave out, e.g. A2")
    parser.add_argument("--add-tare", nargs="+", default=[], help="more wind-off tare runs to use, e.g. E3")
    args = parser.parse_args()
    day = DayPaths(args.day)
    result = postprocess(day, args.run, set(args.skip_tare), set(args.add_tare))
    print(f"{result.height} steady points -> {day.data_dir / STEADY_FILE}")
