"""The 6-axis load cell: its DAQ setup, its calibration to loads about its own centre, its wind-off tares,
and the coefficients.

The load cell is under the model and turns with it, so it measures in the model's (body) axes, and the model's own
weight reads differently at every alpha. The chain, per sample (raw volts V of the six bridges, in the load cell's own
output order Fx, Fy, Fz, Mx, My, Mz):

    F_cell = C (V - V_tare(alpha))          C the 6x6 calibration matrix [N, N m per V], from the certificate;
                                            V_tare the wind-off reading at that alpha (a tare run, interpolated)
    F = R F_cell[0:3]                       R turns the load cell's axes into the model's (CFD axes: x aft, y right,
    M = R F_cell[3:6]                           z up). The moments stay about the load cell's own centre (its
                                            measurement origin): every tunnel moment and moment coefficient is about
                                            it. Moving them to the CFD's reference point (CONFIG.rig.moment_ref_m)
                                            is for post-processing, once the load cell's position is known

then lift and drag [N], across and along the freestream at the model's alpha (the stand's plus
DaqSetup.alpha_offset_deg) (`freestream`, no q needed), and the coefficients as the CFD defines them (`coefficients`):
forces over q S, pitch over q S c, roll and yaw over q S b.

Everything only known on the day (which input each bridge is on, C, R, the alpha offset, the q
signal) is in <day>/daq.json (DaqSetup), written with its defaults the first time it is read, to fill in by hand. The
raw volts are always recorded (daq stream lc_0 .. lc_5), so every number here can be redone afterwards.

The tare: run the wind-off tare run through the day's alphas, then "Use as load cell tare" (Wind Tunnel Test tab):
each of its steady points gives the volts at its alpha (`tare_from_run`). Repeat it as often as the drift asks; each is
kept (<day>/loadcell_tares/), the latest is the one in use (<day>/loadcell_tare.json), and every run's meta.json holds
the one it used.

After the fact (`recompute`): q known only later (no q signal live), or a better tare, calibration or alpha offset.
From a run's recorded volts and alpha, at 100 Hz (tick stream) or the DAQ's full rate (daq stream), into
data/<run>/loads_<stream>.parquet (and .json: what it used); the recording itself is never changed.

    python -m src.hw.tunnel.loadcell --day runs/windtunnel/08-12-2026 --run A1 B2 --q 450 [--stream daq] [--current]
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from src.config import CONFIG, RigParams
from src.data.tunnel import meta, run_stream, session_info, steady_points
from src.data.tunnel_log import TUNNEL_COLUMNS, log_at
from src.hw.tunnel.day import DayPaths
from src.ml.atomic import atomic_write_text

N_BRIDGES: int = 6
BRIDGE_COLUMNS: list[str] = [f"lc_{k}" for k in range(N_BRIDGES)]  # raw volts of each output, the load cell's order
LOAD_COLUMNS: list[str] = ["fx", "fy", "fz", "mx", "my", "mz"]  # model axes, moments about the load cell's centre
FREESTREAM_COLUMNS: list[str] = ["lift", "drag"]  # [N], across and along the freestream: no q needed
# the untared forces (the weight and the gauges' offsets in) in the tunnel's axes: x along the wind (downstream),
# y right, z up (`tunnel_forces`): post-processing only (recompute)
TUNNEL_FORCE_COLUMNS: list[str] = ["fx_tunnel", "fy_tunnel", "fz_tunnel"]


def tunnel_forces(loads: NDArray[np.float64], alpha_deg: NDArray[np.float64]) -> NDArray[np.float64]:
    """The forces of `loads` (n, 6, model axes) in the tunnel's axes (n, 3): x along the freestream (as drag), y as the
    model's (it never yaws), z up (as lift)."""
    lift_drag = freestream(loads, alpha_deg)
    return np.column_stack([lift_drag[:, 1], loads[:, 1], lift_drag[:, 0]])
COEFFICIENT_COLUMNS: list[str] = ["C_L", "C_D", "C_Y", "C_l", "C_m", "C_n"]  # as src/cfd/solve_report.py defines them
ABORT_FRACTION: float = 0.8  # the Safety tab: abort above 80 % of the load cell's rating on any axis
MIN_Q_PA: float = 10.0  # below this q (wind off, or barely on) no coefficients: noise over nothing. 10 keeps 5 m/s (B1, ~15 Pa)
WEIGHT_MIN_SPAN_DEG: float = 10.0  # a wind-off sweep this wide or more gives the weight (weight_from_tare)


class DaqSetup(BaseModel):
    """The day's DAQ and load cell setup (<day>/daq.json). Defaults are placeholders to fill in on the day."""
    device: str = Field("Dev1", description="the USB-6212's name in NI MAX (Dev1, serial 32501644, 8 Dec 2026)")
    bridges: list[str] = Field([f"ai{k}" for k in range(N_BRIDGES)],
                               description="the AI input of each ATI gauge output SG0 .. SG5, in order (the .cal "
                                           "matrix's columns). ai0 .. ai5, 8 Dec 2026")
    terminal: Literal["diff", "rse", "nrse"] = "diff"
    range_v: float = Field(10.0, description="input range +- [V]: the amplifier's output range")
    rate_hz: float = Field(1000.0, description="samples per second per input")
    q_input: str | None = Field(None, description="TODO: the input the tunnel's q signal is on, if any (else q is "
                                                  "typed per run)")
    q_pa_per_v: float | None = Field(None, description="TODO: its scale")
    q_offset_v: float = 0.0
    temp_input: str | None = Field(None, description="the input a temperature signal is on, if any")
    temp_c_per_v: float | None = None
    temp_offset_c: float = 0.0
    calibration: list[list[float]] | None = Field(
        None, description="loads Fx .. Tz [N, N m] = C gauge volts: the ATI .cal file's UserAxis matrix "
                          "(python -m src.hw.tunnel.ati_cal FT<serial>.cal; FT56924, calibrated 27 Jan 2025)")
    axes: list[list[float]] = Field(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        description="TODO: R, the load cell's axes in the model's (x aft, y right, z up): push the model to find it")
    alpha_offset_deg: float = Field(0.0, description="the model's alpha minus the stand's. 0 assumed: not measured "
                                                     "(no inclinometer, 8 Dec 2026); correct alpha in post-processing "
                                                     "if it is found later")
    rating: list[float] | None = Field(
        None, description="the load cell's calibrated range of each axis, Fx, Fy, Fz [N], Mx, My, Mz [N m]: SI-20-1 is "
                          "20, 20, 60, 1, 1, 1 (8 Dec 2026), the .cal file's max (ati_cal writes it). The live "
                          "plots draw it and the abort level (ABORT_FRACTION of it)")

    @property
    def calibrated(self) -> bool:
        """Whether loads can be worked out: the matrix is known."""
        return self.calibration is not None


def load_setup(paths: DayPaths) -> DaqSetup:
    """The day's DaqSetup; written with its defaults first if the day has none (to fill in by hand)."""
    if not paths.daq_file.is_file():
        paths.root.mkdir(parents=True, exist_ok=True)
        atomic_write_text(paths.daq_file, DaqSetup().model_dump_json(indent=2))
    return read_setup(paths)


def read_setup(paths: DayPaths) -> DaqSetup:
    """The day's DaqSetup, or the defaults if the day has none (nothing written)."""
    return DaqSetup.model_validate_json(paths.daq_file.read_text()) if paths.daq_file.is_file() else DaqSetup()


def rating_use(loads: NDArray[np.float64], rating: list[float]) -> NDArray[np.float64]:
    """Each load (6: Fx .. Mz) as a fraction of its rating; NaN where the load is unknown.
    The loads are in model axes about the load cell's centre, the rating in its own axes: the same while they line
    up."""
    return np.abs(loads) / np.asarray(rating, dtype=np.float64)


class Tare(BaseModel):
    """A wind-off tare: the bridges' volts at each alpha of a tare run (sorted by alpha)."""
    run: str
    time: str  # when the run started
    alpha_deg: list[float]
    volts: list[list[float]]  # (len(alpha_deg), N_BRIDGES)

    def at(self, alpha_deg: NDArray[np.float64]) -> NDArray[np.float64]:
        """The volts (n, N_BRIDGES) at each alpha (n,), interpolated (held at the ends); the only point if the tare
        has one. A NaN alpha (the stand off) uses the first point."""
        volts = np.asarray(self.volts, dtype=np.float64)
        if len(self.alpha_deg) == 1:
            return np.broadcast_to(volts[0], (len(alpha_deg), N_BRIDGES)).copy()
        out = np.column_stack([np.interp(alpha_deg, self.alpha_deg, volts[:, k]) for k in range(N_BRIDGES)])
        out[np.isnan(alpha_deg)] = volts[0]
        return out


def load_tare(paths: DayPaths) -> Tare | None:
    return Tare.model_validate_json(paths.loadcell_tare_file.read_text()) if paths.loadcell_tare_file.is_file() else None


def tare_of_run(paths: DayPaths, run: str) -> Tare:
    """A tare from a recorded wind-off run: the bridges' mean volts over each steady hold, at its alpha (points at the
    same alpha, to 0.05 deg, averaged). Nothing saved (tare_from_run saves it as the day's tare in use)."""
    points = steady_points(paths, run)
    missing = [c for c in [*BRIDGE_COLUMNS, "alpha"] if c not in points.columns]
    if points.is_empty() or missing:
        raise ValueError(f"{run} has no steady points with the load cell's volts ({', '.join(missing) or 'no holds'})")
    alpha = pl.when(pl.col("alpha").is_not_null()).then(pl.col("alpha")).otherwise(pl.col("alpha_target"))
    table = (points.with_columns(alpha_key=(alpha / 0.05).round() * 0.05)
             .group_by("alpha_key").agg(pl.col(BRIDGE_COLUMNS).mean()).sort("alpha_key")
             .drop_nulls(BRIDGE_COLUMNS))
    return Tare(run=run, time=str(meta(paths, run)["start_time"]), alpha_deg=table["alpha_key"].fill_null(0.0).to_list(),
                volts=table.select(BRIDGE_COLUMNS).to_numpy().tolist())


def tare_from_run(paths: DayPaths, run: str) -> Tare:
    """tare_of_run, saved as the day's tare in use, and kept by time."""
    tare = tare_of_run(paths, run)
    paths.loadcell_tares_dir.mkdir(parents=True, exist_ok=True)
    text = tare.model_dump_json(indent=1)
    atomic_write_text(paths.loadcell_tares_dir / f"{datetime.now():%Y%m%d-%H%M%S}_{run}.json", text)
    atomic_write_text(paths.loadcell_tare_file, text)
    return tare


def tare_at_time(tares: list[Tare], when: datetime) -> Tare:
    """The tare at `when`, from tares taken through the day (the zero drifts): linear in time between the last one
    before and the first one after (each tare's time is its run's start), held before the first and after the last.
    The blend is a Tare at the first one's alphas; its `run` names both and the weight."""
    ordered = sorted(tares, key=lambda tare: datetime.fromisoformat(tare.time))
    times = [datetime.fromisoformat(tare.time).timestamp() for tare in ordered]
    now = when.timestamp()
    after = next((k for k, t in enumerate(times) if t > now), len(ordered))
    if after == 0 or after == len(ordered):
        return ordered[min(after, len(ordered) - 1)]
    a, b = ordered[after - 1], ordered[after]
    w = (now - times[after - 1]) / (times[after] - times[after - 1])
    alpha = np.asarray(a.alpha_deg, dtype=np.float64)
    volts = (1 - w) * a.at(alpha) + w * b.at(alpha)
    return Tare(run=f"{a.run} {1 - w:.2f} + {b.run} {w:.2f}", time=when.isoformat(), alpha_deg=a.alpha_deg,
                volts=volts.tolist())


class LoadCell:
    """Volts -> loads in model axes, moments about the load cell's centre (see the module docstring)."""

    def __init__(self, setup: DaqSetup, tare: Tare | None, rig: RigParams = CONFIG.rig) -> None:
        self.setup, self.tare, self.rig = setup, tare, rig
        self._c = None if setup.calibration is None else np.asarray(setup.calibration, dtype=np.float64)
        self._r = np.asarray(setup.axes, dtype=np.float64)

    @property
    def ready(self) -> str:
        """"" when loads can be worked out, else what is missing."""
        missing = ([] if self._c is not None else ["the calibration matrix"]) + \
                  ([] if self.tare is not None else ["a wind-off tare"])
        return "" if not missing else f"no loads yet: {', '.join(missing)} (daq.json, or a tare run)"

    @property
    def tared(self) -> bool:
        return self.tare is not None

    def model_alpha(self, stand_alpha_deg: float | None) -> float | None:
        return None if stand_alpha_deg is None else stand_alpha_deg + self.setup.alpha_offset_deg

    def loads(self, volts: NDArray[np.float64], alpha_deg: NDArray[np.float64]) -> NDArray[np.float64] | None:
        """The six loads (n, 6: Fx, Fy, Fz [N], Mx, My, Mz [N m]) from the bridges' volts (n, N_BRIDGES) at the
        model's alpha (n,; NaN if unknown), or None without the calibration. Without a tare they are untared (the
        model's weight and the gauges' offsets in them): `tared` says which."""
        if self._c is None:
            return None
        zero = 0.0 if self.tare is None else self.tare.at(alpha_deg)
        cell = (volts - zero) @ self._c.T
        return np.hstack([cell[:, :3] @ self._r.T, cell[:, 3:] @ self._r.T])


def freestream(loads: NDArray[np.float64], alpha_deg: NDArray[np.float64]) -> NDArray[np.float64]:
    """The loads (n, 6, model axes) at the model's alpha (n,) -> lift and drag [N] (n, 2): lift along
    (-sin a, 0, cos a), drag along the freestream (cos a, 0, sin a), as src/cfd/solve_report.py defines them."""
    a = np.radians(alpha_deg)
    fx, fz = loads[:, 0], loads[:, 2]
    return np.column_stack([fz * np.cos(a) - fx * np.sin(a), fx * np.cos(a) + fz * np.sin(a)])


def coefficients(loads: NDArray[np.float64], q_pa: NDArray[np.float64], alpha_deg: NDArray[np.float64],
                 rig: RigParams = CONFIG.rig) -> NDArray[np.float64]:
    """The loads (n, 6: Fx, Fy, Fz, Mx, My, Mz in model axes, moments about the load cell's centre) at dynamic pressure q
    (n,) and the model's alpha (n,) -> C_L, C_D, C_Y, C_l, C_m, C_n (n, 6), as src/cfd/solve_report.py and
    src/ml/envs/wind_tunnel.py load_coefficients define them; positive roll is right wing down, yaw nose right. NaN
    where q is below MIN_Q_PA (wind off: noise over nothing)."""
    qs = np.where(q_pa >= MIN_Q_PA, q_pa, np.nan) * rig.area
    lift_drag = freestream(loads, alpha_deg)
    return np.column_stack([lift_drag[:, 0] / qs, lift_drag[:, 1] / qs, loads[:, 1] / qs,
                            -loads[:, 3] / (qs * rig.span), loads[:, 4] / (qs * rig.mac),
                            -loads[:, 5] / (qs * rig.span)])


def setup_summary(setup: DaqSetup, tare: Tare | None) -> dict[str, object]:
    """What a run's meta.json keeps of the load cell setup it was recorded with."""
    return {"setup": json.loads(setup.model_dump_json()), "tare": None if tare is None else tare.model_dump()}



def weight_from_tare(tare: Tare, setup: DaqSetup) -> float | None:
    """The model's weight [N] from a wind-off alpha sweep (a tare run), or None if it spans too little alpha.

    The gauges' offsets are unknown (the load cell was never read unloaded), so one wind-off reading is the weight plus
    them. Pitching the model turns its weight in the load cell's axes and leaves the offsets alone: between alphas
    a0 and a the force moves by |F(a) - F(a0)| = 2 W sin(|a - a0| / 2) (any axis order or sign), fitted for W by least
    squares. 8 Dec 2026: 20.3 N (A2_r5) and 20.2 N (E3), each to under 0.1 N rms."""
    alpha = np.asarray(tare.alpha_deg, dtype=np.float64)
    loads = LoadCell(setup, None).loads(np.asarray(tare.volts, dtype=np.float64), alpha)
    if loads is None or len(alpha) < 3 or float(np.ptp(alpha)) < WEIGHT_MIN_SPAN_DEG:
        return None
    first = int(np.argmin(np.abs(alpha)))
    chord = 2 * np.sin(np.radians(np.abs(alpha - alpha[first])) / 2)
    moved = np.linalg.norm(loads[:, :3] - loads[first, :3], axis=1)
    return float(chord @ moved / (chord @ chord))


def recompute(paths: DayPaths, run: str, q_pa: float | None = None, stream: Literal["tick", "daq"] = "tick",
              setup: DaqSetup | None = None, tare: Tare | None = None, log: pl.DataFrame | None = None,
              wind_off: bool = False) -> Path:
    """A run's loads, lift, drag and coefficients again, from its recorded volts and alpha: at q_pa (None: the tunnel
    log's q if `log` is given (src/data/tunnel_log.py; its columns are added too), else the q it recorded, per row),
    with `setup` and `tare` (None: the ones its meta.json says it used; failing that the day's current ones). From the
    tick stream (100 Hz) or the daq stream (the DAQ's full rate; alpha and the recorded q from the tick it falls in).
    The tare takes off the model's weight and the gauges' offsets: what is left is aerodynamic (fx .. mz, lift, drag,
    the coefficients). Every run also gets the untared forces resolved to the tunnel's axes, weight and offsets in
    (fx_tunnel, fy_tunnel, fz_tunnel: tunnel_forces). `wind_off`: no tare (there is nothing aerodynamic to leave): fx .. mz as the
    load cell reads them, and no lift, drag or coefficients.
    Written to data/<run>/loads_<stream>.parquet with a .json of what it used; returns the parquet's path."""
    m = meta(paths, run)
    recorded = m.get("loadcell") or {}
    assert isinstance(recorded, dict)
    if setup is None:
        setup = DaqSetup.model_validate(recorded["setup"]) if recorded.get("setup") else load_setup(paths)
    if wind_off:
        tare = None
    elif tare is None:
        tare = Tare.model_validate(recorded["tare"]) if recorded.get("tare") else load_tare(paths)
    cell = LoadCell(setup, tare)
    if not setup.calibrated or (cell.ready and not wind_off):
        raise ValueError(f"{run}: {cell.ready}")
    tick = run_stream(paths, run, "tick").select("t", "alpha", "alpha_target", "q", *BRIDGE_COLUMNS).collect().sort("t")
    if stream == "tick":
        data = tick
    else:
        daq = run_stream(paths, run, "daq").select("t", *BRIDGE_COLUMNS, "q").collect().sort("t")
        data = daq.join_asof(tick.select("t", "alpha", "alpha_target", pl.col("q").alias("q_tick")), on="t",
                             strategy="backward").with_columns(q=pl.coalesce("q", "q_tick")).drop("q_tick")
    data = data.drop_nulls(BRIDGE_COLUMNS)
    if data.is_empty():
        raise ValueError(f"{run}: no load cell volts in its {stream} stream")
    if log is not None:  # the tunnel's own measurements, at each row's wall time
        start = datetime.fromisoformat(str(session_info(paths, str(m["session"]))["start_time"])).timestamp()
        data = data.hstack(log_at(log, start + data["t"].to_numpy()))
        if q_pa is None:
            data = data.with_columns(q=pl.col("tunnel_q_pa"))
    stand = pl.coalesce(pl.col("alpha"), pl.col("alpha_target").fill_nan(None))
    data = data.with_columns(alpha_model=(stand + setup.alpha_offset_deg).cast(pl.Float64),
                             q=pl.lit(q_pa, pl.Float64) if q_pa is not None else pl.col("q").cast(pl.Float64))
    alpha = data["alpha_model"].fill_null(np.nan).to_numpy()
    q = data["q"].fill_null(np.nan).to_numpy()
    volts = data.select(BRIDGE_COLUMNS).to_numpy().astype(np.float64)
    raw = LoadCell(setup, None).loads(volts, alpha)
    assert raw is not None
    tared = np.full_like(raw, np.nan) if wind_off else cell.loads(volts, alpha)
    assert tared is not None
    out = pl.DataFrame({
        "t": data["t"], "alpha_model": data["alpha_model"], "q": data["q"],
        **{c: (raw if wind_off else tared)[:, k] for k, c in enumerate(LOAD_COLUMNS)},
        **{c: v for c, v in zip(FREESTREAM_COLUMNS, freestream(tared, alpha).T)},
        **{c: v for c, v in zip(COEFFICIENT_COLUMNS, coefficients(tared, q, alpha).T)},
        **{c: v for c, v in zip(TUNNEL_FORCE_COLUMNS, tunnel_forces(raw, alpha).T)},
    }).fill_nan(None)
    if log is not None:
        out = out.hstack(data.select(TUNNEL_COLUMNS))
    path = paths.run_dir(run) / f"loads_{stream}.parquet"
    out.write_parquet(path)
    source = q_pa if q_pa is not None else ("the tunnel log" if log is not None else "as recorded")
    atomic_write_text(path.with_suffix(".json"), json.dumps({
        "time": datetime.now().isoformat(timespec="seconds"), "stream": stream,
        "q_pa": source, "wind_off": wind_off, **setup_summary(setup, tare)}, indent=1))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A run's loads, lift, drag and coefficients again, after the fact.")
    parser.add_argument("--day", type=Path, default=DayPaths().root, help="the day folder")
    parser.add_argument("--run", required=True, nargs="+", help="the run(s), e.g. A1 B13_r2")
    parser.add_argument("--q", type=float, default=None, help="q [Pa] (default: the q each run recorded)")
    parser.add_argument("--stream", choices=["tick", "daq"], default="tick", help="tick (100 Hz) or daq (full rate)")
    parser.add_argument("--current", action="store_true",
                        help="use the day's daq.json and tare as they are now, not the ones each run recorded with")
    args = parser.parse_args()
    day = DayPaths(args.day)
    for name in args.run:
        print(recompute(day, name, args.q, args.stream, *((load_setup(day), load_tare(day)) if args.current else ())))
