"""The open-loop recorder: records every device all day and plays the planned runs on top.

A session starts when the recorder starts and runs until it stops. Everything every device sends is written to
<day>/data/continuous/<session>/<stream>/ in parquet chunks (FLUSH_S apart, so a crash loses seconds), including the
transients between runs. Every row carries the conditions it was recorded in: run, segment, phase and steady, so
post-processing can filter on them directly (e.g. steady rows of D3, or the stand moving between runs).

A 100 Hz tick (src/hw/clock.py) drives everything:
    1. drain every device and stamp its new rows with the current conditions;
    2. check the devices are alive: one that stops sending pauses a run;
    3. advance the run (see schedule.py): alpha -> ramp -> settle -> hold per segment, then back to neutral;
    4. send the surface commands to the PCB (every tick: its watchdog needs them);
    5. write a tick row: commands, targets, conditions and per-tick means of every sensor.

Settled means: the stand reports IDLE at the segment's alpha (within ALPHA_TOL_DEG), the surfaces have reached their
targets and settle_s has passed, and every device is sending. Anything else during settle or hold restarts the settle
(counted in the segment's `resettles`), so a hold window is only ever recorded still.

Controls (thread-safe, from the UI): start_run, pause, resume, next_segment, abort, neutral, home_surfaces,
home_stand, stand_to, zero_taps.

The taps stream holds the PCB's raw pressure frames (all 64 ADC channels, 500 Hz; taps.py). The tick rows carry the
48 tap pressures in Pa, through the day's wind-off zero (Zero taps; <day>/tap_zero.json) and the nominal sensor
sensitivity: empty until a zero has been taken. Recalibrate from the raw frames in post-processing.
A run's folder (<day>/data/<run>/) gets meta.json at the start (status "running") and again at the end, with the
played schedule and segments.parquet: each segment's times on the session clock, its hold window among them.
"""

import json
import math
import queue
import subprocess
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from src.config import CONFIG, ROOT
from src.hw.clock import FixedRateClock
from src.hw.tunnel.day import EVENTS_FILE, DayPaths
from src.hw.tunnel.devices import NI, TAP_COLUMNS, Devices, StandStatus, open_devices
from src.hw.tunnel.loadcell import (
    BRIDGE_COLUMNS,
    COEFFICIENT_COLUMNS,
    FREESTREAM_COLUMNS,
    LOAD_COLUMNS,
    MIN_Q_PA,
    LoadCell,
    coefficients,
    freestream,
    load_setup,
    rating_use,
    read_setup,
    load_tare,
    setup_summary,
)
from src.hw.tunnel.schedule import RAMP_DEG_S, SURFACE_COLUMNS, Segment, read_schedule, time_left_s, to_frame
from src.hw.tunnel.taps import (
    RAW_COLUMNS,
    ZERO_S,
    TapCalibration,
    TapMap,
    TapZero,
    day_tap_map,
    design_tap_map,
    raw_means,
)
from src.ml.atomic import atomic_write_text, replace, tmp_path

TICK_DT_S: float = 0.01
FLUSH_S: float = 5.0  # chunk length of the continuous files
# silence that counts as a device dropping out. The taps only count once they have been seen: a PCB without its
# sensor boards still drives the servos.
STALL_S: dict[str, float] = {"pcb": 0.5, "taps": 0.5, "daq": 0.5, "stand": 1.0}
TAP_VIEW_TICKS: int = 20  # the live tap contour averages this many ticks (0.2 s)
TAP_ROLLING_TICKS: int = 50  # the live mean-tap plot's rolling mean (0.5 s)
# the live plots' loads: forces, moments, lift, drag, and the load cell's raw volts (shown with or without a calibration)
PLOT_LOADS: list[str] = [*LOAD_COLUMNS, *FREESTREAM_COLUMNS, *BRIDGE_COLUMNS]
PRESS_PA: float = 30.0  # a hand-pressed tap: moved at least this (noise is ~0.3 Pa)...
PRESS_RATIO: float = 3.0  # ...and this many times more than any other tap
# Reached alpha within this. The stand firmware locks within FINE_TOL_PULSES = 3 (linactuator.ino), which is 0.15 deg
# near 25 deg and 0.375 deg near -9.7 deg; the run records the measured alpha, so a lock anywhere in that is fine
ALPHA_TOL_DEG: float = 0.4
ALPHA_TIMEOUT_S: float = 180.0  # a stand move this long pauses the run
STAND_RETRIES: int = 2  # re-sends of an alpha the stand stopped short of
PLOT_WINDOW_S: float = 30.0  # what the snapshot keeps for live plots
N_SURFACES: int = CONFIG.rig.n_surfaces
STREAMS: tuple[str, ...] = ("daq", "pcb", "taps", "stand", "tick")
CONDITION_SCHEMA: dict[str, Any] = {"run": pl.String, "plan_id": pl.String, "segment": pl.Int32, "phase": pl.String,
                                    "steady": pl.Boolean}
TICK_SCHEMA: dict[str, Any] = {
    "tick": pl.Int64, "t": pl.Float64, "late_ms": pl.Float32, **CONDITION_SCHEMA, "label": pl.String,
    "alpha_target": pl.Float32, "alpha": pl.Float32, "stand_state": pl.String, "stand_homed": pl.Boolean,
    "pcb_samples": pl.UInt16, "tap_samples": pl.UInt16, "daq_samples": pl.UInt16,
    **{f"cmd_{k:02d}": pl.Float32 for k in range(N_SURFACES)},
    **{f"target_{k:02d}": pl.Float32 for k in range(N_SURFACES)},
    "q": pl.Float32, "temp_c": pl.Float32, **dict.fromkeys(BRIDGE_COLUMNS, pl.Float32),
    **dict.fromkeys(LOAD_COLUMNS, pl.Float32), **dict.fromkeys(FREESTREAM_COLUMNS, pl.Float32),
    **dict.fromkeys(COEFFICIENT_COLUMNS, pl.Float32),
    **dict.fromkeys(TAP_COLUMNS, pl.Float32),
}


# ---- Continuous files -----------------------------------------------------------------------------------------------

class ChunkWriter:
    """Collects rows per stream and writes them as part-NNNNN.parquet every FLUSH_S, on its own thread."""

    def __init__(self, folder: Path, streams: tuple[str, ...] = STREAMS) -> None:
        self.folder = folder
        self.streams = streams
        self._frames: dict[str, list[tuple[pl.DataFrame, dict[str, Any]]]] = {s: [] for s in streams}
        self._ticks: list[dict[str, Any]] = []
        self._parts: dict[str, int] = dict.fromkeys(streams, 0)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.error: str | None = None
        self._thread = threading.Thread(target=self._run, name="chunk-writer", daemon=True)
        self._thread.start()

    def add(self, stream: str, frame: pl.DataFrame, conditions: dict[str, Any]) -> None:
        """Rows of one device, to be stamped with the conditions they were recorded in (here, off the tick)."""
        with self._lock:
            self._frames[stream].append((frame, conditions))

    def add_tick(self, row: dict[str, Any]) -> None:
        with self._lock:
            self._ticks.append(row)

    def _run(self) -> None:
        while not self._stop.wait(FLUSH_S):
            self.flush()

    def flush(self) -> None:
        with self._lock:
            frames, self._frames = self._frames, {s: [] for s in self.streams}
            ticks, self._ticks = self._ticks, []
        tables = {stream: [frame.with_columns(pl.lit(conditions[c], dtype).alias(c) for c, dtype in CONDITION_SCHEMA.items())
                           for frame, conditions in parts]
                  for stream, parts in frames.items()}
        if ticks:
            tables.setdefault("tick", []).append(pl.DataFrame(ticks, schema=TICK_SCHEMA, orient="row"))
        for stream, parts in tables.items():
            if not parts:
                continue
            try:
                path = self.folder / stream / f"part-{self._parts[stream]:05d}.parquet"
                path.parent.mkdir(parents=True, exist_ok=True)
                pl.concat(parts, how="diagonal_relaxed").write_parquet(tmp_path(path))
                replace(tmp_path(path), path)
                self._parts[stream] += 1
            except Exception as error:  # never lose the recorder over a write: report it, keep the rows coming
                self.error = f"writing {stream}: {error}"

    def close(self) -> None:
        self._stop.set()
        self._thread.join()
        self.flush()


# ---- Run state ------------------------------------------------------------------------------------------------------

@dataclass
class RunInputs:
    """What the operator enters for a run (meta.json)."""
    temp_c: float | None = None
    p_atm_pa: float | None = None
    q_pa: float | None = None  # the tunnel's q as read off its gauge, when no q signal is wired into the DAQ
    notes: str = ""


@dataclass
class SegmentRecord:
    segment: int
    label: str
    t_start: float
    t_alpha_done: float | None = None
    t_ramp_done: float | None = None
    t_hold_start: float | None = None
    t_hold_end: float | None = None
    resettles: int = 0
    status: str = "incomplete"  # complete, skipped, incomplete


@dataclass
class Run:
    plan_id: str
    run: str
    attempt: int
    schedule_file: Path
    segments: list[Segment]
    inputs: RunInputs
    t_start: float
    index: int = 0
    records: list[SegmentRecord] = field(default_factory=list)
    status: str = "running"
    t_end: float | None = None
    # phase timing
    phase_t0: float = 0.0
    ramp_from: list[float] = field(default_factory=list)
    ramp_s: float = 0.0
    stand_sent_t: float = 0.0
    stand_tries: int = 0
    stand_pending: bool = False  # an angle waits for the stand to stop (anything sent mid-move is swallowed)
    resume_phase: str = ""

    @property
    def segment(self) -> Segment:
        return self.segments[self.index]

    @property
    def record(self) -> SegmentRecord:
        return self.records[-1]


@dataclass(frozen=True)
class DeviceHealth:
    rate_hz: float  # rows per second over the last second
    age_s: float  # since the last row
    ok: bool


@dataclass(frozen=True)
class Snapshot:
    """What the UI shows, copied out under the lock."""
    session: str
    t: float
    phase: str
    paused: bool
    pause_reason: str
    run: str
    plan_id: str
    segment: int
    n_segments: int
    label: str
    phase_left_s: float  # time left in a settle or hold, nan otherwise
    run_left_s: float  # rough time left in the run (schedule.time_left_s), nan between runs
    alpha_target: float
    stand: StandStatus | None
    stand_log: list[str]
    pcb_log: list[str]
    health: dict[str, DeviceHealth]
    cmd: list[float]
    target: list[float]
    q: float
    late_ticks: int
    messages: list[str]
    plot: dict[str, np.ndarray]  # t, alpha, alpha_target, steady, cmd (T, 12), PLOT_LOADS, q, taps_mean, taps_rolling
    taps_pa: np.ndarray | None  # the 48 taps over the last TAP_VIEW_TICKS [Pa], layout order; None without frames
    taps_working: np.ndarray | None  # (48,) bool: False for a tap whose channel is off-scale (sensor broken)
    tap_zero: str  # when the zero in use was taken ("" if none: taps_pa is then swamped by the sensor offsets)
    tap_zeroing: bool  # a zero is being taken
    tap_status: str  # the PCB's ADC health: which answer, CRC errors, missed and dropped frames
    tap_pressed: str  # the channel that moved most, for mapping by hand ("" while none stands out)
    loadcell_status: str  # the load cell: "" without the NI DAQ, else what it is missing or which tare it uses
    load_rating: list[float] | None  # the load cell's rated range per load (LOAD_COLUMNS), from daq.json; None: not known
    load_use: dict[str, float]  # each load's latest value as a fraction of its rating (empty: no rating or no loads)


# ---- Recorder -------------------------------------------------------------------------------------------------------

class Recorder:
    def __init__(self, paths: DayPaths, stand: str = "mock", pcb: str = "mock", daq: str = "mock") -> None:
        self.paths = paths
        self.specs = {"stand": stand, "pcb": pcb, "daq": daq}
        self.session = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.folder = paths.continuous_dir / self.session
        self.started_utc = datetime.now(UTC)
        self._t0 = time.perf_counter()
        self.devices: Devices | None = None
        self.writer: ChunkWriter | None = None
        self._commands: queue.Queue[tuple[str, tuple[Any, ...]]] = queue.Queue()
        self._lock = threading.Lock()
        self._running = threading.Event()
        self._thread: threading.Thread | None = None

        # state, touched only by the tick thread
        self.run: Run | None = None
        self.phase = "idle"
        self.paused = False
        self.pause_reason = ""
        self.cmd = [0.0] * N_SURFACES
        self.target = [0.0] * N_SURFACES
        self.alpha_target = math.nan
        self.stand: StandStatus | None = None
        self.last_seen: dict[str, float] = {}
        self.arrivals: dict[str, deque[tuple[float, int]]] = {s: deque() for s in ("pcb", "taps", "daq", "stand")}
        # the taps as the day workbook's Tap map tab gives them (the design master, loudly, if it has none)
        self.tap_map_problem = ""
        try:
            tap_map: TapMap = day_tap_map(paths)
        except (OSError, ValueError, KeyError) as error:
            tap_map, self.tap_map_problem = design_tap_map(), str(error)
        self.taps = TapCalibration(TapZero.load(paths.tap_zero_file), tap_map)
        # the load cell, with the NI DAQ: the day's setup (daq.json) and the tare in use; reloaded on reload_loadcell
        self.loadcell: LoadCell | None = None
        self.load_rating: list[float] | None = None  # the load cell's rating (daq.json), read on start and reload
        self.zeroing: tuple[float, list[np.ndarray]] | None = None  # (end time, raw frames so far) while zeroing
        self.tap_view: deque[np.ndarray] = deque(maxlen=TAP_VIEW_TICKS)  # per-tick raw means
        self.taps_working = np.ones(CONFIG.rig.n_taps, dtype=bool)  # off-scale taps (broken sensors) are False
        self.tap_status = "no pressure frames yet"
        self.q = math.nan
        self.tick = 0
        self.clock = FixedRateClock(TICK_DT_S)
        self.messages: deque[str] = deque(maxlen=200)
        self.plot: deque[tuple[float, ...]] = deque(maxlen=int(PLOT_WINDOW_S / TICK_DT_S))
        # the current run's (steady, q, alpha) per tick, for its meta statistics: three floats, not whole rows, so a
        # long run does not fill the heap with dicts (the garbage collector's pauses grow with them)
        self.run_ticks: list[tuple[bool, float, float]] = []
        self.git = git_commit()  # once: git status takes ~50 ms, far too long inside the 100 Hz tick
        self._snapshot: Snapshot | None = None

    def now(self) -> float:
        return time.perf_counter() - self._t0

    # ---- lifecycle --------------------------------------------------------------------------------------------------

    def start(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        self.load_rating = read_setup(self.paths).rating  # with any DAQ: the mock's loads are drawn against it too
        if self.specs["daq"] == NI:
            self.loadcell = LoadCell(load_setup(self.paths), load_tare(self.paths))
        self.devices = open_devices(self.specs["stand"], self.specs["pcb"], self.specs["daq"], self.now,
                                    self.loadcell.setup if self.loadcell else None)
        self.writer = ChunkWriter(self.folder)
        atomic_write_text(self.folder / "session.json", json.dumps({
            "session": self.session, "start_time": self.started_utc.isoformat(), "devices": self.specs,
            "tick_dt_s": TICK_DT_S, "git_commit": self.git, "rig_params": CONFIG.rig.model_dump(mode="json"),
        }, indent=2))
        self._running.set()
        self._thread = threading.Thread(target=self._loop, name="recorder", daemon=True)
        self._thread.start()
        self._say(f"session {self.session} started, recording to {self.folder}")
        source = Path(self.taps.tap_map.source).name
        self._say(f"TAP MAP PROBLEM: {self.tap_map_problem}; using the design master ({source}) instead"
                  if self.tap_map_problem else f"taps read where {source} (tab Tap map) says")

    def stop(self) -> None:
        """Abort any run, surfaces home (parked, watchdog off: nothing moves after), stop recording, close the devices."""
        if self._thread is not None:
            self._commands.put(("shutdown", ()))
            self._thread.join(timeout=5.0)
        self._running.clear()
        if self.devices is not None:
            self.devices.close()  # the PCB's close sends it home
        if self.writer is not None:
            self.writer.close()

    # ---- controls (any thread) --------------------------------------------------------------------------------------

    def start_run(self, plan_id: str, inputs: RunInputs) -> None:
        self._commands.put(("start_run", (plan_id, inputs)))

    def pause(self, reason: str = "operator") -> None:
        self._commands.put(("pause", (reason,)))

    def resume(self) -> None:
        self._commands.put(("resume", ()))

    def next_segment(self) -> None:
        self._commands.put(("next", ()))

    def abort(self) -> None:
        self._commands.put(("abort", ()))

    def neutral(self) -> None:
        """Surfaces to neutral at once (no ramp) and pause any run."""
        self._commands.put(("neutral", ()))

    def home_surfaces(self) -> None:
        """Surfaces to their power-up (home) positions at once (CONFIG.rig.power_up_us: the splitters part open) and
        pause any run. Resume ramps back to the run's targets from there."""
        self._commands.put(("home_surfaces", ()))

    def reset_pcb(self) -> None:
        """Reset the PCB board (servos to neutral) and reconnect; pauses any run."""
        self._commands.put(("reset_pcb", ()))

    def home_stand(self) -> None:
        self._commands.put(("home", ()))

    def stand_to(self, deg: float) -> None:
        """Move the stand by hand, between runs only."""
        self._commands.put(("stand_to", (deg,)))

    def reload_loadcell(self) -> None:
        """Re-read the day's load cell setup (daq.json) and tare: after editing daq.json or taking a tare. The
        inputs and rate stay as opened (restart recording to change those)."""
        self._commands.put(("reload_loadcell", ()))

    def zero_taps(self) -> None:
        """Take a wind-off zero of every pressure channel over the next ZERO_S (the tunnel must be off), save it with
        the day and use it from then on."""
        self._commands.put(("zero_taps", ()))

    def snapshot(self) -> Snapshot | None:
        with self._lock:
            return self._snapshot

    # ---- tick loop --------------------------------------------------------------------------------------------------

    def _loop(self) -> None:
        self.clock.start()
        try:
            while self._running.is_set():
                self.clock.wait()
                try:
                    if not self._tick():
                        break
                except Exception:
                    # Keep recording: a bug in one tick must not stop the data. Surfaces neutral, any run paused.
                    self._say("ERROR in the recorder tick:\n" + traceback.format_exc())
                    self.cmd = [0.0] * N_SURFACES
                    if self.run is not None and not self.paused:
                        self._pause("recorder error (see messages)")
        finally:
            self.clock.close()

    def _tick(self) -> bool:
        assert self.devices is not None and self.writer is not None
        t = self.now()
        while not self._commands.empty():
            name, args = self._commands.get_nowait()
            if name == "shutdown":
                if self.run is not None:
                    self._finish_run("aborted", t)
                return False
            self._handle(name, args, t)

        frames = self._drain(t)
        self._check_devices(t)
        if self.run is not None and not self.paused:
            self._advance(t)
        elif self.run is None and self.phase == "return":
            self._ramp_home(t)
        if self.phase != "no_commands":
            self.devices.pcb.command(self.cmd)
        row = self._tick_row(t, frames)
        self.writer.add_tick(row)
        if self.run is not None:
            nan = math.nan
            self.run_ticks.append((bool(row["steady"]), nan if row["q"] is None else row["q"],
                                   nan if row["alpha"] is None else row["alpha"]))
        self._publish(t, row)
        self.tick += 1
        return True

    def _conditions(self) -> dict[str, Any]:
        run = self.run
        return {
            "run": run.run if run else None,
            "plan_id": run.plan_id if run else None,
            "segment": run.index if run else None,
            "phase": "paused" if self.paused else self.phase,
            "steady": self._steady(),
        }

    def _steady(self) -> bool:
        return not self.paused and self.phase in ("hold", "operator")

    def _drain(self, t: float) -> dict[str, pl.DataFrame]:
        assert self.devices is not None and self.writer is not None
        conditions = self._conditions()
        frames: dict[str, pl.DataFrame] = {}
        pcb, daq, stand = self.devices.pcb, self.devices.daq, self.devices.stand
        for name, drain in (("pcb", pcb.drain), ("taps", pcb.drain_taps), ("daq", daq.drain), ("stand", stand.drain)):
            frame = drain()
            if frame is None or frame.is_empty():
                continue
            frames[name] = frame
            self.last_seen[name] = t
            self.arrivals[name].append((t, frame.height))
            self.writer.add(name, frame, conditions)
        if "taps" in frames:
            self._take_taps(frames["taps"])
        if self.zeroing is not None and t >= self.zeroing[0]:
            self._finish_zero()
        if "stand" in frames:
            last = frames["stand"].row(-1, named=True)
            self.stand = StandStatus(t=last["t"], aoa_deg=float(last["aoa_deg"]), target_deg=float(last["target_deg"]),
                                     state=str(last["state"]), homed=bool(last["homed"]))
        if "daq" in frames and "q" in frames["daq"].columns:
            self.q = float(frames["daq"]["q"].mean())  # type: ignore[arg-type]
        return frames

    def _take_taps(self, frame: pl.DataFrame) -> None:
        """Feed a zero being taken, and keep the ADC health line."""
        if self.zeroing is not None:
            self.zeroing[1].append(frame.select(RAW_COLUMNS).to_numpy())
        last = frame.row(-1, named=True)
        ok = int(last["adcs_ok"])
        missing = [f"{'A' if a < 4 else 'B'}{a % 4 + 1}" for a in range(8) if not ok >> a & 1]
        boards = [b for b in "AB" if all(f"{b}{n}" in missing for n in range(1, 5))]
        adcs = ("all 8 ADCs answering" if not missing else
                f"<b style='color:#e57373'>ADCs NOT answering: {', '.join(missing)}</b>"
                + (f" (sensor board {' and '.join(boards)}: check its ribbon, J4 = A, J5 = B)" if boards else "")
                + (". Board A sets the frame timing: without it frames barely come" if "A" in boards else ""))
        working = self.taps.working(np.array([last[c] for c in RAW_COLUMNS], dtype=np.float64))
        dead = ", ".join(TAP_COLUMNS[i] for i in np.flatnonzero(~working))
        self.tap_status = (f"{adcs}, since power-up: CRC errors {last['crc_errors']}, missed {last['missed']}, "
                           f"dropped {last['dropped']}" + (f"<br>broken, left out (off-scale, or marked in the Tap map): {dead}" if dead else ""))

    def _finish_zero(self) -> None:
        assert self.zeroing is not None
        raw = self.zeroing[1]
        self.zeroing = None
        if not raw:
            self._say("no pressure frames came while zeroing: zero NOT taken (is the PCB streaming?)")
            return
        zero = TapZero.from_raw(np.concatenate(raw).astype(np.float64))
        zero.save(self.paths.tap_zero_file)
        self.paths.tap_zeros_dir.mkdir(exist_ok=True)  # and kept by when, so no zero is ever overwritten
        zero.save(self.paths.tap_zeros_dir / f"{datetime.fromisoformat(zero.time):%Y%m%d-%H%M%S}.json")
        self.taps = TapCalibration(zero, self.taps.tap_map)
        self._say(f"taps zeroed: {zero.frames} frames averaged, saved to {self.paths.tap_zero_file}")

    def health(self, t: float) -> dict[str, DeviceHealth]:
        out = {}
        for name, arrivals in self.arrivals.items():
            if self.devices is not None and not self.devices.on[name]:
                continue  # off: nothing expected from it
            while arrivals and arrivals[0][0] < t - 1.0:
                arrivals.popleft()
            age = t - self.last_seen.get(name, -math.inf)
            out[name] = DeviceHealth(rate_hz=sum(n for _, n in arrivals), age_s=age, ok=age < STALL_S[name])
        return out

    def _check_devices(self, t: float) -> None:
        if self.run is None or self.paused or t < 1.0:
            return
        dead = [name for name, h in self.health(t).items() if not h.ok and (name != "taps" or name in self.last_seen)]
        if dead:
            self._pause(f"no data from {', '.join(dead)}")

    # ---- run playing ------------------------------------------------------------------------------------------------

    def _handle(self, name: str, args: tuple[Any, ...], t: float) -> None:
        assert self.devices is not None
        run = self.run
        if name == "start_run":
            if run is not None:
                self._say(f"run {run.run} is still going: abort it first")
                return
            self._start_run(args[0], args[1], t)
        elif name == "pause":
            if run is not None and not self.paused:
                self._pause(args[0])
        elif name == "resume":
            if run is not None and self.paused:
                self._resume(t)
        elif name == "next":
            if run is not None:
                if self.phase == "operator":
                    run.record.t_hold_end = t
                    run.record.status = "complete"
                else:
                    run.record.status = "skipped"
                    self._say(f"{run.run}: segment {run.index} skipped")
                self._next_segment(t)
        elif name == "abort":
            if run is not None:
                if self.phase == "alpha" and self.stand is not None and not self.stand.idle:
                    self.devices.stand.stop()
                self._finish_run("aborted", t)
        elif name == "neutral":
            self.cmd = [0.0] * N_SURFACES
            self.target = [0.0] * N_SURFACES
            if run is not None and not self.paused:
                self._pause("surfaces sent to neutral")
            self._say("surfaces to neutral")
        elif name == "home_surfaces":
            self.cmd = CONFIG.rig.power_up_deg()
            self.target = list(self.cmd)
            if self.phase == "return":
                self.phase = "idle"  # not back to neutral after all: stay home
            if run is not None and not self.paused:
                self._pause("surfaces sent home")
            self._say("surfaces home")
        elif name == "reset_pcb":
            pcb = self.devices.pcb
            if not hasattr(pcb, "reset"):
                self._say("the PCB is not a real board (mock or off): nothing to reset")
                return
            if run is not None and not self.paused:
                self._pause("PCB reset: servos to neutral")
            self._say("resetting the PCB ...")
            # ~3 s while it reboots: never inside the 100 Hz tick
            threading.Thread(target=lambda: self._say(pcb.reset()), name="pcb-reset", daemon=True).start()
        elif name in ("home", "stand_to") and not self.devices.on["stand"]:
            self._say("the stand is off")
        elif name == "home":
            if run is not None and not self.paused:
                self._say("homing is only allowed between runs or with the run paused")
            else:
                self.devices.stand.home()
        elif name == "stand_to":
            if run is not None:
                self._say("move the stand by hand only between runs")
            elif self.stand is not None and not self.stand.idle:
                self._say("the stand is busy: wait until it is idle")
            else:
                self.alpha_target = float(args[0])
                self.devices.stand.go_to(self.alpha_target)
        elif name == "reload_loadcell":
            self.load_rating = read_setup(self.paths).rating
            if self.loadcell is None:
                self._say("load cell rating reloaded" + ("" if self.load_rating else " (none in daq.json)")
                          + "; the rest of the setup is only used with the NI DAQ")
            else:
                self.loadcell = LoadCell(load_setup(self.paths), load_tare(self.paths))
                tare = self.loadcell.tare
                self._say(f"load cell setup reloaded; tare {'from ' + tare.run if tare else 'none'}"
                          + ("; loads UNTARED until a wind-off tare, no coefficients"
                             if self.loadcell.setup.calibrated and not self.loadcell.tared
                             else f"; {self.loadcell.ready}" if self.loadcell.ready
                             else ": loads and coefficients live"))
        elif name == "zero_taps":
            if not self.devices.on["taps"]:
                self._say("the PCB is off: no taps to zero")
            elif run is not None and not self.paused:
                self._say("zero the taps between runs (or paused), with the tunnel off")
            else:
                self.zeroing = (t + ZERO_S, [])
                self._say(f"zeroing the taps over {ZERO_S:g} s: the tunnel must be off")

    def _start_run(self, plan_id: str, inputs: RunInputs, t: float) -> None:
        schedule_file = self.paths.schedule_file(plan_id)
        try:
            segments = read_schedule(schedule_file)
        except (OSError, ValueError) as error:
            self._say(f"cannot start {plan_id}: {error}")
            return
        if not segments:
            self._say(f"cannot start {plan_id}: its schedule is empty")
            return
        run_id, attempt = self.paths.next_run_id(plan_id)
        self.run = Run(plan_id=plan_id, run=run_id, attempt=attempt, schedule_file=schedule_file, segments=segments,
                       inputs=inputs, t_start=t)
        self.paused, self.pause_reason = False, ""
        self.run_ticks = []
        self.paths.run_dir(run_id).mkdir(parents=True, exist_ok=True)
        to_frame(segments).write_csv(self.paths.run_dir(run_id) / "actuators.csv")
        self._write_meta(t)
        self._say(f"run {run_id} started ({plan_id}, {len(segments)} segments)")
        self._enter_segment(t)

    def _enter_segment(self, t: float) -> None:
        run = self.run
        assert run is not None and self.devices is not None
        seg = run.segment
        run.records.append(SegmentRecord(segment=run.index, label=seg.label, t_start=t))
        run.stand_tries = 0
        self.target = list(seg.deg)
        self._go_alpha(t)

    def _go_alpha(self, t: float) -> None:
        """Send the segment's alpha unless the stand is already there and idle."""
        run = self.run
        assert run is not None and self.devices is not None
        alpha = run.segment.alpha_deg
        self.alpha_target = alpha
        self.phase = "alpha"
        run.phase_t0 = t
        if self._stand_at(alpha):
            self._alpha_done(t)
            return
        run.stand_sent_t = t
        if self.stand is not None and not self.stand.idle:
            # Never send an angle to a moving stand: the firmware aborts the move and swallows whatever else
            # arrives with it. Stop it, then send the angle once it reports idle.
            self.devices.stand.stop()
            run.stand_pending = True
            return
        run.stand_pending = False
        self.devices.stand.go_to(alpha)

    def _stand_at(self, alpha: float) -> bool:
        """The stand is idle at `alpha`. With the stand off, alpha is set by hand and always counts as reached
        (the alpha column stays empty: nothing measured it)."""
        assert self.devices is not None
        if not self.devices.on["stand"]:
            return True
        s = self.stand
        return (s is not None and s.idle and math.isfinite(s.aoa_deg) and abs(s.aoa_deg - alpha) <= ALPHA_TOL_DEG
                and math.isfinite(s.target_deg) and abs(s.target_deg - alpha) < 0.01)

    def _alpha_done(self, t: float) -> None:
        run = self.run
        assert run is not None
        run.record.t_alpha_done = t
        self._start_ramp(t)

    def _start_ramp(self, t: float) -> None:
        run = self.run
        assert run is not None
        run.ramp_from = list(self.cmd)
        run.ramp_s = max(abs(b - a) for a, b in zip(self.cmd, self.target, strict=True)) / run.segment.ramp_deg_s
        run.phase_t0 = t
        self.phase = "ramp"

    def _advance(self, t: float) -> None:
        run = self.run
        assert run is not None and self.devices is not None
        seg = run.segment
        elapsed = t - run.phase_t0
        if self.phase == "alpha":
            s = self.stand
            fresh = s is not None and s.t > run.stand_sent_t + 0.2  # a status from after the command
            if run.stand_pending:
                if fresh and s is not None and s.idle:
                    run.stand_pending = False
                    self.devices.stand.go_to(seg.alpha_deg)
                    run.stand_sent_t = t
                elif elapsed > ALPHA_TIMEOUT_S:
                    self._pause("the stand did not stop to take its new angle")
            elif s is not None and fresh and math.isnan(s.aoa_deg):
                self._pause("the stand's position is unknown: home it ('Home stand'), then resume")
            elif fresh and self._stand_at(seg.alpha_deg):
                self._alpha_done(t)
            elif fresh and s is not None and s.idle and abs(s.target_deg - seg.alpha_deg) < 0.01:
                if run.stand_tries < STAND_RETRIES:  # stopped short (fine adjust gave up): try again
                    run.stand_tries += 1
                    self.devices.stand.go_to(seg.alpha_deg)
                    run.stand_sent_t = t
                else:
                    self._pause(f"the stand stopped at {s.aoa_deg:.2f}, not {seg.alpha_deg:.2f} deg")
            elif elapsed > ALPHA_TIMEOUT_S:
                self._pause(f"the stand took over {ALPHA_TIMEOUT_S:.0f} s to reach {seg.alpha_deg:.2f} deg")
        elif self.phase == "ramp":
            f = 1.0 if run.ramp_s <= 0 else min(1.0, elapsed / run.ramp_s)
            self.cmd = [a + (b - a) * f for a, b in zip(run.ramp_from, self.target, strict=True)]
            if f >= 1.0:
                run.record.t_ramp_done = t
                self._start_settle(t)
        elif self.phase == "settle":
            if not self._still(seg):
                self._resettle(t)
            elif elapsed >= seg.settle_s:
                if seg.mode == "stop_commands":
                    self.phase = "no_commands"
                    self._say("surface commands stopped: the surfaces should go to neutral by themselves")
                else:
                    self.phase = "hold"
                    run.record.t_hold_start = t
                run.phase_t0 = t
        elif self.phase == "hold":
            if not self._still(seg):
                self._resettle(t)
            elif elapsed >= seg.hold_s:
                run.record.t_hold_end = t
                if seg.mode == "operator":
                    self.phase = "operator"  # still steady; Next ends it
                    self._say(f"{run.run} segment {run.index}: held {seg.hold_s:.0f} s, press Next when ready")
                else:
                    run.record.status = "complete"
                    self._next_segment(t)
        elif self.phase == "operator":
            if self._still(seg):
                run.record.t_hold_end = t
            else:
                self._resettle(t)
        elif self.phase == "no_commands":
            if elapsed >= seg.hold_s:
                self.cmd = [0.0] * N_SURFACES  # the watchdog has put them at neutral: carry on from there
                run.record.status = "complete"
                self._next_segment(t)

    def _still(self, seg: Segment) -> bool:
        return self._stand_at(seg.alpha_deg)

    def _start_settle(self, t: float) -> None:
        assert self.run is not None
        self.phase = "settle"
        self.run.phase_t0 = t

    def _resettle(self, t: float) -> None:
        run = self.run
        assert run is not None
        run.record.resettles += 1
        run.record.t_hold_start = None
        run.record.t_hold_end = None
        if self.stand is not None and not self._stand_at(run.segment.alpha_deg) and self.stand.idle:
            self._say(f"{run.run} segment {run.index}: the stand moved off alpha; going back")
            self._go_alpha(t)
            return
        self._start_settle(t)

    def _next_segment(self, t: float) -> None:
        run = self.run
        assert run is not None
        if run.index + 1 >= len(run.segments):
            self._finish_run("complete", t)
            return
        run.index += 1
        self._enter_segment(t)

    def _pause(self, reason: str) -> None:
        assert self.run is not None and self.devices is not None
        self.run.resume_phase = self.phase
        self.paused, self.pause_reason = True, reason
        if self.phase == "alpha" and self.stand is not None and not self.stand.idle:
            self.devices.stand.stop()
        self._say(f"{self.run.run} PAUSED: {reason}")

    def _resume(self, t: float) -> None:
        run = self.run
        assert run is not None
        self.paused, self.pause_reason = False, ""
        self.target = list(run.segment.deg)  # "Neutral" may have changed them
        self._say(f"{run.run} resumed")
        if run.resume_phase == "alpha" or not self._stand_at(run.segment.alpha_deg):
            self._go_alpha(t)
        elif run.resume_phase == "ramp" or self.cmd != self.target:
            self._start_ramp(t)  # from wherever the surfaces are now
        else:
            run.record.t_hold_start = None
            run.record.t_hold_end = None
            self._start_settle(t)  # the hold starts again: the pause broke it

    def _ramp_home(self, t: float) -> None:
        """Between runs: surfaces back to neutral at RAMP_DEG_S."""
        step = RAMP_DEG_S * TICK_DT_S
        self.cmd = [c - max(-step, min(step, c)) for c in self.cmd]
        self.target = [0.0] * N_SURFACES
        if all(c == 0.0 for c in self.cmd):
            self.phase = "idle"

    def _finish_run(self, status: str, t: float) -> None:
        run = self.run
        assert run is not None
        run.status, run.t_end = status, t
        if run.records and run.record.status == "incomplete" and status == "complete":
            run.record.status = "complete"
        self._write_meta(t)
        self._write_segments()
        self._say(f"run {run.run} {status}: {sum(r.status == 'complete' for r in run.records)} of "
                  f"{len(run.segments)} segments complete")
        self.run = None
        self.paused, self.pause_reason = False, ""
        self.phase = "return"

    # ---- run files --------------------------------------------------------------------------------------------------

    def _write_segments(self) -> None:
        run = self.run
        assert run is not None
        table = pl.DataFrame([r.__dict__ for r in run.records], schema={
            "segment": pl.Int32, "label": pl.String, "t_start": pl.Float64, "t_alpha_done": pl.Float64,
            "t_ramp_done": pl.Float64, "t_hold_start": pl.Float64, "t_hold_end": pl.Float64, "resettles": pl.Int32,
            "status": pl.String,
        })
        targets = to_frame(run.segments).select("segment", "mode", "alpha_deg", *SURFACE_COLUMNS, "settle_s", "hold_s")
        path = self.paths.run_dir(run.run) / "segments.parquet"
        table.join(targets.cast({"segment": pl.Int32}), on="segment", how="left").write_parquet(tmp_path(path))
        replace(tmp_path(path), path)

    def _write_meta(self, t: float) -> None:
        run = self.run
        assert run is not None
        ticks = np.array(self.run_ticks, dtype=float).reshape(-1, 3)
        steady = ticks[ticks[:, 0] > 0]
        column = {"q": 1, "alpha": 2}

        def stat(key: str, fn: Callable[[np.ndarray], float]) -> float | None:
            values = steady[:, column[key]]
            values = values[np.isfinite(values)]
            return float(fn(values)) if len(values) else None

        rho = None
        if run.inputs.temp_c is not None and run.inputs.p_atm_pa is not None:
            rho = run.inputs.p_atm_pa / (287.05 * (run.inputs.temp_c + 273.15))
        meta = {
            "run": run.run, "plan_id": run.plan_id, "plan_file": str(self.paths.plan_file),
            "attempt": run.attempt, "status": run.status,
            "session": self.session,
            "t_start": run.t_start, "t_end": run.t_end if run.t_end is not None else t,
            "start_time": (self.started_utc + timedelta(seconds=run.t_start)).isoformat(),
            "end_time": None if run.t_end is None else (self.started_utc + timedelta(seconds=run.t_end)).isoformat(),
            "tick_dt_s": TICK_DT_S, "n_ticks": len(self.run_ticks),
            "n_segments": len(run.segments),
            "n_complete": sum(r.status == "complete" for r in run.records),
            "speed_m_s_planned": run.segments[0].speed_m_s,
            "q_mean_pa": stat("q", np.mean), "q_std_pa": stat("q", np.std),
            "alpha_mean_deg": stat("alpha", np.mean), "alpha_std_deg": stat("alpha", np.std),
            "temp_c": run.inputs.temp_c, "p_atm_pa": run.inputs.p_atm_pa, "rho_kg_m3": rho,
            "p_ref_pa": None,  # TODO: what the transducers' reference side connects to
            "alpha_offset_deg": self.loadcell.setup.alpha_offset_deg if self.loadcell else None,
            # the DAQ setup and tare the tick rows' loads used (the raw volts are in the daq stream)
            "loadcell": None if self.loadcell is None else setup_summary(self.loadcell.setup, self.loadcell.tare),
            "tap_cal_file": None,  # TODO: per-sensor sensitivities; the nominal one is in rig_params
            # the wind-off zero the tick rows' tap pressures used (the raw frames are in the taps stream)
            "tap_zero": None if self.taps.zero is None else {
                "time": self.taps.zero.time, "frames": self.taps.zero.frames, "volts": list(self.taps.zero.volts)},
            "tap_map": self.taps.tap_map.summary(),  # where each tap was read (the day workbook's Tap map)
            "devices": self.specs,
            "rig_params": CONFIG.rig.model_dump(mode="json"),
            "schedule_file": str(run.schedule_file),
            "git_commit": self.git,
            "operator_notes": run.inputs.notes,
        }
        atomic_write_text(self.paths.run_dir(run.run) / "meta.json", json.dumps(meta, indent=2))

    # ---- tick row and snapshot --------------------------------------------------------------------------------------

    def _tick_row(self, t: float, frames: dict[str, pl.DataFrame]) -> dict[str, Any]:
        run = self.run
        seg = run.segment if run else None
        stand = self.stand
        row: dict[str, Any] = {
            "tick": self.tick, "t": t, "late_ms": self.clock.last_lateness * 1000,
            **self._conditions(),
            "label": seg.label if seg else None,
            "alpha_target": self.alpha_target,
            "alpha": stand.aoa_deg if stand else None,
            "stand_state": stand.state if stand else None,
            "stand_homed": stand.homed if stand else None,
            "pcb_samples": frames["pcb"].height if "pcb" in frames else 0,
            "tap_samples": frames["taps"].height if "taps" in frames else 0,
            "daq_samples": frames["daq"].height if "daq" in frames else 0,
            **{f"cmd_{k:02d}": c for k, c in enumerate(self.cmd)},
            **{f"target_{k:02d}": c for k, c in enumerate(self.target)},
        }
        means_daq = column_means(frames.get("daq"))
        q = means_daq.get("q")
        if q is None and run is not None:
            q = run.inputs.q_pa  # read off the tunnel's gauge, when no q signal is wired in
        row["q"] = q
        row["temp_c"] = means_daq.get("temp_c")
        for c in BRIDGE_COLUMNS:
            row[c] = means_daq.get(c)
        alpha = row["alpha"] if row["alpha"] is not None else (
            None if math.isnan(self.alpha_target) else self.alpha_target)  # the stand off: alpha as set
        if self.loadcell is not None:
            alpha = self.loadcell.model_alpha(alpha)
            volts = [means_daq.get(c) for c in BRIDGE_COLUMNS]
            loads = None if None in volts else self.loadcell.loads(
                np.array([volts], dtype=np.float64), np.array([math.nan if alpha is None else alpha]))
        else:  # the mock DAQ gives loads straight away
            values = [means_daq.get(c) for c in LOAD_COLUMNS]
            loads = None if None in values else np.array([values], dtype=np.float64)
        for i, c in enumerate(LOAD_COLUMNS):
            row[c] = None if loads is None else float(loads[0, i])
        # lift and drag need only alpha; the coefficients q too (else recompute them afterwards: loadcell.recompute)
        known = loads is not None and alpha is not None
        lift_drag = freestream(loads, np.array([alpha])) if known else None
        for i, c in enumerate(FREESTREAM_COLUMNS):
            row[c] = None if lift_drag is None else float(lift_drag[0, i])
        tared = self.loadcell is None or self.loadcell.tared  # untared loads: no coefficients from them
        coefs = (coefficients(loads, np.array([q]), np.array([alpha]))
                 if known and tared and q is not None and q >= MIN_Q_PA else None)
        for i, c in enumerate(COEFFICIENT_COLUMNS):
            row[c] = None if coefs is None else float(coefs[0, i])
        raw = raw_means(frames.get("taps"))
        if raw is not None:
            self.tap_view.append(raw)
            self.taps_working = self.taps.working(raw)
        pressures = None if raw is None or self.taps.zero is None else self.taps.pascals(raw).tolist()
        for i, c in enumerate(TAP_COLUMNS):
            row[c] = None if pressures is None else pressures[i]
        return row

    def _tap_view(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """The live tap view: the 48 taps [Pa] over TAP_VIEW_TICKS, and which are working (not off-scale)."""
        if not self.tap_view:
            return None, None
        raw = np.mean(self.tap_view, axis=0)
        return self.taps.pascals(raw), self.taps.working(raw)

    def _pressed(self, taps_pa: np.ndarray | None) -> str:
        """For mapping taps by hand (wind off, zeroed): suck or blow on one tap and this names the sensor channel that
        moved, and the tap the tap map gives that channel. "" unless one tap stands clear of the rest."""
        if taps_pa is None or self.taps.zero is None:
            return ""
        pa = np.where(self.taps_working, taps_pa, 0.0)
        i = int(np.argmax(np.abs(pa)))
        others = np.delete(np.abs(pa), i)
        if abs(pa[i]) < PRESS_PA or abs(pa[i]) < PRESS_RATIO * float(others.max()):
            return ""
        return f"moving: {self.taps.tap_map.channels[i]}  =  {TAP_COLUMNS[i]} in the tap map  ({pa[i]:+.0f} Pa)"

    def _publish(self, t: float, row: dict[str, Any]) -> None:
        # the working taps only: an off-scale sensor reads -15 kPa and would swamp the mean
        taps = [row[c] for c, ok in zip(TAP_COLUMNS, self.taps_working, strict=True) if ok and row[c] is not None]
        nan = math.nan
        self.plot.append((t, row["alpha"] if row["alpha"] is not None else nan, self.alpha_target,
                          1.0 if row["steady"] else 0.0, *(nan if row[c] is None else row[c] for c in PLOT_LOADS),
                          row["q"] if row["q"] is not None else nan, float(np.mean(taps)) if taps else nan, *self.cmd))
        if self.tick % 5:  # the UI polls at ~10 Hz: a fresh snapshot every 50 ms is plenty
            return
        array = np.array(self.plot, dtype=float)
        names = ["t", "alpha", "alpha_target", "steady", *PLOT_LOADS, "q", "taps_mean"]
        plot = {n: array[:, i] for i, n in enumerate(names)}
        plot["cmd"] = array[:, len(names):]
        plot["taps_rolling"] = pl.Series(plot["taps_mean"], nan_to_null=True).rolling_mean(
            TAP_ROLLING_TICKS, min_samples=1).fill_null(nan).to_numpy()
        run = self.run
        left = math.nan
        if run is not None and not self.paused and self.phase in ("settle", "hold", "no_commands"):
            span = run.segment.settle_s if self.phase == "settle" else run.segment.hold_s
            left = max(0.0, span - (t - run.phase_t0))
        assert self.devices is not None
        messages = list(self.messages)
        if self.writer is not None and self.writer.error:
            messages.append(f"WRITE ERROR: {self.writer.error}")
        if self.devices.on["taps"] and "taps" in self.last_seen and t - self.last_seen["taps"] > STALL_S["taps"]:
            self.tap_view.clear()  # stale: show nothing rather than an old frame as if live
        taps_pa, taps_working = self._tap_view()
        snapshot = Snapshot(
            session=self.session, t=t, phase=self.phase, paused=self.paused, pause_reason=self.pause_reason,
            run=run.run if run else "", plan_id=run.plan_id if run else "",
            segment=run.index if run else -1, n_segments=len(run.segments) if run else 0,
            label=run.segment.label if run else "", phase_left_s=left,
            run_left_s=math.nan if run is None else time_left_s(run.segments, run.index, self.phase, left),
            alpha_target=self.alpha_target,
            stand=self.stand, stand_log=self.devices.stand.log(), pcb_log=self.devices.pcb.log(), health=self.health(t), cmd=list(self.cmd),
            target=list(self.target), q=self.q, late_ticks=self.clock.misses, messages=messages, plot=plot,
            taps_pa=taps_pa, taps_working=taps_working, tap_zero=self.taps.zero.time if self.taps.zero else "",
            tap_zeroing=self.zeroing is not None, tap_status=self.tap_status, tap_pressed=self._pressed(taps_pa),
            loadcell_status=self._loadcell_status(), load_rating=self.load_rating, load_use=self._load_use(row),
        )
        with self._lock:
            self._snapshot = snapshot

    def _load_use(self, row: dict[str, Any]) -> dict[str, float]:
        """The latest tick's loads as fractions of the load cell's rating (none without a rating or loads)."""
        if self.load_rating is None or any(row[c] is None for c in LOAD_COLUMNS):
            return {}
        use = rating_use(np.array([row[c] for c in LOAD_COLUMNS], dtype=np.float64), self.load_rating)
        return dict(zip(LOAD_COLUMNS, use.tolist(), strict=True))

    def _loadcell_status(self) -> str:
        if self.loadcell is None:
            return ""
        tare = self.loadcell.tare
        if tare is None and self.loadcell.setup.calibrated:
            return "loads UNTARED (weight and offsets in them; no coefficients): take a wind-off tare"
        return self.loadcell.ready or (f"loads live: tare from {tare.run if tare else '?'}, alpha offset "
                                       f"{self.loadcell.setup.alpha_offset_deg:+.2f} deg")

    def _say(self, text: str) -> None:
        """A message for the operator, also kept in the session's events.jsonl (on the session clock) so the day's
        timeline can show pauses with their reasons, aborts, zeros and errors."""
        now = datetime.now()
        self.messages.append(f"{now:%H:%M:%S}  {text}")
        try:
            with (self.folder / EVENTS_FILE).open("a", encoding="utf-8") as events:
                events.write(json.dumps({"t": round(self.now(), 3), "time": now.isoformat(timespec="seconds"),
                                         "text": text}) + "\n")
        except OSError:
            pass  # the session folder is not there yet (or the disk failed: the write error is reported already)


def column_means(frame: pl.DataFrame | None) -> dict[str, float]:
    """Mean of every float column but t (cheaper than polars' per-column mean at 100 Hz)."""
    if frame is None:
        return {}
    columns = [c for c, dtype in frame.schema.items() if c != "t" and dtype.is_float()]
    if not columns:  # e.g. the PCB before its pressures are wired: status lines only
        return {}
    values = frame.select(columns).to_numpy().mean(axis=0)
    return dict(zip(columns, values.tolist(), strict=True))


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, timeout=5)
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "") if out.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def file_hash(path: Path) -> str | None:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.is_file() else None
