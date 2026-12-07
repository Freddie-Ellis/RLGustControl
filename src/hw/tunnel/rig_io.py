"""The real wind tunnel rig behind `TunnelIO` (src/hw/io.py), so the RL env (src/ml/envs/wind_tunnel.py, io = "rig")
and the actor run on the same PCB, load cell and alpha stand the recorder uses. The two cannot share them: stop
recording in the Wind Tunnel tab before starting the actor (each opens the serial ports itself).

    taps     the PCB's pressure frames through the day's tap map and wind-off zero (taps.py), in Pa. A tap whose
             channel reads off-scale (broken transducer) is given as 0 Pa: the policy always sees a number there
    loads    the NI DAQ's bridge volts through the day's load cell calibration and tare (loadcell.py), in model axes
             moments about the load cell's centre; the mock DAQ (for a bench test) gives its loads directly
    q        typed in (RigIOParams.q_pa: the tunnel's set speed), or the DAQ's q input if one is wired in (q_pa None)
    alpha    the stand's angle plus the day's alpha offset; with the stand off, RigIOParams.alpha_deg
    commands every control tick to the PCB in degrees (CONFIG.rig's servo calibration). The PCB's own watchdog sends
             every surface flush if they stop, which is the watchdog TunnelIO asks for

Before it opens, on the day: the taps zeroed wind-off (Wind Tunnel tab, Zero taps), and with the NI DAQ, daq.json
filled in and a load cell tare taken. It refuses to open otherwise, saying what is missing.

A device that goes quiet for longer than the recorder allows (recorder.STALL_S) gives a reading of NaN, which trips
the env's safety layer: surfaces flush, episode over.

Everything every device sends is recorded raw, as the recorder records it, to <day>/data/rl/<session>/<stream>/
(part files; RL_STREAMS), plus the commands sent (stream "cmd"), so an RL session can be recalibrated afterwards like
any run. Its rows carry phase "rl" while the policy drives and "neutral" after a safe_state.
"""

import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field

from src.config import CONFIG
from src.hw.io import SensorBlock
from src.hw.tunnel.day import DayPaths
from src.hw.tunnel.devices import MOCK, NI, OFF, Devices, open_devices
from src.hw.tunnel.loadcell import BRIDGE_COLUMNS, LOAD_COLUMNS, LoadCell, load_setup, load_tare, setup_summary
from src.hw.tunnel.recorder import ALPHA_TIMEOUT_S, ALPHA_TOL_DEG, STALL_S, ChunkWriter, git_commit
from src.hw.tunnel.taps import RAW_COLUMNS, TapCalibration, TapZero, day_tap_map
from src.ml.atomic import atomic_write_text

RL_DIR: str = "rl"  # <day>/data/rl/<session>/: an RL session's raw recording
RL_STREAMS: tuple[str, ...] = ("daq", "pcb", "taps", "stand", "cmd")
CMD_COLUMNS: list[str] = [f"cmd_{k:02d}" for k in range(CONFIG.rig.n_surfaces)]
STAND_WAIT_S: float = 3.0  # the stand's first status line must come within this
COMMAND_EVERY_S: float = 0.02  # while waiting for the stand, the surfaces are held flush this often


class RigIOParams(BaseModel):
    """Which devices, and what the tunnel does not tell the rig live."""
    model_config = ConfigDict(extra="forbid")

    day: str | None = Field(None, description="the day folder (None: today's, as the Wind Tunnel tab uses)")
    pcb: str = Field("COM10", description="the PCB's serial port")
    daq: str = Field(NI, description=f"{NI!r}, or {MOCK!r} for a bench test without the load cell")
    stand: str = Field(OFF, description=f"the stand's serial port, or {OFF!r} (then alpha_deg is the model's alpha)")
    q_pa: float | None = Field(None, description="the tunnel's q [Pa], typed in from its set speed; None: the DAQ's q "
                                                 "input (daq.json q_input)")
    alpha_deg: float | None = Field(None, description="with the stand: where to move it before the first episode "
                                                      "(None: leave it); without: the model's alpha")


def _day(params: RigIOParams) -> DayPaths:
    return DayPaths() if params.day is None else DayPaths(Path(params.day))


class RigTunnelIO:
    def __init__(self, params: RigIOParams) -> None:
        if params.q_pa is None and params.daq != NI:
            raise ValueError("no q: give q_pa (the mock DAQ has no q input)")
        if params.stand == OFF and params.alpha_deg is None:
            raise ValueError("no alpha: with the stand off, give alpha_deg (the model's alpha)")
        self.params = params
        self.n_taps = CONFIG.rig.n_taps
        self.n_surfaces = CONFIG.rig.n_surfaces
        paths = _day(params)

        zero = TapZero.load(paths.tap_zero_file)
        if zero is None:
            raise ValueError(f"the taps are not zeroed ({paths.tap_zero_file}): Zero taps (wind off) in the Wind "
                             "Tunnel tab first")
        self.taps = TapCalibration(zero, day_tap_map(paths))
        setup = load_setup(paths)
        self.loadcell = LoadCell(setup, load_tare(paths))
        if params.daq == NI and self.loadcell.ready:
            raise ValueError(f"load cell: {self.loadcell.ready}")
        if params.q_pa is None and setup.q_input is None:
            raise ValueError("no q: give q_pa, or wire the tunnel's q into the DAQ (daq.json q_input)")

        self._t0 = time.perf_counter()
        self.devices: Devices = open_devices(params.stand, params.pcb, params.daq, self.now,
                                             setup if params.daq == NI else None)
        self.session = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.folder = paths.data_dir / RL_DIR / self.session
        self.folder.mkdir(parents=True, exist_ok=True)
        self.writer = ChunkWriter(self.folder, RL_STREAMS)
        atomic_write_text(self.folder / "session.json", json.dumps({
            "session": self.session, "start_time": datetime.now(UTC).isoformat(), "rig_io": params.model_dump(),
            "git_commit": git_commit(), "rig_params": CONFIG.rig.model_dump(mode="json"),
            "tap_map": self.taps.tap_map.summary(), "tap_zero": zero.time, "loadcell": setup_summary(setup, self.loadcell.tare),
        }, indent=2, default=str))

        self.phase = "neutral"
        self.working = np.ones(self.n_taps, dtype=bool)  # taps reading on-scale, from the last frames
        self.stand_alpha: float = math.nan
        self.last_loads = np.full(6, np.nan)  # the last DAQ reading, held between its blocks
        self.last_q = math.nan
        now = self.now()
        self.seen: dict[str, float] = {"taps": now, "daq": now, "pcb": now}
        self.commands: list[tuple[float, ...]] = []
        self.watchdog_trips: int | None = None  # the PCB's count at the last status line
        try:
            self.safe_state()
            if params.stand != OFF:
                self._place_stand()
        except BaseException:
            self.close()
            raise

    def now(self) -> float:
        return time.perf_counter() - self._t0

    def _conditions(self) -> dict[str, Any]:
        return {"run": "RL", "plan_id": self.session, "segment": None, "phase": self.phase, "steady": False}

    # ---- the stand ---------------------------------------------------------------------------------------------------

    def _drain_stand(self) -> pl.DataFrame | None:
        frame = self.devices.stand.drain()
        if frame is not None:
            self.writer.add("stand", frame, self._conditions())
            last = frame.row(-1, named=True)
            self.stand_alpha = math.nan if not last["homed"] else float(last["aoa_deg"])
        return frame

    def _place_stand(self) -> None:
        """Wait for the stand's status; move it to alpha_deg (if given) and wait until it is there. The surfaces are
        held flush meanwhile."""
        target = self.params.alpha_deg
        sent = False
        start = time.perf_counter()
        last: dict[str, Any] | None = None
        while True:
            frame = self._drain_stand()
            if frame is not None:
                last = frame.row(-1, named=True)
            waited = time.perf_counter() - start
            if last is None:
                if waited > STAND_WAIT_S:
                    raise RuntimeError(f"no status from the stand on {self.params.stand} in {STAND_WAIT_S:g} s")
            elif not last["homed"]:
                raise RuntimeError("the stand is not homed: home it in the Wind Tunnel tab first")
            elif target is None:
                return
            elif last["state"] == "IDLE" and abs(float(last["aoa_deg"]) - target) <= ALPHA_TOL_DEG:
                return
            elif last["state"] == "IDLE" and not sent:
                self.devices.stand.go_to(target)
                sent = True
            if waited > ALPHA_TIMEOUT_S:
                raise RuntimeError(f"the stand did not reach {target} deg in {ALPHA_TIMEOUT_S:g} s")
            self.devices.pcb.neutral()
            self._drain_pcb()
            self.devices.pcb.drain_taps()  # not wanted yet: keep the buffer from growing
            time.sleep(COMMAND_EVERY_S)

    # ---- reading ------------------------------------------------------------------------------------------------------

    def _drain_pcb(self) -> None:
        frame = self.devices.pcb.drain()
        if frame is not None:
            self.seen["pcb"] = self.now()
            self.writer.add("pcb", frame, self._conditions())
            self.watchdog_trips = int(frame["watchdog_trips"][-1])

    def _alpha(self) -> float:
        """The model's alpha [deg]: the stand's plus the day's offset, or alpha_deg with the stand off."""
        if self.params.stand == OFF:
            return float(self.params.alpha_deg)  # type: ignore[arg-type]
        return self.stand_alpha + self.loadcell.setup.alpha_offset_deg

    def _loads(self, frame: pl.DataFrame, alpha: float) -> None:
        """The DAQ's new samples -> their mean loads (model axes) and q, kept until the next ones."""
        if all(c in frame.columns for c in LOAD_COLUMNS):  # the mock DAQ: loads already
            loads = frame.select(LOAD_COLUMNS).to_numpy().astype(np.float64)
        else:
            volts = frame.select(BRIDGE_COLUMNS).to_numpy().astype(np.float64)
            out = self.loadcell.loads(volts, np.full(len(volts), alpha))
            loads = np.full((len(volts), 6), np.nan) if out is None else out
        self.last_loads = loads.mean(axis=0)
        if "q" in frame.columns:
            self.last_q = float(frame["q"].cast(pl.Float64).mean())  # type: ignore[arg-type]

    def read_block(self) -> SensorBlock:
        """Every pressure frame since the last call (M of them), each with the latest load cell reading (the env only
        uses their means). M = 0 if no frame came, unless a device has been quiet too long: then one row of NaN."""
        now = self.now()
        self._drain_pcb()
        self._drain_stand()
        alpha = self._alpha()
        daq = self.devices.daq.drain()
        if daq is not None:
            self.seen["daq"] = now
            self.writer.add("daq", daq, self._conditions())
            self._loads(daq, alpha)
        frames = self.devices.pcb.drain_taps()
        if frames is not None:
            self.seen["taps"] = now
            self.writer.add("taps", frames, self._conditions())
        self._flush_commands()

        q = self.params.q_pa if self.params.q_pa is not None else self.last_q
        quiet = [name for name, seen in self.seen.items() if now - seen > STALL_S[name]]
        if quiet:  # a device stopped: a reading the env cannot use, so it trips
            return SensorBlock(t=torch.tensor([now]), taps=torch.full((1, self.n_taps), math.nan),
                               loads=torch.full((1, 6), math.nan), q=q, alpha=alpha)
        if frames is None:
            return SensorBlock(t=torch.zeros(0), taps=torch.zeros(0, self.n_taps), loads=torch.zeros(0, 6), q=q,
                               alpha=alpha)
        raw = frames.select(RAW_COLUMNS).to_numpy().astype(np.float64)
        self.working = self.taps.working(raw.mean(axis=0))
        pa = np.where(self.working, self.taps.pascals(raw), 0.0)  # a broken transducer reads 0, not off-scale
        m = len(pa)
        return SensorBlock(t=torch.from_numpy(frames["t"].to_numpy().copy()),
                           taps=torch.from_numpy(pa).float(),
                           loads=torch.from_numpy(np.broadcast_to(self.last_loads, (m, 6)).copy()).float(),
                           q=q, alpha=alpha)

    # ---- commanding ---------------------------------------------------------------------------------------------------

    def _flush_commands(self) -> None:
        if self.commands:
            rows, self.commands = self.commands, []
            self.writer.add("cmd", pl.DataFrame(rows, schema=["t", *CMD_COLUMNS], orient="row"), self._conditions())

    def write_surfaces(self, deg: torch.Tensor) -> None:
        values = [float(d) for d in deg.tolist()]
        self.devices.pcb.command(values)
        self.phase = "rl"
        self.commands.append((self.now(), *values))

    def safe_state(self) -> None:
        self.devices.pcb.neutral()
        self.phase = "neutral"
        self.commands.append((self.now(), *([0.0] * self.n_surfaces)))

    def close(self) -> None:
        """Surfaces flush then parked (the PCB's home), the recording finished, every device closed."""
        try:
            self.safe_state()
            self._flush_commands()
        finally:
            self.devices.close()  # the PCB parks its servos as it closes
            self.writer.close()
