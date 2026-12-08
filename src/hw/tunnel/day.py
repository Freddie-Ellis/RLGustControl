"""Where one test day's files live. One folder per day, e.g. runs/windtunnel/08-12-2026/:

    08-12-2026.xlsx                 the day plan (Run matrix tab), a copy of the Teams master
    actuators/<run>.csv             the actuator schedule of each run (src/hw/tunnel/schedule.py)
    tap_zero.json                   the latest wind-off zero of every pressure channel (src/hw/tunnel/taps.py)
    tap_zeros/<YYYYmmdd-HHMMSS>.json  every zero taken that day, by when (each run's meta.json also holds the one it used)
    daq.json                        the DAQ and load cell setup of the day (src/hw/tunnel/loadcell.py DaqSetup): which
                                    input each bridge is on, the calibration matrix, axes, centre, alpha offset, q signal
    loadcell_tare.json              the wind-off load cell tare in use (volts against alpha, from a tare run)
    loadcell_tares/<time>_<run>.json  every tare taken that day
    stuck_surfaces.json             surfaces that did not move that day and the angle they held: post-processing and
                                    the Analysis tab show them there, whatever was commanded (src/hw/tunnel/postpro.py)
    run_flags.json                  what the day's Log says about runs: superseded, wind off, tufts ... (postpro.py)
    WT-Log-<yyyy-mm-dd>.txt         the tunnel's own log: speed, q, air (src/data/tunnel_log.py)
    data/continuous/<session>/      everything every device sent, all day, in chunks (src/hw/tunnel/recorder.py)
        session.json                when the session started, its devices and settings
        events.jsonl                every message the recorder gave (pauses and why, aborts, zeros, errors), with its
                                    time on the session clock (t) and the wall clock
        daq/part-00000.parquet      load cell (and q, temperature when plugged in), at the DAQ rate
        pcb/part-00000.parquet      the PCB's status lines: the servo pulses it output, watchdog, every 20 ms
        taps/part-00000.parquet     the PCB's pressure frames, 500 Hz: raw codes of all 64 ADC channels (taps.py
                                    calibrates them; the tap map, Tap map.xlsx, picks the 48 taps)
        stand/part-00000.parquet    the alpha stand's status lines
        tick/part-00000.parquet     100 Hz: commands, run state and per-tick averages of everything (taps in Pa)
    data/<run>/                     one folder per recorded run (A1, B13, B13_r2 for a retake)
        meta.json                   what was run, when (session clock), conditions, status
        actuators.csv               the schedule as played
        segments.parquet            per schedule point: when it settled and its steady hold window
    data/runs.parquet               every run's meta, built by src/data/tunnel.py

A run folder holds no copy of the data: its meta and segments give the session and time ranges to read from
data/continuous (src/data/tunnel.py does it).
"""

import re
from dataclasses import dataclass
from pathlib import Path

from src.config import CONFIG

DAYS_DIR: Path = CONFIG.runs_dir / "windtunnel"  # every day folder, and test ones, live here
DAY_DIR: Path = DAYS_DIR / "08-12-2026"
EVENTS_FILE: str = "events.jsonl"  # in each session folder


@dataclass(frozen=True)
class DayPaths:
    root: Path = DAY_DIR

    @property
    def plan_file(self) -> Path:
        """The day plan workbook: <day>/<day>.xlsx."""
        return self.root / f"{self.root.name}.xlsx"

    @property
    def actuators_dir(self) -> Path:
        return self.root / "actuators"

    @property
    def tap_zero_file(self) -> Path:
        return self.root / "tap_zero.json"

    @property
    def tap_zeros_dir(self) -> Path:
        return self.root / "tap_zeros"

    @property
    def daq_file(self) -> Path:
        return self.root / "daq.json"

    @property
    def loadcell_tare_file(self) -> Path:
        return self.root / "loadcell_tare.json"

    @property
    def loadcell_tares_dir(self) -> Path:
        return self.root / "loadcell_tares"

    @property
    def stuck_surfaces_file(self) -> Path:
        return self.root / "stuck_surfaces.json"

    @property
    def run_flags_file(self) -> Path:
        return self.root / "run_flags.json"

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def continuous_dir(self) -> Path:
        return self.data_dir / "continuous"

    def schedule_file(self, plan_id: str) -> Path:
        return self.actuators_dir / f"{plan_id}.csv"

    def run_dir(self, run: str) -> Path:
        return self.data_dir / run

    def recorded_runs(self) -> list[str]:
        """Run folders with a meta.json, in plan order: numbers sort as numbers (A2 before A10) and each retake after
        its first take (B13, B13_r2, ..., B13_r10)."""
        if not self.data_dir.is_dir():
            return []
        return sorted((d.name for d in self.data_dir.iterdir() if (d / "meta.json").is_file()), key=run_order)

    def next_run_id(self, plan_id: str) -> tuple[str, int]:
        """(run ID, attempt) for the next recording of `plan_id`: B13 first, then B13_r2, B13_r3, ..."""
        attempt = 1
        run = plan_id
        while self.run_dir(run).exists():
            attempt += 1
            run = f"{plan_id}_r{attempt}"
        return run, attempt


def run_order(run: str) -> list[str | int]:
    """Sort key for run IDs: "B13_r2" -> ["B", 13, "_r", 2, ""], so digits compare as numbers."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", run)]
