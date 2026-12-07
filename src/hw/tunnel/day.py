"""Where one test day's files live. One folder per day, e.g. runs/windtunnel/08-12-2026/:

    08-12-2026.xlsx                 the day plan (Run matrix tab), a copy of the Teams master
    actuators/<run>.csv             the actuator schedule of each run (src/hw/tunnel/schedule.py)
    tap_zero.json                   the latest wind-off zero of every pressure channel (src/hw/tunnel/taps.py)
    data/continuous/<session>/      everything every device sent, all day, in chunks (src/hw/tunnel/recorder.py)
        session.json                when the session started, its devices and settings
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

from dataclasses import dataclass
from pathlib import Path

from src.config import CONFIG

DAY_DIR: Path = CONFIG.runs_dir / "windtunnel" / "08-12-2026"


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
        """Run folders with a meta.json, sorted."""
        if not self.data_dir.is_dir():
            return []
        return sorted(d.name for d in self.data_dir.iterdir() if (d / "meta.json").is_file())

    def next_run_id(self, plan_id: str) -> tuple[str, int]:
        """(run ID, attempt) for the next recording of `plan_id`: B13 first, then B13_r2, B13_r3, ..."""
        attempt = 1
        run = plan_id
        while self.run_dir(run).exists():
            attempt += 1
            run = f"{plan_id}_r{attempt}"
        return run, attempt
