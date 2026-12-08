"""The wind tunnel's own log (<day>/WT-Log-<yyyy-mm-dd>.txt, saved by the tunnel's PC): 1 Hz rows of

    Time       m/s     mmH2O    oC     mbar     RH%    rpm
    13:26:45   10.00     6.43   11.8   1029.9   64.5   128

the airspeed, the dynamic pressure q (pitot, in mm of water), the air's temperature, pressure and humidity, and the fan
speed. The tunnel only logs while it runs, so a gap in the log is the tunnel stopped (wind off, nothing measured).

The times are the tunnel PC's local clock (UK); they line up with the recorder's (UTC) to about 1 s (checked 8 Dec
2026: the log's q against the load cell's drag, cross-correlated over the day, peaks at 0 to 1 s).

`log_at` gives the log's values at any instants, interpolated between its rows, and None where the nearest rows are
more than LOG_GAP_S apart (a gap: the tunnel was off) or outside the log: nothing is made up for a stretch it did not
measure.
"""

import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
from numpy.typing import NDArray

LOG_GLOB: str = "WT-Log-*.txt"
LOG_ZONE: ZoneInfo = ZoneInfo("Europe/London")  # the tunnel PC's clock
LOG_GAP_S: float = 2.5  # rows further apart than this are a gap in the log: nothing is interpolated across it
PA_PER_MM_H2O: float = 9.80665
# the log's columns -> ours (units in the names)
LOG_COLUMNS: dict[str, str] = {"m/s": "tunnel_speed_m_s", "mmH2O": "tunnel_q_pa", "oC": "tunnel_temp_c",
                               "mbar": "tunnel_p_pa", "RH%": "tunnel_rh_pct", "rpm": "tunnel_rpm"}
TUNNEL_COLUMNS: list[str] = list(LOG_COLUMNS.values())


def read_log(path: Path) -> pl.DataFrame:
    """One log file -> unix_s (UTC seconds) and TUNNEL_COLUMNS (q in Pa, pressure in Pa), in time order."""
    match = re.search(r"(\d{4}-\d{2}-\d{2})", path.name)
    if match is None:
        raise ValueError(f"{path.name}: no date in the name (WT-Log-yyyy-mm-dd.txt)")
    day = datetime.strptime(match.group(1), "%Y-%m-%d").date()
    lines = path.read_text().splitlines()
    header = lines[0].split()
    rows = [line.split() for line in lines[1:] if line.strip()]
    times = [datetime.combine(day, datetime.strptime(r[0], "%H:%M:%S").time(), LOG_ZONE).timestamp() for r in rows]
    values = {LOG_COLUMNS[name]: [float(r[k]) for r in rows] for k, name in enumerate(header) if name in LOG_COLUMNS}
    return pl.DataFrame({"unix_s": times, **values}).with_columns(
        tunnel_q_pa=pl.col("tunnel_q_pa") * PA_PER_MM_H2O,
        tunnel_p_pa=pl.col("tunnel_p_pa") * 100.0,
    ).sort("unix_s")


def read_day_log(root: Path) -> pl.DataFrame | None:
    """Every log file in the day folder, as one frame (None if there is none)."""
    files = sorted(root.glob(LOG_GLOB))
    return pl.concat([read_log(f) for f in files]).sort("unix_s") if files else None


def log_at(log: pl.DataFrame, unix_s: NDArray[np.float64]) -> pl.DataFrame:
    """The log's TUNNEL_COLUMNS at each instant (UTC seconds), linear between its rows; null in a gap (rows more than
    LOG_GAP_S apart) and outside the log."""
    t = log["unix_s"].to_numpy()
    after = np.clip(np.searchsorted(t, unix_s), 1, len(t) - 1)
    covered = (unix_s >= t[0]) & (unix_s <= t[-1]) & (t[after] - t[after - 1] <= LOG_GAP_S)
    out = {}
    for c in TUNNEL_COLUMNS:
        values = np.interp(unix_s, t, log[c].to_numpy())
        out[c] = np.where(covered, values, np.nan)
    return pl.DataFrame(out).fill_nan(None)
