"""Fill the day plan's Tap map tab from the tap layout in use: the confirmed layout the model is built to.

    python -m src.hw.tunnel.tap_map            (close the workbook in Excel first)

One row per tap, in layout order (tap i = DAQ tap_ii): its group, side, skin and position. x, y, z are CFD axes in mm
(as the layout file holds them); the notes give the CAD position the build used (x CAD = x CFD +
CONFIG.rig.cad_origin_ahead_of_cfd_m). Only the cells it owns change (Tap, In first 10, Group, Side, Skin, x, y, z,
Notes, the headers of x/y/z and the note under the table); the bench columns (Responds, Leak OK, DAQ channel, Tube no.,
wind-off reading) are left for the day. The Teams copy is the master: upload the tab after running this.
"""

import argparse
from pathlib import Path

import polars as pl

from src.config import CONFIG
from src.data.xlsx import find_rows, write_cells
from src.hw.tunnel.day import DayPaths
from src.hw.tunnel.recorder import TAP_LAYOUT_FILE

SHEET: str = "Tap map"
FIRST_ROW: int = 2  # tap 0
FIRST_K: int = 10  # "In first 10": the taps a 10-tap deployment would keep (the first in layout order)
SKIN: dict[int, str] = {0: "upper", 1: "lower"}  # cfd_taps UPPER, LOWER
NOTE: str = (f"Confirmed layout ({TAP_LAYOUT_FILE.name}, from src/ml/taps/selections/Confirm Tap locations.xlsx): what "
             "the model is built with. x, y, z in CFD axes (mm); the CAD position is in Notes. Rebuild this tab with "
             "python -m src.hw.tunnel.tap_map if the layout changes.")


def cells(taps: pl.DataFrame) -> dict[str, str]:
    """The Tap map cells for `taps` (the layout file, sorted by order)."""
    offset_mm = 1e3 * CONFIG.rig.cad_origin_ahead_of_cfd_m
    out = {"H1": "x CFD (mm)", "I1": "y CFD (mm)", "J1": "z CFD (mm)"}
    for t in taps.sort("order").iter_rows(named=True):
        row = FIRST_ROW + t["order"]
        out |= {
            f"C{row}": str(t["order"]),
            f"D{row}": "yes" if t["order"] < FIRST_K else "",
            f"E{row}": t["group"],
            f"F{row}": "right" if t["y"] > 0 else "left",
            f"G{row}": SKIN[t["surface"]],
            f"H{row}": f"{1e3 * t['x']:.1f}",
            f"I{row}": f"{1e3 * t['y']:.1f}",
            f"J{row}": f"{1e3 * t['z']:.1f}",
            f"N{row}": f"CAD x {1e3 * t['x'] + offset_mm:.1f}, y {1e3 * t['y']:.1f} mm",
        }
    return out


def fill(plan: Path, layout: Path = TAP_LAYOUT_FILE) -> None:
    taps = pl.read_parquet(layout)
    if taps.height != CONFIG.rig.n_taps:
        raise ValueError(f"{layout} has {taps.height} taps, the rig {CONFIG.rig.n_taps}")
    out = cells(taps)
    notes = [row for text, row in find_rows(plan, SHEET, "A").items()
             if text.startswith(("PROVISIONAL", "Confirmed layout"))]
    if notes:
        out[f"A{notes[0]}"] = NOTE
    skipped = write_cells(plan, SHEET, out)
    if skipped:
        print(f"left alone (formulas): {', '.join(skipped)}")
    print(f"wrote {taps.height} taps into {plan} ({SHEET})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fill the day plan's Tap map tab from the tap layout in use.")
    parser.add_argument("--day", type=Path, default=DayPaths().root)
    args = parser.parse_args()
    fill(DayPaths(args.day).plan_file)
