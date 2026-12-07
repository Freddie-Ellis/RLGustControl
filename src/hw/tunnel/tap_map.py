"""The run plan's Tap map tab, from the design master (TAP_MAP_FILE's channels, the layout in use's positions): written
into a day workbook, which the recorder and the UI read the taps from (src/hw/tunnel/taps.py day_tap_map), and as a
file to paste into the Teams copy of the plan.

    python -m src.hw.tunnel.tap_map                    -> <day>/Tap map.tsv
    python -m src.hw.tunnel.tap_map --write            also into <day>/<day>.xlsx, tab Tap map (close it in Excel)
    python -m src.hw.tunnel.tap_map --write --day runs/windtunnel/test

One line per tap, by the number on the model (tap n = DAQ tap_nn), with the Tap map's columns A to N: select A1 of the
Tap map in Teams and paste (the header line included, as x/y/z are labelled CFD here). x, y, z are CFD axes in mm, as
the layout file holds them; Notes gives the CAD position the build used (x CAD = x CFD + CONFIG.rig.cad_origin_ahead_of_cfd_m). The
DAQ channel is where the tap's sensor is read (sensor board, ADC, channel: the tap map's mapping); the bench columns
(Responds, Leak OK, Tube no., wind-off reading) are blank, so paste before they are filled in.
"""

import argparse
from pathlib import Path

import polars as pl

from src.config import CONFIG
from src.data.xlsx import column_letter, read_sheet, write_cells
from src.hw.tunnel.day import DayPaths
from src.hw.tunnel.taps import DAY_TAP_SHEET, TAP_LAYOUT_FILE, read_tap_map, tap_channels

FILE_NAME: str = "Tap map.tsv"
FIRST_K: int = 10  # "In first 10": the taps a 10-tap deployment would keep (the first in the selection's order)
SKIN: dict[int, str] = {0: "upper", 1: "lower"}  # cfd_taps UPPER, LOWER
HEADER: tuple[str, ...] = ("Responds", "Leak OK", "Tap (order)", "In first 10 (g not chosen)", "Group", "Side", "Skin",
                           "x CFD (mm)", "y CFD (mm)", "z CFD (mm)", "DAQ channel", "Tube no.", "Wind-off reading (Pa)",
                           "Notes")
UNCHECKED: str = "☐"
NOTE: str = ("The taps as numbered on the model (odd left, even right), from src/ml/taps/selections/Tap map.xlsx. "
             "The recorder and the UI read this tab: DAQ channel is where each tap's sensor is read (sensor board, "
             "ADC, channel); change it here if a tube moves. x, y, z in CFD axes (mm); the CAD position is in Notes. "
             "Rewrite this tab with python -m src.hw.tunnel.tap_map --write.")
BENCH: tuple[str, ...] = ("Responds", "Leak OK", "Tube no.", "Wind-off reading (Pa)")  # filled in by hand on the day


def rows(taps: pl.DataFrame) -> list[tuple[str, ...]]:
    """The Tap map rows (HEADER's columns) for `taps`, the layout file, in layout order."""
    offset_mm = 1e3 * CONFIG.rig.cad_origin_ahead_of_cfd_m
    channels = tap_channels()  # tap n at index n - 1
    return [(
        UNCHECKED, UNCHECKED, str(t["order"]), "yes" if t["selection_order"] < FIRST_K else "", t["group"],
        "right" if t["y"] > 0 else "left", SKIN[t["surface"]],
        f"{1e3 * t['x']:.1f}", f"{1e3 * t['y']:.1f}",
        "" if t["z"] is None else f"{1e3 * t['z']:.1f}",  # empty: moved since the HPC put it on the CFD skin
        str(channels[t["order"] - 1]), "", "",
        f"CAD x {1e3 * t['x'] + offset_mm:.1f}, y {1e3 * t['y']:.1f} mm",
    ) for t in taps.sort("order").iter_rows(named=True)]


def write(out: Path, layout: Path = TAP_LAYOUT_FILE) -> Path:
    taps = pl.read_parquet(layout)
    if taps.height != CONFIG.rig.n_taps:
        raise ValueError(f"{layout} has {taps.height} taps, the rig {CONFIG.rig.n_taps}")
    lines = ["\t".join(HEADER), *("\t".join(row) for row in rows(taps))]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {taps.height} taps to {out}: paste it at A1 of the Tap map in the Teams run plan")
    return out


def _value(text: str) -> str | float:
    """A number as a number (Excel sorts and sums it), anything else as text."""
    try:
        return float(text)
    except ValueError:
        return text


def write_workbook(paths: DayPaths, layout: Path = TAP_LAYOUT_FILE, force: bool = False) -> None:
    """The Tap map tab of the day workbook, rewritten from the design master (header and one row per tap; rows beyond
    them emptied). Refuses if any bench column (BENCH) has been filled in, unless `force`: those were checked by hand
    against the old rows."""
    taps = pl.read_parquet(layout)
    headers, old = read_sheet(paths.plan_file, DAY_TAP_SHEET)
    tap = headers.index("Tap (order)") if "Tap (order)" in headers else 2
    filled = [f"{h} row {i + 2}" for i, row in enumerate(old) for j, h in enumerate(headers)
              if row[tap] not in (None, "") and h in BENCH and j < len(row) and row[j] not in (None, "", UNCHECKED)]
    if filled and not force:
        raise ValueError(f"{paths.plan_file.name} has bench checks filled in ({', '.join(filled[:5])}...): "
                         "rewriting would mix them up. Copy them over by hand, or use --force")
    new = [list(HEADER), *(list(row) for row in rows(taps)), [""] * len(HEADER), [NOTE, *[""] * (len(HEADER) - 1)]]
    cells: dict[str, str | float] = {}
    for i in range(max(len(new), len(old) + 1)):
        for j in range(len(HEADER)):
            cells[f"{column_letter(j)}{i + 1}"] = _value(new[i][j]) if i < len(new) else ""
    skipped = write_cells(paths.plan_file, DAY_TAP_SHEET, cells, new_rows=True)
    if skipped:
        print(f"left alone (formulas): {', '.join(skipped)}")
    read_tap_map(paths.plan_file)  # read it back: it must be one the recorder can use
    print(f"wrote {taps.height} taps into {paths.plan_file}, tab {DAY_TAP_SHEET!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write the day's Tap map: a file to paste into the Teams copy, and "
                                                 "with --write into the day workbook the recorder reads.")
    parser.add_argument("--day", type=Path, default=DayPaths().root)
    parser.add_argument("--write", action="store_true", help="also write it into <day>/<day>.xlsx (close it first)")
    parser.add_argument("--force", action="store_true", help="even over bench checks already filled in")
    args = parser.parse_args()
    day = DayPaths(args.day)
    write(day.root / FILE_NAME)
    if args.write:
        write_workbook(day, force=args.force)
