"""The run plan's Tap map tab, from the tap layout in use (the confirmed layout the model is built to), as a file to
paste into the Teams copy of the plan (the master; the local copy is not edited).

    python -m src.hw.tunnel.tap_map            -> <day>/Tap map.tsv

One line per tap, by the number on the model (tap n = DAQ tap_nn), with the Tap map's columns A to N: select A1 of the
Tap map in Teams and paste (the header line included, as x/y/z are labelled CFD here). x, y, z are CFD axes in mm, as the layout
file holds them; Notes gives the CAD position the build used (x CAD = x CFD + CONFIG.rig.cad_origin_ahead_of_cfd_m). The
bench columns (Responds, Leak OK, DAQ channel, Tube no., wind-off reading) are blank, so paste before they are filled in.
"""

import argparse
from pathlib import Path

import polars as pl

from src.config import CONFIG
from src.hw.tunnel.day import DayPaths
from src.hw.tunnel.taps import TAP_LAYOUT_FILE

FILE_NAME: str = "Tap map.tsv"
FIRST_K: int = 10  # "In first 10": the taps a 10-tap deployment would keep (the first in the selection's order)
SKIN: dict[int, str] = {0: "upper", 1: "lower"}  # cfd_taps UPPER, LOWER
HEADER: tuple[str, ...] = ("Responds", "Leak OK", "Tap (order)", "In first 10 (g not chosen)", "Group", "Side", "Skin",
                           "x CFD (mm)", "y CFD (mm)", "z CFD (mm)", "DAQ channel", "Tube no.", "Wind-off reading (Pa)",
                           "Notes")
UNCHECKED: str = "☐"


def rows(taps: pl.DataFrame) -> list[tuple[str, ...]]:
    """The Tap map rows (HEADER's columns) for `taps`, the layout file, in layout order."""
    offset_mm = 1e3 * CONFIG.rig.cad_origin_ahead_of_cfd_m
    return [(
        UNCHECKED, UNCHECKED, str(t["order"]), "yes" if t["selection_order"] < FIRST_K else "", t["group"],
        "right" if t["y"] > 0 else "left", SKIN[t["surface"]],
        f"{1e3 * t['x']:.1f}", f"{1e3 * t['y']:.1f}",
        "" if t["z"] is None else f"{1e3 * t['z']:.1f}",  # empty: moved since the HPC put it on the CFD skin
        "", "", "",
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write the run plan's Tap map, to paste into the Teams copy.")
    parser.add_argument("--day", type=Path, default=DayPaths().root)
    args = parser.parse_args()
    write(args.day / FILE_NAME)
