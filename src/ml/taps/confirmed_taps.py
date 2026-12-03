"""The selection run backwards: score the tap layout confirmed against the CAD, instead of choosing one.

    python -m src.ml.taps.confirmed_taps                              selections/Confirm Tap locations.xlsx
    python -m src.ml.taps.confirmed_taps path/to/sheet.xlsx --compare selections/<run>/taps.parquet

The confirm sheet (CONFIRM_SHEET) holds a selection run's taps after they were moved by hand to clear the build
(leading-edge prints, bars, bolts, control rods). Its `x(mm)` and `y(mm)` columns are the positions in the CAD, whose
origin is CONFIG.rig.cad_origin_ahead_of_cfd_m ahead of the CFD's; they are converted back to CFD axes here (the sheet's
own back-converted `x(m)` / `y(m)` columns are not used). Each tap is then put on the undeflected run's fixed-wing
skin (`TAP_PATCH`) at the nearest face in planform on its own skin, which gives its z and normal. A tap with no such face
within MAX_INTERP_DISTANCE_M is not on the fixed wing (over a control surface or a gap) and is left out of the scoring.

With every tap fixed, `select_taps` only scores the layout: the fraction of each load's variance left unexplained as
the taps are added in the sheet's order, given the known deflections, on every run (training) and by k-fold
cross-validation (each fold refits the estimator on the other runs; the taps stay put). LOADS are every force and
moment coefficient. The layout the sheet started from (`--compare`, default ORIGINAL_LAYOUT) is scored the same way.

Saved in selections/<YYYYmmdd-HHMMSS>_<loads>_confirmed/:
    taps.parquet, taps.csv     the confirmed layout in CFD axes, as a selection run saves it, plus x_cad_mm, y_mm,
                               moved_mm (from the original tap of the same order), off_skin_mm and the sheet's notes
    tap_selection.png          layout on both skins and the unexplained curves, as cfd_taps draws them
    confirmed_vs_original.png  cross-validated error of every load after each group, confirmed against original
    summary.json               those errors and the taps left out
    actuator_observability.*, actuator_signal.png   how well the confirmed taps see each actuator
"""

import argparse
import json
import re
import xml.etree.ElementTree as ElementTree
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
from torch import Tensor

from src.config import CONFIG
from src.data.cfd import CFD_DATA_DIR
from src.ml.atomic import atomic_write_text
from src.ml.taps import actuator_observability
from src.ml.taps.cfd_taps import (
    FOLDS,
    MAX_INTERP_DISTANCE_M,
    OUTPUT_DIR,
    TapLayout,
    TapProblem,
    candidate_cp,
    cross_validated_curve,
    plot_layout,
    reference_run,
    selection_dir,
    skin,
    tap_problem,
    tap_table,
)
from src.ml.taps.tap_selection import select_taps

CONFIRM_FILE: Path = OUTPUT_DIR / "Confirm Tap locations.xlsx"
CONFIRM_SHEET: str = "Confirm Tap locations"
# The selection run the confirm sheet was made from
ORIGINAL_LAYOUT: Path = OUTPUT_DIR / "20261125-155004_C_L+C_m+C_l_actuators" / "taps.parquet"
LOADS: tuple[str, ...] = ("C_L", "C_D", "C_Y", "C_l", "C_m", "C_n")  # forces, then roll, pitch and yaw moments
SKIN_COLUMNS: tuple[str, ...] = ("x", "y", "z", "nx", "ny", "nz", "surface")

_XLSX = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
         "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
_RELS = "{http://schemas.openxmlformats.org/package/2006/relationships}Relationship"


# ---- The confirm sheet ----------------------------------------------------------------------------------------------

def read_sheet(path: Path, sheet: str) -> tuple[list[str], list[list[str | None]]]:
    """Headers (row 1, stripped) and the rows below them of one sheet of an .xlsx, as the values Excel last saved
    (formulas as their results). Read with the standard library, so no Excel package is needed."""
    with zipfile.ZipFile(path) as book:
        names = book.namelist()
        strings = [] if "xl/sharedStrings.xml" not in names else [
            "".join(t.text or "" for t in item.iter(f"{{{_XLSX['m']}}}t"))
            for item in ElementTree.fromstring(book.read("xl/sharedStrings.xml")).findall("m:si", _XLSX)
        ]
        workbook = ElementTree.fromstring(book.read("xl/workbook.xml"))
        ids = {s.get("name"): s.get(f"{{{_XLSX['r']}}}id") for s in workbook.iter(f"{{{_XLSX['m']}}}sheet")}
        if sheet not in ids:
            raise ValueError(f"{path.name} has no sheet {sheet!r}; it has {list(ids)}")
        rels = ElementTree.fromstring(book.read("xl/_rels/workbook.xml.rels"))
        target = next(r.get("Target") for r in rels.iter(_RELS) if r.get("Id") == ids[sheet])
        data = ElementTree.fromstring(book.read("xl/" + str(target).removeprefix("/xl/")))
    rows: list[dict[int, str | None]] = []
    for row in data.iter(f"{{{_XLSX['m']}}}row"):
        cells: dict[int, str | None] = {}
        for cell in row.findall("m:c", _XLSX):
            value = cell.find("m:v", _XLSX)
            text = None if value is None else value.text
            if cell.get("t") == "s" and text is not None:
                text = strings[int(text)]
            cells[_column(str(cell.get("r")))] = text
        rows.append(cells)
    width = max((max(r, default=-1) for r in rows), default=-1) + 1
    table = [[r.get(i) for i in range(width)] for r in rows]
    return [(h or "").strip() for h in table[0]], table[1:]


def _column(reference: str) -> int:
    """'A1' -> 0, 'AB7' -> 27."""
    index = 0
    for letter in str(re.match(r"[A-Z]+", reference).group()):  # type: ignore[union-attr]
        index = index * 26 + ord(letter) - ord("A") + 1
    return index - 1


def read_confirmed(path: Path = CONFIRM_FILE, sheet: str = CONFIRM_SHEET) -> pl.DataFrame:
    """The confirm sheet's taps in layout order: order, x_cad_mm, y_mm, surface, group, x_move, y_move, notes."""
    headers, rows = read_sheet(path, sheet)

    def at(name: str, occurrence: int = 0) -> int:
        found = [i for i, h in enumerate(headers) if h == name]
        if len(found) <= occurrence:
            raise ValueError(f"{sheet!r} has no column {name!r} (occurrence {occurrence}); its headers are {headers}")
        return found[occurrence]

    columns = {"order": at("order"), "x_cad_mm": at("x(mm)"), "y_mm": at("y(mm)"), "surface": at("surface"),
               "group": at("group"), "x_move": at("Translation", 0), "y_move": at("Translation", 1),
               "notes": at("Notes")}
    taps = pl.DataFrame(
        [{k: row[i] for k, i in columns.items()} for row in rows if row[columns["order"]] not in (None, "")],
        schema=dict.fromkeys(columns, pl.String),
    )
    return taps.with_columns(
        pl.col("order").cast(pl.Float64).cast(pl.Int64),
        pl.col("x_cad_mm", "y_mm").cast(pl.Float64),
        pl.col("surface").cast(pl.Float64).cast(pl.Int64),
        pl.col("x_move", "y_move", "notes").str.strip_chars(),
    ).sort("order")


def on_skin(taps: pl.DataFrame, reference: pl.DataFrame) -> pl.DataFrame:
    """`taps` (x, y, surface in CFD axes) moved onto the nearest `reference` face in planform on the same skin, which
    gives z and the normal. off_skin_mm is how far that face is: more than MAX_INTERP_DISTANCE_M and the tap is not
    on the fixed wing."""
    faces = {s: reference.filter(pl.col("surface") == s) for s in taps["surface"].unique().to_list()}
    rows = []
    for tap in taps.iter_rows(named=True):
        skin_faces = faces[tap["surface"]]
        planform = skin_faces.select("x", "y").to_torch(dtype=pl.Float64)
        distance = (planform - torch.tensor([tap["x"], tap["y"]], dtype=torch.float64)).norm(dim=1)
        nearest = int(distance.argmin())
        face = skin_faces.row(nearest, named=True)
        rows.append({**tap, **{c: face[c] for c in ("z", "nx", "ny", "nz")}, "off_skin_mm": 1e3 * float(distance[nearest])})
    return pl.DataFrame(rows)


def confirmed_layout(path: Path, reference: pl.DataFrame, original: pl.DataFrame) -> pl.DataFrame:
    """The confirm sheet's taps in CFD axes, on the skin (`on_skin`), with how far each moved from the `original`
    layout's tap of the same order."""
    taps = read_confirmed(path).with_columns(
        x=pl.col("x_cad_mm") / 1e3 - CONFIG.rig.cad_origin_ahead_of_cfd_m,
        y=pl.col("y_mm") / 1e3,
    )
    taps = on_skin(taps, reference).join(original.select("order", x0="x", y0="y"), on="order", how="left")
    return taps.with_columns(
        moved_mm=1e3 * ((pl.col("x") - pl.col("x0")) ** 2 + (pl.col("y") - pl.col("y0")) ** 2).sqrt()
    ).drop("x0", "y0")


# ---- Scoring a fixed layout -----------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ScoredLayout:
    problem: TapProblem  # the candidates with this layout's taps appended, so its plots show the whole wing
    layout: TapLayout
    heldout: Tensor  # (n_taps + 1, K) cross-validated RMS error / training std against taps placed
    tap_cp: Tensor  # (N, n_taps) Cp at the taps per run

    def errors_after_groups(self) -> dict[str, dict[str, float]]:
        """Cross-validated RMS error / std of each load once each group of taps is in, as summary.json holds them."""
        errors: dict[str, dict[str, float]] = {}
        for k, name in enumerate(self.problem.target_names):
            end, errors[name] = 0, {}
            for group in self.layout.group_names:
                end += self.layout.groups.count(group)
                errors[name][f"after_{group}_{end}_taps"] = float(self.heldout[end, k])
        return errors


def score_layout(problem: TapProblem, taps: pl.DataFrame, data_dir: Path = CFD_DATA_DIR) -> ScoredLayout:
    """`taps` (SKIN_COLUMNS and group, in layout order) as a fixed layout on `problem`: the unexplained curve of every
    target on all runs and cross-validated. Every tap must be on every run's skin."""
    tap_cp, covered = candidate_cp(problem.runs, taps.select(SKIN_COLUMNS), data_dir)
    if not bool(covered.all()):
        raise ValueError(f"taps {taps['order'].filter(pl.Series((~covered).numpy())).to_list()} are not on every "
                         "run's skin")
    first = problem.candidates.height
    appended = (taps.select(SKIN_COLUMNS)
                .with_columns(mirror=pl.int_range(first, first + taps.height))  # fixed taps need no mirror
                .cast(dict(problem.candidates.schema)))
    extended = replace(problem, candidates=pl.concat([problem.candidates, appended]),
                       cp=torch.cat([problem.cp, tap_cp], dim=1))
    groups = tuple(taps["group"].to_list())

    def fixed(p: TapProblem, placed: Tensor) -> TapLayout:
        return TapLayout(select_taps(p.cp, p.targets, p.points, n_taps=len(placed), known=p.known, fixed=placed),
                         groups)

    placed = torch.arange(first, first + taps.height)
    return ScoredLayout(extended, fixed(extended, placed), cross_validated_curve(extended, placed, choose=fixed), tap_cp)


def plot_comparison(confirmed: ScoredLayout, original: ScoredLayout, path: Path) -> None:
    """Cross-validated error of every load against taps placed, confirmed (solid) and original (dashed), with the
    group ends marked, and the error with all taps in as bars."""
    names = confirmed.problem.target_names
    fig, (curves, bars) = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": (3, 2)})
    for k, name in enumerate(names):
        line, = curves.plot(confirmed.heldout[:, k].numpy(), label=f"{name} confirmed")
        curves.plot(original.heldout[:, k].numpy(), "--", color=line.get_color(), label=f"{name} original")
    end = 0
    for group in confirmed.layout.group_names:
        end += confirmed.layout.groups.count(group)
        curves.axvline(end, color="0.5", linestyle=":", linewidth=1)
        curves.text(end, 1.0, f" {group} ", transform=curves.get_xaxis_transform(), ha="right", va="top", fontsize=8)
    curves.set_ylim(0, 1)
    curves.set_xlabel("Taps (layout order)")
    curves.set_ylabel(f"{FOLDS}-fold cross-validated RMS error / std")
    curves.set_title("Unexplained load as the taps go in (deflections known)")
    curves.legend(fontsize=7, ncols=2)
    curves.grid(alpha=0.3)
    x = np.arange(len(names))
    for offset, scored, label in [(-0.2, original, "original"), (0.2, confirmed, "confirmed")]:
        values = scored.heldout[-1].numpy()
        bars.bar(x + offset, values, width=0.4, label=f"{label} ({len(scored.layout.groups)} taps)")
        for xi, v in zip(x + offset, values, strict=True):
            bars.text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    bars.set_xticks(x, list(names))
    bars.set_ylabel(f"{FOLDS}-fold cross-validated RMS error / std")
    bars.set_title("With every tap in")
    bars.legend()
    bars.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---- Script ---------------------------------------------------------------------------------------------------------

def main(confirm_file: Path = CONFIRM_FILE, original_file: Path = ORIGINAL_LAYOUT, loads: tuple[str, ...] = LOADS,
         show: bool = False, data_dir: Path = CFD_DATA_DIR) -> Path:
    """Score the confirmed layout and the original against `loads` on the CFD data in `data_dir`, check its actuator
    observability, and save it all (see the module docstring). Returns the folder."""
    problem = tap_problem(data_dir, targets=loads)
    reference = skin(reference_run(problem.runs), data_dir)
    original = pl.read_parquet(original_file).sort("order")
    confirmed = confirmed_layout(confirm_file, reference, original)
    off = confirmed.filter(pl.col("off_skin_mm") > 1e3 * MAX_INTERP_DISTANCE_M)
    if off.height:
        print(f"left out, not on the fixed wing (nearest skin face over {1e3 * MAX_INTERP_DISTANCE_M:.0f} mm away):")
        with pl.Config(tbl_rows=-1, tbl_width_chars=200):
            print(off.select("order", "group", "x_cad_mm", "y_mm", "surface", "off_skin_mm", "notes"))
    kept = confirmed.filter(pl.col("off_skin_mm") <= 1e3 * MAX_INTERP_DISTANCE_M)
    print(f"{problem.runs.height} runs, {kept.height} of {confirmed.height} confirmed taps, loads {loads}, "
          f"known {problem.known_names}")

    scored = score_layout(problem, kept, data_dir)
    baseline = score_layout(problem, original.select(*SKIN_COLUMNS, "order", "group"), data_dir)
    taps = tap_table(scored.problem, scored.layout).drop("mirror").with_columns(
        order=kept["order"],  # the sheet's numbering, so taps keep their names even with some left out
        **{c: kept[c] for c in ("x_cad_mm", "y_mm", "moved_mm", "off_skin_mm", "x_move", "y_move", "notes")},
    )
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250, float_precision=3):
        print(taps.drop("x", "y", "z", "nx", "ny", "nz"))
    errors = {"confirmed": scored.errors_after_groups(), "original": baseline.errors_after_groups()}
    for name in loads:
        last = f"after_{scored.layout.group_names[-1]}_{len(scored.layout.groups)}_taps"
        last_original = f"after_{baseline.layout.group_names[-1]}_{len(baseline.layout.groups)}_taps"
        print(f"{name}: cross-validated RMS error / std {errors['confirmed'][name][last]:.3f} confirmed, "
              f"{errors['original'][name][last_original]:.3f} original")

    folder = selection_dir(loads, "confirmed")
    taps.write_parquet(folder / "taps.parquet")
    taps.write_csv(folder / "taps.csv")
    atomic_write_text(folder / "summary.json", json.dumps({
        "confirm_file": str(confirm_file),
        "original_layout": str(original_file),
        "targets": list(loads),
        "known": list(problem.known_names),
        "n_runs": problem.runs.height,
        "cad_origin_ahead_of_cfd_m": CONFIG.rig.cad_origin_ahead_of_cfd_m,
        "left_out_not_on_fixed_wing": off["order"].to_list(),
        "groups": {g: scored.layout.groups.count(g) for g in scored.layout.group_names},
        "folds": FOLDS,
        "cross_validated_rms_error_over_std": errors,
    }, indent=2))
    plot_layout(scored.problem, scored.layout, folder / "tap_selection.png", scored.heldout, show)
    plot_comparison(scored, baseline, folder / "confirmed_vs_original.png")
    print(f"saved {folder}")
    print("\nHow well the confirmed taps see each actuator:")
    actuator_observability.report(taps, problem.runs, scored.tap_cp, folder)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score the tap layout on the confirm sheet (the selection run "
                                                 "backwards) and check how well it sees each actuator.")
    parser.add_argument("confirm_file", nargs="?", type=Path, default=CONFIRM_FILE,
                        help=f"the confirm workbook, sheet {CONFIRM_SHEET!r} (default {CONFIRM_FILE.name})")
    parser.add_argument("--compare", type=Path, default=ORIGINAL_LAYOUT,
                        help="taps.parquet of the layout the sheet started from (default the actuators run)")
    parser.add_argument("--loads", nargs="+", default=list(LOADS),
                        help=f"runs.parquet coefficients to score against (default: {' '.join(LOADS)})")
    parser.add_argument("--data-dir", type=Path, default=CFD_DATA_DIR,
                        help=f"extracted CFD data: runs.parquet and surface/ (default {CFD_DATA_DIR})")
    parser.add_argument("--show", action="store_true", help="also open the layout figure")
    args = parser.parse_args()
    main(args.confirm_file, args.compare, tuple(args.loads), args.show, args.data_dir)
