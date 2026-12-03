"""The day plan's Run matrix: one row per planned run (A1, B13, D8, ...).

Read from the local copy of the day workbook. The Teams copy is the master: download it over <day>/<day>.xlsx
before generating schedules if it has changed.
"""

from pathlib import Path

import polars as pl

from src.data.xlsx import read_table

RUN_MATRIX_SHEET: str = "Run matrix"
# Run matrix header -> column name used here
COLUMNS: dict[str, str] = {
    "Run ID": "plan_id",
    "Block": "block",
    "Priority": "priority",
    "Test": "test",
    "Purpose": "purpose",
    "Speed (m/s)": "speed_m_s",
    "Alpha (deg)": "alpha",
    "Surfaces": "surfaces",
    "Grid": "grid",
    "Hold per point (s)": "hold_s",
    "Points": "points",
    "Tare run": "tare_run",
    "Comments": "comments",
}


def load_run_matrix(plan_file: Path) -> pl.DataFrame:
    """Every planned run in the plan's order, with the COLUMNS above (alpha and surfaces as the plan writes them)."""
    table = read_table(plan_file, RUN_MATRIX_SHEET)
    if missing := [h for h in COLUMNS if h not in table.columns and h != "Comments"]:
        raise ValueError(f"{plan_file.name} '{RUN_MATRIX_SHEET}' has no columns {missing}")
    table = table.select([pl.col(h).alias(name) for h, name in COLUMNS.items() if h in table.columns])
    return (
        table.filter(pl.col("plan_id").str.contains(r"^[A-Z]+\d+$"))
        .with_columns(
            pl.col("speed_m_s", "hold_s").cast(pl.Float64, strict=False),
            pl.col("points").cast(pl.Float64, strict=False).cast(pl.Int64, strict=False),
        )
    )
