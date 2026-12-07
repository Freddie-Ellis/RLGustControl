"""The Data tab's queries: any parquet dataset under runs/ as a table to read, filter, sort, colour and plot.

A dataset is one .parquet file (a run's segments.parquet, a day's runs.parquet, ...) or a folder of part files (a
recording stream: data/continuous/<session>/tick/, ...), read as one table. Filters and highlights are SQL conditions
on its columns, as after WHERE: `run = 'B13' AND steady`, `q > 100`, `abs(fz) > 20`, `tap_04 IS NULL`. Everything is
read lazily, so only the rows and columns asked for are loaded: at most max_rows rows, after the filter and the sort.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from src.config import CONFIG

DATA_ROOT: Path = CONFIG.runs_dir
MAX_ROWS: int = 200_000  # rows loaded into the table at most (the Data tab can change it)
PART_PREFIX: str = "part-"  # a recording stream's chunk files: their folder is the dataset


@dataclass(frozen=True)
class TableView:
    frame: pl.DataFrame  # the rows and columns to show
    columns: list[str]  # every column of the dataset, in its order
    dtypes: dict[str, str]  # each column's type, as text
    total: int  # rows in the dataset
    matched: int  # rows the filter keeps
    truncated: bool  # more matched than are shown (max_rows)
    highlight: NDArray[np.bool_]  # which shown rows match the highlight condition


def datasets(root: Path = DATA_ROOT) -> list[Path]:
    """Every dataset under `root`: each .parquet file, and each folder of part files (once), sorted."""
    found = {p.parent if p.name.startswith(PART_PREFIX) else p for p in root.rglob("*.parquet")}
    return sorted(found)


def scan(path: Path) -> pl.LazyFrame:
    """A dataset, lazily: a file, or a folder's part files as one table (a column missing in a part is null)."""
    if path.is_dir():
        return pl.scan_parquet(path / "*.parquet", missing_columns="insert", extra_columns="ignore")
    return pl.scan_parquet(path)


HIGHLIGHT_COLUMN: str = "__highlight"


def _first_line(error: Exception) -> str:
    return str(error).strip().splitlines()[0][:300]


def query(path: Path, where: str = "", columns: list[str] | None = None, sort: tuple[str, bool] | None = None,
          max_rows: int = MAX_ROWS, highlight: str = "") -> TableView:
    """The dataset's rows that match `where` (SQL condition; empty: all), sorted by (column, descending), only
    `columns` (None: all), at most max_rows; and which of them match `highlight` (an SQL condition on any of the
    dataset's columns, loaded or not). Raises ValueError on a condition polars cannot read."""
    lazy = scan(path)
    schema = lazy.collect_schema()
    total = lazy.select(pl.len()).collect().item()
    try:
        if where.strip():
            lazy = lazy.sql(f"SELECT * FROM self WHERE {where}")
        matched = lazy.select(pl.len()).collect().item() if where.strip() else total
    except Exception as error:  # polars' SQL and compute errors: say what was wrong with the condition
        raise ValueError(f"filter: {_first_line(error)}") from error
    try:
        lazy = lazy.sql(f"SELECT *, COALESCE(({highlight}), FALSE) AS {HIGHLIGHT_COLUMN} FROM self")             if highlight.strip() else lazy.with_columns(pl.lit(False).alias(HIGHLIGHT_COLUMN))
        lazy.collect_schema()
    except Exception as error:
        raise ValueError(f"highlight: {_first_line(error)}") from error
    if sort is not None and sort[0] in schema:
        lazy = lazy.sort(sort[0], descending=sort[1], nulls_last=True)
    keep = list(schema) if columns is None else [c for c in columns if c in schema]
    try:
        frame = lazy.select([*keep, HIGHLIGHT_COLUMN]).head(max_rows).collect()
    except Exception as error:
        raise ValueError(_first_line(error)) from error
    return TableView(frame=frame.drop(HIGHLIGHT_COLUMN), columns=list(schema),
                     dtypes={c: str(t) for c, t in schema.items()}, total=total, matched=matched,
                     truncated=matched > frame.height, highlight=frame[HIGHLIGHT_COLUMN].to_numpy().astype(bool))


def plot_series(frame: pl.DataFrame, x: str | None, columns: list[str]
                ) -> tuple[NDArray[np.float64], dict[str, NDArray[np.float64]]]:
    """The numeric (or boolean) `columns` against `x` (None: the row number), ordered by x so a sorted table still
    plots as a line; other columns are left out."""
    use = [c for c in columns if frame.schema[c].is_numeric() or frame.schema[c] == pl.Boolean]
    xs = pl.int_range(pl.len()).cast(pl.Float64) if x is None else pl.col(x).cast(pl.Float64, strict=False)
    ordered = frame.select(xs.alias("__x"), *[pl.col(c).cast(pl.Float64) for c in use]).sort("__x", nulls_last=True)
    return ordered["__x"].to_numpy(), {c: ordered[c].to_numpy() for c in use}


def numeric_ranges(frame: pl.DataFrame) -> dict[str, tuple[float, float]]:
    """Each numeric column's (min, max) over the shown rows, for colouring its cells (columns with one value left
    out)."""
    out = {}
    for name, dtype in frame.schema.items():
        if dtype.is_numeric():
            low, high = frame[name].min(), frame[name].max()
            if low is not None and high is not None and high > low:  # type: ignore[operator]
                out[name] = (float(low), float(high))  # type: ignore[arg-type]
    return out


def column_stats(frame: pl.DataFrame) -> pl.DataFrame:
    """One row per column: its type, count, nulls, mean, std, min, median, max (numbers only where they apply)."""
    rows = []
    for name, dtype in frame.schema.items():
        series = frame[name]
        numeric = dtype.is_numeric() or dtype == pl.Boolean
        values = series.cast(pl.Float64) if numeric else None
        rows.append({
            "column": name, "type": str(dtype), "count": series.len() - series.null_count(),
            "nulls": series.null_count(),
            "mean": values.mean() if values is not None else None,
            "std": values.std() if values is not None else None,
            "min": values.min() if values is not None else None,
            "median": values.median() if values is not None else None,
            "max": values.max() if values is not None else None,
        })
    return pl.DataFrame(rows, schema={"column": pl.String, "type": pl.String, "count": pl.Int64, "nulls": pl.Int64,
                                      "mean": pl.Float64, "std": pl.Float64, "min": pl.Float64, "median": pl.Float64,
                                      "max": pl.Float64})


def save_csv(frame: pl.DataFrame, path: Path) -> None:
    """The frame as CSV (lists and structs written as text)."""
    nested = [c for c, t in frame.schema.items() if t.is_nested()]
    frame.with_columns([pl.col(c).map_elements(str, return_dtype=pl.String) for c in nested]).write_csv(path)
