"""Read a sheet of an .xlsx workbook with the standard library (an .xlsx is zipped XML), so no Excel package is needed.

Values are what Excel last saved: a formula reads as its result. Used for the team's workbooks (the tap confirm sheet,
the tunnel day plan's Run matrix).
"""

import re
import xml.etree.ElementTree as ElementTree
import zipfile
from pathlib import Path

import polars as pl

_XLSX = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
         "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
_RELS = "{http://schemas.openxmlformats.org/package/2006/relationships}Relationship"


def read_sheet(path: Path, sheet: str, header_row: int = 0) -> tuple[list[str], list[list[str | None]]]:
    """Headers (row `header_row`, 0-based, stripped) and every row below them, as text (None for an empty cell)."""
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
        target = str(next(r.get("Target") for r in rels.iter(_RELS) if r.get("Id") == ids[sheet]))
        data = ElementTree.fromstring(book.read("xl/" + target.removeprefix("/xl/").removeprefix("xl/")))
    rows: list[dict[int, str | None]] = []
    for row in data.iter(f"{{{_XLSX['m']}}}row"):
        cells: dict[int, str | None] = {}
        for cell in row.findall("m:c", _XLSX):
            value = cell.find("m:v", _XLSX)
            inline = cell.find("m:is", _XLSX)
            if value is not None:
                text = value.text
            elif inline is not None:
                text = "".join(t.text or "" for t in inline.iter(f"{{{_XLSX['m']}}}t"))
            else:
                text = None
            if cell.get("t") == "s" and text is not None:
                text = strings[int(text)]
            cells[_column(str(cell.get("r")))] = text
        rows.append(cells)
    width = max((max(r, default=-1) for r in rows), default=-1) + 1
    table = [[r.get(i) for i in range(width)] for r in rows]
    return [(h or "").strip() for h in table[header_row]], table[header_row + 1:]


def read_table(path: Path, sheet: str, header_row: int = 0) -> pl.DataFrame:
    """The sheet as a DataFrame of strings, one column per non-empty header (the first of any repeated one), with
    the rows that are empty in every column dropped."""
    headers, rows = read_sheet(path, sheet, header_row)
    columns = {h: i for i, h in reversed(list(enumerate(headers))) if h}
    frame = pl.DataFrame([{h: row[i] for h, i in columns.items()} for row in rows],
                         schema=dict.fromkeys(columns, pl.String), orient="row")
    return frame.filter(~pl.all_horizontal(pl.all().is_null()))


def _column(reference: str) -> int:
    """'A1' -> 0, 'AB7' -> 27."""
    letters = re.match(r"[A-Z]+", reference)
    if letters is None:
        raise ValueError(f"not a cell reference: {reference!r}")
    index = 0
    for letter in letters.group():
        index = index * 26 + ord(letter) - ord("A") + 1
    return index - 1
