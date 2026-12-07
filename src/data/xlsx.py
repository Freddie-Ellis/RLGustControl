"""Read and fill in sheets of an .xlsx workbook with the standard library (an .xlsx is zipped XML), so no Excel
package is needed.

Values are what Excel last saved: a formula reads as its result. Used for the team's workbooks (the tap confirm sheet,
the tunnel day plan's Run matrix, the DAQ channel sheet).

`write_cells` changes only the cells it is given (text as text, numbers as numbers), keeping each cell's style; every other part of the workbook
is copied byte for byte. It never overwrites a formula, and asks Excel to recalculate on open.
"""

import html
import os
import re
import xml.etree.ElementTree as ElementTree
import zipfile
from collections.abc import Mapping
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


# ---- Writing --------------------------------------------------------------------------------------------------------

def column_letter(index: int) -> str:
    """0 -> 'A', 27 -> 'AB'."""
    letters = ""
    index += 1
    while index:
        index, rest = divmod(index - 1, 26)
        letters = chr(ord("A") + rest) + letters
    return letters


def _sheet_part(book: zipfile.ZipFile, sheet: str) -> str:
    workbook = ElementTree.fromstring(book.read("xl/workbook.xml"))
    ids = {s.get("name"): s.get(f"{{{_XLSX['r']}}}id") for s in workbook.iter(f"{{{_XLSX['m']}}}sheet")}
    if sheet not in ids:
        raise ValueError(f"no sheet {sheet!r}; there are {list(ids)}")
    rels = ElementTree.fromstring(book.read("xl/_rels/workbook.xml.rels"))
    target = str(next(r.get("Target") for r in rels.iter(_RELS) if r.get("Id") == ids[sheet]))
    return "xl/" + target.removeprefix("/xl/").removeprefix("xl/")


def find_rows(path: Path, sheet: str, column: str) -> dict[str, int]:
    """Text in `column` (e.g. "C") -> its row number (1-based), for every non-empty cell of that column."""
    with zipfile.ZipFile(path) as book:
        names = book.namelist()
        strings = [] if "xl/sharedStrings.xml" not in names else [
            "".join(t.text or "" for t in item.iter(f"{{{_XLSX['m']}}}t"))
            for item in ElementTree.fromstring(book.read("xl/sharedStrings.xml")).findall("m:si", _XLSX)
        ]
        data = ElementTree.fromstring(book.read(_sheet_part(book, sheet)))
    rows: dict[str, int] = {}
    for cell in data.iter(f"{{{_XLSX['m']}}}c"):
        ref = str(cell.get("r"))
        letters = re.match(r"[A-Z]+", ref)
        if letters is None or letters.group() != column:
            continue
        value = cell.find("m:v", _XLSX)
        inline = cell.find("m:is", _XLSX)
        text = value.text if value is not None else (
            "".join(t.text or "" for t in inline.iter(f"{{{_XLSX['m']}}}t")) if inline is not None else None)
        if cell.get("t") == "s" and text is not None:
            text = strings[int(text)]
        if text:
            rows.setdefault(text.strip(), int(ref[letters.end():]))
    return rows


def _add_row(xml: str, row: int) -> str:
    """`xml` with an empty <row r="row"> in sheetData, in row order, and the sheet's dimension and autofilter grown to
    cover it (the autofilter only if the row is directly below it, as appending to a list is)."""
    later = next((m for m in re.finditer(r'<row r="(\d+)"', xml) if int(m.group(1)) > row), None)
    at = later.start() if later is not None else xml.index("</sheetData>")
    xml = xml[:at] + f'<row r="{row}"></row>' + xml[at:]
    for tag in ("dimension", "autoFilter"):
        found = re.search(rf'<{tag} ref="([A-Z]+\d+):([A-Z]+)(\d+)"', xml)
        if found and (row > int(found.group(3)) if tag == "dimension" else row == int(found.group(3)) + 1):
            xml = xml[:found.start()] + f'<{tag} ref="{found.group(1)}:{found.group(2)}{row}"' + xml[found.end():]
    return xml


def _cell_xml(ref: str, style: str, value: str | float) -> str:
    """A cell holding `value`: a number as a number (so Excel sorts and sums it), text as an inline string."""
    if isinstance(value, str):
        return (f'<c r="{ref}"{style} t="inlineStr"><is><t xml:space="preserve">'
                f'{html.escape(value, quote=False)}</t></is></c>')
    return f'<c r="{ref}"{style}><v>{value!r}</v></c>'


def write_cells(path: Path, sheet: str, cells: Mapping[str, str | float], new_rows: bool = False) -> list[str]:
    """Set each cell ("H5" -> text or number) of `sheet`, keeping its style. Returns the refs skipped: formula cells (never
    overwritten) and cells in rows that do not exist. With `new_rows`, a missing row is added instead, and a cell that
    did not exist takes the style of the cell above it (so a row appended to a list looks like the list). Writes a
    temporary copy, then replaces the file: fails if the workbook is open in Excel."""
    with zipfile.ZipFile(path) as book:
        part = _sheet_part(book, sheet)
        xml = book.read(part).decode("utf-8")
        workbook = book.read("xl/workbook.xml").decode("utf-8")
        items = [(info, book.read(info.filename)) for info in book.infolist()]
    skipped = []
    for ref, text in cells.items():
        letters = re.match(r"[A-Z]+", ref)
        assert letters is not None, ref
        row = ref[letters.end():]
        existing = re.search(rf'<c r="{ref}"(?P<attrs>[^>]*?)(?:/>|>(?P<body>.*?)</c>)', xml, flags=re.S)
        if existing is not None:
            if "<f" in (existing.group("body") or ""):
                skipped.append(ref)
                continue
            style = re.search(r'\ss="(\d+)"', existing.group("attrs"))
            new = _cell_xml(ref, f' s="{style.group(1)}"' if style else "", text)
            xml = xml[:existing.start()] + new + xml[existing.end():]
            continue
        row_match = re.search(rf'<row r="{row}"[^>]*?(?:/>|>(?P<body>.*?)</row>)', xml, flags=re.S)
        if row_match is None:
            if not new_rows:
                skipped.append(ref)
                continue
            xml = _add_row(xml, int(row))
            row_match = re.search(rf'<row r="{row}"[^>]*?(?:/>|>(?P<body>.*?)</row>)', xml, flags=re.S)
            assert row_match is not None, ref
        above = re.search(rf'<c r="{letters.group(0)}{int(row) - 1}"[^>]*?\ss="(\d+)"', xml)
        style = f' s="{above.group(1)}"' if new_rows and above else ""
        new = _cell_xml(ref, style, text)
        if row_match.group("body") is None:  # an empty <row .../>
            opened = row_match.group(0)[:-2] + ">"
            xml = xml[:row_match.start()] + opened + new + "</row>" + xml[row_match.end():]
            continue
        # insert in column order among the row's cells
        target = _column(ref)
        body_start = row_match.start("body")
        insert_at = row_match.end("body")
        for cell in re.finditer(r'<c r="([A-Z]+)\d+"', row_match.group("body")):
            if _column(cell.group(1) + row) > target:
                insert_at = body_start + cell.start()
                break
        xml = xml[:insert_at] + new + xml[insert_at:]
    if 'fullCalcOnLoad="1"' not in workbook:
        workbook = re.sub(r"<calcPr([^>]*?)/>", r'<calcPr\1 fullCalcOnLoad="1"/>', workbook)
    tmp = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as out:
        for info, data in items:
            if info.filename == part:
                data = xml.encode("utf-8")
            elif info.filename == "xl/workbook.xml":
                data = workbook.encode("utf-8")
            out.writestr(info, data)
    os.replace(tmp, path)
    return skipped
