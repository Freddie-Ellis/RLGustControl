"""Actuator schedules: one CSV per planned run, generated from the Run matrix, played by the recorder.

    python -m src.hw.tunnel.schedule            write <day>/actuators/<run>.csv for every run (keeps existing files)
    python -m src.hw.tunnel.schedule --force    rewrite them all
    python -m src.hw.tunnel.schedule D3 D8      only these runs

A schedule is a list of points (segments), not a time series, because the recorder only starts timing a point once
the rig has really got there. For each segment, in order:
    1. alpha:   the stand moves to alpha_deg (the surfaces hold where they were) and must report it is there and
                stopped;
    2. ramp:    every surface moves from where it is to deg_00..deg_11 at ramp_deg_s, all arriving together, so the
                transients are recorded;
    3. settle:  settle_s with everything still, not counted as steady;
    4. hold:    hold_s, the steady window (tick.steady is True), unless anything moves or a device drops out, which
                restarts the settle.
mode: "auto" plays the segment and moves on; "operator" holds after hold_s until the operator presses Next (e.g. hanging
weights); "stop_commands" stops sending surface commands for hold_s (the watchdog test, A5).

CSV columns: segment, label, mode, speed_m_s (what the tunnel should be set to; the operator sets it), alpha_deg,
deg_00..deg_11 (surface order of CONFIG.rig.surface_names), ramp_deg_s, settle_s, hold_s. Edit a CSV by hand to change
a run; --force overwrites hand edits.
"""

import argparse
import math
import re
import zlib
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import torch

from src.config import CONFIG
from src.hw.tunnel.day import DayPaths
from src.hw.tunnel.plan import load_run_matrix
from src.ml.taps.latin_hyper import ANGLE_RESOLUTION_DEG, SPLITTER_MIN_OPEN_DEG, actuator_input

N_SURFACES: int = CONFIG.rig.n_surfaces
SURFACE_COLUMNS: list[str] = [f"deg_{k:02d}" for k in range(N_SURFACES)]
MODES: tuple[str, ...] = ("auto", "operator", "stop_commands")

STAND_DEG_S: float = 2.0  # TODO: the stand's real speed, from a timed move. Only for time estimates
RAMP_DEG_S: float = 60.0  # TODO: from the servos' wind-on speed (run C16). Surface speed between points
STEP_RAMP_DEG_S: float = 1000.0  # A4 / C16 step responses: faster than any servo, so the step is the servo's own
SETTLE_S: float = 0.5  # the plan's D runs: "Hold 4 s: 0.5 s settle + 3.5 s average". The plan's hold includes it
MIN_HOLD_S: float = 0.5
# Random actuation (D8-D10): move to a random point, wait a second, move again
RANDOM_SETTLE_S: float = 0.3
RANDOM_HOLD_S: float = 0.7
SPLITTER_CLOSED_FRACTION: float = 0.2  # share of random / LHS points with each splitter closed, as in the CFD design
ALPHA_RAMP_STEP_DEG: float = 1.0  # "0 > 20 over 60 s": the stand moves in steps (it has no speed control)
STEP_SEQUENCE: tuple[float, ...] = (0.0, 25.0, 0.0, -25.0, 0.0)  # A4 / C16 step responses
SPLITTER_STEP_SEQUENCE: tuple[float, ...] = (0.0, 35.0, 0.0)
WATCHDOG_TEST_DEG: float = 20.0  # A5: all surfaces here, then commands stop


@dataclass(frozen=True)
class Segment:
    label: str
    alpha_deg: float
    deg: tuple[float, ...]  # (N_SURFACES,) target deflections
    hold_s: float
    settle_s: float = SETTLE_S
    ramp_deg_s: float = RAMP_DEG_S
    mode: str = "auto"
    speed_m_s: float = 0.0


# ---- Limits ---------------------------------------------------------------------------------------------------------

def travel() -> tuple[list[float], list[float]]:
    """Each surface's (min, max) in degrees, as CONFIG.rig sets them (splitters 0 .. their maximum)."""
    rig = CONFIG.rig
    return rig.min_deg.tolist(), rig.max_deg.tolist()


def cfd_limits() -> tuple[list[float], list[float]]:
    """Each surface's range in the CFD design (src/ml/taps/latin_hyper.py), inside the rig travel: random and LHS
    points stay where the CFD has data."""
    inputs = [actuator_input(k) for k in range(N_SURFACES)]
    return [i.lower for i in inputs], [i.upper for i in inputs]


def clamp(deg: list[float]) -> tuple[float, ...]:
    lower, upper = travel()
    return tuple(min(max(d, lo), hi) for d, lo, hi in zip(deg, lower, upper, strict=True))


def neutral() -> tuple[float, ...]:
    return (0.0,) * N_SURFACES


def one_surface(k: int, deg: float) -> tuple[float, ...]:
    values = [0.0] * N_SURFACES
    values[k] = deg
    return clamp(values)


def one_label(k: int, deg: float) -> str:
    """A single-surface point's label: the angle it really goes to, and the plan's when the travel cut it short."""
    done = one_surface(k, deg)[k]
    return f"{CONFIG.rig.surface_names[k]} {done:g}" + ("" if done == deg else f" (plan {deg:g}, past its travel)")


# ---- Parsing the plan's text ----------------------------------------------------------------------------------------

NUMBER = r"[-+]?\d+(?:\.\d+)?"


def numbers(text: str) -> list[float]:
    return [float(n) for n in re.findall(NUMBER, text)]


def alphas(text: str, hold_s: float) -> list[tuple[float, float]]:
    """(alpha, hold) points from the plan's Alpha cell: "10", "20, 16, 12", "-2, 0, 2 ... 24" or "0 > 20 over 60 s"."""
    if ramp := re.fullmatch(rf"\s*({NUMBER})\s*>\s*({NUMBER})\s*over\s*({NUMBER})\s*s\s*", text):
        start, end, duration = (float(g) for g in ramp.groups())
        n = int(abs(end - start) / ALPHA_RAMP_STEP_DEG) + 1
        values = torch.linspace(start, end, n).tolist()
        return [(a, duration / n) for a in values]
    if "..." in text:
        head, tail = text.split("...")
        first = numbers(head)
        if len(first) < 2:
            raise ValueError(f"alpha {text!r}: need two values before '...' to know the step")
        step, last = first[-1] - first[-2], numbers(tail)[0]
        values = list(first)
        while values[-1] + step <= last + 1e-9:
            values.append(values[-1] + step)
        return [(a, hold_s) for a in values]
    return [(a, hold_s) for a in numbers(text)]


def surface_index(test: str) -> int:
    """The surface a single-surface run is for: the "(k)" in its Test cell."""
    found = re.search(r"\((\d+)\)", test)
    if found is None:
        raise ValueError(f"no surface index '(k)' in {test!r}")
    return int(found.group(1))


# ---- Point sets -----------------------------------------------------------------------------------------------------

def _generator(plan_id: str) -> torch.Generator:
    return torch.Generator().manual_seed(zlib.crc32(plan_id.encode()))  # the same points every time for a run


def _from_unit(u: torch.Tensor) -> torch.Tensor:
    """Unit-cube samples (n, N_SURFACES) -> deflections within the CFD limits, splitters closed or open >= 20 deg."""
    lower, upper = (torch.tensor(v) for v in cfd_limits())
    deg = lower + u * (upper - lower)
    for k in CONFIG.rig.splitter_surfaces:
        open_u = (u[:, k] - SPLITTER_CLOSED_FRACTION) / (1 - SPLITTER_CLOSED_FRACTION)
        opened = SPLITTER_MIN_OPEN_DEG + open_u * (upper[k] - SPLITTER_MIN_OPEN_DEG)
        deg[:, k] = torch.where(u[:, k] < SPLITTER_CLOSED_FRACTION, torch.zeros(()), opened)
    return (deg / ANGLE_RESOLUTION_DEG).round() * ANGLE_RESOLUTION_DEG


def latin_hypercube(n: int, plan_id: str) -> list[tuple[float, ...]]:
    """n points, every surface's range split into n strata with one point in each (CFD limits)."""
    g = _generator(plan_id)
    strata = torch.stack([torch.randperm(n, generator=g) for _ in range(N_SURFACES)], dim=1)
    u = (strata + torch.rand(n, N_SURFACES, generator=g, dtype=torch.float64)) / n
    return [clamp(row) for row in _from_unit(u).tolist()]


def random_points(duration_s: float, plan_id: str) -> list[tuple[float, ...]]:
    """Independent random points (CFD limits) until moving between them and waiting at each fills `duration_s`."""
    g = _generator(plan_id)
    points: list[tuple[float, ...]] = []
    here, elapsed = neutral(), 0.0
    while elapsed < duration_s:
        point = clamp(_from_unit(torch.rand(1, N_SURFACES, generator=g, dtype=torch.float64))[0].tolist())
        elapsed += ramp_time(here, point, RAMP_DEG_S) + RANDOM_SETTLE_S + RANDOM_HOLD_S
        points.append(point)
        here = point
    return points


def ramp_time(start: tuple[float, ...], end: tuple[float, ...], rate: float) -> float:
    return max(abs(b - a) for a, b in zip(start, end, strict=True)) / rate


# ---- Run matrix row -> segments -------------------------------------------------------------------------------------

def segments_for(row: dict[str, object], matrix: pl.DataFrame) -> list[Segment]:
    """The schedule of one Run matrix row (see the module docstring)."""
    plan_id = str(row["plan_id"])
    surfaces = str(row["surfaces"] or "").strip()
    text = surfaces.lower()
    plan_hold = float(row["hold_s"]) if row["hold_s"] is not None else 0.0  # type: ignore[arg-type]
    hold = max(plan_hold - SETTLE_S, MIN_HOLD_S)  # the plan's hold per point includes the settle
    speed = float(row["speed_m_s"] or 0.0)  # type: ignore[arg-type]
    points = row["points"]
    alpha_points = alphas(str(row["alpha"]), hold)
    alpha = alpha_points[0][0]

    def seg(label: str, deg: tuple[float, ...], hold_s: float = hold, **kw: object) -> Segment:
        return Segment(label=label, alpha_deg=kw.pop("alpha", alpha), deg=deg, hold_s=hold_s,  # type: ignore[arg-type]
                       speed_m_s=speed, **kw)  # type: ignore[arg-type]

    names = CONFIG.rig.surface_names
    lower, upper = travel()

    if text == "all neutral":
        if len(alpha_points) == 1 and isinstance(points, int) and points > 1:
            # Several points at one condition with nothing moving: the operator changes something between them
            return [seg(f"point {i + 1}", neutral(), mode="operator") for i in range(points)]
        return [seg(f"alpha {a:g}", neutral(), h, alpha=a) for a, h in alpha_points]

    if text.startswith("each surface min, 0, max"):
        return [seg(f"{names[k]} {d:g}", one_surface(k, d))
                for k in range(N_SURFACES) for d in (lower[k], 0.0, upper[k])]

    if text.startswith("each surface 0>+25>0>-25>0"):
        out = []
        for k in range(N_SURFACES):
            sequence = SPLITTER_STEP_SEQUENCE if k in CONFIG.rig.splitter_surfaces else STEP_SEQUENCE
            for d in sequence:  # the plan's hold covers one surface's whole sequence
                out.append(seg(f"{names[k]} step {d:g}", one_surface(k, d), max(plan_hold / len(sequence), MIN_HOLD_S),
                               settle_s=0.0, ramp_deg_s=STEP_RAMP_DEG_S))
        return out

    if text.startswith("all at"):
        deg = clamp([WATCHDOG_TEST_DEG] * N_SURFACES)
        return [seg(f"all {WATCHDOG_TEST_DEG:g}", deg), seg("commands stopped", deg, plan_hold, mode="stop_commands")]

    if text.startswith("all 12 surfaces, same angles as alpha"):
        reference = numbers(text)[-1]
        sweeps = matrix.filter(pl.col("test").str.starts_with("Single-surface sweep"),
                               pl.col("alpha").cast(pl.Float64, strict=False) == reference)
        return [replace_alpha(s, alpha) for r in sweeps.iter_rows(named=True) for s in segments_for(r, matrix)]

    if found := re.fullmatch(r"surfaces ([\d,\s]+) at (.+)", text):
        ks = [int(k) for k in numbers(found.group(1))]
        return [seg(one_label(k, d), one_surface(k, d)) for k in ks for d in numbers(found.group(2))]

    if found := re.match(r"(\d+) latin hypercube points", text):
        return [seg(f"lhs {i + 1}", p) for i, p in enumerate(latin_hypercube(int(found.group(1)), plan_id))]

    if text.startswith("band-limited random"):
        return [seg(f"random {i + 1}", p, RANDOM_HOLD_S, settle_s=RANDOM_SETTLE_S)
                for i, p in enumerate(random_points(plan_hold, plan_id))]

    if re.fullmatch(rf"\s*\d+\s*:\s*{NUMBER}(\s*,\s*\d+\s*:\s*{NUMBER})*\s*", surfaces):
        deg = [0.0] * N_SURFACES
        for k, d in re.findall(rf"(\d+)\s*:\s*({NUMBER})", surfaces):
            deg[int(k)] = float(d)
        cut = [f"{names[k]} {d:g} -> {c:g}" for k, (d, c) in enumerate(zip(deg, clamp(deg), strict=True)) if d != c]
        return [seg("replay" + (f" (past the travel: {', '.join(cut)})" if cut else ""), clamp(deg))]

    if str(row["test"]).startswith("Single-surface sweep"):
        k = surface_index(str(row["test"]))
        values = numbers(re.sub(r"\(.*?\)", "", surfaces))
        return [seg(one_label(k, d), one_surface(k, d)) for d in values]

    raise ValueError(f"{plan_id}: no rule for Surfaces {surfaces!r}; write its CSV by hand")


def replace_alpha(segment: Segment, alpha: float) -> Segment:
    return Segment(**{**segment.__dict__, "alpha_deg": alpha})


# ---- CSV ------------------------------------------------------------------------------------------------------------

def to_frame(segments: list[Segment]) -> pl.DataFrame:
    return pl.DataFrame([
        {"segment": i, "label": s.label, "mode": s.mode, "speed_m_s": s.speed_m_s, "alpha_deg": s.alpha_deg,
         **dict(zip(SURFACE_COLUMNS, s.deg, strict=True)),
         "ramp_deg_s": s.ramp_deg_s, "settle_s": s.settle_s, "hold_s": round(s.hold_s, 3)}
        for i, s in enumerate(segments)
    ])


def write_schedule(segments: list[Segment], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    to_frame(segments).write_csv(path)


def read_schedule(path: Path) -> list[Segment]:
    """A schedule CSV, checked: every column present, modes known, deflections inside the rig's travel."""
    table = pl.read_csv(path)
    needed = ["segment", "label", "mode", "speed_m_s", "alpha_deg", *SURFACE_COLUMNS, "ramp_deg_s", "settle_s", "hold_s"]
    if missing := [c for c in needed if c not in table.columns]:
        raise ValueError(f"{path.name}: missing columns {missing}")
    segments = []
    for row in table.sort("segment").iter_rows(named=True):
        deg = tuple(float(row[c]) for c in SURFACE_COLUMNS)
        if clamp(list(deg)) != deg:
            raise ValueError(f"{path.name} segment {row['segment']}: deflections outside the travel in CONFIG.rig")
        if row["mode"] not in MODES:
            raise ValueError(f"{path.name} segment {row['segment']}: mode {row['mode']!r} is not one of {MODES}")
        if row["ramp_deg_s"] <= 0 or row["hold_s"] < 0 or row["settle_s"] < 0:
            raise ValueError(f"{path.name} segment {row['segment']}: ramp must be > 0, settle and hold >= 0")
        segments.append(Segment(label=str(row["label"]), alpha_deg=float(row["alpha_deg"]), deg=deg,
                                hold_s=float(row["hold_s"]), settle_s=float(row["settle_s"]),
                                ramp_deg_s=float(row["ramp_deg_s"]), mode=str(row["mode"]),
                                speed_m_s=float(row["speed_m_s"])))
    return segments


def duration_s(segments: list[Segment], stand_deg_s: float = STAND_DEG_S, after: Segment | None = None) -> float:
    """Rough playing time: ramps, settles, holds, and the stand moving at `stand_deg_s` (operator points excluded),
    from where `after` left the rig (None: neutral, at the first point's alpha)."""
    here = after.deg if after is not None else neutral()
    alpha = after.alpha_deg if after is not None else segments[0].alpha_deg if segments else 0.0
    total = 0.0
    for s in segments:
        total += abs(s.alpha_deg - alpha) / stand_deg_s + ramp_time(here, s.deg, s.ramp_deg_s) + s.settle_s + s.hold_s
        here, alpha = s.deg, s.alpha_deg
    return total


def time_left_s(segments: list[Segment], index: int, phase: str, phase_left_s: float) -> float:
    """Rough time left in a run playing segment `index` in `phase` (phase_left_s: what is left of a settle or hold):
    the rest of this segment, then every later one (duration_s). Operator holds count as nothing."""
    s = segments[index]
    now = {"settle": phase_left_s + s.hold_s, "hold": phase_left_s, "no_commands": phase_left_s,
           "operator": 0.0}.get(phase, s.settle_s + s.hold_s)  # alpha, ramp: still moving, then settle and hold
    return (0.0 if math.isnan(now) else now) + duration_s(segments[index + 1:], after=s)


def generate(paths: DayPaths = DayPaths(), only: list[str] | None = None, force: bool = False) -> None:
    """Write <day>/actuators/<run>.csv for every Run matrix row (or `only` these), keeping existing files unless
    `force`. Prints each run's point count against the plan's Points."""
    matrix = load_run_matrix(paths.plan_file)
    for row in matrix.iter_rows(named=True):
        plan_id = str(row["plan_id"])
        if only and plan_id not in only:
            continue
        path = paths.schedule_file(plan_id)
        if path.exists() and not force:
            print(f"{plan_id}: kept {path.name} (--force to rewrite)")
            continue
        try:
            segments = segments_for(row, matrix)
        except ValueError as error:
            print(f"{plan_id}: SKIPPED: {error}")
            continue
        write_schedule(segments, path)
        planned = row["points"]
        note = "" if planned in (None, len(segments)) or row["surfaces"] and "random" in str(row["surfaces"]).lower() \
            else f"  (plan says {planned} points)"
        print(f"{plan_id}: {len(segments)} points, ~{duration_s(segments) / 60:.1f} min{note}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write the actuator CSV of every run in the day plan.")
    parser.add_argument("runs", nargs="*", help="only these run IDs (default: all)")
    parser.add_argument("--force", action="store_true", help="overwrite existing CSVs (hand edits are lost)")
    parser.add_argument("--day", type=Path, default=DayPaths().root, help="the test day's folder")
    args = parser.parse_args()
    generate(DayPaths(args.day), args.runs or None, args.force)
