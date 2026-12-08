"""The ATI Mini40 IP65 load cell's calibration (FT<serial>.cal) into the day's daq.json.

The sensor is ATI's DAQ type (FT56924, SI-20-1): its six outputs are the raw strain gauges SG0 .. SG5, +-10 V
differential (the file's OutputRange 20, bipolar), and every load is a mix of all six through the file's 6x6 matrix:
rows Fx, Fy, Fz, Tx, Ty, Tz, columns the gauges in order, so DaqSetup.bridges lists the AI of SG0 .. SG5. Built from
the file's UserAxis rows (its Axis rows are scaled for ATI's own use), units turned into N and N m, each axis' max into
`rating`. The zero (ATI's "bias") is the wind-off tare, as for any load cell. A gauge not read spoils most loads: SG5
alone carries about half of Fx and a third of Tz.

    python -m src.hw.tunnel.ati_cal "runs/windtunnel/08-12-2026/FT56924 mini40.cal" --day runs/windtunnel/08-12-2026

    python -m src.hw.tunnel.ati_cal --full-scale --day ...
        Only without the .cal file: each output taken as one axis, +-range_v = +- its rating (diagonal). Wrong for
        this sensor; kept for a resolved-output box.

The rest of daq.json is kept. Then Reload daq.json (Wind Tunnel Test tab). The raw volts are always recorded, so loads
can be redone (loadcell --current).
"""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

from src.hw.tunnel.day import DayPaths
from src.hw.tunnel.loadcell import N_BRIDGES, load_setup
from src.ml.atomic import atomic_write_text

AXES: tuple[str, ...] = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")
FORCE_TO_N: dict[str, float] = {"N": 1.0, "kN": 1e3, "lbf": 4.4482216152605, "klbf": 4448.2216152605, "kgf": 9.80665,
                                "g": 9.80665e-3}
TORQUE_TO_NM: dict[str, float] = {"N-m": 1.0, "N-mm": 1e-3, "N-cm": 1e-2, "kN-m": 1e3, "lbf-in": 0.1129848290276167,
                                  "lbf-ft": 1.3558179483314, "kgf-cm": 0.0980665, "gf-cm": 9.80665e-5}


class AtiCalibration:
    """A parsed .cal file: the matrix [N, N m per V] (rows Fx .. Tz), each axis' range [N, N m], and its identity."""

    def __init__(self, path: Path) -> None:
        root = ET.parse(path).getroot()
        calibration = root.find(".//Calibration")
        if calibration is None:
            raise ValueError(f"{path}: no <Calibration> element: not an ATI .cal file?")
        force_unit, torque_unit = calibration.get("ForceUnits", "N"), calibration.get("TorqueUnits", "N-m")
        if force_unit not in FORCE_TO_N or torque_unit not in TORQUE_TO_NM:
            raise ValueError(f"{path}: units {force_unit!r} / {torque_unit!r} not known: add them to ati_cal.py")
        # ATI: build the matrix from the UserAxis rows; the Axis rows are scaled for its own use only
        axes = {a.get("Name"): a for a in calibration.iter("UserAxis") if a.get("Name")}
        missing = [name for name in AXES if name not in axes]
        if missing:
            raise ValueError(f"{path}: no axis {', '.join(missing)}")
        self.matrix: list[list[float]] = []
        self.rating: list[float] = []
        for name in AXES:
            scale = FORCE_TO_N[force_unit] if name.startswith("F") else TORQUE_TO_NM[torque_unit]
            values = [float(v) for v in (axes[name].get("values") or "").split()]
            if len(values) != N_BRIDGES:
                raise ValueError(f"{path}: axis {name} has {len(values)} values, not {N_BRIDGES}")
            self.matrix.append([v * scale for v in values])
            self.rating.append(float(axes[name].get("max", "nan")) * scale)
        self.serial = root.get("Serial", "?")
        self.part = calibration.get("PartNumber", "?")
        self.date = calibration.get("CalDate", "?")
        self.units = f"{force_unit}, {torque_unit}"


def write_into_day(cal: AtiCalibration, paths: DayPaths) -> None:
    """The calibration and rating into the day's daq.json, everything else in it kept."""
    setup = load_setup(paths).model_copy(update={"calibration": cal.matrix, "rating": cal.rating})
    atomic_write_text(paths.daq_file, setup.model_dump_json(indent=2))


def write_full_scale(paths: DayPaths) -> list[float]:
    """Each output as one axis, +-range_v = +- its rating: the diagonal rating / range_v [N, N m per V] into the day's
    daq.json. Returns the scales."""
    setup = load_setup(paths)
    if setup.rating is None:
        raise ValueError(f"{paths.daq_file}: no rating to scale to")
    scales = [r / setup.range_v for r in setup.rating]
    matrix = [[scales[i] if i == j else 0.0 for j in range(N_BRIDGES)] for i in range(N_BRIDGES)]
    atomic_write_text(paths.daq_file, setup.model_copy(update={"calibration": matrix}).model_dump_json(indent=2))
    return scales


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="The load cell's volts-to-loads matrix into the day's daq.json.")
    parser.add_argument("cal", type=Path, nargs="?", help="the FT<serial>.cal file")
    parser.add_argument("--full-scale", action="store_true", help="no .cal file: +-range_v = +- each axis' rating")
    parser.add_argument("--day", type=Path, default=DayPaths().root, help="the day folder")
    args = parser.parse_args()
    if args.full_scale:
        scales = write_full_scale(DayPaths(args.day))
        print(f"{args.day / 'daq.json'}: per V", ", ".join(f"{name} {s:g}" for name, s in zip(AXES, scales)))
        raise SystemExit
    if args.cal is None:
        parser.error("give the .cal file, or --full-scale")
    cal = AtiCalibration(args.cal)
    write_into_day(cal, DayPaths(args.day))
    print(f"{cal.serial} {cal.part}, calibrated {cal.date} (file units {cal.units}) -> {args.day / 'daq.json'}")
    print("rating [N, N m]:", ", ".join(f"{name} {r:g}" for name, r in zip(AXES, cal.rating)))
