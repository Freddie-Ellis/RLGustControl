"""Fill the day's DAQ channel sheet (<day>/DAQ channels.xlsx) with what is known about the rig, as it becomes known.

    python -m src.hw.tunnel.daq_sheet            write the facts below into the sheet (close it in Excel first)

The facts live here, one entry per channel (its "Saved as" name) and column, so the sheet keeps up as the hardware is
brought up: add or change an entry, run this again. Only measured or documented values go in; anything still open
stays a TODO, which the sheet highlights. Sources: the Kestrel Master Board Guide (Daniel, 3 Dec 2026), the PCB
firmware (src/hw/pcb/pcb.ino), the confirmed tap layout (src/ml/taps/selections/Confirm Tap
locations.xlsx), the alpha stand firmware (src/hw/linactuator) and the recorder (src/hw/tunnel).
Only the cells named here change; the sheet's layout, styles and formulas are kept.
"""

import argparse
from pathlib import Path

from src.config import CONFIG
from src.data.xlsx import find_rows, write_cells
from src.hw.tunnel.day import DayPaths
from src.ml.taps.confirmed_taps import CONFIRM_FILE, read_confirmed

SHEET_NAME: str = "DAQ channels.xlsx"
# Channels tab: header -> column (row 4 of the sheet)
COLUMN: dict[str, str] = {
    "description": "E", "physical source": "G", "make / model": "H", "signal type": "I", "device": "J", "channel": "K",
    "sample rate": "L", "saved at": "M", "range": "N", "resolution": "O", "anti-alias": "P", "calibration": "Q",
    "zero": "R", "frame": "S", "code": "V", "notes": "W",
}

PCB = "Kestrel master board: ESP32-S3 (Waveshare DEV-KIT-N8R8), native USB"
SERVO_GPIO = (17, 18, 8, 9, 14, 1, 2, 42, 41, 40, 39, 21)  # headers S1..S12, board guide
NO_DAQ_DRIVER = "TODO: the DAQ driver (nidaqmx) is not written; the recorder runs the DAQ as mock or off"

TIME: dict[str, dict[str, str]] = {
    "t": {
        "physical source": "Recorder session clock (PC), stamped as each device's data arrives",
        "device": "PC",
        "frame": "Seconds since the recording session started (data/continuous/<session>/session.json has its UTC "
                 "start)",
        "code": "src/hw/tunnel/recorder.py Recorder.now: the t of every stream (daq, pcb, stand, tick)",
        "notes": "Every device is timestamped on one PC clock as its data arrives. TODO: measure the USB latency "
                 "spread per device",
    },
    "t_cmd": {
        "code": "src/hw/tunnel/recorder.py: commands go out in the tick whose t is in tick/*.parquet",
        "notes": "Same PC clock as every stream: no separate command clock",
    },
    "sync": {
        "notes": "Not used: all devices are timestamped on one PC clock. Add one only if the USB latency proves too "
                 "variable (TODO: check)",
    },
}

STAND: dict[str, dict[str, str]] = {
    "alpha": {
        "physical source": "Alpha stand: linear actuator through a linkage, angle from its encoder count",
        "make / model": "Firgelli FA-OS-240-12-9 (12 V, optical encoder), Elegoo Uno R3, 2-ch relay H-bridge",
        "signal type": "Encoder pulses -> angle in the Arduino (linkage kinematics), sent as ST status lines",
        "device": "Arduino Uno, USB serial 115200 (firmware src/hw/linactuator)",
        "sample rate": "20 (status line every 50 ms, firmware 'r 50')",
        "saved at": "every status line (stand/*.parquet); latest one per tick (tick.alpha)",
        "range": "-9.68 to 25 deg (linkage)",
        "resolution": "1 encoder pulse = 0.254 mm of stroke (3.94 pulses/mm, Firgelli datasheet). TODO: measure",
        "calibration": "TODO: recalibrate (h, j 100, measure the stroke). 3.94 pulses/mm from the Firgelli datasheet "
                       "until then. The 1 Dec 2026 fit (12.81) counted motor noise spikes as pulses (about 3 per real "
                       "pulse extending, fewer retracting: the zero drifted); since 4 Dec 2026 the firmware ignores "
                       "spikes shorter than 20 us and pin 2 has an external 4.7k pull-up",
        "code": "src/hw/tunnel/devices.py SerialStand -> tick.alpha; the recorder waits for IDLE within 0.2 deg "
                "before a hold",
    },
}

LOAD_CELL = {
    f"raw_{k}": {
        "device": "NI USB-6251 BNC (16-bit, 1.25 MS/s, 8 differential AI on BNC; USB-B into a USB-A port)",
        "channel": "TODO: which AI (AI0..AI7) each bridge is on",
        "resolution": "16-bit",
        "code": NO_DAQ_DRIVER,
    } for k in range(6)
}
TUNNEL = {
    "q": {"device": "NI USB-6251 BNC, if the tunnel's q signal is plugged into an AI (TODO)"},
    "temp_c": {"device": "NI USB-6251 BNC, if a temperature signal is plugged in (TODO); else entered per run "
                         "(Wind Tunnel Test tab)"},
}

SKIN = {0: "upper", 1: "lower"}  # cfd_taps UPPER, LOWER


def tap_positions() -> dict[str, dict[str, str]]:
    """Each tap's place on the model, from the confirm sheet (the tunnel layout): tap i is the sheet's order i."""
    taps = read_confirmed(CONFIRM_FILE)
    return {
        f"tap_{t['order']:02d}": {
            "description": f"Tap {t['order']}: {t['group']}, {'right' if t['y_mm'] > 0 else 'left'} {SKIN[t['surface']]}",
            "frame": f"x {t['x_cad_mm']:.1f}, y {t['y_mm']:.1f} mm (CAD frame, +y right; CFD x = CAD x - "
                     f"{1e3 * CONFIG.rig.cad_origin_ahead_of_cfd_m:.1f} mm), on the {SKIN[t['surface']]} skin",
            "notes": f"Confirmed layout ({CONFIRM_FILE.name}, order {t['order']}). TODO: confirm DAQ channel i = "
                     "layout tap i (src/cfd/wing_view.py)",
        } for t in taps.iter_rows(named=True)
    }


TAP_POSITIONS = tap_positions()
TAPS = {
    f"tap_{i:02d}": {
        **TAP_POSITIONS.get(f"tap_{i:02d}", {}),
        "physical source": "GZP160 pressure sensor on a Kestrel sensor board (board A or B, 24 each)",
        "make / model": "GZP160-010S, 10 kPa piezoresistive bridge, 2.5 V excitation (LP5907)",
        "signal type": "Bridge voltage, about 25 mV full scale; read differentially by a 24-bit ADC",
        "device": "TI ADS131M08 (8 per system, shared 8.192 MHz clock and SYNC) -> " + PCB,
        "channel": "TODO: tap-to-ADC-channel table from the sensor-board schematic",
        "sample rate": "TODO: firmware does not read the ADCs yet (1-2 kSPS suggested; up to 32 kSPS)",
        "range": "10 kPa sensor; ADC +-39 mV at gain 32 (suggested)",
        "resolution": "24-bit ADC",
        "calibration": "V = n * 1.25 / (G * 2^23); p = (V - V0) / S. TODO: S (V/kPa) per channel",
        "zero": "Wind-off zero V0 per channel (offsets differ by several mV)",
        "code": "TODO: the PCB firmware streams no pressures yet; the pcb stream will carry them",
    } for i in range(CONFIG.rig.n_taps)
}

SURFACES = {
    f"cmd_{k:02d}": {
        "physical source": "Recorder -> PCB -> servo header S" + str(CONFIG.rig.servo_headers[k]),
        "make / model": "MG90S-class servo (labelled MF90)",
        "signal type": "50 Hz servo PWM, pulse width in us",
        "device": PCB + " (MCPWM, firmware src/hw/pcb)",
        "channel": f"Header S{CONFIG.rig.servo_headers[k]}, GPIO {SERVO_GPIO[CONFIG.rig.servo_headers[k] - 1]} "
                   "(TODO: headers to surfaces until the wings are wired)",
        "saved at": "every tick (tick cmd_xx, deg) and the pulse the PCB output (pcb us_xx, every 20 ms)",
        "resolution": "about 0.9 deg (5 us servo dead band)",
        "calibration": f"us = {CONFIG.rig.servo_neutral_us[k]} + {CONFIG.rig.servo_us_per_deg[k]:.3f} * deg "
                       "(nominal 1500 us centre, 1000/2000 us = -+90 deg; TODO: trim on the model, CONFIG.rig)",
        "code": "src/hw/tunnel/recorder.py -> SerialPcb.command: a U line every 10 ms; firmware clamps to 1000-2000 us",
        "zero": "At power-up and on a watchdog trip the servo goes to its neutral pulse: the last N the recorder "
                "sent (CONFIG.rig.servo_neutral_us), 1500 us until trimmed. Seen on the bench 3 Dec 2026",
        "notes": "Applied within one 20 ms PWM frame; MG90S moves about 0.09 s per 60 deg at 5 V. Power USB first, "
                 "then the servo supply: unpowered ESP32 = no pulse = limp servos",
    } for k in range(CONFIG.rig.n_surfaces)
}
FEEDBACK = {
    f"pos_{k:02d}": {
        "physical source": "None: the servos have no position feedback",
        "make / model": "-", "signal type": "-", "device": "-", "channel": "-", "sample rate": "-",
        "saved at": "-", "range": "-", "resolution": "-", "anti-alias": "-", "calibration": "-", "zero": "-",
        "frame": "-", "code": "-",
        "notes": "No feedback (board guide). The PCB reports the pulse it outputs (pcb us_xx), not the position",
    } for k in range(CONFIG.rig.n_surfaces)
}
SERVO_POWER = {
    name: {
        "physical source": "Bench supply into screw terminal J1, 5.0 V, about 3 A current limit; 5 A resettable "
                           "fuse F1",
        "device": "Not read by the PCB: read off the bench supply",
        "notes": "TODO: measure servo current under tunnel load. Limp servos = fuse or current limit tripped",
    } for name in ("servo_v", "servo_a")
}
SAFETY = {
    "watchdog": {
        "physical source": "PCB firmware (src/hw/pcb/pcb.ino)",
        "make / model": "ESP32-S3",
        "signal type": "PCB status line: armed, watchdog_trips; a WD line on each trip",
        "device": PCB,
        "sample rate": "50 (status line every 20 ms)",
        "saved at": "every status line (pcb/*.parquet: armed, watchdog_trips)",
        "notes": "No U command for 200 ms -> every servo to its neutral pulse. Test in run A7",
    },
}

CHANNELS: dict[str, dict[str, str]] = {**TIME, **STAND, **TUNNEL, **LOAD_CELL, **TAPS, **SURFACES, **FEEDBACK,
                                       **SERVO_POWER, **SAFETY}

# Timing tab: item -> {column letter: text}
TIMING: dict[str, dict[str, str]] = {
    "DAQ sample rate (taps, load cell)": {
        "F": "Taps are on the PCB now (ADS131M08: 1-2 kSPS suggested, up to 32 kSPS); the NI USB-6251 has the load "
             "cell (and q, temperature if plugged in). TODO: both rates",
    },
    "Actuator delay": {"F": "Board guide: a command lands within one 20 ms PWM frame. TODO: measure (run A6)"},
    "Servo lag (time constant)": {
        "F": "Board guide: MG90S about 0.09 s per 60 deg at 5 V, a 10 deg step about 15 ms. TODO: measure (run A6)",
    },
    "Watchdog timeout": {"B": "0.2", "D": "in PCB firmware", "E": "src/hw/pcb/pcb.ino WATCHDOG_MS",
                         "F": "No U command for 200 ms -> neutral. The recorder sends one every 10 ms"},
}
RUN_METADATA: dict[str, dict[str, str]] = {
    "TODO: the real recorder (what writes these files) is not written yet; Phase 4 adds the real IO backend "
    "(WindTunnelParams.io only has 'mock').": {
        "A": "The recorder is src/hw/tunnel/recorder.py: data/<run>/meta.json per run, layout in src/hw/tunnel/day.py",
    },
}


def fill(sheet: Path) -> None:
    """Write CHANNELS, TIMING and RUN_METADATA into the sheet, reporting any channel or cell it could not place."""
    rows = find_rows(sheet, "Channels", "C")
    cells: dict[str, str] = {}
    for name, facts in CHANNELS.items():
        if name not in rows:
            print(f"Channels: no row 'Saved as' = {name!r}")
            continue
        for column, text in facts.items():
            cells[f"{COLUMN[column]}{rows[name]}"] = text
    report("Channels", write_cells(sheet, "Channels", cells))
    for tab, items in (("Timing", TIMING), ("Run metadata", RUN_METADATA)):
        rows = find_rows(sheet, tab, "A")
        cells = {}
        for item, facts in items.items():
            if item not in rows:
                print(f"{tab}: no row {item[:60]!r} (already replaced?)")
                continue
            cells.update({f"{letter}{rows[item]}": text for letter, text in facts.items()})
        report(tab, write_cells(sheet, tab, cells))
    print(f"wrote {sheet}")


def report(tab: str, skipped: list[str]) -> None:
    if skipped:
        print(f"{tab}: left alone (formula or no such row): {', '.join(skipped)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fill the day's DAQ channel sheet with what is known about the rig.")
    parser.add_argument("--day", type=Path, default=DayPaths().root)
    args = parser.parse_args()
    fill(args.day / SHEET_NAME)
