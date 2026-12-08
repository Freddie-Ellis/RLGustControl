"""Fill the day's DAQ channel sheet (<day>/DAQ channels.xlsx) with what is known about the rig, as it becomes known.

    python -m src.hw.tunnel.daq_sheet            write the facts below into the sheet (close it in Excel first)

The facts live here, one entry per channel (its "Saved as" name) and column, so the sheet keeps up as the hardware is
brought up: add or change an entry, run this again. Only measured or documented values go in; anything still open
stays a TODO, which the sheet highlights. Sources: the Kestrel Master Board Guide (Daniel, 3 Dec 2026), the PCB
firmware (src/hw/pcb/pcb.ino), the tap map (src/ml/taps/selections/Tap map.xlsx: positions and
sensor-board channels), the alpha stand firmware (src/hw/linactuator) and the recorder (src/hw/tunnel).
Only the cells named here change; the sheet's layout, styles and formulas are kept.
"""

import argparse
from pathlib import Path

from src.config import CONFIG
from src.data.xlsx import find_rows, write_cells
from src.hw.tunnel.day import DayPaths
from src.hw.tunnel.taps import TAP_COLUMNS, day_tap_map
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
    f"lc_{k}": {
        "physical source": f"ATI gauge output SG{k} (each load is a mix of all six gauges through the .cal matrix)",
        "make / model": "ATI Mini40 IP65 6-axis F/T sensor FT56924 (DAQ type), calibration SI-20-1 (Fx, Fy 20 N; Fz 60 N; Tx, Ty, Tz 1 N m), "
                        "factory calibrated (recalibrated by ATI yearly)",
        "signal type": "Strain gauge voltage, +-10 V, ground referenced differential (.cal OutputRange 20)",
        "device": "NI USB-6212 'Dev1' (serial 32501644; 16-bit, 400 kS/s aggregate, 8 differential / 16 single-ended AI; "
                  "USB bus-powered)",
        "channel": f"AI{k} differential (AI{k}+ / AI{k + 8} as AI{k}-), gauge SG{k} (<day>/daq.json bridges). "
                   "8 Dec 2026: AI5 (SG5) read like the unconnected AI6/AI7 at bring-up, but worked in every "
                   "recorded run (it follows the weight through the tare sweeps like the other gauges)",
        "resolution": "16-bit",
        "sample rate": "1000 per input (daq.json rate_hz), hardware-timed",
        "saved at": "every sample, raw volts (daq/*.parquet lc_0..lc_5); per tick: their means, the tared loads in "
                    "model axes, moments about the load cell's centre (fx..mz) and the coefficients (C_L..C_n)",
        "calibration": "ATI 6x6 matrix (UserAxis rows) from FT56924 mini40.cal, calibrated 27 Jan 2025, in "
                       "<day>/daq.json (python -m src.hw.tunnel.ati_cal). TODO: the axes (push the model). Wind-off "
                       "tare against alpha from a tare run (ATI's bias)",
        "code": "src/hw/tunnel/devices.py NiDaq -> src/hw/tunnel/loadcell.py",
        "notes": "8 Dec 2026: NI error -50808 (USB transfer failed) came from a bad USB cable; a new cable fixed it. "
                 "If it comes back, check the cable first, and tie it down",
    } for k in range(6)
}
TUNNEL = {
    "q": {"device": "NI USB-6212, if the tunnel's q signal is plugged into an AI (TODO)"},
    "temp_c": {"device": "NI USB-6212, if a temperature signal is plugged in (TODO); else entered per run "
                         "(Wind Tunnel Test tab)"},
}

SKIN = {0: "upper", 1: "lower"}  # cfd_taps UPPER, LOWER


def tap_positions() -> dict[str, dict[str, str]]:
    """Each tap's place on the model, from the tap map (the tunnel layout): tap n is the one numbered n on the model."""
    taps = read_confirmed(CONFIRM_FILE)
    return {
        f"tap_{t['order']:02d}": {
            "description": f"Tap {t['order']}: {t['group']}, {'right' if t['y_mm'] > 0 else 'left'} {SKIN[t['surface']]}",
            "frame": f"x {t['x_cad_mm']:.1f}, y {t['y_mm']:.1f} mm (CAD frame, +y right; CFD x = CAD x - "
                     f"{1e3 * CONFIG.rig.cad_origin_ahead_of_cfd_m:.1f} mm), on the {SKIN[t['surface']]} skin",
            "notes": f"Numbered {t['order']} on the model ({CONFIRM_FILE.name}; {t['selection_order']} in the CFD "
                     "selection)",
        } for t in taps.iter_rows(named=True)
    }


TAP_POSITIONS = tap_positions()
# ADC channels (8 * adc + channel) of the two broken transducers, plugged as the tap map says (7 Dec 2026: off-scale
# in every recording; on 6 Dec the boards were plugged the other way round, so they showed on Board B)
OFF_SCALE_CHANNELS: frozenset[int] = frozenset({8 * 1 + 5, 8 * 3 + 2})


def adc_channel(tap: int) -> str:
    where = day_tap_map(DayPaths()).channels[tap]  # the day workbook's Tap map
    adc, c = divmod(where.raw, 8)
    return (f"Board {where.board} ADC {where.adc} channel {c} = taps adc{adc}_ch{c}"
            + (". OFF-SCALE (7 Dec 2026, every recording): transducer broken" if where.raw in
               OFF_SCALE_CHANNELS else "")
            + ("" if where.confirmed else ". TODO: provisional in the tap map (Tap map.xlsx) until checked by "
                                          "pressing the tap"))


TAPS = {
    TAP_COLUMNS[i]: {
        **TAP_POSITIONS.get(TAP_COLUMNS[i], {}),
        "physical source": "GZP160 pressure sensor on a Kestrel sensor board (board A or B, 24 each)",
        "make / model": "GZP160-010S, 10 kPa piezoresistive bridge, 2.5 V excitation (LP5907)",
        "signal type": "Bridge voltage, about 25 mV full scale; read differentially by a 24-bit ADC",
        "device": "TI ADS131M08 (8 per system, shared 8.192 MHz clock and SYNC) -> " + PCB,
        "channel": adc_channel(i),
        "sample rate": "500 (every ADC conversion, firmware 'P 500'; OSR 8192)",
        "saved at": "every conversion, raw (taps/*.parquet, adc<a>_ch<c>, all 64 channels); per-tick mean in Pa "
                    "(tick tap_xx, 100 Hz, once the taps are zeroed)",
        "range": "10 kPa sensor; ADC +-39 mV at gain 32 (firmware GAIN_32_ALL)",
        "resolution": "24-bit ADC: 0.15 uV per code. Noise 0.7 uV rms = 0.3 Pa rms at the nominal sensitivity "
                      "(measured 6 Dec 2026, wind off, 500 Hz)",
        "anti-alias": "The ADC's sinc3 digital filter (OSR 8192, 500 SPS)",
        "calibration": "V = n * 1.25 / (32 * 2^23); p = s (V - V0) / S, S = 2.5 uV/Pa nominal (25 mV over 10 kPa, "
                       "CONFIG.rig.tap_sensitivity_v_per_pa); s = -1 on channels 2, 4, 6 of every ADC (bridge wired "
                       "the other way round: alternating wind-off offsets 6 Dec, equal and opposite mirror pairs wind "
                       "on 8 Dec 2026; taps.py REVERSED_CHANNELS). TODO: S per sensor; confirm the sign by blowing",
        "zero": "Wind-off zero V0 per channel (offsets 1-3 mV): Zero taps button in the Wind Tunnel tab (2 s mean, "
                "<day>/tap_zero.json, copied into each run's meta.json)",
        "code": "src/hw/pcb/pcb.ino (ADS131M08 driver, P lines) -> src/hw/tunnel/devices.py SerialPcb.drain_taps "
                "-> src/hw/tunnel/taps.py TapCalibration",
    } for i in range(CONFIG.rig.n_taps)
}

HEADERS_CHECKED: frozenset[int] = frozenset(range(12))  # surfaces whose header was confirmed on the model: all, 7 Dec
SURFACES = {
    f"cmd_{k:02d}": {
        "physical source": "Recorder -> PCB -> servo header S" + str(CONFIG.rig.servo_headers[k]),
        "make / model": "MG90S-class 180 deg positional servo (labelled MF90). Step test 6 Dec 2026: steps and holds",
        "signal type": "50 Hz servo PWM, pulse width in us",
        "device": PCB + " (MCPWM, firmware src/hw/pcb)",
        "channel": f"Header S{CONFIG.rig.servo_headers[k]}, GPIO {SERVO_GPIO[CONFIG.rig.servo_headers[k] - 1]} "
                   + ("(checked on the model)" if k in HEADERS_CHECKED else "(TODO: check on the model)"),
        "saved at": "every tick (tick cmd_xx, deg) and the pulse the PCB output (pcb us_xx, every 20 ms)",
        "range": f"{CONFIG.rig.min_deg[k]:g} to {CONFIG.rig.max_deg[k]:g} deg (CONFIG.rig travel: where the surface hit "
                 "something on the model, 7 Dec 2026, or the servo's own +-90 deg; splitters open one way, upper up "
                 "and lower down)",
        "resolution": "about 0.5 deg (5 us servo dead band)",
        "calibration": f"us = {CONFIG.rig.servo_neutral_us[k]} + {CONFIG.rig.servo_us_per_deg[k]:.3f} * deg "
                       "(measured on the model, 7 Dec 2026: about 90 deg per 1000 us through each linkage, splitters "
                       "65 deg at their 750 us stop; the sign makes + the CFD's positive, mirrored servos opposite; "
                       "neutral 1500 us set flush. CONFIG.rig)",
        "code": "src/hw/tunnel/recorder.py -> SerialPcb.command: a U line every 10 ms; firmware clamps to 500-2500 us "
                "and to this channel's own limits, " + "{}-{} us".format(*CONFIG.rig.servo_limits_us()[CONFIG.rig.servo_headers[k] - 1])
                + " (L command, saved in flash, sent from CONFIG.rig.servo_limits_us on every connect)",
        "zero": f"0 deg = flush = {CONFIG.rig.servo_neutral_us[k]} us. At power-up, on Stop recording and on the "
                f"HOME button the servo goes to its power-up pulse, "
                f"{CONFIG.rig.power_up_pulses()[CONFIG.rig.servo_headers[k] - 1]} us (CONFIG.rig.power_up_pulses, the "
                "PCB's N; part open where a surface would jam on the servo's power-on kick). On a watchdog trip it goes "
                "flush (the PCB's W, sent from CONFIG.rig on connect). Power USB first, then the servo supply",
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
        "notes": "TODO: measure servo current under tunnel load. Limp servos = fuse or current limit tripped. "
                 "A lower limit collapsed the rail to 1.7 V at power-up (servos stalled on stops, 6 Dec 2026) and the "
                 "starved servos then jittered or spun. 8 front servos idle at 1500 us: 0.14 A. Humming servos that "
                 "do not move = check the supply voltage first",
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
        "notes": "No U command for 200 ms -> every servo to its neutral pulse. Test in run A5",
    },
}

CHANNELS: dict[str, dict[str, str]] = {**TIME, **STAND, **TUNNEL, **LOAD_CELL, **TAPS, **SURFACES, **FEEDBACK,
                                       **SERVO_POWER, **SAFETY}

# Timing tab: item -> {column letter: text}
TIMING: dict[str, dict[str, str]] = {
    "DAQ sample rate (taps, load cell)": {
        "F": "Taps: 500 Hz, every ADC conversion of all 64 channels streamed raw over the PCB's USB (firmware "
             "'P 500'; at 1000 Hz the ESP32 kept up with only ~860 frames/s, 6 Dec 2026). The NI USB-6212 has the "
             "load cell (and q, temperature if plugged in): 1000 Hz per input, hardware-timed (daq.json rate_hz)",
    },
    "Actuator delay": {"F": "Board guide: a command lands within one 20 ms PWM frame. TODO: measure (run A4, filmed in slow motion)"},
    "Servo lag (time constant)": {
        "F": "Board guide: MG90S about 0.09 s per 60 deg at 5 V, a 10 deg step about 15 ms. Measured 7 Dec 2026, "
             "unloaded (wind off): wingtip from its max (75 deg) to flush in 0.35 s, about 215 deg/s average; assumed for every surface "
             "(the others not timed). Wind-on: run A4, if filmed",
    },
    "Watchdog timeout": {"B": "0.2", "D": "in PCB firmware", "E": "src/hw/pcb/pcb.ino WATCHDOG_MS",
                         "F": "No U command for 200 ms -> neutral. The recorder sends one every 10 ms"},
}
RUN_METADATA: dict[str, dict[str, str]] = {
    "TODO: the real recorder (what writes these files) is not written yet; Phase 4 adds the real IO backend "
    "(WindTunnelParams.io only has 'mock').": {
        "A": "The recorder is src/hw/tunnel/recorder.py: data/<run>/meta.json per run, layout in src/hw/tunnel/day.py. "
             "RL sessions drive the rig through src/hw/tunnel/rig_io.py (WindTunnelParams.io = 'rig') and record raw "
             "to data/rl/<session>/",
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
