"""The three devices the recorder talks to, each behind a small interface, with a mock of each.

    stand   the alpha stand: the Arduino linear actuator (src/hw/linactuator), USB serial. Streams status lines
            (ST,...) once the recorder sends 'r <ms>'; takes an angle, 'x' (stop) and 'h' (home)
    pcb     the team's PCB (ESP32-S3, firmware src/hw/pcb), native USB: the 12 servo commands out (pulse widths,
            from CONFIG.rig's servo calibration), its status lines in (drain) and the raw pressure frames of all 64
            ADC channels in (drain_taps; calibrated in taps.py)
    daq     the NI USB-6212 (NiDaq, nidaqmx): the load cell's six outputs as raw volts (lc_0 .. lc_5), and q
            and air temperature if wired in; the day's setup is <day>/daq.json (src/hw/tunnel/loadcell.py, which also
            turns the volts into loads). Needs NI-DAQmx installed (python -m nidaqmx installdriver, as admin)

Every device timestamps what it receives on the recorder's session clock (seconds since the session started), as it
arrives, so the three streams line up. A device's `drain()` returns everything since the last call as a DataFrame with
`t` first (None if nothing came).

A device spec is "off", "mock", a serial port name ("COM5"), or for the DAQ NI ("NI USB-6212").
"""

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import polars as pl
import torch

from src.config import CONFIG
from src.hw.mock import MockTunnelIO, MockTunnelParams
from src.hw.tunnel.loadcell import BRIDGE_COLUMNS, LOAD_COLUMNS, DaqSetup
from src.hw.tunnel.taps import RAW_COLUMNS, TAP_COLUMNS, TAP_RATE_HZ, TAPS_SCHEMA, parse_frame, raw_from_pascals

type Clock = Callable[[], float]

STAND_BAUD: int = 115200
STAND_STATUS_MS: int = 50  # the stand's status stream period (firmware 'r <ms>')
# No status line this long while the stand still talks and has just stopped (SETTLED / Locked): its stream is off
# (a restart whose banner or 'r' went astray, 8 Dec 2026): ask again. Only then: anything sent mid-move aborts it
STAND_STATUS_ASK_S: float = 1.0
STAND_IDLE_MARKS: tuple[str, ...] = (",SETTLED", "[MOVE] Locked", "[HOME] Done")
PCB_BAUD: int = 115200  # native USB ignores it
PCB_STATUS_MS: int = 20  # the PCB's status stream period (firmware 'r <ms>'): the servo side's heartbeat
PCB_LINE_MAX: int = 4096  # bytes without a newline: noise, thrown away
SERVO_COLUMNS: list[str] = [f"us_{k:02d}" for k in range(CONFIG.rig.n_surfaces)]
PCB_SCHEMA: dict[str, Any] = {"t": pl.Float64, "ms": pl.UInt32, "armed": pl.Boolean, "watchdog_trips": pl.UInt32,
                              "enabled": pl.Boolean, **dict.fromkeys(SERVO_COLUMNS, pl.UInt16)}
STAND_LOG_LINES: int = 200  # the stand's other output (messages, faults) kept for the UI
MOCK_STAND_DEG_S: float = 2.0  # TODO: the real stand's speed, from a timed move. Mock only
MOCK_DAQ_Q_PA: float = 240.0  # mock tunnel q: about 20 m/s. Mock only
MOCK_TEMP_C: float = 20.0
MOCK_POLL_GAP_S: float = 0.004  # drains closer than this after a simulation share it (same tick)
MOCK_RATE_HZ: float = 500.0  # mock PCB and DAQ rate: the mock simulates each sample in Python, 1 kHz costs a third of a tick

NI_READ_S: float = 0.02  # the NI DAQ's samples are collected this often
NI_BUFFER_S: float = 5.0  # its driver buffer: this long without a read before samples are lost
STAND_SCHEMA: dict[str, Any] = {"t": pl.Float64, "ms": pl.UInt32, "count": pl.Int32, "aoa_deg": pl.Float32,
                                "target_deg": pl.Float32, "state": pl.String, "homed": pl.Boolean}


@dataclass(frozen=True)
class StandStatus:
    """The stand's latest status line."""
    t: float  # session clock when it arrived
    aoa_deg: float  # nan while the position is unknown (needs homing)
    target_deg: float  # nan before any move
    state: str  # IDLE, BUSY, MOVING, HOLD, HOMING
    homed: bool

    @property
    def idle(self) -> bool:
        return self.state == "IDLE"


class Device(Protocol):
    def drain(self) -> pl.DataFrame | None: ...
    def close(self) -> None: ...


class Stand(Device, Protocol):
    def go_to(self, deg: float) -> None:
        """Move to `deg`. Only while idle: anything sent during a move aborts it (the firmware's rule)."""
        ...
    def stop(self) -> None: ...
    def home(self) -> None: ...
    def log(self) -> list[str]:
        """Its recent non-status output, oldest first."""
        ...


class Pcb(Device, Protocol):
    def drain_taps(self) -> pl.DataFrame | None:
        """The pressure frames since the last call (TAPS_SCHEMA: raw codes of all 64 ADC channels), or None."""
        ...
    def command(self, deg: list[float]) -> None:
        """Every servo [n_surfaces], in degrees. Sent every control tick: the PCB's watchdog needs it."""
        ...
    def neutral(self) -> None: ...
    def home(self) -> None:
        """Every servo to its power-up (home) position and left there: the last thing sent on Stop."""
        ...
    def log(self) -> list[str]:
        """Its recent non-status output, oldest first."""
        ...


def serial_ports() -> list[str]:
    """Serial ports on this machine (empty if pyserial is not installed)."""
    try:
        from serial.tools import list_ports
    except ImportError:
        return []
    return sorted(p.device for p in list_ports.comports())


def ni_present(device: str) -> bool:
    """Whether NI-DAQmx sees `device` (e.g. "Dev1") plugged in. False without nidaqmx or its driver."""
    try:
        import nidaqmx.system
        return device in nidaqmx.system.System.local().devices.device_names
    except Exception:  # no nidaqmx, or no NI-DAQmx driver
        return False


# ---- Alpha stand ----------------------------------------------------------------------------------------------------

def parse_status(line: str, t: float) -> tuple[Any, ...] | None:
    """'ST,<ms>,<count>,<aoa>,<target>,<state>,<homed>' -> a STAND_SCHEMA row, or None if it is not one."""
    parts = line.strip().split(",")
    if len(parts) != 7 or parts[0] != "ST":
        return None
    try:
        return (t, int(parts[1]), int(parts[2]), float(parts[3]), float(parts[4]), parts[5], parts[6] == "1")
    except ValueError:
        return None


class SerialStand:
    """The Arduino over USB serial. A reader thread timestamps every line as it arrives."""

    def __init__(self, port: str, clock: Clock) -> None:
        import serial  # only needed with the real stand

        self.clock = clock
        self._serial = serial.Serial()
        self._serial.port = port
        self._serial.baudrate = STAND_BAUD
        self._serial.timeout = 0.1
        self._serial.dtr = False  # opening with DTR resets an Uno, which then needs homing: try not to
        self._serial.open()
        self._lock = threading.Lock()
        self._rows: list[tuple[Any, ...]] = []
        self._log: deque[str] = deque(maxlen=STAND_LOG_LINES)
        self._running = True
        self._last_status = clock()  # the last status line, or when the stream was last asked for
        self._thread = threading.Thread(target=self._read, name="stand-serial", daemon=True)
        self._thread.start()
        # Opening the port can leave a stray byte in the Uno's line buffer, which then spoils the first command
        # ("Not understood"): end that line with a bare newline first.
        self._send("")
        self._send(f"r {STAND_STATUS_MS}")

    def _send(self, text: str) -> None:
        self._serial.write((text + "\n").encode("ascii"))

    def _read(self) -> None:
        while self._running:
            try:
                raw = self._serial.readline()
            except Exception as error:  # unplugged: keep the thread alive so the recorder sees the stall
                with self._lock:
                    self._log.append(f"[recorder] serial read failed: {error}")
                time.sleep(0.5)
                continue
            if not raw:
                continue
            t = self.clock()
            line = raw.decode("ascii", errors="replace").strip()
            row = parse_status(line, t)
            with self._lock:
                if row is not None:
                    self._last_status = t
                    self._rows.append(row)
                else:
                    self._log.append(f"{t:9.2f}  {line}")
            if row is None and t - self._last_status > STAND_STATUS_ASK_S and any(m in line for m in STAND_IDLE_MARKS):
                with self._lock:
                    self._log.append(f"{t:9.2f}  [recorder] no status lines while the stand talks: asking again "
                                     f"(r {STAND_STATUS_MS})")
                self._last_status = t
                self._send(f"r {STAND_STATUS_MS}")
            # The board restarted (its status stream is off again), or a command arrived garbled (perhaps the 'r'
            # itself): ask for the stream again. Harmless if it is already on.
            if line.startswith(("=== Linear actuator", "[CMD] Not understood")):
                self._send(f"r {STAND_STATUS_MS}")

    def drain(self) -> pl.DataFrame | None:
        with self._lock:
            rows, self._rows = self._rows, []
        return pl.DataFrame(rows, schema=STAND_SCHEMA, orient="row") if rows else None

    def go_to(self, deg: float) -> None:
        self._send(f"{deg:.2f}")

    def stop(self) -> None:
        self._send("x")

    def home(self) -> None:
        self._send("h")

    def log(self) -> list[str]:
        with self._lock:
            return list(self._log)

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self._serial.close()


class MockStand:
    """Moves at MOCK_STAND_DEG_S to the commanded angle and streams status lines like the firmware."""

    def __init__(self, clock: Clock, start_deg: float = 0.0) -> None:
        self.clock = clock
        self.aoa = start_deg
        self.target = math.nan
        self.state = "IDLE"
        self._last = clock()
        self._log: deque[str] = deque(["mock stand: position known, no homing needed"], maxlen=STAND_LOG_LINES)

    def _advance(self) -> list[tuple[Any, ...]]:
        rows = []
        now = self.clock()
        step = STAND_STATUS_MS / 1000
        while self._last + step <= now:
            self._last += step
            if self.state == "MOVING":
                remaining = self.target - self.aoa
                move = math.copysign(min(abs(remaining), MOCK_STAND_DEG_S * step), remaining)
                self.aoa += move
                if abs(self.target - self.aoa) < 1e-6:
                    self.state = "IDLE"
            rows.append((self._last, int(self._last * 1000) % 2**32, 0, self.aoa, self.target, self.state, True))
        return rows

    def drain(self) -> pl.DataFrame | None:
        rows = self._advance()
        return pl.DataFrame(rows, schema=STAND_SCHEMA, orient="row") if rows else None

    def go_to(self, deg: float) -> None:
        self._advance()
        self.target = deg
        self.state = "MOVING"
        self._log.append(f"{self.clock():9.2f}  [CMD] Target angle: {deg:.2f} deg")

    def stop(self) -> None:
        self._advance()
        self.state = "IDLE"
        self._log.append(f"{self.clock():9.2f}  [MOVE] Aborted by user")

    def home(self) -> None:
        self._log.append(f"{self.clock():9.2f}  [HOME] mock: nothing to do")

    def log(self) -> list[str]:
        return list(self._log)

    def close(self) -> None:
        pass


# ---- PCB -------------------------------------------------------------------------------------------------------------

def parse_pcb_status(line: str, t: float) -> tuple[Any, ...] | None:
    """'PCB,<ms>,<armed>,<trips>,<enabled>,<us0>,...,<us11>' -> a PCB_SCHEMA row, or None if it is not one."""
    parts = line.strip().split(",")
    if len(parts) != 5 + len(SERVO_COLUMNS) or parts[0] != "PCB":
        return None
    try:
        return (t, int(parts[1]), parts[2] == "1", int(parts[3]), parts[4] == "1", *(int(u) for u in parts[5:]))
    except ValueError:
        return None


PCB_HEAL_S: tuple[float, float, float, float] = (1.0, 3.0, 6.0, 15.0)  # quiet this long: ask to stream again,
# reopen the port, reset the board, give up and say so. The S3's native USB serial can go deaf (seen 3 Dec 2026,
# probably Windows suspending the idle device); a reopen or a reset brings it back.
PCB_RESET_USB_ID: tuple[int, int] = (0x1A86, 0x55D3)  # the dev kit's CH343 port (VID, PID): its RTS line resets the ESP32
PCB_BOOT_S: float = 3.0  # after a reset the native USB port disappears and comes back
PCB_TAP_ASK_S: float = 2.0  # no pressure frame this long while the board answers: ask for the stream again
PCB_STATUS_ASK_S: float = 1.0  # no status line this long while other lines come (pressure frames): send the setup again
# Between the setup commands: sent in one burst while the board streams pressures, its USB input overflowed and lost
# some (8 Dec 2026: the watchdog pulses and "r 20" never answered, so no status lines and every run paused)
PCB_COMMAND_GAP_S: float = 0.01


def pcb_reset_port() -> str | None:
    """The dev kit's CH343 serial port (COM9 here), whose RTS resets the ESP32, or None if not plugged in."""
    try:
        from serial.tools import list_ports
    except ImportError:
        return None
    for port in list_ports.comports():
        if (port.vid, port.pid) == PCB_RESET_USB_ID:
            return str(port.device)
    return None


def reset_pcb_board() -> str:
    """Reset the ESP32 through the CH343 port's RTS line, like its RST button. Every servo goes to neutral as it
    boots. Returns what happened, for the log."""
    import serial

    port = pcb_reset_port()
    if port is None:
        return "no CH343 port found to reset the PCB through: press the dev kit's RST button"
    with serial.Serial(port, 115200, timeout=0.2) as line:
        line.dtr = False  # IO0 high: boot the app, not the bootloader
        line.rts = True  # EN low: in reset
        time.sleep(0.15)
        line.rts = False
    return f"PCB reset through {port}"


class SerialPcb:
    """The PCB over USB serial: servo pulse widths out every tick, its status lines and pressure frames in
    (timestamped on arrival; the frames also carry the ESP32's own microsecond clock).

    Reads in chunks, not readline(): pyserial's readline() goes a byte at a time and managed only ~190 of the 500
    pressure frames a second (6 Dec 2026).

    Heals itself: if the status lines stop, it asks for them again, then reopens the port, then resets the board
    (PCB_HEAL_S), logging each step to the PCB log pane. The recorder pauses any run meanwhile (the stream stalls)."""

    def __init__(self, port: str, clock: Clock) -> None:
        import serial  # only needed with the real PCB

        self._serial_module = serial
        self.port = port
        self.clock = clock
        self._lock = threading.Lock()  # rows and log
        self._io = threading.Lock()  # the port: writes from the tick, reopen from the reader
        self._rows: list[tuple[Any, ...]] = []
        self._taps: list[tuple[Any, ...]] = []
        self._log: deque[str] = deque(maxlen=STAND_LOG_LINES)
        self._serial = self._open()
        self._last_line = clock()
        self._last_status = clock()  # the last status line, or when the setup was last sent again for it
        self._last_tap = clock()  # the last pressure frame, or when the stream was last asked for
        self._tap_asks = 0
        self._stage = 0  # how far the healing has gone since the last line
        self._running = True
        self._thread = threading.Thread(target=self._read, name="pcb-serial", daemon=True)
        self._thread.start()
        self._hello()

    def _open(self) -> Any:
        port = self._serial_module.Serial()
        port.port = self.port
        port.baudrate = PCB_BAUD
        port.timeout = 0.1
        port.write_timeout = 0.05  # a stuck port must not stall the 100 Hz tick for long
        port.dtr = False  # the ESP32-S3's USB resets on some DTR/RTS sequences
        port.rts = False
        port.open()
        return port

    def _reopen(self) -> bool:
        with self._io:
            try:
                self._serial.close()
            except Exception:
                pass
            try:
                self._serial = self._open()
            except Exception as error:
                self._note(f"reopening {self.port} failed: {error}")
                return False
        self._hello()
        return True

    def _hello(self) -> None:
        """Each servo's limits, its power-up and watchdog pulses and the status stream: sent on connecting, after a
        reopen and after the board restarts. The limits go first, so the pulses are already inside them. A watchdog
        trip sends the surfaces flush (0 deg); a power-up parks them clear of the stops (CONFIG.rig.power_up_us)."""
        commands = [*(f"L {channel} {lo} {hi}" for channel, (lo, hi) in enumerate(CONFIG.rig.servo_limits_us())),
                    "N " + " ".join(str(u) for u in CONFIG.rig.power_up_pulses()),
                    "W " + " ".join(str(u) for u in CONFIG.rig.servo_us([0.0] * CONFIG.rig.n_surfaces)),
                    f"r {PCB_STATUS_MS}", f"P {TAP_RATE_HZ}"]
        for command in commands:
            self._send(command)
            time.sleep(PCB_COMMAND_GAP_S)

    def _note(self, text: str) -> None:
        with self._lock:
            self._log.append(f"{self.clock():9.2f}  [recorder] {text}")

    def _send(self, text: str) -> None:
        with self._io:
            try:
                self._serial.write((text + "\n").encode("ascii"))
            except Exception as error:  # unplugged or stuck: the missing status lines show it and pause any run
                with self._lock:
                    self._log.append(f"[recorder] PCB write failed: {error}")

    def _read(self) -> None:
        pending = b""
        while self._running:
            try:
                chunk = self._serial.read(max(1, self._serial.in_waiting))
            except Exception as error:  # the port went away (unplugged, board resetting): heal() reopens it
                chunk, pending = b"", b""
                if self._stage == 0:
                    self._note(f"PCB read failed: {error}")
                time.sleep(0.2)
            if chunk:
                t = self.clock()
                *lines, pending = (pending + chunk).split(b"\n")
                if len(pending) > PCB_LINE_MAX:
                    pending = b""
                if lines:
                    self._last_line = t
                    if self._stage:
                        self._note("PCB answering again")
                    self._stage = 0
                for raw in lines:
                    self._take(raw.decode("ascii", errors="replace").strip(), t)
            self._heal()

    def _take(self, line: str, t: float) -> None:
        if line.startswith("P,"):
            frame = parse_frame(line, t)
            if frame is not None:
                self._last_tap = t
                self._tap_asks = 0
                with self._lock:
                    self._taps.append(frame)
                return
        row = parse_pcb_status(line, t)
        with self._lock:
            if row is not None:
                self._last_status = t
                self._rows.append(row)
            elif line:
                self._log.append(f"{t:9.2f}  {line}")
        if line.startswith("=== PCB servo controller"):  # it restarted: neutral and both streams are reset
            self._hello()

    def _heal(self) -> None:
        now = self.clock()
        quiet = now - self._last_line
        ask, reopen, reset, give_up = PCB_HEAL_S
        # The board answers but sends no pressures (seen once straight after a reflash): ask for them again. Only noted
        # once, as a PCB without its sensor boards never will.
        if self._stage == 0 and now - self._last_tap > PCB_TAP_ASK_S:
            if self._tap_asks == 0:
                self._note(f"no pressure frames for {PCB_TAP_ASK_S:g} s: asking for them again (P {TAP_RATE_HZ})")
            self._send(f"P {TAP_RATE_HZ}")
            self._last_tap = now
            self._tap_asks += 1
        # The board answers (pressure frames) but sends no status lines: part of the setup was lost. Send it all again
        if self._stage == 0 and now - self._last_status > PCB_STATUS_ASK_S:
            self._note(f"no PCB status line for {now - self._last_status:.1f} s while it answers: sending the setup "
                       "again (limits, neutral, watchdog, status, pressures)")
            self._last_status = now
            self._hello()
        if self._stage == 0 and quiet > ask:
            self._note(f"PCB quiet {quiet:.1f} s: asking for its status stream again")
            self._send(f"r {PCB_STATUS_MS}")
            self._stage = 1
        elif self._stage == 1 and quiet > reopen:
            self._note(f"PCB still quiet: reopening {self.port}")
            self._reopen()
            self._stage = 2
        elif self._stage == 2 and quiet > reset:
            self._note("PCB still quiet: " + self.reset())
            self._stage = 3
        elif self._stage == 3 and quiet > give_up:
            self._note("PCB not answering after a reset: check its USB cable, press RST, or restart recording")
            self._stage = 4

    def reset(self) -> str:
        """Reset the board (servos to neutral) and reconnect once it is back. Returns what happened."""
        try:
            message = reset_pcb_board()
        except Exception as error:
            return f"reset failed: {error}"
        time.sleep(PCB_BOOT_S)
        return message + ("; reconnected" if self._reopen() else "; not back yet, will keep trying")

    def drain(self) -> pl.DataFrame | None:
        with self._lock:
            rows, self._rows = self._rows, []
        return pl.DataFrame(rows, schema=PCB_SCHEMA, orient="row") if rows else None

    def drain_taps(self) -> pl.DataFrame | None:
        with self._lock:
            rows, self._taps = self._taps, []
        return pl.DataFrame(rows, schema=TAPS_SCHEMA, orient="row") if rows else None

    def command(self, deg: list[float]) -> None:
        self._send("U " + " ".join(str(u) for u in CONFIG.rig.servo_us(deg)))

    def neutral(self) -> None:
        self.command([0.0] * CONFIG.rig.n_surfaces)

    def log(self) -> list[str]:
        with self._lock:
            return list(self._log)

    def home(self) -> None:
        """Every servo to its power-up pulse with the watchdog off (the firmware's H): left parked when the laptop lets
        go, so nothing moves afterwards and the next power-up finds them already there."""
        self._send("H")

    def close(self) -> None:
        self.home()
        self._send("r 0")  # stop both streams: nobody reads them once the port is closed
        self._send("P 0")
        self._running = False
        self._thread.join(timeout=1.0)
        with self._io:
            self._serial.close()


# ---- PCB and DAQ mocks (one simulated rig feeds both) ----------------------------------------------------------------

class MockRig:
    """The mock wind tunnel (src/hw/mock.py), its samples split between the mock PCB (taps, as the raw codes perfect
    zero-offset sensors would give) and mock DAQ (loads). The mock stand's angle is its angle of attack."""

    def __init__(self, clock: Clock, stand: MockStand | None) -> None:
        self.clock = clock
        self.stand = stand
        self.io = MockTunnelIO(CONFIG.rig, MockTunnelParams(q_pa=MOCK_DAQ_Q_PA, alpha_deg=0.0, daq_rate_hz=MOCK_RATE_HZ))
        self.offset = clock()  # the mock's own time starts now
        self._polled = -1.0
        self._frames = 0
        self.taps: list[pl.DataFrame] = []
        self.loads: list[pl.DataFrame] = []

    def poll(self) -> None:
        """Simulate up to now, once per control tick however many mock devices ask (each drain calls it)."""
        if self.clock() - self._polled < MOCK_POLL_GAP_S:
            return
        if self.stand is not None:
            self.io.params.alpha_deg = self.stand.aoa
        block = self.io.read_block()
        m = len(block.t)
        if m == 0:
            return
        t = pl.Series("t", (block.t.to(torch.float64) + self.offset).numpy())
        header = pl.DataFrame({
            "frame": np.arange(self._frames, self._frames + m, dtype=np.uint32),
            "us": (t.to_numpy() * 1e6).astype(np.uint64), "adcs_ok": np.full(m, 255, dtype=np.uint8),
            **{c: np.zeros(m, dtype=np.uint32) for c in ("crc_errors", "missed", "dropped")},
        })
        self._frames += m
        raw = pl.from_numpy(raw_from_pascals(block.taps.numpy().astype(np.float64)), schema=RAW_COLUMNS)
        self.taps.append(pl.concat([header, raw], how="horizontal").insert_column(0, t))
        extra = np.column_stack([np.full(m, block.q), np.full(m, MOCK_TEMP_C)]).astype(np.float32)
        loads = np.hstack([block.loads.numpy(), extra])
        self.loads.append(pl.from_numpy(loads, schema=[*LOAD_COLUMNS, "q", "temp_c"]).insert_column(0, t))
        self._polled = self.clock()  # from the end: the next device's drain in this tick comes straight after


class MockPcb:
    """Status lines every PCB_STATUS_MS (the pulses of the last command, never a watchdog trip) and the mock rig's
    pressure frames."""

    def __init__(self, rig: MockRig) -> None:
        self.rig = rig
        self._us = CONFIG.rig.power_up_pulses()
        self._last_status = rig.clock()

    def drain(self) -> pl.DataFrame | None:
        rows = []
        now = self.rig.clock()
        step = PCB_STATUS_MS / 1000
        while self._last_status + step <= now:
            self._last_status += step
            rows.append((self._last_status, int(self._last_status * 1000) % 2**32, True, 0, True, *self._us))
        return pl.DataFrame(rows, schema=PCB_SCHEMA, orient="row") if rows else None

    def drain_taps(self) -> pl.DataFrame | None:
        self.rig.poll()
        frames, self.rig.taps = self.rig.taps, []
        return pl.concat(frames).cast(TAPS_SCHEMA) if frames else None

    def command(self, deg: list[float]) -> None:
        self._us = CONFIG.rig.servo_us(deg)
        self.rig.io.write_surfaces(torch.tensor(deg, dtype=torch.float32))

    def home(self) -> None:
        self.command(CONFIG.rig.power_up_deg())

    def neutral(self) -> None:
        self.rig.io.safe_state()

    def log(self) -> list[str]:
        return []

    def close(self) -> None:
        self.rig.io.close()


class MockDaq:
    def __init__(self, rig: MockRig) -> None:
        self.rig = rig

    def drain(self) -> pl.DataFrame | None:
        self.rig.poll()
        frames, self.rig.loads = self.rig.loads, []
        return pl.concat(frames) if frames else None

    def close(self) -> None:
        pass


# ---- NI DAQ (load cell) ---------------------------------------------------------------------------------------------

class NiDaq:
    """The NI USB-6212: every input of the day's DaqSetup, hardware-timed and continuous, collected by a thread every
    NI_READ_S. drain() gives t, the bridges' raw volts (lc_0 .. lc_5, the load cell's own order) and q [Pa] and temp_c
    if they are wired in. Each sample is timed back from when its block arrived, at the sample rate."""

    def __init__(self, setup: DaqSetup, clock: Clock) -> None:
        import nidaqmx  # only with the real DAQ: needs NI-DAQmx installed
        from nidaqmx.constants import AcquisitionType, TerminalConfiguration

        self.setup, self.clock = setup, clock
        terminal = {"diff": TerminalConfiguration.DIFF, "rse": TerminalConfiguration.RSE,
                    "nrse": TerminalConfiguration.NRSE}[setup.terminal]
        inputs = [*setup.bridges, *([setup.q_input] if setup.q_input else []),
                  *([setup.temp_input] if setup.temp_input else [])]
        self.task = nidaqmx.Task()
        for name in inputs:
            self.task.ai_channels.add_ai_voltage_chan(f"{setup.device}/{name}", terminal_config=terminal,
                                                      min_val=-setup.range_v, max_val=setup.range_v)
        self.task.timing.cfg_samp_clk_timing(setup.rate_hz, sample_mode=AcquisitionType.CONTINUOUS,
                                             samps_per_chan=int(setup.rate_hz * NI_BUFFER_S))
        self.task.start()
        self._frames: list[pl.DataFrame] = []
        self._log: deque[str] = deque([f"NI DAQ {setup.device}: {', '.join(inputs)} at {setup.rate_hz:g} Hz"],
                                      maxlen=STAND_LOG_LINES)
        self._lock = threading.Lock()
        self._running = threading.Event()
        self._running.set()
        self._thread = threading.Thread(target=self._loop, name="ni-daq", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        from nidaqmx.constants import READ_ALL_AVAILABLE

        setup = self.setup
        while self._running.is_set():
            time.sleep(NI_READ_S)
            try:
                data = np.asarray(self.task.read(number_of_samples_per_channel=READ_ALL_AVAILABLE, timeout=0.0),
                                  dtype=np.float64)
            except Exception as error:  # a lost USB link or buffer overrun: say so, keep trying
                with self._lock:
                    self._log.append(f"[recorder] NI DAQ read failed: {error}")
                continue
            if data.ndim == 1:  # one input reads as a flat list
                data = data[None, :]
            n = data.shape[1] if data.size else 0
            if n == 0:
                continue
            t = self.clock() - np.arange(n - 1, -1, -1) / setup.rate_hz
            columns: dict[str, Any] = {"t": t, **{c: data[k] for k, c in enumerate(BRIDGE_COLUMNS)}}
            k = len(setup.bridges)
            if setup.q_input:
                columns["q"] = (data[k] - setup.q_offset_v) * (setup.q_pa_per_v or math.nan)
                k += 1
            if setup.temp_input:
                columns["temp_c"] = data[k] * (setup.temp_c_per_v or math.nan) + setup.temp_offset_c
            frame = pl.DataFrame(columns).with_columns(pl.exclude("t").cast(pl.Float32))
            with self._lock:
                self._frames.append(frame)

    def drain(self) -> pl.DataFrame | None:
        with self._lock:
            frames, self._frames = self._frames, []
        return pl.concat(frames) if frames else None

    def log(self) -> list[str]:
        with self._lock:
            return list(self._log)

    def close(self) -> None:
        self._running.clear()
        self._thread.join(timeout=1.0)
        try:
            self.task.stop()  # raises if the task already failed (a lost USB link): it must still be closed
        finally:
            self.task.close()  # releases the DAQ; skipped, the next recording finds it reserved (-50103)


# ---- Opening devices from specs -------------------------------------------------------------------------------------

OFF: str = "off"
MOCK: str = "mock"
NI: str = "NI USB-6212"  # the DAQ: the NI board, read with nidaqmx (its setup from the day's daq.json)


class OffDevice:
    """A device that is not in use: sends nothing, ignores every command. The recorder knows it is off (Devices.on),
    so it is never counted as dropped out and nothing is made up in its place."""

    def drain(self) -> pl.DataFrame | None:
        return None

    def drain_taps(self) -> pl.DataFrame | None:
        return None

    def go_to(self, deg: float) -> None:
        pass

    def stop(self) -> None:
        pass

    def home(self) -> None:
        pass

    def command(self, deg: list[float]) -> None:
        pass

    def neutral(self) -> None:
        pass

    def log(self) -> list[str]:
        return ["(off)"]

    def close(self) -> None:
        pass


@dataclass
class Devices:
    stand: Stand
    pcb: Pcb
    daq: Device
    on: dict[str, bool]  # which of stand, pcb, taps (the PCB's pressures), daq are in use (not OFF)

    def close(self) -> None:
        for device in (self.pcb, self.daq, self.stand):
            try:
                device.close()
            except Exception as error:  # closing must not stop the others closing
                print(f"closing {type(device).__name__}: {error}")


def open_devices(stand: str, pcb: str, daq: str, clock: Clock, daq_setup: DaqSetup | None = None) -> Devices:
    """Each spec is "off", "mock" or a serial port (the DAQ: NI, with `daq_setup`); they mix freely (e.g. the real PCB
    with the stand and DAQ off). The PCB and DAQ mocks share one simulated rig."""
    if daq not in (OFF, MOCK, NI):
        raise ValueError(f"the DAQ is {OFF!r}, {MOCK!r} or {NI!r}, not {daq!r}")
    if daq == NI and daq_setup is None:
        raise ValueError("the NI DAQ needs the day's setup (daq.json)")
    opened: list[Device] = []  # closed again if a later one fails, or its port stays taken until the app closes
    try:
        the_stand: Stand = (OffDevice() if stand == OFF else MockStand(clock)  # type: ignore[assignment]
                            if stand == MOCK else SerialStand(stand, clock))
        opened.append(the_stand)
        rig = MockRig(clock, the_stand if isinstance(the_stand, MockStand) else None) if MOCK in (pcb, daq) else None
        the_pcb: Pcb = (OffDevice() if pcb == OFF else MockPcb(rig) if pcb == MOCK  # type: ignore[assignment,arg-type]
                        else SerialPcb(pcb, clock))
        opened.append(the_pcb)
        the_daq: Device = (OffDevice() if daq == OFF else NiDaq(daq_setup, clock) if daq == NI  # type: ignore[arg-type]
                           else MockDaq(rig))  # type: ignore[arg-type]
    except Exception:
        for device in reversed(opened):
            try:
                device.close()
            except Exception as error:  # closing the others must not hide why opening failed
                print(f"closing {type(device).__name__}: {error}")
        raise
    return Devices(stand=the_stand, pcb=the_pcb, daq=the_daq,
                   on={"stand": stand != OFF, "pcb": pcb != OFF, "taps": pcb != OFF, "daq": daq != OFF})
