"""The three devices the recorder talks to, each behind a small interface, with a mock of each.

    stand   the alpha stand: the Arduino linear actuator (src/hw/linactuator), USB serial. Streams status lines
            (ST,...) once the recorder sends 'r <ms>'; takes an angle, 'x' (stop) and 'h' (home)
    pcb     the team's PCB, USB-C: the 48 tap pressures in, the 12 servo commands out
            TODO: its message format; only the mock exists until the board arrives
    daq     the load cell (6 bridges), maybe q and air temperature
            TODO: make, model and driver (photos pending); only the mock exists

Every device timestamps what it receives on the recorder's session clock (seconds since the session started), as it
arrives, so the three streams line up. A device's `drain()` returns everything since the last call as a DataFrame with
`t` first (None if nothing came).

A device spec is "mock" or a serial port name ("COM5").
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

type Clock = Callable[[], float]

STAND_BAUD: int = 115200
STAND_STATUS_MS: int = 50  # the stand's status stream period (firmware 'r <ms>')
STAND_LOG_LINES: int = 200  # the stand's other output (messages, faults) kept for the UI
MOCK_STAND_DEG_S: float = 2.0  # TODO: the real stand's speed, from a timed move. Mock only
MOCK_DAQ_Q_PA: float = 240.0  # mock tunnel q: about 20 m/s. Mock only
MOCK_TEMP_C: float = 20.0
MOCK_RATE_HZ: float = 500.0  # mock PCB and DAQ rate: the mock simulates each sample in Python, 1 kHz costs a third of a tick

LOAD_COLUMNS: list[str] = ["fx", "fy", "fz", "mx", "my", "mz"]
TAP_COLUMNS: list[str] = [f"tap_{i:02d}" for i in range(CONFIG.rig.n_taps)]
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
    def command(self, deg: list[float]) -> None:
        """Every servo [n_surfaces], in degrees. Sent every control tick: the PCB's watchdog needs it."""
        ...
    def neutral(self) -> None: ...


def serial_ports() -> list[str]:
    """Serial ports on this machine (empty if pyserial is not installed)."""
    try:
        from serial.tools import list_ports
    except ImportError:
        return []
    return sorted(p.device for p in list_ports.comports())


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
        self._thread = threading.Thread(target=self._read, name="stand-serial", daemon=True)
        self._thread.start()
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
                    self._rows.append(row)
                else:
                    self._log.append(f"{t:9.2f}  {line}")
            if line.startswith("=== Linear actuator"):  # the board restarted: its status stream is off again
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


# ---- PCB and DAQ mocks (one simulated rig feeds both) ----------------------------------------------------------------

class MockRig:
    """The mock wind tunnel (src/hw/mock.py), its samples split between the mock PCB (taps) and mock DAQ (loads).
    The mock stand's angle is its angle of attack."""

    def __init__(self, clock: Clock, stand: MockStand | None) -> None:
        self.clock = clock
        self.stand = stand
        self.io = MockTunnelIO(CONFIG.rig, MockTunnelParams(q_pa=MOCK_DAQ_Q_PA, alpha_deg=0.0, daq_rate_hz=MOCK_RATE_HZ))
        self.offset = clock()  # the mock's own time starts now
        self.taps: list[pl.DataFrame] = []
        self.loads: list[pl.DataFrame] = []

    def poll(self) -> None:
        """Simulate up to now. The mock PCB calls it (the recorder drains the PCB first); the mock DAQ takes its
        share of the same samples."""
        if self.stand is not None:
            self.io.params.alpha_deg = self.stand.aoa
        block = self.io.read_block()
        m = len(block.t)
        if m == 0:
            return
        t = pl.Series("t", (block.t.to(torch.float64) + self.offset).numpy())
        self.taps.append(pl.from_numpy(block.taps.numpy(), schema=TAP_COLUMNS).insert_column(0, t))
        extra = np.column_stack([np.full(m, block.q), np.full(m, MOCK_TEMP_C)]).astype(np.float32)
        loads = np.hstack([block.loads.numpy(), extra])
        self.loads.append(pl.from_numpy(loads, schema=[*LOAD_COLUMNS, "q", "temp_c"]).insert_column(0, t))


class MockPcb:
    def __init__(self, rig: MockRig) -> None:
        self.rig = rig

    def drain(self) -> pl.DataFrame | None:
        self.rig.poll()
        frames, self.rig.taps = self.rig.taps, []
        return pl.concat(frames) if frames else None

    def command(self, deg: list[float]) -> None:
        self.rig.io.write_surfaces(torch.tensor(deg, dtype=torch.float32))

    def neutral(self) -> None:
        self.rig.io.safe_state()

    def close(self) -> None:
        self.rig.io.close()


class MockDaq:
    def __init__(self, rig: MockRig) -> None:
        self.rig = rig

    def drain(self) -> pl.DataFrame | None:
        frames, self.rig.loads = self.rig.loads, []
        return pl.concat(frames) if frames else None

    def close(self) -> None:
        pass


# ---- Opening devices from specs -------------------------------------------------------------------------------------

@dataclass
class Devices:
    stand: Stand
    pcb: Pcb
    daq: Device

    def close(self) -> None:
        for device in (self.pcb, self.daq, self.stand):
            try:
                device.close()
            except Exception as error:  # closing must not stop the others closing
                print(f"closing {type(device).__name__}: {error}")


def open_devices(stand: str, pcb: str, daq: str, clock: Clock) -> Devices:
    """Each spec is "mock" or a serial port. The PCB and DAQ mocks share one simulated rig."""
    the_stand: Stand = MockStand(clock) if stand == "mock" else SerialStand(stand, clock)
    rig = MockRig(clock, the_stand if isinstance(the_stand, MockStand) else None) if "mock" in (pcb, daq) else None
    if pcb != "mock":
        raise NotImplementedError("the real PCB's protocol is not written yet (TODO once the board arrives): use mock")
    if daq != "mock":
        raise NotImplementedError("the real DAQ driver is not written yet (TODO: make and model): use mock")
    assert rig is not None
    return Devices(stand=the_stand, pcb=MockPcb(rig), daq=MockDaq(rig))
