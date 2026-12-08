/*
 * Closed-loop linear actuator angle controller (serial)
 * Board   : Elegoo Uno R3 (Arduino Uno)
 * Actuator: Firgelli FA-OS-240-12-9 (12V, single-channel optical encoder)
 * Relays  : Yizhet 2-ch, ACTIVE-LOW, wired as an H-bridge
 *
 * Serial Monitor: 115200 baud, any line ending
 *   h        home the actuator. Optional straight after power-up (the
 *            actuator is then assumed to be at the bottom stop, 25 deg).
 *            REQUIRED after any restart (crash, noise, USB, opening the
 *            monitor) or fault: the board refuses to move until it has homed.
 *   <number> go to that angle in degrees, e.g.  12.5   -5   0   -9.68
 *   p        print current position
 *   j <n>    jog n encoder pulses (+ extends, - retracts), for calibration
 *   x        stop (sending anything during a move aborts it, except '?')
 *   ?        print one status line now. Safe during a move or sweep: it is
 *            the only character that does NOT abort.
 *   r <ms>   stream a status line every <ms> (20 or more) in every state:
 *            idle, moving, homing, holding. r 0 stops it. Off at power-up.
 *            The recorder (src/hw/tunnel) turns it on and sends nothing
 *            else while the actuator is moving.
 *            Status line: ST,<ms>,<count>,<aoa_deg>,<target_deg>,<state>,<homed>
 *              ms          Arduino millis()
 *              count       encoder pulses from home
 *              aoa_deg     angle from the count; nan while the position is unknown
 *              target_deg  last commanded angle; nan if none yet
 *              state       IDLE, BUSY, MOVING, HOLD (sweep hold), HOMING
 *              homed       1 or 0
 *   t        hardware test: each relay on for 2 s, reports encoder activity
 *   s <angle>:<hold_s>,<angle>:<hold_s>,...
 *            sweep: go to each angle and hold it, e.g.  s 0:5,2:5,4:10
 *   s <hold_s> <a1>,<a2>,...
 *            sweep with the same hold for every angle, e.g.  s 5 0,2,4,6
 *            (up to 40 steps; send anything to stop)
 *            sweep.ps1 turns a CSV table (angle_deg,hold_s) into the command.
 *
 * Wiring (encoder). Check the colours against the Firgelli diagram:
 *   Blue  -> Arduino 5V      Yellow -> Arduino GND
 *   Green -> Arduino Pin 2   (open collector: INPUT_PULLUP is used, plus an
 *            external 4.7k pull-up to 5V since 4 Dec 2026)
 *   Do NOT put a 0.1uF capacitor on Pin 2 (1-4.7nF max if you need filtering).
 *   The motor puts spikes a few us long on Pin 2. Each change on the pin is
 *   read again PULSE_CONFIRM_US later and only counts if it held, so spikes
 *   are ignored. 't' shows the raw edges next to the pulses actually counted.
 *
 * Relay 1 (pin 7) energised -> EXTEND  (stroke increases)
 * Relay 2 (pin 8) energised -> RETRACT (stroke decreases)
 * If it moves the wrong way, swap RELAY_EXT_PIN / RELAY_RET_PIN.
 *
 * CALIBRATE BEFORE CONNECTING THE WING:
 *   h, measure the length, j 100, measure again.
 *   PULSES_PER_MM = 100 / (change in length in mm). Then j -100 and check it
 *   comes back the same amount.
 */

#include <stdlib.h>
#include <math.h>

void serviceStatus();   // status stream, defined after the kinematics
void printStatus();

// ------------------------------------------------------------------
// Pins
// ------------------------------------------------------------------
const uint8_t ENC_PIN       = 2;   // INT0
const uint8_t RELAY_EXT_PIN = 7;   // IN1, extend
const uint8_t RELAY_RET_PIN = 8;   // IN2, retract

const uint8_t RELAY_ON  = LOW;     // active LOW
const uint8_t RELAY_OFF = HIGH;

// ------------------------------------------------------------------
// Mechanism geometry (mm / degrees)
// ------------------------------------------------------------------
const float L1            = 182.36f;
const float L2            = 200.00f;
const float Y_HOME        = -189.70f;
const float STROKE_MAX_MM = 132.70f;
const float MODEL_MAX_DEG = 25.00f;   // linkage model angle at 0 mm stroke
const float MODEL_MIN_DEG = -9.68f;   // linkage model angle at max stroke

// ZERO CALIBRATION. Real AoA = linkage model angle + AOA_OFFSET_DEG.
// Command 0, read the wing with a protractor, and ADD that reading to this
// value (e.g. it reads +1.5 deg -> make this 1.5; reads -0.8 -> make it -0.8).
// Upload, command 0 again and repeat until it reads 0.
const float AOA_OFFSET_DEG = 0.0f;   // protractor reads 25 deg at home = model 25

// Real-AoA limits, after the offset
const float ANGLE_MAX_DEG = MODEL_MAX_DEG + AOA_OFFSET_DEG;
const float ANGLE_MIN_DEG = MODEL_MIN_DEG + AOA_OFFSET_DEG;

// TODO: recalibrate on the rig (h, j 100, measure). 3.94 is the Firgelli
// datasheet value. The old fit, 12.81 (1 Dec 2026, protractor at 25, 8 and
// 3 deg), counted motor noise spikes as pulses: about 3 per real pulse when
// extending and fewer when retracting, so the zero drifted. With the spike
// filter only real pulses count. Kept at the datasheet value until measured:
// if any noise still gets counted, every move stops short of its target
// (towards home) rather than overshooting.
const float PULSES_PER_MM   = 3.94f;
const int32_t MAX_PULSES    = (int32_t)(STROKE_MAX_MM * PULSES_PER_MM + 0.5f);

// ------------------------------------------------------------------
// Control tuning (1 pulse = about 0.1 mm)
// ------------------------------------------------------------------
// The coarse move cuts the motor this far before the target and lets it coast
// in. Learned from every coarse stop, per direction, starting from this guess.
const int32_t  COAST_START_PULSES = 0;      // measured 8 Dec 2026: it stops dead (coasted 0)
const int32_t  COAST_MAX_PULSES   = 30;
const int32_t  FINE_TOL_PULSES    = 3;      // ~0.8 mm, 0.15-0.4 deg (each nudge is a relay spike)
const uint8_t  FINE_MAX_NUDGES    = 5;      // few: every nudge switches a relay twice
const uint16_t NUDGE_MS_START     = 50;     // first nudge: ~10 ms relay close + ~36 ms per pulse at full speed
const uint16_t NUDGE_MS_STEP      = 25;     // added if a nudge produced no motion
const uint16_t NUDGE_MS_MAX       = 150;
const uint16_t SETTLE_QUIET_MS    = 150;    // no pulses for this long = stopped
const uint16_t SETTLE_TIMEOUT_MS  = 1500;
const uint16_t REVERSE_DEAD_MS    = 50;     // pause between opposite directions
const uint16_t STALL_MOVE_MS      = 500;    // no pulses while moving -> fault
const uint16_t STALL_HOME_MS      = 1200;   // no pulses while homing -> at stop
const uint16_t HOME_CHECK_MS      = 2000;   // extend time to prove the encoder works
const uint32_t HOME_TIMEOUT_MS    = 180000UL;
const uint32_t MOVE_TIMEOUT_MS    = 180000UL;
const uint32_t PULSE_DEBOUNCE_US  = 400;    // ignore edges closer than this
const uint8_t  PULSE_CONFIRM_US   = 20;     // a pin 2 change counts only if it holds this long
const int32_t  OVERTRAVEL_PULSES  = 30;     // software limit margin, ~3 mm
const int32_t  JOG_MAX_PULSES     = 3000;
const uint32_t MIN_REAL_PULSES    = 10;     // fewer while homing = not moving
const uint16_t LINE_IDLE_MS       = 100;    // ends a command sent with no newline
const uint16_t AOA_PRINT_MS       = 250;    // live AoA print interval while moving
const uint16_t LINE_MAX           = 400;    // longest command line, incl. sweeps
const uint8_t  SWEEP_MAX_STEPS    = 40;
const uint16_t STATUS_MIN_MS      = 20;     // fastest status stream (a line is ~45 chars at 115200 baud)

// ------------------------------------------------------------------
// Encoder state (shared with ISR)
// ------------------------------------------------------------------
volatile int32_t  pulseCount  = 0;   // position in pulses (0 = home)
volatile uint32_t pulseTotal  = 0;   // all accepted pulses
volatile uint32_t lastPulseUs = 0;   // time of last accepted pulse
volatile int8_t   countDir    = 0;   // +1 extend, -1 retract, 0 = ignore
volatile uint32_t rawEdges    = 0;   // every change on pin 2, spikes included (for 't')
volatile uint32_t goodPulses  = 0;   // pulses that passed the filters, any direction (for 't')
volatile bool     encHigh     = true;  // pin 2 level, as last confirmed

uint32_t stallRefUs = 0;             // stall timer start, separate from debounce
bool     homed      = false;
// True only after a cold power-up, when the actuator is assumed to be at the
// bottom stop. A restart (crash, noise, USB, opening the monitor) or a fault
// leaves it false, and then moves need 'h' first.
bool     positionAssumed = false;
int8_t   motorDir   = 0;

// Survive a reset (not a power-up): RAM keeps its contents through a reset but
// is random after power-up, so a magic value here means "this is a restart".
const uint32_t BOOT_MAGIC = 0xA0A5C0DEUL;
uint32_t bootMagic   __attribute__((section(".noinit")));
// Newer Optiboot bootloaders pass the reset cause (MCUSR) in r2. Grab it
// before the C runtime runs. Older bootloaders leave junk here; checked below.
uint8_t  bootR2      __attribute__((section(".noinit")));
void grabResetFlags() __attribute__((naked, used, section(".init0")));
// Also grab DDRD: a real reset clears it, but a software crash that jumps back
// to address 0 leaves pin 7 still set as an output by the previous run.
uint8_t  bootDDRD    __attribute__((section(".noinit")));
// And the stack pointer and the bytes above it, before the C runtime resets SP
// and setup() reuses that memory. After a crash through a bad call or an
// unhandled interrupt, the top two bytes are the code address it came from.
const uint8_t BOOT_STACK_BYTES = 8;
uint8_t  bootSPL     __attribute__((section(".noinit")));
uint8_t  bootSPH     __attribute__((section(".noinit")));
uint8_t  bootStack[BOOT_STACK_BYTES] __attribute__((section(".noinit")));
void grabResetFlags() {
  __asm__ __volatile__(
    "sts %[r2], r2\n\t"
    "in r0, %[ddrd]\n\t"
    "sts %[dd], r0\n\t"
    "in r26, %[spl]\n\t"
    "in r27, %[sph]\n\t"
    "sts %[sl], r26\n\t"
    "sts %[sh], r27\n\t"
    "cpi r27, 1\n\t"              // SP below 0x100 is not RAM: copy nothing
    "brlo 2f\n\t"
    "adiw r26, 1\n\t"             // SP points at the next free byte
    "ldi r30, lo8(%[stk])\n\t"
    "ldi r31, hi8(%[stk])\n\t"
    "ldi r24, %[n]\n\t"
    "1: ld r0, X+\n\t"
    "st Z+, r0\n\t"
    "dec r24\n\t"
    "brne 1b\n\t"
    "2:\n\t"
    : [r2] "=m"(bootR2), [dd] "=m"(bootDDRD), [sl] "=m"(bootSPL), [sh] "=m"(bootSPH)
    : [ddrd] "I"(_SFR_IO_ADDR(DDRD)), [spl] "I"(_SFR_IO_ADDR(SPL)), [sph] "I"(_SFR_IO_ADDR(SPH)),
      [stk] "i"(bootStack), [n] "M"(BOOT_STACK_BYTES));
}

// An interrupt with no handler: avr-libc would jump to 0 silently. Mark it
// first, so the restart report can say so. The interrupted code's address is
// left on the stack for grabResetFlags.
#define BAD_ISR_MARK 0xB1   // a literal: the naked ISR's asm needs a constant
volatile uint8_t badIsr __attribute__((section(".noinit")));
ISR(BADISR_vect, ISR_NAKED) {
  __asm__ __volatile__(
    "ldi r24, %[mark]\n\t"
    "sts %[flag], r24\n\t"
    "jmp 0\n\t"
    : [flag] "=m"(badIsr)
    : [mark] "M"(BAD_ISR_MARK));
}

// ------------------------------------------------------------------
// Crash log: the last relay switches and commands with their times, the last
// moment the code was seen running, the Uno's 5V during the last move and the
// encoder noise. Survives a restart and is printed after one, to tell a noise
// spike from the motor (an event a few ms before the last sign of life) from
// a code bug.
// ------------------------------------------------------------------
enum Event : uint8_t {
  EV_NONE = 0, EV_CMD, EV_EXT_ON, EV_RET_ON, EV_EXT_OFF, EV_RET_OFF, EV_SETTLED, EV_FAULT
};
const uint8_t CRASH_EVENTS = 16;     // a power of two: the index wraps with the byte
struct CrashLog {
  uint32_t aliveUs;                  // micros() the last time the code was seen running
  uint16_t vccMinMv, vccMaxMv;       // Uno 5V since the motor last started
  uint32_t rawEdges, goodPulses;     // pin 2 edges and real pulses since boot, at aliveUs
  uint8_t  head;
  uint8_t  ev[CRASH_EVENTS];
  uint32_t evUs[CRASH_EVENTS];
};
CrashLog crashLog __attribute__((section(".noinit")));

// ------------------------------------------------------------------
// Restart diagnostics: what the code was doing, and how close the stack came
// to running out. Both survive a restart and are printed after one.
// ------------------------------------------------------------------
enum Where : uint8_t {
  W_IDLE = 1, W_COMMAND, W_SWEEP_PARSE, W_SWEEP_MOVE, W_SWEEP_HOLD,
  W_DRIVE, W_FINE, W_SETTLE, W_HOME, W_PRINT_AOA
};
volatile uint8_t where __attribute__((section(".noinit")));

const __FlashStringHelper *whereName(uint8_t w) {
  switch (w) {
    case W_IDLE:        return F("idle, waiting for a command");
    case W_COMMAND:     return F("handling a command");
    case W_SWEEP_PARSE: return F("sweep: reading the step list");
    case W_SWEEP_MOVE:  return F("sweep: starting a move");
    case W_SWEEP_HOLD:  return F("sweep: holding an angle");
    case W_DRIVE:       return F("motor running (main move)");
    case W_FINE:        return F("fine adjust nudges");
    case W_SETTLE:      return F("waiting for the motor to stop");
    case W_HOME:        return F("homing");
    case W_PRINT_AOA:   return F("printing an AOA line");
    default:            return F("unknown");
  }
}

// Free RAM between the end of the variables and the stack is filled with this
// at start-up. Bytes the stack never reached keep it, so counting them gives
// the least free memory there has been.
const uint8_t STACK_PAINT = 0xAA;
extern uint8_t __heap_start;

uint16_t stackNeverUsed() {
  uint8_t *p = &__heap_start;
  uint16_t n = 0;
  while (p < (uint8_t *)SP && *p == STACK_PAINT) { p++; n++; }
  return n;
}

void paintStack() {
  uint8_t *p = &__heap_start;
  uint8_t *top = (uint8_t *)SP - 32;   // keep clear of the current frame
  while (p < top) *p++ = STACK_PAINT;
}

void setHomed() {
  homed = true;
}

// Position no longer trustworthy until the next successful home.
void positionLost() {
  homed = false;
  positionAssumed = false;
}

bool positionKnown() {
  return homed || positionAssumed;
}

bool     stopRequested = false;     // set by an abort or a fault; ends a sweep

// Status stream for the recorder ('r <ms>'). 0 = off.
uint16_t statusMs     = 0;
uint32_t lastStatusMs = 0;
float    targetDeg    = NAN;        // last commanded angle, for the status line

char     lineBuf[LINE_MAX];
uint16_t lineLen    = 0;
uint32_t lastCharMs = 0;

// ==================================================================
// ISR
// ==================================================================
// Runs on every change of pin 2. The pin is read again PULSE_CONFIRM_US later:
// a motor noise spike has gone by then and leaves the pin at its confirmed
// level, so it is ignored. A real pulse lasts milliseconds. One pulse is
// counted per confirmed low-to-high change.
void onPulse() {
  rawEdges++;
  delayMicroseconds(PULSE_CONFIRM_US);
  bool high = PIND & _BV(PD2);   // pin 2 (ENC_PIN) on the Uno, read straight from the port
  if (high == encHigh) return;
  encHigh = high;
  if (!high) return;
  uint32_t now = micros();
  if ((uint32_t)(now - lastPulseUs) < PULSE_DEBOUNCE_US) return;
  lastPulseUs = now;
  goodPulses++;
  if (countDir > 0)      { pulseCount++; pulseTotal++; }
  else if (countDir < 0) { pulseCount--; pulseTotal++; }
}

int32_t getCount() {
  noInterrupts(); int32_t c = pulseCount; interrupts(); return c;
}
uint32_t getTotal() {
  noInterrupts(); uint32_t t = pulseTotal; interrupts(); return t;
}
void setCount(int32_t v) {
  noInterrupts(); pulseCount = v; interrupts();
}
void resetStallTimer() {
  stallRefUs = micros();
}
// Time since the last pulse or the last timer reset, whichever is more recent.
uint32_t msSinceActivity() {
  noInterrupts(); uint32_t last = lastPulseUs; interrupts();
  uint32_t now = micros();
  uint32_t sincePulse = now - last;
  uint32_t sinceReset = now - stallRefUs;
  return (sincePulse < sinceReset ? sincePulse : sinceReset) / 1000UL;
}

// ==================================================================
// Crash log
// ==================================================================
void logEvent(uint8_t code) {
  uint8_t i = crashLog.head % CRASH_EVENTS;
  crashLog.ev[i] = code;
  crashLog.evUs[i] = micros();
  crashLog.head++;
}

// Uno 5V from the internal 1.1V bandgap against AVcc (the bandgap is only good
// to about 10%, so trust the dips, not the absolute value). One conversion
// takes ~110 us; each call reads the finished one and starts the next.
const uint32_t BANDGAP_MV_X1024 = 1100UL * 1024UL;
void startVcc() {
  ADMUX = _BV(REFS0) | _BV(MUX3) | _BV(MUX2) | _BV(MUX1);
  ADCSRA |= _BV(ADSC);
}
void resetVccRange() {
  crashLog.vccMinMv = 0xFFFF;
  crashLog.vccMaxMv = 0;
}
void sampleVcc() {
  if (ADCSRA & _BV(ADSC)) return;    // still converting
  uint16_t a = ADC;
  if (a > 0) {
    uint16_t mv = (uint16_t)(BANDGAP_MV_X1024 / a);
    if (mv < crashLog.vccMinMv) crashLog.vccMinMv = mv;
    if (mv > crashLog.vccMaxMv) crashLog.vccMaxMv = mv;
  }
  ADCSRA |= _BV(ADSC);
}

// Called from every busy loop (through serviceStatus) and from loop().
void heartbeat() {
  crashLog.aliveUs = micros();
  noInterrupts();
  crashLog.rawEdges = rawEdges;
  crashLog.goodPulses = goodPulses;
  interrupts();
  sampleVcc();
}

void printVccRange() {
  if (crashLog.vccMaxMv == 0) { Serial.println(F("no reading")); return; }
  Serial.print(F("min "));
  Serial.print(crashLog.vccMinMv / 1000.0f, 2);
  Serial.print(F(" V, max "));
  Serial.print(crashLog.vccMaxMv / 1000.0f, 2);
  Serial.println(F(" V"));
}

// ==================================================================
// Motor control (only one relay is ever energised)
// ==================================================================
void motorStop() {
  digitalWrite(RELAY_EXT_PIN, RELAY_OFF);
  digitalWrite(RELAY_RET_PIN, RELAY_OFF);
  if (motorDir > 0) logEvent(EV_EXT_OFF);
  if (motorDir < 0) logEvent(EV_RET_OFF);
  motorDir = 0;
}

// dir: +1 extend, -1 retract
void motorRun(int8_t dir) {
  if (dir == 0) { motorStop(); return; }
  if (dir == motorDir) return;

  bool reversing = (motorDir != 0);
  motorStop();
  if (reversing) delay(REVERSE_DEAD_MS);

  noInterrupts(); countDir = dir; interrupts();

  resetVccRange();
  logEvent(dir > 0 ? EV_EXT_ON : EV_RET_ON);
  if (dir > 0) digitalWrite(RELAY_EXT_PIN, RELAY_ON);
  else         digitalWrite(RELAY_RET_PIN, RELAY_ON);
  motorDir = dir;
}

// Wait until the encoder has been quiet, then stop counting.
// countDir stays valid during coast-down so the last pulses are counted.
void settle() {
  uint32_t t0 = millis();
  resetStallTimer();
  uint8_t was = where;
  where = W_SETTLE;
  while (msSinceActivity() < SETTLE_QUIET_MS) {
    if (millis() - t0 > SETTLE_TIMEOUT_MS) break;
    serviceStatus();
  }
  noInterrupts(); countDir = 0; interrupts();
  logEvent(EV_SETTLED);
  where = was;
}

void stopAndSettle() {
  motorStop();
  settle();
}

// Any character except a line ending or '?' aborts the current move. The line
// ending of the command that started the move may still be arriving, so skip
// those. '?' asks for a status line and lets the move carry on. Every busy loop
// calls this, so it also keeps the status stream going.
bool abortRequested() {
  serviceStatus();
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch == '\r' || ch == '\n') continue;
    if (ch == '?') { printStatus(); continue; }
    delay(20);                                   // let the rest of the line arrive
    while (Serial.available()) Serial.read();    // flush it
    stopRequested = true;
    return true;
  }
  return false;
}

// ==================================================================
// Kinematics
// ==================================================================
bool angleToPulses(float theta, int32_t &pulses, float &strokeMM) {
  if (theta > ANGLE_MAX_DEG + 0.001f || theta < ANGLE_MIN_DEG - 0.001f) return false;

  float alpha = (90.0f - (theta - AOA_OFFSET_DEG)) * DEG_TO_RAD;   // model angle
  float xp = L1 * sin(alpha);
  float yp = -L1 * cos(alpha);
  float rad = L2 * L2 - xp * xp;
  if (rad < 0.0f) return false;

  float ya = yp - sqrt(rad);
  strokeMM = ya - Y_HOME;

  if (strokeMM < -0.5f || strokeMM > STROKE_MAX_MM + 0.5f) return false;
  if (strokeMM < 0.0f) strokeMM = 0.0f;
  if (strokeMM > STROKE_MAX_MM) strokeMM = STROKE_MAX_MM;

  pulses = (int32_t)lround(strokeMM * PULSES_PER_MM);
  return true;
}

// Inverse of angleToPulses. From L2^2 = L1^2 + 2*L1*ya*sin(theta) + ya^2
float pulsesToAngle(int32_t pulses) {
  float ya = Y_HOME + pulses / PULSES_PER_MM;
  float s = (L2 * L2 - L1 * L1 - ya * ya) / (2.0f * L1 * ya);
  return asin(constrain(s, -1.0f, 1.0f)) * RAD_TO_DEG + AOA_OFFSET_DEG;
}

// CSV line for the datasheet: AOA,time_s,aoa_deg,state
// The angle is worked out from the encoder count, so without homing it is only
// right if the actuator was at the bottom stop at power-up/reset.
void printAoA(const __FlashStringHelper *state) {
  if (!positionKnown()) return;   // never log an angle we cannot know
  uint8_t was = where;
  where = W_PRINT_AOA;
  Serial.print(F("AOA,"));
  Serial.print(millis() / 1000.0f, 2);
  Serial.print(',');
  Serial.print(pulsesToAngle(getCount()), 2);
  Serial.print(',');
  Serial.println(state);
  where = was;
}

// ==================================================================
// Status stream (for the recorder): see 'r' and '?' in the header.
// ==================================================================
const __FlashStringHelper *stateName(uint8_t w) {
  switch (w) {
    case W_IDLE:       return F("IDLE");
    case W_SWEEP_HOLD: return F("HOLD");
    case W_HOME:       return F("HOMING");
    case W_SWEEP_MOVE:
    case W_DRIVE:
    case W_FINE:
    case W_SETTLE:     return F("MOVING");
    default:           return F("BUSY");
  }
}

void printStatus() {
  uint8_t was = where;
  Serial.print(F("ST,"));
  Serial.print(millis());
  Serial.print(',');
  Serial.print(getCount());
  Serial.print(',');
  if (positionKnown()) Serial.print(pulsesToAngle(getCount()), 2);
  else                 Serial.print(F("nan"));
  Serial.print(',');
  if (isnan(targetDeg)) Serial.print(F("nan"));
  else                  Serial.print(targetDeg, 2);
  Serial.print(',');
  Serial.print(stateName(was));
  Serial.print(',');
  Serial.println(homed ? 1 : 0);
}

// Print a status line if the stream is on and one is due.
void serviceStatus() {
  heartbeat();
  if (statusMs == 0) return;
  uint32_t now = millis();
  if (now - lastStatusMs < statusMs) return;
  lastStatusMs = now;
  printStatus();
}

// ==================================================================
// Homing
// ==================================================================
// Retract until the pulses stop (the internal limit switch has cut the motor).
bool retractToStall(uint32_t &seen) {
  where = W_HOME;
  uint32_t t0 = millis();
  uint32_t startTotal = getTotal();

  motorRun(-1);
  resetStallTimer();

  while (msSinceActivity() < STALL_HOME_MS) {
    if (millis() - t0 > HOME_TIMEOUT_MS) {
      stopAndSettle();
      Serial.println(F("[HOME] FAULT: timeout"));
      return false;
    }
    if (abortRequested()) {
      stopAndSettle();
      Serial.println(F("[HOME] Aborted"));
      return false;
    }
  }

  stopAndSettle();
  seen = getTotal() - startTotal;
  return true;
}

// Extend briefly. Returns the pulses seen, or -1 if aborted.
int32_t extendForCheck() {
  uint32_t t0 = millis();
  uint32_t startTotal = getTotal();

  motorRun(1);
  while (millis() - t0 < HOME_CHECK_MS) {
    if (abortRequested()) {
      stopAndSettle();
      Serial.println(F("[HOME] Aborted"));
      return -1;
    }
  }
  stopAndSettle();
  return (int32_t)(getTotal() - startTotal);
}

bool homeActuator() {
  Serial.println(F("[HOME] Retracting until stall... (send any character to abort)"));
  positionLost();
  uint32_t seen = 0;
  if (!retractToStall(seen)) return false;

  // No pulses means either we started on the bottom stop or the encoder is dead.
  // Never accept that as home: move out and prove the encoder counts.
  // A stray edge or two (relay noise) does not count as movement.
  if (seen < MIN_REAL_PULSES) {
    Serial.println(F("[HOME] No pulses. Extending briefly to test the encoder..."));
    int32_t out = extendForCheck();
    if (out < 0) return false;
    if (out < (int32_t)MIN_REAL_PULSES) {
      Serial.println(F("[HOME] FAULT: no encoder pulses in either direction."));
      Serial.println(F("       Check encoder wiring, 12V supply and relay wiring."));
      return false;
    }
    if (!retractToStall(seen)) return false;
    if (seen < MIN_REAL_PULSES) {
      Serial.println(F("[HOME] FAULT: extends but does not retract. Check relay 2."));
      return false;
    }
  }

  setCount(0);
  setHomed();
  Serial.print(F("[HOME] Done. Pulses seen while retracting: "));
  Serial.println(seen);
  printAoA(F("SETTLED"));
  return true;
}

// ==================================================================
// Positioning
// ==================================================================
int32_t coastPulses[2] = {COAST_START_PULSES, COAST_START_PULSES};   // [retract, extend]
int32_t cutCount = 0;   // the count when driveTo last cut the motor

// Run until the count is within `margin` of `target`. Used by moves and jogs.
// `travelLimit` faults past the software limits; an unhomed jog turns it off,
// since its count means nothing (the stall check still stops it at a stop).
bool driveTo(int32_t target, int32_t margin, bool travelLimit) {
  int32_t err = target - getCount();
  if (abs(err) <= margin) return true;

  int8_t dir = (err > 0) ? 1 : -1;
  uint32_t t0 = millis();
  uint32_t startTotal = getTotal();
  uint32_t lastPrintMs = t0;

  motorRun(dir);
  resetStallTimer();

  while (true) {
    where = W_DRIVE;
    if (millis() - lastPrintMs >= AOA_PRINT_MS) {
      lastPrintMs = millis();
      printAoA(F("MOVING"));
    }
    int32_t c = getCount();
    err = target - c;

    if (dir > 0 && err <= margin) break;
    if (dir < 0 && err >= -margin) break;

    const __FlashStringHelper *fault = nullptr;
    if (travelLimit && (c > MAX_PULSES + OVERTRAVEL_PULSES || c < -OVERTRAVEL_PULSES)) {
      fault = F("[MOVE] FAULT: software travel limit. Re-home needed.");
    } else if (msSinceActivity() > STALL_MOVE_MS) {
      fault = F("[MOVE] FAULT: no encoder pulses. Re-home needed.");
    }
    if (fault != nullptr) {
      logEvent(EV_FAULT);
      stopAndSettle();
      stopRequested = true;
      Serial.println(fault);
      Serial.print(F("       pulses since start="));
      Serial.print(getTotal() - startTotal);
      Serial.print(F("  count="));
      Serial.print(getCount());
      Serial.print(F("  elapsed_ms="));
      Serial.println(millis() - t0);
      positionLost();
      return false;
    }
    if (millis() - t0 > MOVE_TIMEOUT_MS) {
      stopAndSettle();
      stopRequested = true;
      Serial.println(F("[MOVE] FAULT: timeout"));
      return false;
    }
    if (abortRequested()) {
      stopAndSettle();
      Serial.println(F("[MOVE] Aborted by user"));
      return false;
    }
  }
  cutCount = getCount();
  stopAndSettle();
  return true;
}

// Moves are allowed without homing. The count then starts from wherever the
// actuator was at power-up/reset, which is assumed to be the bottom stop (25 deg).
bool moveToPulses(int32_t target) {
  if (!positionKnown()) {
    Serial.println(F("[MOVE] Position unknown (restart or fault). Send 'h' first."));
    stopRequested = true;   // also ends a sweep
    return false;
  }
  if (!homed) {
    Serial.println(F("[MOVE] Warning: not homed, assuming it started at the bottom stop."));
  }

  // ---------- Coarse ----------
  // Cut the motor the learned coast short of the target, then learn the coast
  // again from what actually happened.
  int8_t dir = (target > getCount()) ? 1 : -1;
  int32_t &coast = coastPulses[dir > 0 ? 1 : 0];
  int32_t before = getCount();
  if (!driveTo(target, coast, true)) return false;
  if (getCount() != before) {
    int32_t seen = (getCount() - cutCount) * dir;   // pulses after the cut, + = same way
    coast = constrain((coast + seen + 1) / 2, 0, COAST_MAX_PULSES);
    Serial.print(F("[MOVE] Coarse done. err="));
    Serial.print(target - getCount());
    Serial.print(F(" pulses, coasted "));
    Serial.print(seen);
    Serial.print(F(", next cut "));
    Serial.print(coast);
    Serial.println(F(" early"));
  }

  // ---------- Fine ----------
  uint16_t nudgeMs = NUDGE_MS_START;
  int32_t prevErr = target - getCount();

  for (uint8_t i = 0; i <= FINE_MAX_NUDGES; i++) {
    where = W_FINE;
    int32_t c = getCount();
    int32_t err = target - c;

    if (abs(err) <= FINE_TOL_PULSES) {
      Serial.print(F("[MOVE] Locked. count="));
      Serial.print(c);
      Serial.print(F("  err="));
      Serial.print(err);
      Serial.println(F(" pulses"));
      return true;
    }
    if (i == FINE_MAX_NUDGES) break;

    if (i > 0 && err == prevErr && nudgeMs < NUDGE_MS_MAX) nudgeMs += NUDGE_MS_STEP;
    prevErr = err;

    motorRun(err > 0 ? 1 : -1);
    delay(nudgeMs);
    stopAndSettle();

    if (abortRequested()) {
      Serial.println(F("[MOVE] Aborted by user"));
      return false;
    }
  }

  int32_t c = getCount();
  Serial.print(F("[MOVE] Fine adjust ended. count="));
  Serial.print(c);
  Serial.print(F("  err="));
  Serial.print(target - c);
  Serial.println(F(" pulses (outside tolerance)"));
  return false;
}

// Move a number of pulses from wherever we are. Works without homing.
void jog(int32_t n) {
  if (n == 0 || n > JOG_MAX_PULSES || n < -JOG_MAX_PULSES) {
    Serial.println(F("[JOG] Use j <pulses>, -3000 to 3000, not 0"));
    return;
  }
  int32_t start = getCount();
  int32_t target = start + n;
  if (homed) target = constrain(target, 0, MAX_PULSES);

  driveTo(target, 0, homed);
  Serial.print(F("[JOG] Pulses moved: "));
  Serial.println(getCount() - start);
  Serial.print(F("[JOG] Uno 5V during the jog: "));
  printVccRange();
  printAoA(F("SETTLED"));
}

// Hardware test: run each relay for 2 s and report what pin 2 saw.
// Polls the pin as well as counting interrupts, so it shows whether the
// encoder signal changes at all, independent of debounce and direction.
void testRun(int8_t dir) {
  Serial.println(dir > 0 ? F("[TEST] Relay pin 7 ON for 2 s. Watch the rod.")
                         : F("[TEST] Relay pin 8 ON for 2 s. Watch the rod."));
  noInterrupts(); uint32_t e0 = rawEdges; uint32_t g0 = goodPulses; interrupts();
  uint32_t t0 = millis();
  uint32_t changes = 0, highs = 0, samples = 0;
  int last = digitalRead(ENC_PIN);

  digitalWrite(dir > 0 ? RELAY_EXT_PIN : RELAY_RET_PIN, RELAY_ON);
  while (millis() - t0 < 2000) {
    int v = digitalRead(ENC_PIN);
    if (v != last) { changes++; last = v; }
    if (v) highs++;
    samples++;
  }
  motorStop();
  delay(300);

  noInterrupts(); uint32_t e1 = rawEdges; uint32_t g1 = goodPulses; interrupts();
  Serial.print(F("       counted pulses="));
  Serial.print(g1 - g0);
  Serial.print(F("  (polled changes/2="));
  Serial.print(changes / 2);
  Serial.print(F(", should match)  raw edges="));
  Serial.print(e1 - e0);
  Serial.print(F("  pin2 HIGH "));
  Serial.print(samples ? (100UL * highs / samples) : 0);
  Serial.println(F("% of the time"));
}

void hardwareTest() {
  positionLost();
  Serial.print(F("[TEST] Pin 2 at rest: "));
  Serial.println(digitalRead(ENC_PIN) ? F("HIGH") : F("LOW"));
  testRun(1);
  delay(REVERSE_DEAD_MS);
  testRun(-1);
  Serial.println(F("[TEST] Done. Re-home with 'h'."));
}

void goToAngle(float theta) {
  int32_t pulses;
  float strokeMM;
  Serial.print(F("[CMD] Target angle: "));
  Serial.print(theta, 2);
  Serial.println(F(" deg"));

  if (!angleToPulses(theta, pulses, strokeMM)) {
    // targetDeg keeps the last valid target: nothing moves
    Serial.print(F("[CMD] Out of range. Allowed "));
    Serial.print(ANGLE_MIN_DEG, 2);
    Serial.print(F(" to "));
    Serial.print(ANGLE_MAX_DEG, 2);
    Serial.println(F(" deg"));
    return;
  }
  targetDeg = theta;
  Serial.print(F("[CMD] Stroke "));
  Serial.print(strokeMM, 2);
  Serial.print(F(" mm -> "));
  Serial.print(pulses);
  Serial.println(F(" pulses"));

  moveToPulses(pulses);
  printAoA(F("SETTLED"));   // at rest, whether or not it reached the target
}

// ==================================================================
// Sweep, two forms:
//   s <angle>:<hold_s>,<angle>:<hold_s>,...   e.g.  s 0:5,2:5,4:10
//   s <hold_s> <a1>,<a2>,...                  e.g.  s 5 0,2,4,6   (same hold)
// Goes to each angle in turn and holds it, timed from when it settles. Every
// step is checked before anything moves. Sending anything stops the sweep;
// so does a fault. A restart (crash) ends the sweep.
// ==================================================================
struct SweepState {
  uint8_t  n;          // number of steps
  float    angles[SWEEP_MAX_STEPS];
  float    holds[SWEEP_MAX_STEPS];
};
SweepState sweep;      // global rather than on the stack

bool validHold(float h) { return h >= 0.0f && h <= 3600.0f; }

void sweepUsage() {
  Serial.println(F("[SWEEP] Use: s <angle>:<hold_s>,...  e.g.  s 0:5,2:5,4:10"));
  Serial.println(F("        or:  s <hold_s> <a1>,<a2>,...  e.g.  s 5 0,2,4"));
}

// Run the parsed sweep.
void executeSweep() {
  stopRequested = false;
  uint8_t n = sweep.n;
  for (uint8_t i = 0; i < n; i++) {
    Serial.print(F("[SWEEP] Step "));
    Serial.print(i + 1);
    Serial.print('/');
    Serial.print(n);
    Serial.print(F(": "));
    Serial.print(sweep.angles[i], 2);
    Serial.print(F(" deg, hold "));
    Serial.print(sweep.holds[i], 1);
    Serial.println(F(" s"));
    where = W_SWEEP_MOVE;
    goToAngle(sweep.angles[i]);
    if (stopRequested) break;

    printAoA(F("HOLD_START"));
    uint32_t holdMs = (uint32_t)(sweep.holds[i] * 1000.0f);
    uint32_t t0 = millis();
    where = W_SWEEP_HOLD;
    while (millis() - t0 < holdMs) {
      if (abortRequested()) break;
    }
    if (stopRequested) break;
    printAoA(F("HOLD_END"));
  }

  Serial.println(stopRequested ? F("[SWEEP] Stopped early.") : F("[SWEEP] Done."));
  stopRequested = false;
}

void runSweep(char *args) {
  where = W_SWEEP_PARSE;
  char *p = args;
  bool pairs = strchr(args, ':') != nullptr;
  float sameHold = 0.0f;
  if (!pairs) {
    sameHold = strtod(p, &p);
    if (p == args || !validHold(sameHold)) { sweepUsage(); return; }
  }

  float *angles = sweep.angles;
  float *holds = sweep.holds;
  uint8_t n = 0;
  while (true) {
    while (*p == ' ' || *p == ',' || *p == ';' || *p == '\t') p++;
    if (*p == '\0') break;
    char *end;
    float a = strtod(p, &end);
    if (end == p) {
      Serial.print(F("[SWEEP] Not a number at: "));
      Serial.println(p);
      return;
    }
    float hold = sameHold;
    if (pairs) {
      while (*end == ' ') end++;
      if (*end != ':') {
        Serial.print(F("[SWEEP] Missing ':<hold_s>' after angle "));
        Serial.println(a, 2);
        sweepUsage();
        return;
      }
      char *hs = end + 1;
      hold = strtod(hs, &end);
      if (end == hs || !validHold(hold)) {
        Serial.print(F("[SWEEP] Bad hold time for angle "));
        Serial.print(a, 2);
        Serial.println(F(" (0 to 3600 s)"));
        return;
      }
    }
    int32_t pulses;
    float strokeMM;
    if (!angleToPulses(a, pulses, strokeMM)) {
      Serial.print(F("[SWEEP] Out of range: "));
      Serial.print(a, 2);
      Serial.print(F(" deg. Allowed "));
      Serial.print(ANGLE_MIN_DEG, 2);
      Serial.print(F(" to "));
      Serial.println(ANGLE_MAX_DEG, 2);
      return;
    }
    if (n == SWEEP_MAX_STEPS) {
      Serial.print(F("[SWEEP] Too many angles, max "));
      Serial.println(SWEEP_MAX_STEPS);
      return;
    }
    angles[n] = a;
    holds[n] = hold;
    n++;
    p = end;
  }
  if (n == 0) {
    Serial.println(F("[SWEEP] No angles given."));
    return;
  }

  Serial.print(F("[SWEEP] "));
  Serial.print(n);
  Serial.println(F(" steps. Send anything to stop."));

  sweep.n = n;
  executeSweep();
}

// ==================================================================
// Serial command handling (non-blocking line assembly)
// ==================================================================
void handleLine(char *s) {
  where = W_COMMAND;
  logEvent(EV_CMD);
  // trim leading spaces
  while (*s == ' ') s++;
  if (*s == '\0') return;

  if (*s == 'h' || *s == 'H') { homeActuator(); return; }
  if (*s == 'x' || *s == 'X') { motorStop(); Serial.println(F("[STOP]")); return; }
  if (*s == 'j' || *s == 'J') { jog(atol(s + 1)); return; }
  if (*s == 't' || *s == 'T') { hardwareTest(); return; }
  if (*s == 's' || *s == 'S') { runSweep(s + 1); return; }
  if (*s == '?') { printStatus(); return; }
  if (*s == 'r' || *s == 'R') {
    long ms = atol(s + 1);
    if (ms < 0 || ms > 60000L) {
      Serial.println(F("[STATUS] Use r <ms>, 0 (off) or 20 to 60000"));
      return;
    }
    statusMs = (ms == 0) ? 0 : (uint16_t)max(ms, (long)STATUS_MIN_MS);
    lastStatusMs = millis();
    Serial.print(F("[STATUS] Stream every "));
    Serial.print(statusMs);
    Serial.println(F(" ms (0 = off)"));
    return;
  }
  if (*s == 'p' || *s == 'P') {
    int32_t c = getCount();
    Serial.print(F("[POS] homed="));
    Serial.print(homed ? F("yes") : F("NO"));
    Serial.print(F("  count="));
    Serial.print(c);
    Serial.print(F("  ("));
    Serial.print(c / PULSES_PER_MM, 2);
    Serial.print(F(" mm)  least free RAM so far: "));
    Serial.print(stackNeverUsed());
    Serial.println(F(" bytes"));
    Serial.print(F("[POS] Uno 5V since the motor last started: "));
    printVccRange();
    printAoA(F("SETTLED"));
    return;
  }

  char *end;
  double v = strtod(s, &end);
  while (*end == ' ') end++;
  if (end == s || *end != '\0') {
    Serial.println(F("[CMD] Not understood. Use: h, p, x, t, ?, r <ms>, j <n>, s <hold_s> <angles>, or an angle like 12.5"));
    return;
  }
  goToAngle((float)v);
}

bool lineTooLong = false;

void runLine() {
  lineBuf[lineLen] = '\0';
  lineLen = 0;
  if (lineTooLong) {
    // Never run a cut-off command: a truncated sweep could hit a wrong angle.
    lineTooLong = false;
    Serial.print(F("[CMD] Line too long, ignored. Max characters: "));
    Serial.println(LINE_MAX - 1);
    return;
  }
  handleLine(lineBuf);
}

void handleSerial() {
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch == '\n' || ch == '\r') {
      if (lineLen > 0) runLine();
    } else {
      if (lineLen < sizeof(lineBuf) - 1) lineBuf[lineLen++] = ch;
      else lineTooLong = true;
      lastCharMs = millis();
    }
  }
  // Serial Monitor set to "No line ending"
  if (lineLen > 0 && millis() - lastCharMs > LINE_IDLE_MS) runLine();
}

// ==================================================================
// Setup / loop
// ==================================================================
// Reset cause from MCUSR bits (PORF=0, EXTRF=1, BORF=2, WDRF=3).
void printResetCause(uint8_t f) {
  if (f == 0 || (f & 0xF0)) {
    Serial.println(F("not reported by this bootloader"));
    return;
  }
  if (f & _BV(BORF))  Serial.print(F("BROWN-OUT (5V dipped: power/noise) "));
  if (f & _BV(EXTRF)) Serial.print(F("RESET PIN (USB/monitor reconnect, reset button, or noise) "));
  if (f & _BV(WDRF))  Serial.print(F("WATCHDOG "));
  if (f & _BV(PORF))  Serial.print(F("POWER-ON "));
  Serial.println();
}

const __FlashStringHelper *eventName(uint8_t e) {
  switch (e) {
    case EV_CMD:     return F("command received");
    case EV_EXT_ON:  return F("relay 1 on (extend)");
    case EV_RET_ON:  return F("relay 2 on (retract)");
    case EV_EXT_OFF: return F("relay 1 off (extend stopped)");
    case EV_RET_OFF: return F("relay 2 off (retract stopped)");
    case EV_SETTLED: return F("motor settled");
    case EV_FAULT:   return F("fault");
    default:         return nullptr;
  }
}

void printHexWord(uint16_t v) {
  Serial.print(F("0x"));
  for (int8_t shift = 12; shift >= 0; shift -= 4) Serial.print((v >> shift) & 0xF, HEX);
}

// The crash log left by the previous run (see CrashLog).
void printCrashLog() {
  Serial.println(F("!! Last events, ms before the code was last seen running:"));
  for (uint8_t k = 0; k < CRASH_EVENTS; k++) {
    uint8_t i = (crashLog.head + k) % CRASH_EVENTS;   // oldest first
    const __FlashStringHelper *name = eventName(crashLog.ev[i]);
    if (name == nullptr) continue;
    Serial.print(F("!!   "));
    Serial.print((int32_t)(crashLog.aliveUs - crashLog.evUs[i]) / 1000.0f, 2);
    Serial.print(F(" ms  "));
    Serial.println(name);
  }
  Serial.print(F("!! Uno 5V since the motor last started: "));
  printVccRange();
  Serial.print(F("!! Encoder pin 2 since the boot before: "));
  Serial.print(crashLog.rawEdges);
  Serial.print(F(" edges for "));
  Serial.print(crashLog.goodPulses);
  Serial.println(F(" real pulses (2 edges each; the rest is noise)"));
  uint16_t sp = ((uint16_t)bootSPH << 8) | bootSPL;
  Serial.print(F("!! Stack pointer at the crash: "));
  printHexWord(sp);
  Serial.print(F("  top bytes:"));
  for (uint8_t k = 0; k < BOOT_STACK_BYTES; k++) {
    Serial.print(' ');
    if (bootStack[k] < 0x10) Serial.print('0');
    Serial.print(bootStack[k], HEX);
  }
  Serial.println();
  // A return address is pushed high byte last, so it reads high then low; it is
  // a word address: doubled, it matches the addresses in the .elf.
  uint16_t ret = ((((uint16_t)bootStack[0] << 8) | bootStack[1]) & 0x3FFF) * 2;
  Serial.print(F("!! Came from (if through a bad call or interrupt): "));
  printHexWord(ret);
  Serial.println();
  if (badIsr == BAD_ISR_MARK) {
    Serial.println(F("!! Cause: an interrupt with no handler fired (it interrupted the address above)"));
  }
}

void clearCrashLog() {
  crashLog.head = 0;
  for (uint8_t i = 0; i < CRASH_EVENTS; i++) crashLog.ev[i] = EV_NONE;
  crashLog.aliveUs = micros();
  resetVccRange();
  badIsr = 0;
}

void setup() {
  // Read the restart diagnostics left by the previous run before anything
  // (including painting the stack) overwrites them.
  uint16_t prevLeastFree = stackNeverUsed();
  uint8_t  prevWhere = where;
  paintStack();

  // Work out why we started: MCUSR if the bootloader left it, else r2.
  uint8_t mcusr = MCUSR;
  MCUSR = 0;
  uint8_t resetFlags = mcusr ? mcusr : bootR2;
  bool flagsValid = resetFlags != 0 && !(resetFlags & 0xF0);
  // A software crash jumps to address 0 without a hardware reset, so pin 7 is
  // still an output from the previous run. A real reset always clears DDRD.
  bool crashed = (bootDDRD & _BV(7)) != 0;
  // Only trust POWER-ON when the chip itself reports it (r2 may be junk).
  bool powerOn = (mcusr & _BV(PORF)) && !crashed;
  // A restart if RAM survived, or a reset cause says so (a deep brown-out can
  // scramble RAM but still sets BORF). Erring this way only asks for 'h'.
  bool restarted = !powerOn &&
                   (crashed || bootMagic == BOOT_MAGIC ||
                    (flagsValid && (resetFlags & (_BV(BORF) | _BV(EXTRF) | _BV(WDRF)))));
  bootMagic = BOOT_MAGIC;

  // Power-up: assume the bottom stop. After a restart the position is unknown
  // until 'h'.
  positionAssumed = !restarted;

  // Drive relay pins HIGH (off) BEFORE making them outputs: no boot click
  digitalWrite(RELAY_EXT_PIN, RELAY_OFF);
  digitalWrite(RELAY_RET_PIN, RELAY_OFF);
  pinMode(RELAY_EXT_PIN, OUTPUT);
  pinMode(RELAY_RET_PIN, OUTPUT);
  motorStop();

  Serial.begin(115200);

  pinMode(ENC_PIN, INPUT_PULLUP);
  encHigh = digitalRead(ENC_PIN);
  attachInterrupt(digitalPinToInterrupt(ENC_PIN), onPulse, CHANGE);

  Serial.println(F("=== Linear actuator angle controller (serial) ==="));
  Serial.print(F("Allowed angle: "));
  Serial.print(ANGLE_MIN_DEG, 2);
  Serial.print(F(" to "));
  Serial.print(ANGLE_MAX_DEG, 2);
  Serial.print(F(" deg   Max pulses: "));
  Serial.println(MAX_PULSES);
  if (restarted) {
    Serial.println(F("!! RESTARTED, not a power-up."));
    if (crashed) {
      Serial.println(F("!! Type: SOFTWARE CRASH (no hardware reset happened)"));
    } else {
      Serial.print(F("!! Type: hardware reset. Cause: "));
      printResetCause(resetFlags);
    }
    Serial.print(F("!! It was: "));
    Serial.println(whereName(prevWhere));
    Serial.print(F("!! Least free RAM before restart: "));
    Serial.print(prevLeastFree);
    Serial.println(F(" bytes (near 0 = ran out of memory)"));
    printCrashLog();
    Serial.println(F("!! Position unknown: send 'h' before moving."));
  } else {
    Serial.print(F("Power-up: position assumed at the bottom stop ("));
    Serial.print(ANGLE_MAX_DEG, 2);
    Serial.println(F(" deg). 'h' homes properly."));
  }
  Serial.print(F("AoA zero offset: "));
  Serial.print(AOA_OFFSET_DEG, 2);
  Serial.println(F(" deg"));
  Serial.println(F("Type an angle and press Enter, or a sweep like: s 0:5,2:5,4:10"));
  Serial.println(F("AOA,time_s,aoa_deg,state"));
  clearCrashLog();
  startVcc();
}

void loop() {
  where = W_IDLE;
  handleSerial();
  serviceStatus();
}
