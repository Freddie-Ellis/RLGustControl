/*
 * Kestrel master board servo controller (Waveshare ESP32-S3-DEV-KIT-N8R8): 12 MG90S-class servos on headers
 * S1-S12, commanded over USB by the recorder (src/hw/tunnel/devices.py SerialPcb), or by hand from a serial monitor.
 * Pins and limits from the Kestrel Master Board Guide (Daniel, 3 Dec 2026).
 *
 * Build: arduino-cli compile --fqbn esp32:esp32:esp32s3:CDCOnBoot=cdc,PSRAM=opi,FlashSize=8M src/hw/pcb
 * USB: the board's native USB port (COM8 here, VID 303A). The other port (CH343, COM9) shows boot messages only.
 *
 * Everything here is in servo pulse widths (us), in HEADER order: channel 0 = S1 ... 11 = S12. Which surface is on
 * which header, and the degrees <-> us calibration (neutral trim, direction, us per degree), live on the laptop in
 * CONFIG.rig, so neither needs a reflash.
 *
 * Commands, one per line:
 *   U <us0> ... <us11>   set every servo. Arms the watchdog: no U for WATCHDOG_MS puts every servo at neutral
 *                        (the laptop hung, crashed or was unplugged). The recorder sends this every 10 ms.
 *   C <ch> <us>          set one servo by hand (channel 0..11 = header S1..S12). Disarms the watchdog.
 *   N <us0> ... <us11>   set the neutral pulse of every servo, saved in flash: the board starts up there.
 *   D                    every output low: no pulses, the servos go limp.
 *   E                    outputs on again, at the last pulses.
 *   ?                    one status line now.
 *   r <ms>               stream a status line every <ms> (10 or more), r 0 stops. Off at power-up.
 *   T                    self-test: each output reads back its own pin and reports the real pulses
 *                        T,<ch>,<gpio>,<pulses in 60 ms>,<last high time us>  (expect 3 and the set width)
 *   h                    this help.
 * Status line: PCB,<ms>,<armed>,<watchdog_trips>,<enabled>,<us0>,...,<us11>
 * Watchdog trip:  WD,<ms>
 * Pressures: TODO (not wired yet): they will come as their own line type, P,<ms>,<p0>,...
 */

#include <Arduino.h>
#include <Preferences.h>
#include "driver/mcpwm_prelude.h"
#include "driver/gpio.h"
#include "esp_timer.h"

const uint8_t  N_SERVOS        = 12;
// GPIO of headers S1..S12 (board guide, "Servo outputs"). -1 would disable a channel.
const int      SERVO_PINS[N_SERVOS] = {17, 18, 8, 9, 14, 1, 2, 42, 41, 40, 39, 21};

const uint32_t RESOLUTION_HZ   = 1000000;   // 1 tick = 1 us
const uint32_t PERIOD_US       = 20000;     // 50 Hz, the MG90S frame
const uint16_t HARD_MIN_US     = 1000;      // +-90 deg on an MG90S (guide): nothing outside ever reaches a servo
const uint16_t HARD_MAX_US     = 2000;
const uint16_t DEFAULT_NEUTRAL = 1500;
const uint16_t WATCHDOG_MS     = 200;       // 20 recorder ticks
const uint16_t STATUS_MIN_MS   = 10;
const uint16_t CMD_LINE_MAX        = 200;

uint16_t neutralUs[N_SERVOS];
uint16_t pulseUs[N_SERVOS];
mcpwm_cmpr_handle_t comparators[N_SERVOS] = {};
mcpwm_gen_handle_t  generators[N_SERVOS] = {};

bool     armed        = false;   // watchdog on (U commands are coming)
bool     enabled      = true;
uint32_t lastUMs      = 0;
uint32_t watchdogTrips = 0;
uint16_t statusMs     = 0;
uint32_t lastStatusMs = 0;

char     lineBuf[CMD_LINE_MAX];
uint16_t lineLen = 0;

Preferences prefs;

uint16_t clampUs(long us) {
  return (uint16_t)constrain(us, (long)HARD_MIN_US, (long)HARD_MAX_US);
}

void applyPulse(uint8_t ch, uint16_t us) {
  pulseUs[ch] = clampUs(us);
  if (comparators[ch] != nullptr) mcpwm_comparator_set_compare_value(comparators[ch], pulseUs[ch]);
}

void setEnabled(bool on) {
  enabled = on;
  for (uint8_t ch = 0; ch < N_SERVOS; ch++) {
    if (generators[ch] == nullptr) continue;
    // -1 releases the force: the generator follows the timer and comparator again
    mcpwm_generator_set_force_level(generators[ch], on ? -1 : 0, true);
  }
}

void toNeutral() {
  for (uint8_t ch = 0; ch < N_SERVOS; ch++) applyPulse(ch, neutralUs[ch]);
}

// Two MCPWM groups, each one timer and three operators with two generators: 12 outputs.
// Servo ch is group ch / 6, operator (ch % 6) / 2, generator ch % 2.
bool setupPwm() {
  for (int group = 0; group < 2; group++) {
    mcpwm_timer_handle_t timer = nullptr;
    mcpwm_timer_config_t tc = {};
    tc.group_id = group;
    tc.clk_src = MCPWM_TIMER_CLK_SRC_DEFAULT;
    tc.resolution_hz = RESOLUTION_HZ;
    tc.count_mode = MCPWM_TIMER_COUNT_MODE_UP;
    tc.period_ticks = PERIOD_US;
    if (mcpwm_new_timer(&tc, &timer) != ESP_OK) return false;

    for (int op = 0; op < 3; op++) {
      mcpwm_oper_handle_t oper = nullptr;
      mcpwm_operator_config_t oc = {};
      oc.group_id = group;
      if (mcpwm_new_operator(&oc, &oper) != ESP_OK) return false;
      if (mcpwm_operator_connect_timer(oper, timer) != ESP_OK) return false;

      for (int k = 0; k < 2; k++) {
        uint8_t ch = group * 6 + op * 2 + k;
        if (SERVO_PINS[ch] < 0) continue;
        mcpwm_comparator_config_t cc = {};
        cc.flags.update_cmp_on_tez = true;   // a new pulse width takes effect at the next frame, never mid-pulse
        if (mcpwm_new_comparator(oper, &cc, &comparators[ch]) != ESP_OK) return false;
        mcpwm_generator_config_t gc = {};
        gc.gen_gpio_num = SERVO_PINS[ch];
        if (mcpwm_new_generator(oper, &gc, &generators[ch]) != ESP_OK) return false;
        gpio_input_enable((gpio_num_t)SERVO_PINS[ch]);   // so the self-test (T) can read the real output
        mcpwm_comparator_set_compare_value(comparators[ch], pulseUs[ch]);
        mcpwm_generator_set_action_on_timer_event(generators[ch],
          MCPWM_GEN_TIMER_EVENT_ACTION(MCPWM_TIMER_DIRECTION_UP, MCPWM_TIMER_EVENT_EMPTY, MCPWM_GEN_ACTION_HIGH));
        mcpwm_generator_set_action_on_compare_event(generators[ch],
          MCPWM_GEN_COMPARE_EVENT_ACTION(MCPWM_TIMER_DIRECTION_UP, comparators[ch], MCPWM_GEN_ACTION_LOW));
      }
    }
    if (mcpwm_timer_enable(timer) != ESP_OK) return false;
    if (mcpwm_timer_start_stop(timer, MCPWM_TIMER_START_NO_STOP) != ESP_OK) return false;
  }
  return true;
}

// A status line is ~90 characters. If the laptop is not reading (recorder stopped, port closed) the USB buffer fills;
// then the line is dropped rather than block the loop, which once left the board deaf to commands.
const int STATUS_LINE_MAX = 100;

void printStatus() {
  if (Serial.availableForWrite() < STATUS_LINE_MAX) return;
  Serial.print("PCB,");
  Serial.print(millis());
  Serial.print(',');
  Serial.print(armed ? 1 : 0);
  Serial.print(',');
  Serial.print(watchdogTrips);
  Serial.print(',');
  Serial.print(enabled ? 1 : 0);
  for (uint8_t ch = 0; ch < N_SERVOS; ch++) {
    Serial.print(',');
    Serial.print(pulseUs[ch]);
  }
  Serial.println();
}

// T: read every wired output pin back for 60 ms (three 20 ms frames) and report what it really does: the number of
// pulses and the width of the last one. 0 pulses = the pin never went high (no PWM on it); a stuck-high pin shows 0
// pulses too, with level 1.
void selfTest() {
  for (uint8_t ch = 0; ch < N_SERVOS; ch++) {
    int pin = SERVO_PINS[ch];
    if (pin < 0) continue;
    gpio_num_t gpio = (gpio_num_t)pin;
    int64_t end = esp_timer_get_time() + 60000;
    int last = gpio_get_level(gpio);
    int64_t rise = -1;
    long width = -1;
    int pulses = 0;
    while (esp_timer_get_time() < end) {
      int level = gpio_get_level(gpio);
      int64_t now = esp_timer_get_time();
      if (level && !last) rise = now;
      if (!level && last && rise >= 0) { width = (long)(now - rise); pulses++; }
      last = level;
    }
    Serial.printf("T,%u,%d,%d,%ld,level=%d,set=%u\n", ch, pin, pulses, width, last, pulseUs[ch]);
  }
}

void printHelp() {
  Serial.println("[PCB] U <12 us> | C <ch> <us> | N <12 us> | D | E | ? | r <ms> | T | h");
  Serial.print("[PCB] wired channels:");
  for (uint8_t ch = 0; ch < N_SERVOS; ch++) {
    if (SERVO_PINS[ch] >= 0) { Serial.print(' '); Serial.print(ch); Serial.print("=GPIO"); Serial.print(SERVO_PINS[ch]); }
  }
  Serial.println();
}

// Parse exactly N_SERVOS integers from s into out. False if there are not 12 numbers.
bool parseTwelve(char *s, uint16_t *out) {
  char *p = s;
  for (uint8_t ch = 0; ch < N_SERVOS; ch++) {
    char *end;
    long v = strtol(p, &end, 10);
    if (end == p) return false;
    out[ch] = clampUs(v);
    p = end;
  }
  while (*p == ' ' || *p == ',') p++;
  return *p == '\0';
}

void handleLine(char *s) {
  while (*s == ' ') s++;
  if (*s == '\0') return;
  char cmd = *s;
  char *args = s + 1;
  uint16_t values[N_SERVOS];

  switch (cmd) {
    case 'U': case 'u':
      if (!parseTwelve(args, values)) { Serial.println("[PCB] U needs 12 pulse widths in us"); return; }
      for (uint8_t ch = 0; ch < N_SERVOS; ch++) applyPulse(ch, values[ch]);
      armed = true;
      lastUMs = millis();
      return;
    case 'C': case 'c': {
      char *end;
      long ch = strtol(args, &end, 10);
      long us = strtol(end, &end, 10);
      if (ch < 0 || ch >= N_SERVOS) { Serial.println("[PCB] C <ch 0..11> <us>"); return; }
      armed = false;
      applyPulse((uint8_t)ch, (uint16_t)clampUs(us));
      if (SERVO_PINS[ch] < 0) Serial.println("[PCB] warning: that channel has no pin set (SERVO_PINS)");
      printStatus();
      return;
    }
    case 'N': case 'n':
      if (!parseTwelve(args, values)) { Serial.println("[PCB] N needs 12 pulse widths in us"); return; }
      for (uint8_t ch = 0; ch < N_SERVOS; ch++) neutralUs[ch] = values[ch];
      prefs.putBytes("neutral", neutralUs, sizeof(neutralUs));
      Serial.println("[PCB] neutral saved");
      return;
    case 'D': case 'd': setEnabled(false); Serial.println("[PCB] outputs off"); return;
    case 'E': case 'e': setEnabled(true);  Serial.println("[PCB] outputs on");  return;
    case '?': printStatus(); return;
    case 'R': case 'r': {
      long ms = strtol(args, nullptr, 10);
      statusMs = (ms <= 0) ? 0 : (uint16_t)max(ms, (long)STATUS_MIN_MS);
      lastStatusMs = millis();
      Serial.print("[PCB] status every "); Serial.print(statusMs); Serial.println(" ms (0 = off)");
      return;
    }
    case 'T': case 't': selfTest(); return;
    case 'H': case 'h': printHelp(); return;
    default: Serial.println("[PCB] not understood; h for help"); return;
  }
}

void handleSerial() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (lineLen > 0) { lineBuf[lineLen] = '\0'; lineLen = 0; handleLine(lineBuf); }
    } else if (lineLen < CMD_LINE_MAX - 1) {
      lineBuf[lineLen++] = c;
    } else {
      lineLen = 0;   // never run a cut-off command
      Serial.println("[PCB] line too long, ignored");
    }
  }
}

void setup() {
  for (uint8_t ch = 0; ch < N_SERVOS; ch++) neutralUs[ch] = DEFAULT_NEUTRAL;
  prefs.begin("pcb", false);
  if (prefs.getBytesLength("neutral") == sizeof(neutralUs)) prefs.getBytes("neutral", neutralUs, sizeof(neutralUs));
  for (uint8_t ch = 0; ch < N_SERVOS; ch++) pulseUs[ch] = clampUs(neutralUs[ch]);

  Serial.setTxTimeoutMs(0);   // never wait on USB output: with no reader, writes are dropped (see printStatus)
  Serial.begin(115200);
  bool ok = setupPwm();
  delay(200);
  Serial.println("=== PCB servo controller ===");
  if (!ok) Serial.println("[PCB] FAULT: MCPWM setup failed; check SERVO_PINS");
  printHelp();
  printStatus();
}

void loop() {
  handleSerial();
  uint32_t now = millis();
  if (armed && now - lastUMs > WATCHDOG_MS) {
    toNeutral();
    armed = false;
    watchdogTrips++;
    Serial.print("WD,");
    Serial.println(now);
  }
  if (statusMs && now - lastStatusMs >= statusMs) {
    lastStatusMs = now;
    printStatus();
  }
}
