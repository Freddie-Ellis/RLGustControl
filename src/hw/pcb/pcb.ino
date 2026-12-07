/*
 * Kestrel master board firmware (Waveshare ESP32-S3-DEV-KIT-N8R8): 12 MG90S-class servos on headers S1-S12 out, the
 * 48 tap pressures in (8 ADS131M08 ADCs on sensor boards A and B), over USB to the recorder
 * (src/hw/tunnel/devices.py SerialPcb), or by hand from a serial monitor.
 * Pins and limits from the Kestrel Master Board Guide (Daniel, 3 Dec 2026).
 *
 * Build: arduino-cli compile --fqbn esp32:esp32:esp32s3:CDCOnBoot=cdc,PSRAM=opi,FlashSize=8M src/hw/pcb
 * USB: the board's native USB port (COM10 on the lab laptop, VID 303A). The other port (CH343, COM11) shows boot
 * messages only. By hand use src/hw/pcb/console.ps1, not the VS Code Serial Monitor (it leaves the board deaf).
 *
 * Everything here is in servo pulse widths (us), in HEADER order: channel 0 = S1 ... 11 = S12. Which surface is on
 * which header, and the degrees <-> us calibration (neutral trim, direction, us per degree), live on the laptop in
 * CONFIG.rig, so neither needs a reflash.
 *
 * Commands, one per line:
 *   U <us0> ... <us11>   set every servo. Arms the watchdog: no U for WATCHDOG_MS puts every servo at its watchdog
 *                        pulse (the laptop hung, crashed or was unplugged). The recorder sends this every 10 ms.
 *   C <ch> <us>          set one servo by hand (channel 0..11 = header S1..S12). Disarms the watchdog.
 *   N <us0> ... <us11>   set the power-up pulse of every servo, saved in flash: the board starts up there (parked
 *                        clear of the stops, so the servos' power-on kick cannot jam them).
 *   W <us0> ... <us11>   set the watchdog pulse of every servo (flush), saved in flash.
 *   H                    home: every servo to its power-up pulse, watchdog off (the recorder sends it on Stop).
 *   L <ch> <min> <max>   limit one servo to min..max us, saved in flash: no command, neutral or watchdog trip ever
 *                        sends it outside (e.g. a splitter that can only open one way). The recorder sends every
 *                        channel's limits from CONFIG.rig when it connects. L alone lists them:
 *                        LIM,<ch>,<min>,<max> per channel.
 *   D                    every output low: no pulses, the servos go limp.
 *   E                    outputs on again, at the last pulses.
 *   ?                    one status line now.
 *   r <ms>               stream a status line every <ms> (10 or more), r 0 stops. Off at power-up.
 *   T                    self-test: each output reads back its own pin and reports the real pulses
 *                        T,<ch>,<gpio>,<pulses in 60 ms>,<last high time us>  (expect 3 and the set width)
 *   P <hz>               stream every ADC frame as a P line at 250 or 500 Hz (the ADCs' own data rate: their sinc3
 *                        filter is the anti-alias). P 0 stops. P alone prints one frame now. Off at power-up.
 *                        The laptop must read in chunks: pyserial's readline() manages only ~190 lines/s.
 *   A                    ADC report: per ADC, ADC,<n>,<ok>,<status>,<mode>,<clock>,<gain1>,<gain2> (hex registers),
 *                        then re-initialises them all (as at power-up).
 *   h                    this help (lower case: H is home).
 * Status line: PCB,<ms>,<armed>,<watchdog_trips>,<enabled>,<us0>,...,<us11>
 * Watchdog trip:  WD,<ms>
 * Pressure frame: P,<frame>,<us>,<adcs_ok>,<crc_errors>,<missed>,<dropped>,<n0>,...,<n63>
 *   frame       ADC conversion counter since power-up (a gap = frames lost)
 *   us          ESP32 microseconds at the data-ready edge
 *   adcs_ok     bit a set = ADC a answered this frame with a sane status word
 *   crc_errors  frames whose CRC failed since power-up (their values are still sent)
 *   missed      conversions the loop was too busy to read; dropped: frames read but not sent (USB buffer full)
 *   n<8a+c>     raw 24-bit two's complement code of ADC a (0-3 board A ADC 1-4, 4-7 board B ADC 1-4), channel c.
 *               All 64 channels are sent (6 of 8 per ADC carry a sensor): the PC picks the 48 taps
 *               (the tap map, src/ml/taps/selections/Tap map.xlsx) and calibrates: V = n * 1.25 / (32 * 2^23).
 */

#include <Arduino.h>
#include <Preferences.h>
#include <SPI.h>
#include "driver/mcpwm_prelude.h"
#include "driver/gpio.h"
#include "esp_timer.h"

const uint8_t  N_SERVOS        = 12;
// GPIO of headers S1..S12 (board guide, "Servo outputs"). -1 would disable a channel.
const int      SERVO_PINS[N_SERVOS] = {17, 18, 8, 9, 14, 1, 2, 42, 41, 40, 39, 21};

const uint32_t RESOLUTION_HZ   = 1000000;   // 1 tick = 1 us
const uint32_t PERIOD_US       = 20000;     // 50 Hz, the MG90S frame
const uint16_t HARD_MIN_US     = 500;       // the servo spec sheet's full range: nothing outside ever reaches a servo.
const uint16_t HARD_MAX_US     = 2500;      // each channel's own limits (L) sit inside
const uint16_t DEFAULT_NEUTRAL = 1500;
const uint16_t WATCHDOG_MS     = 200;       // 20 recorder ticks
const uint16_t STATUS_MIN_MS   = 10;
const uint16_t CMD_LINE_MAX        = 200;

uint16_t neutralUs[N_SERVOS];    // power-up pulse (N)
uint16_t watchdogUs[N_SERVOS];   // watchdog pulse (W)
uint16_t pulseUs[N_SERVOS];
uint16_t minUs[N_SERVOS];   // each channel's own limits (L), inside HARD_MIN_US..HARD_MAX_US
uint16_t maxUs[N_SERVOS];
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

uint16_t clampChannel(uint8_t ch, long us) {
  return (uint16_t)constrain(us, (long)minUs[ch], (long)maxUs[ch]);
}

// Flash wears with writes, and the recorder sends N and L on every connect: write only what changed.
void saveIfChanged(const char *key, const uint16_t *values) {
  uint16_t stored[N_SERVOS];
  if (prefs.getBytesLength(key) == sizeof(stored) && prefs.getBytes(key, stored, sizeof(stored)) == sizeof(stored)
      && memcmp(stored, values, sizeof(stored)) == 0) return;
  prefs.putBytes(key, values, sizeof(stored));
}

void applyPulse(uint8_t ch, uint16_t us) {
  pulseUs[ch] = clampChannel(ch, us);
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

void toWatchdog() {
  for (uint8_t ch = 0; ch < N_SERVOS; ch++) applyPulse(ch, watchdogUs[ch]);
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

// ---- Pressure ADCs ---------------------------------------------------------------------------------------------------
// Eight TI ADS131M08 on one SPI bus behind a 1-of-8 decoder: address pins pick the ADC, GPIO10 strobes the decoder as
// the bus's chip select. All share the 8.192 MHz clock and SYNC/RESET, so every conversion is simultaneous; board A's
// data-ready (GPIO16) marks each new frame for all eight (board guide, "ESP32 pin map", "Pressure measurement chain").

const uint8_t  N_ADCS          = 8;
const uint8_t  ADC_CHANNELS    = 8;
const uint8_t  N_ADC_VALUES    = N_ADCS * ADC_CHANNELS;
const int      PIN_ADC_CS      = 10;
const int      PIN_ADC_MOSI    = 11;
const int      PIN_ADC_SCLK    = 12;
const int      PIN_ADC_MISO    = 13;
const int      PIN_ADC_ADDR[3] = {4, 5, 6};   // A0, A1, A2
const int      PIN_ADC_SYNC    = 15;          // SYNC/RESET: low > 2048 clocks (250 us) resets, shorter re-syncs
const int      PIN_ADC_DRDY    = 16;
const uint32_t ADC_SPI_HZ      = 8000000;     // TODO: bench-check over the ribbons (the guide's estimate used 10 MHz)
const uint8_t  ADC_FRAME_BYTES = 30;          // 10 words of 24 bits: status (or a reply), 8 channels, CRC

// Registers (ADS131M08 datasheet register map)
const uint8_t  REG_STATUS = 0x01, REG_MODE = 0x02, REG_CLOCK = 0x03, REG_GAIN1 = 0x04, REG_GAIN2 = 0x05;
const uint16_t MODE_VALUE  = 0x0110;   // 24-bit words, SPI timeout on, DRDY active low; clears the RESET flag
const uint16_t CLOCK_ALL_ON = 0xFF00;  // CH7_EN..CH0_EN
const uint16_t CLOCK_EXTREF = 0x0040;  // EXTREF_EN: the 1.25 V reference from the sensor board (ratiometric)
const uint16_t CLOCK_HIGH_RES = 0x0002;   // PWR = high resolution
const uint16_t GAIN_32_ALL = 0x5555;   // PGAGAIN = 101 (32) on all four channels of a GAIN register (guide: +-39 mV)
const uint16_t STATUS_WLENGTH_MASK = 0x0300, STATUS_WLENGTH_24 = 0x0100;

// Data rate -> OSR code (fMOD = 8.192 MHz / 2; rate = fMOD / OSR)
struct AdcRate { uint16_t hz; uint8_t osr; };
// OSR 16256 (252 Hz), 8192. 1000 Hz (OSR 4096) was tried on 6 Dec 2026: the loop kept up with only ~860 frames/s
// (formatting 64 codes as text is the cost), so it is not offered.
const AdcRate ADC_RATES[] = {{250, 7}, {500, 6}};
const uint8_t ADC_DEFAULT_OSR = 6;
const uint8_t ADC_SETTLE_FRAMES = 4;   // after a reset or sync the sinc3 filter outputs zeros: not sent

int32_t  adcValues[N_ADC_VALUES];
uint8_t  adcOkMask     = 0;
uint8_t  adcOsr        = ADC_DEFAULT_OSR;
bool     pStreaming    = false;
uint32_t adcFrames     = 0;    // conversions read
uint32_t adcCrcErrors  = 0;
uint32_t adcMissed     = 0;
uint32_t adcDropped    = 0;
uint32_t drdyHandled   = 0;
uint8_t  adcSettle     = 0;    // conversions still to skip after a sync
volatile uint32_t drdyCount = 0;
volatile int64_t  drdyUs    = 0;

void IRAM_ATTR onDrdy() {
  drdyCount++;
  drdyUs = esp_timer_get_time();
}

uint16_t crc16Ccitt(const uint8_t *data, size_t n) {
  uint16_t crc = 0xFFFF;
  for (size_t i = 0; i < n; i++) {
    crc ^= (uint16_t)data[i] << 8;
    for (uint8_t b = 0; b < 8; b++) crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
  }
  return crc;
}

// One full SPI frame with ADC `adc`: command word, one data word, zeros. rx gets the 30 bytes back.
void adcTransfer(uint8_t adc, uint16_t command, uint16_t data, uint8_t *rx) {
  uint8_t tx[ADC_FRAME_BYTES] = {0};
  tx[0] = command >> 8; tx[1] = command & 0xFF;
  tx[3] = data >> 8;    tx[4] = data & 0xFF;
  for (uint8_t bit = 0; bit < 3; bit++) digitalWrite(PIN_ADC_ADDR[bit], (adc >> bit) & 1);
  SPI.beginTransaction(SPISettings(ADC_SPI_HZ, MSBFIRST, SPI_MODE1));
  digitalWrite(PIN_ADC_CS, LOW);
  SPI.transferBytes(tx, rx, ADC_FRAME_BYTES);
  digitalWrite(PIN_ADC_CS, HIGH);
  SPI.endTransaction();
}

uint16_t word16(const uint8_t *rx, uint8_t word) { return ((uint16_t)rx[3 * word] << 8) | rx[3 * word + 1]; }

void adcWriteReg(uint8_t adc, uint8_t addr, uint16_t value) {
  uint8_t rx[ADC_FRAME_BYTES];
  adcTransfer(adc, 0x6000 | ((uint16_t)addr << 7), value, rx);   // WREG, one register
}

uint16_t adcReadReg(uint8_t adc, uint8_t addr) {
  uint8_t rx[ADC_FRAME_BYTES];
  adcTransfer(adc, 0xA000 | ((uint16_t)addr << 7), 0, rx);   // RREG, one register: the reply comes in the next frame
  adcTransfer(adc, 0x0000, 0, rx);
  return word16(rx, 0);
}

uint16_t clockValue() { return CLOCK_ALL_ON | CLOCK_EXTREF | ((uint16_t)adcOsr << 2) | CLOCK_HIGH_RES; }

// A short SYNC/RESET low pulse: every ADC restarts its conversion together (longer would reset them).
void adcSync() {
  digitalWrite(PIN_ADC_SYNC, LOW);
  delayMicroseconds(20);
  digitalWrite(PIN_ADC_SYNC, HIGH);
  adcSettle = ADC_SETTLE_FRAMES;
}

// Reset every ADC (SYNC/RESET held low), configure them, then re-sync so all eight convert together.
void adcInit() {
  digitalWrite(PIN_ADC_SYNC, LOW);
  delay(1);
  digitalWrite(PIN_ADC_SYNC, HIGH);
  delay(5);
  adcOkMask = 0;
  for (uint8_t adc = 0; adc < N_ADCS; adc++) {
    adcWriteReg(adc, REG_MODE, MODE_VALUE);
    adcWriteReg(adc, REG_GAIN1, GAIN_32_ALL);
    adcWriteReg(adc, REG_GAIN2, GAIN_32_ALL);
    adcWriteReg(adc, REG_CLOCK, clockValue());
    if (adcReadReg(adc, REG_CLOCK) == clockValue()) adcOkMask |= 1 << adc;
  }
  adcSync();
  drdyHandled = drdyCount;
}

void adcReport() {
  for (uint8_t adc = 0; adc < N_ADCS; adc++) {
    uint16_t status = adcReadReg(adc, REG_STATUS);
    Serial.printf("ADC,%u,%d,%04X,%04X,%04X,%04X,%04X\n", adc, (adcOkMask >> adc) & 1, status,
                  adcReadReg(adc, REG_MODE), adcReadReg(adc, REG_CLOCK), adcReadReg(adc, REG_GAIN1),
                  adcReadReg(adc, REG_GAIN2));
  }
}

// Read the latest conversion of all eight ADCs into adcValues.
void adcReadAll() {
  uint8_t rx[ADC_FRAME_BYTES];
  uint8_t ok = 0;
  for (uint8_t adc = 0; adc < N_ADCS; adc++) {
    adcTransfer(adc, 0x0000, 0, rx);   // NULL: the reply is the status word, then the data
    uint16_t status = word16(rx, 0);
    if ((status & STATUS_WLENGTH_MASK) == STATUS_WLENGTH_24) ok |= 1 << adc;
    if (crc16Ccitt(rx, 27) != word16(rx, 9)) adcCrcErrors++;
    for (uint8_t ch = 0; ch < ADC_CHANNELS; ch++) {
      const uint8_t *w = rx + 3 * (1 + ch);
      int32_t v = ((int32_t)w[0] << 16) | ((int32_t)w[1] << 8) | w[2];
      if (v & 0x800000) v -= 0x1000000;
      adcValues[adc * ADC_CHANNELS + ch] = v;
    }
  }
  adcOkMask = ok;
  adcFrames++;
}

const int P_LINE_MAX = 720;   // 7 header fields + 64 codes of up to 9 characters each
char pLine[P_LINE_MAX];

void printFrame(int64_t us) {
  int n = snprintf(pLine, P_LINE_MAX, "P,%lu,%llu,%u,%lu,%lu,%lu", (unsigned long)adcFrames, (unsigned long long)us,
                   adcOkMask, (unsigned long)adcCrcErrors, (unsigned long)adcMissed, (unsigned long)adcDropped);
  for (uint8_t i = 0; i < N_ADC_VALUES && n < P_LINE_MAX; i++) n += snprintf(pLine + n, P_LINE_MAX - n, ",%ld", (long)adcValues[i]);
  if (n >= P_LINE_MAX - 1) return;
  pLine[n++] = '\n';
  // Never block the loop on USB: with nobody reading, drop the frame (counted) rather than stall the servos.
  if (Serial.availableForWrite() < n) { adcDropped++; return; }
  Serial.write((const uint8_t *)pLine, n);
}

// Called every loop: read a new conversion if data-ready fired, and stream it. Data-ready comes from sensor board A
// only: with board A unplugged it never fires, so after DRDY_FALLBACK_PERIODS conversion periods without it the
// ADCs are read on the clock instead (board B keeps streaming; such frames are not synchronised to the conversion).
const uint8_t DRDY_FALLBACK_PERIODS = 3;
int64_t lastReadUs = 0;

int64_t conversionUs() { return adcOsr == 7 ? 3969 : 2000; }   // 252 or 500 Hz

void serviceAdcs() {
  uint32_t count = drdyCount;
  int64_t now = esp_timer_get_time();
  int64_t us;
  if (count != drdyHandled) {
    if (count - drdyHandled > 1) adcMissed += count - drdyHandled - 1;
    drdyHandled = count;
    us = drdyUs;
  } else if (now - lastReadUs > DRDY_FALLBACK_PERIODS * conversionUs()) {
    us = now;   // no data-ready lately (board A missing): read on the clock
    lastReadUs = now - (DRDY_FALLBACK_PERIODS - 1) * conversionUs();   // then once per conversion period
  } else {
    return;
  }
  if (us != now) lastReadUs = us;
  adcReadAll();
  if (adcSettle) { adcSettle--; return; }
  if (pStreaming) printFrame(us);
}

bool setAdcRate(long hz) {
  for (const AdcRate &r : ADC_RATES) {
    if (r.hz == hz) {
      adcOsr = r.osr;
      for (uint8_t adc = 0; adc < N_ADCS; adc++) adcWriteReg(adc, REG_CLOCK, clockValue());
      adcSync();
      return true;
    }
  }
  return false;
}

void setupAdcs() {
  for (int pin : PIN_ADC_ADDR) pinMode(pin, OUTPUT);
  pinMode(PIN_ADC_CS, OUTPUT);
  digitalWrite(PIN_ADC_CS, HIGH);
  pinMode(PIN_ADC_SYNC, OUTPUT);
  digitalWrite(PIN_ADC_SYNC, HIGH);
  pinMode(PIN_ADC_DRDY, INPUT_PULLUP);
  SPI.begin(PIN_ADC_SCLK, PIN_ADC_MISO, PIN_ADC_MOSI, -1);
  attachInterrupt(digitalPinToInterrupt(PIN_ADC_DRDY), onDrdy, FALLING);
  adcInit();
}

void printLimits() {
  for (uint8_t ch = 0; ch < N_SERVOS; ch++) Serial.printf("LIM,%u,%u,%u\n", ch, minUs[ch], maxUs[ch]);
}

void printHelp() {
  Serial.println("[PCB] U <12 us> | C <ch> <us> | N <12 us> | W <12 us> | H | L <ch> <min> <max> | L | D | E | ? | r <ms> | T | P <hz> | A | h");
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
      for (uint8_t ch = 0; ch < N_SERVOS; ch++) neutralUs[ch] = values[ch];   // used through the limits (applyPulse)
      saveIfChanged("neutral", neutralUs);
      Serial.println("[PCB] neutral saved");
      return;
    case 'L': case 'l': {
      char *end;
      long ch = strtol(args, &end, 10);
      if (end == args) { printLimits(); return; }
      long lo = strtol(end, &end, 10);
      long hi = strtol(end, &end, 10);
      if (ch < 0 || ch >= N_SERVOS || lo > hi) { Serial.println("[PCB] L <ch 0..11> <min us> <max us>, min <= max"); return; }
      minUs[ch] = clampUs(lo);
      maxUs[ch] = clampUs(hi);
      saveIfChanged("lim_min", minUs);
      saveIfChanged("lim_max", maxUs);
      applyPulse((uint8_t)ch, pulseUs[ch]);   // a servo already outside its new limits moves inside now
      Serial.printf("LIM,%ld,%u,%u\n", ch, minUs[ch], maxUs[ch]);
      return;
    }
    case 'W': case 'w':
      if (!parseTwelve(args, values)) { Serial.println("[PCB] W needs 12 pulse widths in us"); return; }
      for (uint8_t ch = 0; ch < N_SERVOS; ch++) watchdogUs[ch] = values[ch];   // used through the limits
      saveIfChanged("watchdog", watchdogUs);
      Serial.println("[PCB] watchdog pulses saved");
      return;
    case 'H':
      armed = false;
      toNeutral();
      Serial.println("[PCB] home: power-up pulses, watchdog off");
      printStatus();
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
    case 'P': case 'p': {
      char *end;
      long hz = strtol(args, &end, 10);
      if (end == args) { printFrame(drdyUs); return; }
      if (hz <= 0) { pStreaming = false; Serial.println("[PCB] pressure stream off"); return; }
      if (!setAdcRate(hz)) { Serial.println("[PCB] P <250|500> or P 0"); return; }
      pStreaming = true;
      Serial.printf("[PCB] pressure stream at %ld Hz, ADCs answering: %02X\n", hz, adcOkMask);
      return;
    }
    case 'A': case 'a': adcReport(); adcInit(); return;
    case 'T': case 't': selfTest(); return;
    case 'h': printHelp(); return;   // lower case only: upper-case H is home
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
  for (uint8_t ch = 0; ch < N_SERVOS; ch++) { neutralUs[ch] = DEFAULT_NEUTRAL; watchdogUs[ch] = DEFAULT_NEUTRAL; }
  prefs.begin("pcb", false);
  if (prefs.getBytesLength("neutral") == sizeof(neutralUs)) prefs.getBytes("neutral", neutralUs, sizeof(neutralUs));
  if (prefs.getBytesLength("watchdog") == sizeof(watchdogUs)) prefs.getBytes("watchdog", watchdogUs, sizeof(watchdogUs));
  for (uint8_t ch = 0; ch < N_SERVOS; ch++) { minUs[ch] = HARD_MIN_US; maxUs[ch] = HARD_MAX_US; }
  if (prefs.getBytesLength("lim_min") == sizeof(minUs) && prefs.getBytesLength("lim_max") == sizeof(maxUs)) {
    prefs.getBytes("lim_min", minUs, sizeof(minUs));
    prefs.getBytes("lim_max", maxUs, sizeof(maxUs));
  }
  for (uint8_t ch = 0; ch < N_SERVOS; ch++) pulseUs[ch] = clampChannel(ch, neutralUs[ch]);   // limits hold from boot

  Serial.setTxTimeoutMs(0);   // never wait on USB output: with no reader, writes are dropped (see printStatus)
  Serial.setTxBufferSize(16384);   // room for ~25 pressure frames: the laptop reads in bursts
  Serial.begin(115200);
  bool ok = setupPwm();
  setupAdcs();
  delay(200);
  Serial.println("=== PCB servo controller ===");
  if (!ok) Serial.println("[PCB] FAULT: MCPWM setup failed; check SERVO_PINS");
  Serial.printf("[PCB] pressure ADCs answering: %02X (FF = all 8)\n", adcOkMask);
  printHelp();
  printStatus();
  drdyHandled = drdyCount;   // conversions during the boot pause were never meant to be read: not "missed"
}

void loop() {
  serviceAdcs();
  handleSerial();
  uint32_t now = millis();
  if (armed && now - lastUMs > WATCHDOG_MS) {
    toWatchdog();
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
