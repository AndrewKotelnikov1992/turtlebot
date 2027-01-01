#pragma once

#include <math.h>
#include <stdint.h>

// Jetson renews the dock observation once per second. Refreshing must not
// restart the fade. All intervals are unsigned for millis() wraparound.
struct ChargeLed {
  static constexpr uint8_t pixel = 3;  // fourth from DIN, camera panel
  bool enabled = false;
  uint32_t renewed = 0, start = 0;

  void set(bool on, uint32_t now) {
    if (on && (!enabled || now - renewed >= 3000)) start = now;
    renewed = now;
    enabled = on;
  }

  // -1 means the normal strip renderer owns the LEDs. 0 is a valid trough.
  int sample(uint32_t now, bool allowed) {
    if (!allowed || now - renewed >= 3000) enabled = false;
    if (!enabled) return -1;
    const uint32_t phase = ((now - start) % 10000u * 3u) % 10000u;
    return lroundf(127.5f * (1.0f - cosf(phase * (6.28318530718f / 10000.0f))));
  }
};
