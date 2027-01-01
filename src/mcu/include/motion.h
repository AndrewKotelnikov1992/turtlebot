#pragma once

#include <stdint.h>
#include <stdlib.h>
#include <math.h>

// Delimiters, bounds and finite values are part of the UART protocol.
inline bool numbers(const char *s, float *out, unsigned count) {
  for (unsigned i = 0; i < count; ++i) {
    if (*s != ' ') return false;
    char *end = nullptr;
    out[i] = strtof(s, &end);
    if (end == s || !isfinite(out[i])) return false;
    s = end;
  }
  return *s == 0;
}

struct MotorLease {
  static constexpr uint32_t ttl = 400;
  bool active = false;
  uint32_t last = 0;
  void refresh(uint32_t now) { last = now; active = true; }
  bool expired(uint32_t now) const { return active && uint32_t(now - last) >= ttl; }
};

// Discard the rest of overlong or incomplete frames. Never parse their suffix.
struct SerialLine {
  char data[100] = {};
  unsigned used = 0;
  bool bad = false;
  uint32_t start = 0;
  bool push(char c, uint32_t now) {
    if (!used) start = now;
    if (now - start > 100) bad = true;
    if (c == '\n') {
      bool ready = !bad && used;
      data[used] = 0;
      used = 0;
      bad = false;
      return ready;
    }
    if (c == '\r') return false;
    if (c < 32 || c > 126 || used >= sizeof(data) - 1) bad = true;
    if (!bad) data[used++] = c;
    return false;
  }
};
