#include "charge_led.h"
#include "motion.h"
#include <cassert>
#include <cstring>

int main() {
  ChargeLed led;
  const uint32_t start = 0xffffff10;
  assert(led.sample(start, true) == -1);
  int previous = 0, peaks = 0;
  for (uint32_t t = 0; t <= 10000; t++) {
    if (t % 1000 == 0) led.set(true, start + t);
    int level = led.sample(start + t, true);
    assert(level >= 0 && level <= 255 && abs(previous - level) <= 1);
    if (level == 255 && previous < 255) ++peaks;
    previous = level;
  }
  assert(peaks == 3 && previous == 0);
  assert(led.sample(start + 12999, true) >= 0);
  assert(led.sample(start + 13000, true) == -1);
  led.set(true, 20000);
  assert(led.sample(21667, true) == 255);
  assert(led.sample(21668, false) == -1);
  assert(led.sample(21669, true) == -1);
  led.set(true, 23000);
  led.set(false, 23001);
  assert(led.sample(23002, true) == -1);

  MotorLease m;
  assert(!m.expired(900));
  m.refresh(0xfffffffe);
  assert(!m.expired(397));
  assert(m.expired(398));
  float v[2];
  assert(numbers(" 50.000 0",v,2) && v[0]==50 && v[1]==0);
  assert(!numbers(" 1 NaN",v,2) && !numbers(" 1 inf",v,2));
  assert(!numbers(" 0 1extra",v,2) && !numbers(" 50",v,2));
  SerialLine f;
  for(int i=0;i<101;++i) assert(!f.push('1',i));
  assert(!f.push('\n',101));
  assert(!f.push('a',120) && !f.push('\n',250));
  assert(!f.push('b',270) && f.push('\n',271) && !strcmp(f.data,"b"));
}
