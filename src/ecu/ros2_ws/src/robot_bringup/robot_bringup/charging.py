"""Estimate dock power for the lamp only. Never authorize motion on this basis."""

from collections import deque
from statistics import median

# On the stationary robot, cutting dock power produced an 81 mV drop,
# reconnecting a 99 mV rise. Apply this threshold only to the 5-sample median.
DOCK_STEP_V = 0.060
# Cold-start estimate for this pack under idle load. Unpowered dock measured
# up to 16.65 V after settling, powered dock at least 16.70 V on this trace.
DOCK_HIGH_V = 16.68


class DockPower:
    def __init__(self):
        self.samples = deque(maxlen=5)
        self.reset()

    def reset(self):
        self.samples.clear()
        self.use_high_voltage = True
        self.since = self.last_seen = self.last_sample = None
        self.low = self.peak = None
        self.likely = False

    def update(self, now, dock, voltage, stationary):
        # Called at 4 Hz. Reject stale sensors and motion immediately.
        if not stationary or voltage is None or not 11.0 <= voltage <= 17.0:
            self.reset()
            return False
        if self.last_sample is not None and now - self.last_sample > 1:
            self.reset()
        self.last_sample = now
        self.samples.append(voltage)
        aligned = (
            dock
            and 0.200 <= dock["range_m"] <= 0.224
            and abs(dock["offset_m"]) <= 0.012
        )
        if not aligned:
            # Tolerate a missed chamfer, but never a positive observation farther away.
            if (
                dock is None
                and self.last_seen is not None
                and now - self.last_seen < 0.8
            ):
                return self.likely
            self.since = self.last_seen = self.peak = None
            self.likely = False
            self.use_high_voltage = True
            self.low = median(self.samples) if len(self.samples) >= 3 else None
            return False
        if self.since is None:
            self.since = now
        self.last_seen = now
        if len(self.samples) < 3:
            return False
        v = median(self.samples)
        if self.low is None or v < self.low:
            self.low = v
        # Boot on a powered dock, or observe a sustained rise on a depleted pack.
        if now - self.since >= 3 and not self.likely:
            self.likely = (
                self.use_high_voltage and v >= DOCK_HIGH_V
            ) or v - self.low >= DOCK_STEP_V
        if self.likely:
            self.peak = max(self.peak or v, v)
            if self.peak - v >= DOCK_STEP_V:
                self.use_high_voltage = False
                self.likely = False
                self.low, self.peak, self.since = v, None, now
        return self.likely
