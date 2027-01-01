"""Generate short original notification tones, mono PCM, without audio libraries."""

import math
import struct
import wave
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "src/ecu/music"
RATE = 24000
NOTES = {
    "find": [(0, 659), (0.13, 988), (0.64, 659), (0.77, 988), (1.28, 1319)],
    "start": [(0, 587), (0.095, 880)],
    "arrive": [(0, 659), (0.11, 880), (0.22, 1109)],
    "attention": [(0, 587), (0.17, 440)],
    "saved": [(0, 784), (0.10, 988), (0.18, 784)],
    "battery": [(0, 523), (0.13, 392), (0.30, 392)],
}


def tone(t, hz):
    if not 0 < t < 0.39:
        return 0
    phase = math.tau * hz * (t - 0.0015 * (1 - math.exp(-45 * t)))
    envelope = (1 - math.exp(-200 * t)) * math.exp(-12 * t) * min(1, (0.39 - t) * 50)
    return envelope * (
        math.sin(phase) + 0.13 * math.sin(phase * 2.002) * math.exp(-24 * t)
    )


if __name__ == "__main__":
    for name, notes in NOTES.items():
        with wave.open(str(OUT / (name + ".wav")), "wb") as track:
            track.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            samples = [
                sum(tone(i / RATE - start, hz) for start, hz in notes)
                for i in range(round((notes[-1][0] + 0.4) * RATE))
            ]
            track.writeframes(
                b"".join(struct.pack("<h", round(s * 14500)) for s in samples)
            )
