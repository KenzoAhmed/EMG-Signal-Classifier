"""EMG sources for the simulator.

Everything downstream only needs `chunks()`: an iterator of
(samples (n x 4, raw, 1 kHz), true_labels (n,)) blocks. That is the swap point:
today it replays BioPatRec; later `SerialStream` reads the STM32.

ReplayStream builds a usage-like session from ONE held-out repetition of each
movement (by default repetition 3, which the classifier never trains on):

    Open, Close, Open, Side Grip, Open, Fine Grip, Open, Pointer, Open, Agree

Each item is that movement's 6 s period (3 s contraction, 3 s rest), so the
user "opens, grasps, relaxes, opens, grasps another way ...". The pieces are
separate recordings spliced together; the filter runs continuously across the
splices (small transient, same in every pipeline compared). Gesture-to-gesture
transitions therefore always pass through the rest phase, a limitation of the
dataset: BioPatRec never records one gesture directly following another.
"""

from __future__ import annotations

import numpy as np

from ml import datasets as ds

DEFAULT_SEQUENCE = ["Open Hand", "Close Hand", "Open Hand", "Side Grip", "Open Hand",
                    "Fine Grip", "Open Hand", "Pointer", "Open Hand", "Agree"]


class ReplayStream:
    def __init__(self, subject: int, rep: int = 2, sequence=DEFAULT_SEQUENCE, chunk_ms: int = 10):
        raw = ds.load_biopatrec_raw(subject)
        self.fs = ds.TARGET_FS
        cT, period = raw["contraction_s"], raw["contraction_s"] + raw["rest_s"]
        a, b = int(rep * period * self.fs), int((rep + 1) * period * self.fs)
        xs, ys, self.segments = [], [], []
        t0 = 0.0
        for mov in sequence:
            x = ds._to_target_fs(raw["tdata"][:, :, raw["movements"].index(mov)], raw["fs"])[a:b]
            y = np.where(np.arange(len(x)) < cT * self.fs, mov, "Rest")
            xs.append(x)
            ys.append(y)
            self.segments.append((t0, mov))       # (start time in s, movement asked for)
            t0 += len(x) / self.fs
        self.x = np.vstack(xs)
        self.y = np.concatenate(ys)
        self.contraction_s = cT
        self.chunk = int(chunk_ms * self.fs / 1000)

    @property
    def duration(self) -> float:
        return len(self.x) / self.fs

    def chunks(self):
        for i in range(0, len(self.x), self.chunk):
            yield self.x[i:i + self.chunk], self.y[i:i + self.chunk]


class SerialStream:
    """Placeholder for live data from the STM32 (needs `pip install pyserial`).

    Planned frame: 4 x float32 raw samples per 1 ms, or 1 byte decision per
    50 ms if the MCU runs the classifier itself (then skip OnlineClassifier).
    """

    def __init__(self, port: str, baud: int = 921600):
        import serial  # noqa: F401  (imported here so replay works without it)
        raise NotImplementedError("define the STM32 frame format first; see sim/README.md")
