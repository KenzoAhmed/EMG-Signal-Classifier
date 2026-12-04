"""Dataset loaders for the EMG gesture classifier.

Every loader returns a list of `Segment` objects. A segment is one continuous
piece of EMG with ONE label, for example "subject 3, Close Hand, repetition 2".

Why segments and not windows?
    Windowing (200 ms windows every 50 ms) happens later, *inside* each segment.
    That way a window can never straddle two different gestures, and we always
    know which repetition / time block a window came from. That "group" id is
    what lets us split train and test honestly (leave-one-repetition-out), so
    that overlapping windows from the same contraction never end up on both
    sides of the split (that is the leakage behind the Zenodo paper's 99 %).

When your own recordings exist, write one more loader that returns the same
`Segment` list; nothing downstream has to change.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.signal import decimate

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "datasets"

TARGET_FS = 1000  # Hz. Our STM32 will sample each channel at 1 kHz.


@dataclass
class Segment:
    """One continuous, single-label piece of multi-channel EMG."""

    signal: np.ndarray  # shape (n_samples, n_channels), sampled at `fs`
    fs: int             # sampling rate in Hz
    label: str          # class name, e.g. "Close Hand"
    subject: int        # subject number as in the dataset
    group: int          # repetition (BioPatRec) or time block (Zenodo); used for CV splits
    t_start: float      # where the segment starts in the original recording (s), for plots

    @property
    def duration(self) -> float:
        return len(self.signal) / self.fs


# --------------------------------------------------------------------------
# BioPatRec 10mov4ch
# --------------------------------------------------------------------------
BIOPATREC_DIR = DATA_DIR / "biopatrec_10mov4ch" / "raw"
BIOPATREC_MAINS_HZ = 50  # recorded in Sweden (50 Hz grid)

# The 7 classes we train on. Flex/Extend Hand and Pronation/Supination are
# dropped because our wrist is passive (no motor to drive).
BIOPATREC_CLASSES = [
    "Rest", "Open Hand", "Close Hand", "Side Grip", "Fine Grip", "Pointer", "Agree",
]

# Fraction of each 3 s period that we KEEP. Measured on the 317 clear
# contractions (plateau >= 1.5x rest) of all 20 subjects, on FILTERED data
# (ml/check_segmentation.py):
#   real onset : median 0.31 s after the 'contract' cue, 95 % by 0.69 s
#   real offset: median 3.37 s (0.37 s AFTER the 'relax' cue), 95 % by 3.79 s
# So we keep 0.75-2.55 s of the contraction and 4.00-5.25 s for rest, and the
# transitions (where the label is ambiguous) are left out of TRAINING.
# These cut points come from cue/envelope timing, not from classifier accuracy,
# so they define the labels rather than tune the model. The real hand will see
# transitions, which is why evaluate.py also tests on the continuous stream.
CONTRACTION_KEEP = (0.25, 0.85)  # 0.75 s .. 2.55 s of the 3 s contraction
REST_KEEP = (1 / 3, 0.75)        # 1.00 s .. 2.25 s of the 3 s rest (4.00-5.25 s)


def load_biopatrec_raw(subject: int) -> dict:
    """Read one subject's .mat file exactly as stored (2 kHz, all 10 movements)."""
    path = BIOPATREC_DIR / f"{subject}.mat"
    rec = sio.loadmat(path, squeeze_me=True, struct_as_record=False)["recSession"]
    return {
        "fs": int(rec.sF),
        "n_reps": int(rec.nR),
        "contraction_s": float(rec.cT),
        "rest_s": float(rec.rT),
        "movements": [str(m) for m in rec.mov],
        "tdata": np.asarray(rec.tdata, dtype=np.float64),  # (samples, channels, movements)
    }


def _to_target_fs(x: np.ndarray, fs: int) -> np.ndarray:
    """Downsample along time to TARGET_FS.

    `decimate` low-pass filters first (anti-aliasing) and then keeps every
    q-th sample. BioPatRec's hardware already low-passes at 400 Hz, below our
    new Nyquist frequency of 500 Hz, so nothing useful is lost.
    zero_phase=True avoids shifting the signal in time.
    """
    if fs == TARGET_FS:
        return x
    q = fs // TARGET_FS
    assert fs == q * TARGET_FS, f"cannot decimate {fs} Hz to {TARGET_FS} Hz by an integer factor"
    return decimate(x, q, ftype="fir", zero_phase=True, axis=0)


def _cut(x: np.ndarray, fs: int, t0: float, t1: float) -> np.ndarray:
    return x[int(round(t0 * fs)): int(round(t1 * fs))]


def load_biopatrec(subjects=range(1, 21), classes=BIOPATREC_CLASSES,
                   transform=None) -> list[Segment]:
    """BioPatRec segments at 1 kHz: one segment per (movement, repetition), plus rest.

    Timing of each movement's 18 s recording: [contract 3 s, rest 3 s] x 3.
    group = repetition index (0, 1, 2), so leave-one-repetition-out is possible.
    Rest is cut from the rest periods of the kept movements (not the wrist ones),
    which makes Rest the largest class; the evaluation handles that imbalance.

    transform: optional function (x, fs) -> x applied to each movement's whole
    continuous 18 s trace BEFORE cutting, e.g. preprocess.make_filter(1000, 50).
    """
    segments: list[Segment] = []
    for subj in subjects:
        raw = load_biopatrec_raw(subj)
        period = raw["contraction_s"] + raw["rest_s"]
        for m_idx, mov in enumerate(raw["movements"]):
            if mov not in classes:
                continue
            # Downsample and filter the whole 18 s trace first, so filter
            # start-up effects stay outside the pieces we keep.
            x = _to_target_fs(raw["tdata"][:, :, m_idx], raw["fs"])
            if transform is not None:
                x = transform(x, TARGET_FS)
            for rep in range(raw["n_reps"]):
                c0 = rep * period
                t0 = c0 + CONTRACTION_KEEP[0] * raw["contraction_s"]
                t1 = c0 + CONTRACTION_KEEP[1] * raw["contraction_s"]
                segments.append(Segment(_cut(x, TARGET_FS, t0, t1), TARGET_FS, mov, subj, rep, t0))

                if "Rest" in classes:
                    r0 = c0 + raw["contraction_s"]
                    t0 = r0 + REST_KEEP[0] * raw["rest_s"]
                    t1 = r0 + REST_KEEP[1] * raw["rest_s"]
                    segments.append(Segment(_cut(x, TARGET_FS, t0, t1), TARGET_FS, "Rest", subj, rep, t0))
    return segments


# --------------------------------------------------------------------------
# Zenodo 4-channel gestures (Toro-Ossaba et al. 2022)
# --------------------------------------------------------------------------
ZENODO_DIR = DATA_DIR / "zenodo_4ch_gestures" / "raw"
ZENODO_FS = 1000
ZENODO_MAINS_HZ = 60  # recorded in Colombia (60 Hz grid); the hum is visible at 60 Hz

# File index -> label. The dataset does not state the mapping; we assume the
# paper's Fig. 1 order. BUT file 0 sits at the noise floor for every subject
# (RMS ~0.008 vs 0.02-0.08 for the others), which looks like REST, not an
# open hand (an open hand activates the extensors). Hence the "?" label until
# we can confirm it (e.g. by asking the dataset authors).
ZENODO_CLASSES = ["Rest or Open?", "Power Grip", "Pinch Grip", "Point To", "Rock"]

# Each file is one sustained ~20 s hold: no repetitions, no rest. To test
# honestly we split it into consecutive time blocks (block = group) and drop a
# gap between blocks, so neighbouring blocks share no nearly-identical samples.
ZENODO_EDGE_TRIM_S = 1.0  # drop the first and last second of each file
ZENODO_N_BLOCKS = 5
ZENODO_GAP_S = 0.5


def load_zenodo_raw(subject: int, file_idx: int) -> np.ndarray:
    """One file as stored: (n_samples, 4), 1 kHz, already filtered and zero-mean."""
    return np.loadtxt(ZENODO_DIR / f"subject {subject}" / f"{file_idx}.txt")


def load_zenodo(subjects=range(1, 9), n_blocks=ZENODO_N_BLOCKS,
                gap_s=ZENODO_GAP_S, edge_trim_s=ZENODO_EDGE_TRIM_S,
                transform=None) -> list[Segment]:
    """Zenodo segments: each file split into `n_blocks` equal time blocks with gaps.

    transform: optional function (x, fs) -> x applied to the whole file before
    cutting. The 1 s edge trim also removes the filter's start-up transient.
    """
    segments: list[Segment] = []
    fs = ZENODO_FS
    for subj in subjects:
        for f_idx, label in enumerate(ZENODO_CLASSES):
            x = load_zenodo_raw(subj, f_idx)
            if transform is not None:
                x = transform(x, fs)
            usable0 = edge_trim_s
            usable1 = len(x) / fs - edge_trim_s
            # n blocks and (n - 1) gaps fill the usable time exactly.
            block_s = (usable1 - usable0 - (n_blocks - 1) * gap_s) / n_blocks
            for b in range(n_blocks):
                t0 = usable0 + b * (block_s + gap_s)
                segments.append(Segment(_cut(x, fs, t0, t0 + block_s), fs, label, subj, b, t0))
    return segments


# --------------------------------------------------------------------------
def summarize(segments: list[Segment]) -> str:
    """Seconds of data and number of segments per class (for a quick sanity check)."""
    labels = sorted({s.label for s in segments}, key=lambda l: [s.label for s in segments].index(l))
    lines = [f"{'class':<16}{'segments':>9}{'seconds':>10}{'s/subject':>11}"]
    n_subj = len({s.subject for s in segments})
    for lab in labels:
        segs = [s for s in segments if s.label == lab]
        sec = sum(s.duration for s in segs)
        lines.append(f"{lab:<16}{len(segs):>9}{sec:>10.1f}{sec / n_subj:>11.1f}")
    return "\n".join(lines)


if __name__ == "__main__":
    print("BioPatRec (7 classes, 1 kHz)")
    print(summarize(load_biopatrec()))
    print("\nZenodo (5 files, 1 kHz)")
    print(summarize(load_zenodo()))
