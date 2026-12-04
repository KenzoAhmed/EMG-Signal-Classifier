"""Time-domain features (Hudgins set + RMS): 5 numbers per channel per window.

For a window x[0..N-1] of one channel (N = 200 samples at 1 kHz):

  MAV  mean absolute value   = mean(|x|)                 how strong (average size of the wiggles)
  RMS  root mean square      = sqrt(mean(x^2))           how strong (weights big peaks more)
  WL   waveform length       = sum(|x[i+1] - x[i]|)      strength AND frequency together
  ZC   zero crossings        = # sign changes            roughly the signal's frequency
  SSC  slope sign changes    = # peaks and valleys       frequency / complexity

ZC and SSC use an amplitude threshold. Without it, tiny noise wiggles around
zero would count as crossings and ZC would be high at REST, the opposite of
what we want. A crossing / slope change only counts if the jump is at least
`thr`. The threshold is set per channel from that channel's rest noise
(`noise_thresholds`), the way the STM32 would calibrate at power-on from a
few seconds of relaxed arm.

4 channels x 5 features = 20 numbers per window; that vector is all the
classifier ever sees. Each feature costs a handful of operations per sample,
so all of them together take well under 0.1 ms per window on the STM32F446.
"""

from __future__ import annotations

import numpy as np

from ml.datasets import Segment
from ml.preprocess import STEP_MS, WINDOW_MS, sliding_windows

FEATURES = ["MAV", "RMS", "WL", "ZC", "SSC"]

# Threshold = THRESH_K x the channel's rest RMS. Measured on BioPatRec (all
# 20 subjects, filtered with mains + harmonic notches), average ZC per window
# and how well ZC alone separates rest from gestures (AUC: 0.5 = useless,
# 1 = perfect, < 0.5 = backwards):
#   k = 0 : rest 81, gesture 72, AUC 0.17  -> noise makes ZC HIGHER at rest
#   k = 1 : rest 44, gesture 60, AUC 0.91
#   k = 2 : rest 13, gesture 43, AUC 0.98  <- chosen
#   k = 3 : rest  3, gesture 30, AUC 0.99  (barely better, fewer counts left)
# Honesty note: k was picked on the same 20 subjects that are later tested.
# The audit measured the effect: LDA accuracy is flat over k = 1.5-3
# (89.0 / 89.3 / 88.7 %), and choosing k inside nested CV instead gives 88.4 %,
# so fixing k = 2 in advance is worth at most ~1 point of optimism.
# Re-check this once your own sensor data exists (ml/check_features.py).
THRESH_K = 2.0


def feature_names(n_channels: int = 4) -> list[str]:
    """Column names in the order `window_features` returns them: MAV_ch1..ch4, RMS_ch1.., ..."""
    return [f"{f}_ch{c + 1}" for f in FEATURES for c in range(n_channels)]


def window_features(w: np.ndarray, thr: np.ndarray | float = 0.0) -> np.ndarray:
    """Features of a batch of windows.

    w   : (n_windows, N, n_channels)
    thr : ZC/SSC threshold, scalar or one value per channel
    returns (n_windows, 5 * n_channels), grouped by feature (see feature_names)
    """
    thr = np.broadcast_to(np.asarray(thr, dtype=float), (w.shape[2],))
    d = np.diff(w, axis=1)                          # x[i+1] - x[i]
    mav = np.mean(np.abs(w), axis=1)
    rms = np.sqrt(np.mean(w ** 2, axis=1))
    wl = np.sum(np.abs(d), axis=1)
    # ZC: neighbours have opposite sign AND the jump between them is big enough.
    zc = np.sum((w[:, :-1] * w[:, 1:] < 0) & (np.abs(d) >= thr), axis=1)
    # SSC: x[i] is a local peak or valley (slopes on both sides have opposite
    # sign) AND at least one of the two slopes is big enough.
    left, right = d[:, :-1], d[:, 1:]               # x[i]-x[i-1], x[i+1]-x[i]
    ssc = np.sum((left * right < 0) & ((np.abs(left) >= thr) | (np.abs(right) >= thr)), axis=1)
    return np.hstack([mav, rms, wl, zc, ssc]).astype(float)


def noise_thresholds(segments: list[Segment], rest_label: str = "Rest",
                     k: float = THRESH_K) -> dict[int, np.ndarray]:
    """Per-subject, per-channel ZC/SSC threshold = k x RMS of that subject's rest data.

    Pass ONLY training segments here. Computing it from test data would let
    the test set influence the features (a small but real leak).
    """
    out: dict[int, np.ndarray] = {}
    for subj in sorted({s.subject for s in segments}):
        rest = [s.signal for s in segments if s.subject == subj and s.label == rest_label]
        if not rest:
            raise ValueError(f"subject {subj}: no '{rest_label}' segments to estimate noise from")
        out[subj] = k * np.sqrt(np.mean(np.vstack(rest) ** 2, axis=0))
    return out


def extract(segments: list[Segment], thresholds: dict[int, np.ndarray] | None = None,
            window_ms: int = WINDOW_MS, step_ms: int = STEP_MS):
    """Window every segment and compute its features.

    Windows are cut INSIDE each segment, so no window ever mixes two labels or
    two repetitions. Returns a dict of aligned arrays, one row per window:
        X       (n, 20) features
        y       class name
        subject subject number
        group   repetition / time block (for honest train/test splits)
        seg     index of the segment the window came from (windows of one
                segment are consecutive in time; used later for majority voting)
    """
    X, y, subject, group, seg = [], [], [], [], []
    for i, s in enumerate(segments):
        w = sliding_windows(s.signal, s.fs, window_ms, step_ms)
        if len(w) == 0:
            continue
        thr = thresholds[s.subject] if thresholds is not None else 0.0
        X.append(window_features(w, thr))
        n = len(w)
        y += [s.label] * n
        subject += [s.subject] * n
        group += [s.group] * n
        seg += [i] * n
    return {
        "X": np.vstack(X),
        "y": np.array(y),
        "subject": np.array(subject),
        "group": np.array(group),
        "seg": np.array(seg),
        "names": feature_names(segments[0].signal.shape[1]),
    }
