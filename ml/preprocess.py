"""Filtering and windowing.

Filtering
    * Band-pass 20-450 Hz. Surface EMG lives roughly between 20 and 450 Hz.
      Below 20 Hz is mostly motion artefact (cable and skin movement); above
      450 Hz is mostly amplifier noise. The upper edge is capped below the
      Nyquist frequency (fs / 2), the highest frequency a sampled signal can hold.
    * Notches at the mains frequency (50 Hz in Egypt and Sweden, 60 Hz in
      Colombia) AND its odd harmonics up to Nyquist (50, 150, 250, 350, 450 Hz;
      60, 180, 300, 420 Hz). The 450 Hz notch looks redundant because the
      band-pass edge is there, but the edge is only -3 dB: subject 14 channel 2
      keeps a strong 450 Hz hum, and dropping that notch halves its
      contraction/rest contrast (6.8 -> 3.1). So it stays (checked after audit m4).
      Power lines couple into the electrode cables; the hum is not a pure tone
      but has strong odd harmonics. BioPatRec channel 2 carries 41 % of its rest
      power at 50 Hz alone, with equally tall peaks at 150-450 Hz. Notching the
      harmonics too raised channel 2's contraction/rest contrast from 6.1 to 14.9
      (subject 1) and from 1.6 to 6.3 (subject 14); clean channels barely change.
      Cost: one extra biquad per harmonic, trivial on the STM32.

    The filters are CAUSAL (they only use past samples), exactly like the
    filter the STM32 will run sample by sample. A zero-phase filter (filtfilt)
    looks cleaner offline but needs future samples, so it would make the
    offline results slightly better than what the hand can really achieve.

    Filter the CONTINUOUS recording before cutting it into segments: a causal
    filter needs ~100 ms to settle, and that start-up transient must not land
    inside the data we keep (see `make_filter` and the loaders' `transform`).

Windowing
    The classifier never sees raw samples. It sees one 200 ms window at a
    time, and a new window starts every 50 ms (so neighbouring windows overlap
    by 150 ms). One window -> one feature vector -> one decision. On the hand
    that means a new decision every 50 ms, each based on the last 200 ms.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, tf2sos

BAND_HZ = (20.0, 450.0)
NOTCH_Q = 30.0          # quality factor: notch width = f0 / Q (1.7 Hz at 50 Hz, 15 Hz at 450 Hz)
BUTTER_ORDER = 4        # per edge; a 4th-order Butterworth is a common, gentle choice

WINDOW_MS = 200
STEP_MS = 50


def design_filter(fs: int, mains_hz: float | None = 50.0, harmonics: bool = True,
                  band=BAND_HZ, order=BUTTER_ORDER, notch_q=NOTCH_Q) -> np.ndarray:
    """Return the whole filter chain as second-order sections (SOS).

    SOS = a cascade of small 2nd-order filters ("biquads"). It is numerically
    safer than one big polynomial and it is exactly the form CMSIS-DSP's
    arm_biquad_cascade_df1_f32 runs on the STM32, so these coefficients can be
    exported as they are.
    """
    low, high = band
    high = min(high, 0.45 * fs)  # stay safely below Nyquist
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    if mains_hz:
        # 1st, 3rd, 5th ... multiple, staying just below Nyquist.
        n_max = 1 if not harmonics else int((0.5 * fs - 1) // mains_hz)
        for n in range(1, n_max + 1, 2):
            b, a = iirnotch(n * mains_hz, notch_q, fs=fs)
            sos = np.vstack([sos, tf2sos(b, a)])
    return sos


def make_filter(fs: int, mains_hz: float | None = 50.0, **kwargs):
    """A function x -> filtered x, to pass to a loader as `transform=`."""
    sos = design_filter(fs, mains_hz, **kwargs)

    def apply(x: np.ndarray, x_fs: int) -> np.ndarray:
        assert x_fs == fs, f"filter designed for {fs} Hz, got {x_fs} Hz"
        return sosfilt(sos, x, axis=0)

    return apply


def sliding_windows(x: np.ndarray, fs: int, window_ms: int = WINDOW_MS,
                    step_ms: int = STEP_MS) -> np.ndarray:
    """Cut a (n_samples, n_channels) signal into windows.

    Returns shape (n_windows, window_len, n_channels). Only whole windows are
    kept; a segment shorter than one window gives zero windows.
    The result is a *view* into x (no copy), so it is cheap even when windows overlap.
    """
    win = int(window_ms * fs / 1000)
    step = int(step_ms * fs / 1000)
    if len(x) < win:
        return np.empty((0, win, x.shape[1]), dtype=x.dtype)
    v = np.lib.stride_tricks.sliding_window_view(x, win, axis=0)  # (n_samples-win+1, ch, win)
    return v[::step].transpose(0, 2, 1)
