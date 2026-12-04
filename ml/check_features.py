"""Visual and numeric check of filtering, windowing and features.

Run:  .venv/bin/python -m ml.check_features
Writes PNGs to results/features/ and prints window counts.

Figures:
  1_filter.png       what the filter keeps (top) and what it removes from a
                     noisy rest recording (bottom)
  2_zc_threshold.png why ZC/SSC need a noise threshold
  3_fingerprints.png average feature values per gesture: if the rows differ,
                     a classifier can tell the gestures apart
  4_features_time.png the 20 features of one recording over time, window by window
"""

from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import sosfreqz, welch

from ml import datasets as ds
from ml import features as ft
from ml import preprocess as pp

OUT = ds.PROJECT_DIR / "results" / "features"
FS = ds.TARGET_FS


def fig_filter(path):
    sos = pp.design_filter(FS, ds.BIOPATREC_MAINS_HZ)
    f, h = sosfreqz(sos, worN=4096, fs=FS)
    raw = ds.load_biopatrec_raw(1)
    x = ds._to_target_fs(raw["tdata"][:, :, 0], raw["fs"])      # subject 1, Open Hand trace
    y = pp.make_filter(FS, ds.BIOPATREC_MAINS_HZ)(x, FS)
    rest = slice(4000, 5250)                                      # first kept rest piece
    fw, p_raw = welch(x[rest, 1], fs=FS, nperseg=500)
    _, p_flt = welch(y[rest, 1], fs=FS, nperseg=500)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7))
    axes[0].plot(f, 20 * np.log10(np.maximum(np.abs(h), 1e-6)))
    axes[0].set_ylim(-60, 5)
    axes[0].axvspan(*pp.BAND_HZ, color="green", alpha=0.1, label="kept band 20-450 Hz")
    [axes[0].axvline(h, color="red", ls="--", lw=0.8) for h in (150, 250, 350, 450)]
    axes[0].axvline(ds.BIOPATREC_MAINS_HZ, color="red", ls="--", lw=0.8, label="mains notches (50 Hz + odd harmonics)")
    axes[0].set_ylabel("gain (dB)\n0 = unchanged, -20 = 10x smaller")
    axes[0].set_title("Filter response: band-pass 20-450 Hz + notches at 50, 150, 250, 350, 450 Hz")
    axes[0].legend()
    axes[1].semilogy(fw, p_raw, label="before filter", color="grey")
    axes[1].semilogy(fw, p_flt, label="after filter", color="tab:blue")
    axes[1].set_title("Subject 1, channel 2, relaxed arm: where the noise power sits")
    axes[1].set_xlabel("frequency (Hz)")
    axes[1].set_ylabel("power")
    axes[1].legend()
    for ax in axes:
        ax.set_xlim(0, 500)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"  channel 2 rest RMS, subject 1: before {x[rest, 1].std():.4f}, after {y[rest, 1].std():.4f}")


def fig_zc_threshold(segs, path):
    ks = [0, 0.5, 1, 1.5, 2, 3]
    rest_zc, gest_zc = [], []
    for k in ks:
        d = ft.extract(segs, ft.noise_thresholds(segs, k=k))
        zc = d["X"][:, 12:16].mean(axis=1)
        r = d["y"] == "Rest"
        rest_zc.append(zc[r].mean())
        gest_zc.append(zc[~r].mean())
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ks, rest_zc, "o-", color="grey", label="Rest windows")
    ax.plot(ks, gest_zc, "o-", color="tab:red", label="Gesture windows")
    ax.axvline(ft.THRESH_K, color="green", ls="--", label=f"chosen k = {ft.THRESH_K}")
    ax.set_xlabel("threshold = k x channel's rest RMS")
    ax.set_ylabel("zero crossings per 200 ms window")
    ax.set_title("Without a threshold, noise makes ZC HIGHER at rest")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_fingerprints(d, subjects, path):
    classes = ds.BIOPATREC_CLASSES
    fig, axes = plt.subplots(1, len(subjects), figsize=(8 * len(subjects), 4.8))
    for ax, subj in zip(np.atleast_1d(axes), subjects):
        m = d["subject"] == subj
        X = d["X"][m]
        # z-score each feature over this subject's windows, so all 20 share one
        # colour scale (MAV is ~0.05 while ZC is ~40).
        Z = (X - X.mean(0)) / X.std(0)
        means = np.array([Z[d["y"][m] == c].mean(0) for c in classes])
        im = ax.imshow(means, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xticks(range(len(d["names"])), d["names"], rotation=90, fontsize=8)
        for b in (3.5, 7.5, 11.5, 15.5):
            ax.axvline(b, color="k", lw=0.8)
        ax.set_title(f"Subject {subj}: mean feature value per class (z-score)")
    fig.colorbar(im, ax=axes, label="below average  <-  0  ->  above average", shrink=0.8)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_features_time(path, subj=1, movement="Close Hand"):
    """All 20 features of one continuous 18 s recording, one value per window."""
    raw = ds.load_biopatrec_raw(subj)
    x = ds._to_target_fs(raw["tdata"][:, :, raw["movements"].index(movement)], raw["fs"])
    x = pp.make_filter(FS, ds.BIOPATREC_MAINS_HZ)(x, FS)
    thr = ft.noise_thresholds(ds.load_biopatrec([subj], transform=pp.make_filter(FS, 50)))[subj]
    w = pp.sliding_windows(x, FS)
    F = ft.window_features(w, thr)
    t = (np.arange(len(w)) * pp.STEP_MS + pp.WINDOW_MS) / 1000  # time at the END of each window
    fig, axes = plt.subplots(5, 1, figsize=(11, 10), sharex=True)
    for i, (ax, name) in enumerate(zip(axes, ft.FEATURES)):
        for c in range(4):
            ax.plot(t, F[:, i * 4 + c], lw=0.9, label=f"ch{c + 1}")
        for rep in range(3):
            ax.axvspan(rep * 6 + 0.75, rep * 6 + 2.55, color="green", alpha=0.12)
            ax.axvspan(rep * 6 + 4.0, rep * 6 + 5.25, color="grey", alpha=0.2)
        ax.set_ylabel(name)
    axes[0].legend(ncol=4, fontsize=8, loc="upper right")
    axes[-1].set_xlabel("time (s), one point per 200 ms window, every 50 ms")
    fig.suptitle(f"Subject {subj}, {movement}: the 20 features over time "
                 "(green = kept contraction, grey = kept rest)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("Filter")
    fig_filter(OUT / "1_filter.png")

    bio = ds.load_biopatrec(transform=pp.make_filter(FS, ds.BIOPATREC_MAINS_HZ))
    d = ft.extract(bio, ft.noise_thresholds(bio))
    print(f"\nBioPatRec: {d['X'].shape[0]} windows x {d['X'].shape[1]} features")
    for c in ds.BIOPATREC_CLASSES:
        n = (d["y"] == c).sum()
        print(f"  {c:<11} {n:>6} windows  ({n / 20:.0f} per subject)")
    assert np.isfinite(d["X"]).all(), "non-finite feature values"

    zen = ds.load_zenodo(transform=pp.make_filter(FS, ds.ZENODO_MAINS_HZ))
    dz = ft.extract(zen, ft.noise_thresholds(zen, rest_label="Rest or Open?"))
    print(f"\nZenodo: {dz['X'].shape[0]} windows x {dz['X'].shape[1]} features")
    for c in ds.ZENODO_CLASSES:
        n = (dz["y"] == c).sum()
        print(f"  {c:<14} {n:>6} windows  ({n / 8:.0f} per subject)")

    fig_zc_threshold(bio, OUT / "2_zc_threshold.png")
    fig_fingerprints(d, [1, 14], OUT / "3_fingerprints.png")
    fig_features_time(OUT / "4_features_time.png")
    print(f"\nPlots written to {OUT}")


if __name__ == "__main__":
    main()
