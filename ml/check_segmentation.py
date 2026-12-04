"""Visual and numeric check of how datasets.py cuts the recordings.

Run:  .venv/bin/python -m ml.check_segmentation
Writes PNGs to results/segmentation/ and prints onset/offset statistics.

What to look at in the plots:
  * green bands (kept contraction) should sit on the flat top of the envelope,
  * grey bands (kept rest) should sit on the flat floor,
  * no band should touch a rising or falling edge.
"""

from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")  # write files, no window
import matplotlib.pyplot as plt

from ml import datasets as ds
from ml import preprocess as pp

# Envelopes are measured on FILTERED data (band-pass + mains notches), the
# same signal the classifier sees; raw data would let channel-2 hum inflate
# the rest level (audit finding m7).
FILTER = pp.make_filter(ds.TARGET_FS, ds.BIOPATREC_MAINS_HZ)

OUT = ds.PROJECT_DIR / "results" / "segmentation"
CH_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]


def envelope(x: np.ndarray, fs: int, win_s: float = 0.05) -> np.ndarray:
    """Moving RMS per channel (50 ms window). Shape stays (n_samples, n_channels)."""
    n = max(1, int(win_s * fs))
    kernel = np.ones(n) / n
    return np.sqrt(np.apply_along_axis(lambda c: np.convolve(c ** 2, kernel, mode="same"), 0, x))


# --------------------------------------------------------------------------
# BioPatRec
# --------------------------------------------------------------------------
GESTURES = [c for c in ds.BIOPATREC_CLASSES if c != "Rest"]


def biopatrec_timing(subjects=range(1, 21)):
    """For every contraction, find when the subject really started and stopped.

    Activation = 200 ms RMS envelope of each channel divided by that channel's
    own rest level, averaged over channels ("how many times above rest").
    Normalising matters: channel 2 has a high noise floor that would otherwise
    hide weak contractions. Threshold = halfway between rest (1.0) and the
    contraction plateau, and a crossing must last 200 ms to count, so a single
    spike or dip is ignored. Times are relative to the 'contract' cue.
    """
    fs = ds.TARGET_FS
    hold = int(0.2 * fs)

    def first_sustained(mask: np.ndarray) -> int | None:
        run = np.convolve(mask.astype(int), np.ones(hold, int), mode="valid")
        idx = np.flatnonzero(run == hold)
        return int(idx[0]) if idx.size else None

    rows = []
    for subj in subjects:
        raw = ds.load_biopatrec_raw(subj)
        cT, rT = raw["contraction_s"], raw["rest_s"]
        for m_idx, mov in enumerate(raw["movements"]):
            if mov not in GESTURES:
                continue
            x = FILTER(ds._to_target_fs(raw["tdata"][:, :, m_idx], raw["fs"]), ds.TARGET_FS)
            env = envelope(x, fs, win_s=0.2)
            for rep in range(raw["n_reps"]):
                c0 = rep * (cT + rT)
                rest_lvl = np.median(ds._cut(env, fs, c0 + cT + ds.REST_KEEP[0] * rT,
                                              c0 + cT + ds.REST_KEEP[1] * rT), axis=0)
                act = (env / rest_lvl).mean(axis=1)
                plateau = np.median(ds._cut(act, fs, c0 + ds.CONTRACTION_KEEP[0] * cT,
                                             c0 + ds.CONTRACTION_KEEP[1] * cT))
                thr = 1.0 + 0.5 * (plateau - 1.0)
                a = max(0.0, c0 - 1.0)
                i = first_sustained(ds._cut(act, fs, a, c0 + 2.0) > thr)
                onset = a + i / fs - c0 if i is not None else np.nan
                i = first_sustained(ds._cut(act, fs, c0 + 1.0, c0 + cT + rT) < thr)
                offset = 1.0 + i / fs if i is not None else np.nan
                rows.append(dict(subject=subj, movement=mov, rep=rep, onset=onset,
                                 offset=offset, snr=plateau))
    return rows


def plot_biopatrec_subject(subj: int, path):
    raw = ds.load_biopatrec_raw(subj)
    fs = ds.TARGET_FS
    segs = [s for s in ds.load_biopatrec([subj]) if s.subject == subj]
    fig, axes = plt.subplots(len(GESTURES), 1, figsize=(12, 2.0 * len(GESTURES)), sharex=True)
    for ax, mov in zip(axes, GESTURES):
        m_idx = raw["movements"].index(mov)
        x = FILTER(ds._to_target_fs(raw["tdata"][:, :, m_idx], raw["fs"]), ds.TARGET_FS)
        env = envelope(x, fs)
        t = np.arange(len(x)) / fs
        for c in range(env.shape[1]):
            ax.plot(t, env[:, c], lw=0.8, color=CH_COLORS[c], label=f"ch{c + 1}")
        # Kept pieces. Rest segments come from every movement's recording, so
        # we only shade the rest pieces cut from THIS movement's trace.
        reps_here = [s for s in segs if s.label == mov]
        for s in reps_here:
            ax.axvspan(s.t_start, s.t_start + s.duration, color="green", alpha=0.15)
        for rep in range(raw["n_reps"]):
            r0 = rep * 6 + 3
            ax.axvspan(r0 + ds.REST_KEEP[0] * 3, r0 + ds.REST_KEEP[1] * 3, color="grey", alpha=0.25)
            ax.axvline(rep * 6, color="k", ls=":", lw=0.8)  # cue: start contracting
            ax.axvline(rep * 6 + 3, color="k", ls="--", lw=0.8)  # cue: relax
        ax.set_ylabel(mov, rotation=0, ha="right", va="center")
    axes[0].legend(ncol=4, loc="upper right", fontsize=8)
    axes[-1].set_xlabel("time (s)   dotted = 'contract' cue, dashed = 'relax' cue, "
                        "green = kept contraction, grey = kept rest")
    fig.suptitle(f"BioPatRec subject {subj}: 50 ms RMS envelope per channel")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_timing_hist(rows, path):
    on = np.array([r["onset"] for r in rows])
    off = np.array([r["offset"] for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    axes[0].hist(on[~np.isnan(on)], bins=40, color="tab:blue")
    axes[0].axvline(ds.CONTRACTION_KEEP[0] * 3, color="green", label="kept contraction starts")
    axes[0].set_title("Real onset relative to 'contract' cue (s)")
    axes[1].hist(off[~np.isnan(off)], bins=40, color="tab:orange")
    axes[1].axvline(ds.CONTRACTION_KEEP[1] * 3, color="green", label="kept contraction ends")
    axes[1].axvline(3 + ds.REST_KEEP[0] * 3, color="grey", label="kept rest starts")
    axes[1].set_title("Real offset relative to 'contract' cue (s)")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------
# Zenodo
# --------------------------------------------------------------------------
def plot_zenodo(path):
    segs = ds.load_zenodo()
    fig, axes = plt.subplots(8, 5, figsize=(16, 14), sharey=True)
    for s_i, subj in enumerate(range(1, 9)):
        for f_idx, label in enumerate(ds.ZENODO_CLASSES):
            ax = axes[s_i, f_idx]
            x = ds.load_zenodo_raw(subj, f_idx)
            env = envelope(x, ds.ZENODO_FS)
            t = np.arange(len(x)) / ds.ZENODO_FS
            for c in range(env.shape[1]):
                ax.plot(t, env[:, c], lw=0.5, color=CH_COLORS[c])
            for s in segs:
                if s.subject == subj and s.label == label:
                    ax.axvspan(s.t_start, s.t_start + s.duration, color="green", alpha=0.15)
            if s_i == 0:
                ax.set_title(f"file {f_idx}: {label}", fontsize=9)
            if f_idx == 0:
                ax.set_ylabel(f"subj {subj}")
    fig.suptitle("Zenodo: RMS envelope per channel; green = the 5 time blocks kept (gaps between)")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    rows = biopatrec_timing()
    snr = np.array([r["snr"] for r in rows])
    # Timing is only meaningful where there is a clear edge to detect.
    strong = [r for r in rows if r["snr"] >= 1.5]
    on = np.array([r["onset"] for r in strong])
    off = np.array([r["offset"] for r in strong])
    c_start, c_end = (k * 3 for k in ds.CONTRACTION_KEEP)
    r_start = 3 + ds.REST_KEEP[0] * 3
    r_end = 3 + ds.REST_KEEP[1] * 3

    print(f"BioPatRec: {len(rows)} contractions (20 subjects x 6 gestures x 3 reps); "
          f"timing below uses the {len(strong)} with plateau >= 1.5x rest")
    print(f"  onset  after cue: median {np.nanmedian(on):.2f} s, 95th pct {np.nanpercentile(on, 95):.2f} s, "
          f"max {np.nanmax(on):.2f} s, not found {np.isnan(on).sum()}")
    print(f"  offset after cue: median {np.nanmedian(off):.2f} s, 95th pct {np.nanpercentile(off, 95):.2f} s, "
          f"max {np.nanmax(off):.2f} s, not found {np.isnan(off).sum()}")
    print(f"  kept contraction = {c_start:.2f}-{c_end:.2f} s; kept rest = {r_start:.2f}-{r_end:.2f} s")
    print(f"  onset later than kept start ({c_start:.2f} s): {(on > c_start).sum()} contractions")
    print(f"  offset earlier than kept end ({c_end:.2f} s): {(off < c_end).sum()}")
    print(f"  offset later than kept rest start ({r_start:.2f} s): {(off > r_start).sum()}")
    print(f"  contraction plateau, in multiples of rest level: median {np.median(snr):.1f}, "
          f"min {snr.min():.2f}")
    weak = [r for r in rows if r["snr"] < 1.5]
    print(f"  weak contractions (plateau < 1.5x rest): {len(weak)} of {len(rows)}")
    by_subj: dict[int, list[str]] = {}
    for r in weak:
        by_subj.setdefault(r["subject"], []).append(f"{r['movement']} r{r['rep']}")
    for subj, items in sorted(by_subj.items()):
        print(f"    subject {subj:>2}: {', '.join(items)}")

    plot_timing_hist(strong, OUT / "biopatrec_timing.png")
    # Subject 1 plus the subject with the latest offsets, to see the worst case.
    late = max(range(1, 21), key=lambda s: np.nanmax([r["offset"] for r in rows if r["subject"] == s]))
    for subj in sorted({1, late}):
        plot_biopatrec_subject(subj, OUT / f"biopatrec_subject{subj}.png")
    plot_zenodo(OUT / "zenodo_all.png")
    print(f"\nPlots written to {OUT}  (latest-offset subject: {late})")


if __name__ == "__main__":
    main()
