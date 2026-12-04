"""Controller testbench: does the control layer make classifier errors harmless?

Run:  .venv/bin/python -m sim.evaluate_controller
Writes results/sim/controller_metrics.md, controller_metrics.csv and timeline.png.

For each of the 20 BioPatRec subjects: train the LDA on repetitions 1-2,
replay repetition 3 (never seen in training) as a 60 s usage session
(sim/stream.py: open, grasp, relax, open, grasp another way, ...), and drive
the hand's 5 DOF with each pipeline. No physics is needed for these metrics:
they use the commanded DOF positions (rate-limited like motors).

Metrics (a "pose reached" means every DOF within 0.2 of the pose):
  grip reached        % of grasp contractions where the hand reaches the asked
                      grip by the end of the 3 s contraction
  grip kept at rest   % of grasp contractions whose grip is still held at the
                      end of the following 3 s rest (the user relaxed while
                      holding: a prosthesis must not drop the object)
  open reached        % of Open contractions that end with the hand open
  time to grip (s)    median time from the cue until the asked grip is reached
  unintended moves/min  motor-motion episodes that start while the user is
                      relaxed (rest phase, after 0.5 s for the relax reaction)
                      per minute of rest: twitches, drops, wrong grips
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from scipy.signal import sosfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml import datasets as ds
from ml import features as ft
from ml import preprocess as pp
from ml.evaluate import training_set
from ml.export_lda import fold_scaler
from sim.controller import DirectController, GripController, OnlineClassifier
from sim.poses import DOF_NAMES, pose
from sim.stream import ReplayStream

OUT = ds.PROJECT_DIR / "results" / "sim"
FS = ds.TARGET_FS
TOL = 0.2
GRACE_S = 0.5

PIPELINES = {
    # name: (controller class, votes, reject_below)
    "A. direct, no vote (old plan)": (DirectController, 1, None),
    "B. direct, vote 3": (DirectController, 3, None),
    "C. grip state machine, vote 3": (GripController, 3, None),
    "D. state machine, vote 3, reject < 0.90": (GripController, 3, 0.90),
    "E. state machine, vote 3, reject < 0.99": (GripController, 3, 0.99),
}


def train_subject_model(subject: int, train_reps=(0, 1)):
    """LDA trained exactly like evaluate.py, on the given repetitions only."""
    sos = pp.design_filter(FS, ds.BIOPATREC_MAINS_HZ)
    segs = [s for s in ds.load_biopatrec([subject], transform=pp.make_filter(FS, ds.BIOPATREC_MAINS_HZ))
            if s.group in train_reps]
    thr, X, y, _, _ = training_set(segs, "Rest")
    model = Pipeline([("scale", StandardScaler()), ("clf", LinearDiscriminantAnalysis())]).fit(X, y)
    W, b = fold_scaler(model, ds.BIOPATREC_CLASSES)
    return W, b, thr[subject], sos


def run_session(stream: ReplayStream, model, controller_cls, votes, reject):
    W, b, thr, sos = model
    clf = OnlineClassifier(W, b, ds.BIOPATREC_CLASSES, thr, sos, votes=votes, reject_below=reject)
    ctl = controller_cls()
    rows = []
    for x, y in stream.chunks():
        for idx, raw, conf, voted in clf.push(x):
            pos = ctl.update(voted)
            rows.append({"t": (idx + 1) / FS, "true": stream.y[idx], "raw": raw, "conf": conf,
                         "voted": voted, **dict(zip(DOF_NAMES, pos))})
    return pd.DataFrame(rows)


def session_metrics(log: pd.DataFrame, stream: ReplayStream):
    P = log[DOF_NAMES].to_numpy()
    t = log.t.to_numpy()
    moving = np.r_[False, np.any(np.abs(np.diff(P, axis=0)) > 1e-6, axis=1)]
    cT = stream.contraction_s
    out = {"grip reached": [], "grip kept at rest": [], "open reached": [], "time to grip": []}
    rest_minutes, unintended = 0.0, 0
    for t0, mov in stream.segments:
        target = pose(mov)
        near = np.all(np.abs(P - target) <= TOL, axis=1)
        in_c = (t >= t0) & (t < t0 + cT)
        end_c = np.flatnonzero(in_c)[-1]
        end_r = np.flatnonzero((t >= t0) & (t < t0 + 2 * cT))[-1]
        if mov == "Open Hand":
            out["open reached"].append(near[end_c])
        else:
            out["grip reached"].append(near[end_c])
            out["grip kept at rest"].append(near[end_r])
            hit = np.flatnonzero(in_c & near)
            out["time to grip"].append(t[hit[0]] - t0 if hit.size else np.nan)
        rest = (t >= t0 + cT + GRACE_S) & (t < t0 + 2 * cT)
        rest_minutes += rest.sum() * pp.STEP_MS / 1000 / 60
        starts = moving & ~np.r_[False, moving[:-1]]   # first step of a motion episode
        unintended += int((starts & rest).sum())
    m = {k: float(np.nanmean(v)) * 100 if k != "time to grip" else float(np.nanmedian(v))
         for k, v in out.items()}
    m["unintended moves/min"] = unintended / rest_minutes
    return m


def _subject(subject):
    stream = ReplayStream(subject)
    model = train_subject_model(subject)
    # Sanity check: the online classifier equals the batch pipeline (no vote).
    W, b, thr, sos = model
    y = sosfilt(sos, stream.x, axis=0)
    batch = np.argmax(ft.window_features(pp.sliding_windows(y, FS), thr) @ W.T + b, axis=1)
    online = run_session(stream, model, DirectController, 1, None)
    assert (np.array(ds.BIOPATREC_CLASSES)[batch] == online.raw.to_numpy()).all()
    rows, logs = [], {}
    for name, (cls, votes, reject) in PIPELINES.items():
        log = run_session(stream, model, cls, votes, reject)
        logs[name] = log
        rows.append({"subject": subject, "pipeline": name, **session_metrics(log, stream)})
    return rows, (logs if subject in (1, 13) else None)


def fig_timeline(logs, stream, subject, path):
    names = [n for n in PIPELINES if n.startswith(("A.", "D."))]
    fig, axes = plt.subplots(1 + len(names), 1, figsize=(15, 9), sharex=True,
                             gridspec_kw={"height_ratios": [1.3] + [1] * len(names)})
    classes = ds.BIOPATREC_CLASSES
    ax = axes[0]
    log = logs[names[-1]]
    ax.plot(log.t, [classes.index(c) for c in log.true], color="k", lw=2, label="asked (cue)")
    ax.plot(log.t, [classes.index(c) for c in log.raw], ".", ms=3, color="tab:red", alpha=0.6,
            label="raw LDA decision")
    ax.plot(log.t, [classes.index(c) for c in log.voted], color="tab:blue", lw=1, label=f"after {names[-1][3:]}")
    ax.set_yticks(range(len(classes)), classes, fontsize=8)
    ax.legend(fontsize=8, loc="upper right", ncol=3)
    ax.set_title(f"Subject {subject}, held-out repetition replayed as a usage session")
    for ax, name in zip(axes[1:], names):
        lg = logs[name]
        for dname in DOF_NAMES:
            ax.plot(lg.t, lg[dname], lw=1.2, label=dname)
        ax.set_ylabel("DOF (0 open, 1 bent)", fontsize=8)
        ax.set_title(name, fontsize=10)
        ax.set_ylim(-0.05, 1.05)
    axes[1].legend(fontsize=8, ncol=5, loc="upper right")
    for ax in axes:
        for t0, mov in stream.segments:
            ax.axvspan(t0, t0 + stream.contraction_s, color="green", alpha=0.07)
    axes[-1].set_xlabel("time (s); green = contraction asked, white = relax")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = Parallel(n_jobs=-1)(delayed(_subject)(s) for s in range(1, 21))
    df = pd.DataFrame([r for rows, _ in res for r in rows])
    df.to_csv(OUT / "controller_metrics.csv", index=False)
    cols = ["grip reached", "grip kept at rest", "open reached", "time to grip",
            "unintended moves/min"]
    mean = df.groupby("pipeline", sort=False)[cols].mean()
    worst = df.groupby("pipeline", sort=False)[cols].agg(
        lambda c: c.max() if c.name in ("time to grip", "unintended moves/min") else c.min())
    for s, (rows, logs) in zip(range(1, 21), res):
        if logs:
            fig_timeline(logs, ReplayStream(s), s, OUT / f"timeline_subject{s}.png")
    lines = ["# Controller testbench (BioPatRec replay, 20 subjects)", "",
             "Model per subject trained on repetitions 1-2; repetition 3 replayed as a 60 s session "
             "(open, grasp, relax ...). See sim/evaluate_controller.py for the metric definitions.",
             "", "## Mean over subjects", "", table(mean), "",
             "## Worst subject (min for %, max for time and unintended moves)", "", table(worst), ""]
    (OUT / "controller_metrics.md").write_text("\n".join(lines))
    print(mean.round(2).to_string())
    print("\nworst subject:\n" + worst.round(2).to_string())


def table(d: pd.DataFrame) -> str:
    d = d.round(2).reset_index()
    lines = ["| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
