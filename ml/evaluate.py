"""Train and evaluate the gesture classifiers honestly.

Run:  .venv/bin/python -m ml.evaluate            (full run, ~15 min on 20 cores)
      .venv/bin/python -m ml.evaluate --quick    (4 + 3 subjects, for testing the code)
Writes everything to results/evaluation/ (summary.md is the place to start).

THE RULE THAT MATTERS MOST: test data must never influence training.
Neighbouring windows overlap by 150 ms and look almost identical. If windows
of one contraction land in both the training and the test set, the classifier
is tested on data it has practically seen, and the score is inflated (the
Zenodo paper's 99 %). So we split by whole repetitions / time blocks /
subjects, never by individual windows, and everything learned from data
(ZC/SSC thresholds, feature scaling, hyperparameters) is learned from the
training part only.

Protocols
  within-subject, BioPatRec : train on 2 repetitions, test on the 3rd, x3
                              (leave-one-repetition-out). The real hand is
                              trained on its user, so this is the main result.
      - "trimmed" test : only the steady middle of each contraction / rest
                         (same pieces as training). Offline, steady-state.
      - "stream" test  : EVERY window of the held-out repetition, transitions
                         included, exactly as the hand would see it. Labelled
                         by the cue; a 0.5 s reaction-time grace after each
                         cue is also reported. Used to choose the vote length.
  within-subject, Zenodo    : train on 4 time blocks, test on the 5th, x5
                              (an upper bound: all blocks are one 20 s hold),
                              plus "train early, test late" (blocks 0-1 -> 4).
  cross-subject, BioPatRec  : train on 19 people, test on the 20th, x20
                              (leave-one-subject-out). Shows why per-user
                              training is needed. The test person's first
                              rest period is used only to calibrate the ZC/SSC
                              threshold (like a power-on calibration); the
                              test uses their repetitions 2 and 3.

Models (all as  StandardScaler -> classifier, scaler fitted on training data)
  Chance        always predicts one class; balanced accuracy = 1 / n_classes
  LDA           the baseline; one weight per feature per class
  Shrinkage LDA LDA with a regularised covariance (better with little data)
  Linear SVM    another linear model, max-margin instead of Gaussian classes
  RBF SVM       non-linear; stores support vectors (costs flash on the MCU)
  kNN           non-linear; stores ALL training windows (heavy on the MCU)
Hyperparameters (SVM C and gamma, kNN k) are chosen by an inner
cross-validation inside the training data only ("nested CV").

Metrics
  Balanced accuracy = mean of per-class recall. Rest has ~4x more test windows
  than each gesture; plain accuracy would reward predicting Rest.
  Macro-F1, confusion matrices, mean +- std over subjects (std with ddof=1).
  Model-vs-LDA: paired Wilcoxon over subjects, Holm-corrected for the 4
  comparisons made per protocol.
"""

from __future__ import annotations

import argparse
import itertools
import subprocess
import time
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from ml import datasets as ds
from ml import features as ft
from ml import preprocess as pp

OUT = ds.PROJECT_DIR / "results" / "evaluation"
FS = ds.TARGET_FS

# name -> (classifier, hyperparameter grid searched by inner CV). The grids
# are wide on purpose: if the chosen value sits on the edge of its grid, the
# best value may lie outside it (see summary.md "Chosen hyperparameters").
MODELS = {
    "Chance": (DummyClassifier(strategy="most_frequent"), {}),
    "LDA": (LinearDiscriminantAnalysis(), {}),
    "Shrinkage LDA": (LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"), {}),
    "Linear SVM": (LinearSVC(dual="auto", max_iter=20000),
                   {"clf__C": [0.001, 0.01, 0.1, 1, 10, 100]}),
    "RBF SVM": (SVC(kernel="rbf"), {"clf__C": [0.1, 1, 10, 100, 1000],
                                    "clf__gamma": [1e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3]}),
    "kNN": (KNeighborsClassifier(), {"clf__n_neighbors": [1, 3, 5, 9, 15, 25, 50, 100, 200, 300]}),
}
MODEL_NAMES = list(MODELS)
VOTE_N = [1, 3, 5, 7, 9]
WINDOWS_MS = [100, 150, 200, 250, 300]
GRACE_S = 0.5          # reaction-time allowance after each cue in the stream test
STREAM_WARMUP_S = 0.5  # vote history before the cue (outside every training piece)


def controller_delay_ms(window_ms=pp.WINDOW_MS, step_ms=pp.STEP_MS, votes=1):
    """Average delay the classifier adds (Farrell & Weir 2007): half a window
    + half a step, plus half the vote span. Recommended total: 100-125 ms."""
    return window_ms / 2 + step_ms / 2 + (votes - 1) * step_ms / 2


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------
def balance_index(y: np.ndarray) -> np.ndarray:
    """Indices that cut over-represented classes (Rest) down to the median class size.

    Evenly spaced rather than random, so the kept Rest windows still come from
    every repetition and every movement's rest period. Applied to TRAINING data
    only; the test set is left as it is (balanced accuracy handles it).
    """
    classes, counts = np.unique(y, return_counts=True)
    target = int(np.median(counts))
    keep = []
    for c, n in zip(classes, counts):
        idx = np.flatnonzero(y == c)
        if n > 1.2 * target:
            idx = idx[np.linspace(0, n - 1, target).round().astype(int)]
        keep.append(idx)
    return np.sort(np.concatenate(keep))


def channel_columns(channels, n_channels: int = 4) -> np.ndarray:
    """Feature columns belonging to the given channels (0-based)."""
    return np.array([f * n_channels + c for f in range(len(ft.FEATURES)) for c in channels])


def fit_model(name, Xtr, ytr, gtr, inner_cv):
    """Fit one model, with a nested hyperparameter search if it has a grid."""
    clf, grid = MODELS[name]
    pipe = Pipeline([("scale", StandardScaler()), ("clf", clf)])
    if grid:
        search = GridSearchCV(pipe, grid, cv=inner_cv, scoring="balanced_accuracy", n_jobs=1)
        search.fit(Xtr, ytr, groups=gtr)
        model, params = search.best_estimator_, search.best_params_
    else:
        model, params = pipe.fit(Xtr, ytr), {}
    info = {k.replace("clf__", ""): v for k, v in params.items()}
    if name == "RBF SVM":
        info["n_support_vectors"] = int(model.named_steps["clf"].n_support_.sum())
    if name == "kNN":
        info["n_stored_windows"] = len(ytr)
    return model, info


def training_set(train_segs, rest_label, window_ms=pp.WINDOW_MS, channels=(0, 1, 2, 3),
                 calib_segs=()):
    """Thresholds, balanced training features and CV groups from training segments.

    calib_segs: extra rest segments of the TEST subject used only to set their
    ZC/SSC threshold (cross-subject protocol).
    """
    thr = ft.noise_thresholds(list(train_segs) + list(calib_segs), rest_label)
    d = ft.extract(train_segs, thr, window_ms)
    keep = balance_index(d["y"])
    cols = channel_columns(channels)
    one_subject = d["subject"].min() == d["subject"].max()
    groups = (d["group"] if one_subject else d["subject"])[keep]
    return thr, d["X"][keep][:, cols], d["y"][keep], groups, cols


def evaluate_split(train_segs, test_segs, rest_label, models, inner_cv,
                   window_ms=pp.WINDOW_MS, channels=(0, 1, 2, 3), calib_segs=()):
    """One train/test split -> predictions for every model."""
    thr, Xtr, ytr, gtr, cols = training_set(train_segs, rest_label, window_ms, channels, calib_segs)
    dte = ft.extract(test_segs, thr, window_ms)
    out = {}
    for name in models:
        model, info = fit_model(name, Xtr, ytr, gtr, inner_cv)
        out[name] = (model.predict(dte["X"][:, cols]), info)
    return dte, out


def prediction_frame(dte, out, **tags) -> pd.DataFrame:
    frames = []
    for name, (pred, _) in out.items():
        frames.append(pd.DataFrame({
            **tags, "model": name, "subject": dte["subject"], "group": dte["group"],
            "seg": dte["seg"], "y_true": dte["y"], "y_pred": pred,
        }))
    return pd.concat(frames, ignore_index=True)


def info_rows(out, **tags):
    return [{**tags, "model": name, **info} for name, (_, info) in out.items() if info]


# --------------------------------------------------------------------------
# Protocols (each runs one subject per CPU core)
# --------------------------------------------------------------------------
def _within_one(subject, segs, rest_label, models, window_ms, channels, protocol, splits):
    segs = [s for s in segs if s.subject == subject]
    preds, infos = [], []
    for train_groups, test_groups in splits:
        train = [s for s in segs if s.group in train_groups]
        test = [s for s in segs if s.group in test_groups]
        dte, out = evaluate_split(train, test, rest_label, models, LeaveOneGroupOut(),
                                  window_ms, channels)
        fold = "+".join(map(str, test_groups))
        preds.append(prediction_frame(dte, out, protocol=protocol, fold=fold))
        infos += info_rows(out, protocol=protocol, subject=subject, fold=fold)
    return pd.concat(preds, ignore_index=True), infos


def leave_one_group_out_splits(segs):
    groups = sorted({s.group for s in segs})
    return [([g2 for g2 in groups if g2 != g], [g]) for g in groups]


def run_within(segs, rest_label, protocol, models=MODEL_NAMES, window_ms=pp.WINDOW_MS,
               channels=(0, 1, 2, 3), splits=None):
    subjects = sorted({s.subject for s in segs})
    splits = splits or leave_one_group_out_splits(segs)
    res = Parallel(n_jobs=-1)(delayed(_within_one)(s, segs, rest_label, models, window_ms,
                                                   channels, protocol, splits) for s in subjects)
    return pd.concat([r[0] for r in res], ignore_index=True), [i for r in res for i in r[1]]


def _loso_one(subject, segs, rest_label, models, protocol):
    train = [s for s in segs if s.subject != subject]
    mine = [s for s in segs if s.subject == subject]
    calib = [s for s in mine if s.group == 0 and s.label == rest_label]
    test = [s for s in mine if s.group != 0]
    n_inner = min(4, len({s.subject for s in train}))
    dte, out = evaluate_split(train, test, rest_label, models, GroupKFold(n_inner), calib_segs=calib)
    return (prediction_frame(dte, out, protocol=protocol, fold=subject),
            info_rows(out, protocol=protocol, subject=subject, fold=subject))


def run_loso(segs, rest_label, protocol, models=MODEL_NAMES):
    subjects = sorted({s.subject for s in segs})
    res = Parallel(n_jobs=-1)(delayed(_loso_one)(s, segs, rest_label, models, protocol)
                              for s in subjects)
    return pd.concat([r[0] for r in res], ignore_index=True), [i for r in res for i in r[1]]


def _stream_one(subject, segs, model_name):
    """Leave-one-repetition-out, but test on the CONTINUOUS held-out repetition.

    For each kept movement, every 200 ms window whose END falls inside the
    held-out 6 s period is classified. Label = what the cue asked for at that
    moment: the gesture 0-3 s after the 'contract' cue, Rest 3-6 s after it.
    For repetitions 2 and 3, windows ending in the last 0.5 s before the cue
    are also classified (label "warmup", never scored) so the majority vote
    starts with a history, as it would on the hand. Those samples (5.3-6.0 s
    of the previous period) are outside every training piece (rest ends 5.25 s).
    """
    raw = ds.load_biopatrec_raw(subject)
    filt = pp.make_filter(FS, ds.BIOPATREC_MAINS_HZ)
    cT, period = raw["contraction_s"], raw["contraction_s"] + raw["rest_s"]
    traces = {m: filt(ds._to_target_fs(raw["tdata"][:, :, i], raw["fs"]), FS)
              for i, m in enumerate(raw["movements"]) if m in ds.BIOPATREC_CLASSES}
    mine = [s for s in segs if s.subject == subject]
    win, step = pp.WINDOW_MS / 1000, pp.STEP_MS / 1000
    rows = []
    for g in sorted({s.group for s in mine}):
        train = [s for s in mine if s.group != g]
        thr, Xtr, ytr, gtr, _ = training_set(train, "Rest")
        model, _ = fit_model(model_name, Xtr, ytr, gtr, LeaveOneGroupOut())
        c0 = g * period
        first_end = c0 - STREAM_WARMUP_S if g > 0 else win
        start = int(round((first_end - win) * FS))
        stop = int(round((c0 + period) * FS))
        for mov, x in traces.items():
            w = pp.sliding_windows(x[start:stop], FS)
            t_end = first_end + np.arange(len(w)) * step - c0  # relative to the cue
            pred = model.predict(ft.window_features(w, thr[subject]))
            y = np.where(t_end < -1e-9, "warmup", np.where(t_end < cT, mov, "Rest"))
            rows.append(pd.DataFrame({"subject": subject, "fold": g, "movement": mov,
                                      "t": t_end.round(3), "y_true": y, "y_pred": pred}))
    return pd.concat(rows, ignore_index=True)


def run_stream(segs, model_name="LDA"):
    subjects = sorted({s.subject for s in segs})
    res = Parallel(n_jobs=-1)(delayed(_stream_one)(s, segs, model_name) for s in subjects)
    return pd.concat(res, ignore_index=True)


def _leaky_one(subject, segs, rest_label):
    """What a naive pipeline does: shuffle all windows, 5-fold split, threshold from all data."""
    segs = [s for s in segs if s.subject == subject]
    d = ft.extract(segs, ft.noise_thresholds(segs, rest_label))
    keep = balance_index(d["y"])
    X, y = d["X"][keep], d["y"][keep]
    pred = np.empty_like(y)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        model = Pipeline([("scale", StandardScaler()), ("clf", LinearDiscriminantAnalysis())])
        pred[te] = model.fit(X[tr], y[tr]).predict(X[te])
    return balanced_accuracy_score(y, pred)


# --------------------------------------------------------------------------
# Scoring and analyses
# --------------------------------------------------------------------------
def subject_scores(pred: pd.DataFrame, exclude_classes=()) -> pd.DataFrame:
    """One score per (protocol, model, subject), pooling that subject's test folds.

    exclude_classes: score only the other classes (mean recall over them);
    predictions of an excluded class still count as errors.
    """
    rows = []
    for (protocol, model, subject), g in pred.groupby(["protocol", "model", "subject"]):
        if exclude_classes:
            g = g[~g.y_true.isin(exclude_classes)]
        rows.append({"protocol": protocol, "model": model, "subject": subject,
                     "balanced_accuracy": balanced_accuracy_score(g.y_true, g.y_pred),
                     "macro_f1": f1_score(g.y_true, g.y_pred, average="macro",
                                          labels=sorted(g.y_true.unique()))})
    return pd.DataFrame(rows)


def causal_vote(pred: np.ndarray, n: int) -> np.ndarray:
    """Majority vote over the current and previous n-1 decisions (past only, like the MCU).

    Ties go to the most recent of the tied labels.
    """
    out = np.empty_like(pred)
    for i in range(len(pred)):
        w = pred[max(0, i - n + 1): i + 1]
        counts = Counter(w)
        top = max(counts.values())
        out[i] = next(p for p in w[::-1] if counts[p] == top)
    return out


def first_sustained(t: np.ndarray, ok: np.ndarray, k: int = 3) -> float:
    """Time of the k-th of the first k consecutive True values (NaN if never)."""
    run = np.convolve(ok.astype(int), np.ones(k, int), mode="valid")
    idx = np.flatnonzero(run == k)
    return float(t[idx[0] + k - 1]) if idx.size else np.nan


def stream_analysis(stream: pd.DataFrame, cT: float = 3.0):
    """Accuracy, reaction latency and flicker on the continuous stream, per vote length."""
    stream = stream.sort_values(["subject", "fold", "movement", "t"]).reset_index(drop=True)
    groups = list(stream.groupby(["subject", "fold", "movement"], sort=False).indices.values())
    rows, curves = [], {}
    for n in VOTE_N:
        voted = np.empty(len(stream), dtype=object)
        for idx in groups:
            voted[idx] = causal_vote(stream.y_pred.to_numpy()[idx], n)
        s = stream.assign(y_pred=voted)
        s = s[s.y_true != "warmup"]
        t = s.t.to_numpy()
        grace = ~(((t >= 0) & (t < GRACE_S)) | ((t >= cT) & (t < cT + GRACE_S)))
        strict = s.groupby("subject").apply(lambda q: balanced_accuracy_score(q.y_true, q.y_pred))
        graced = s[grace].groupby("subject").apply(
            lambda q: balanced_accuracy_score(q.y_true, q.y_pred))
        onset, release, flicker = [], [], []
        for (_, _, mov), q in s.groupby(["subject", "fold", "movement"]):
            tq, pq = q.t.to_numpy(), q.y_pred.to_numpy()
            c = tq < cT
            onset.append(first_sustained(tq[c], pq[c] == mov))
            release.append(first_sustained(tq[~c], pq[~c] == "Rest") - cT)
            for lo, hi in ((1.0, 2.5), (cT + 1.0, cT + 2.5)):  # steady phases
                m = (tq >= lo) & (tq < hi)
                flicker.append((pq[m][1:] != pq[m][:-1]).sum() / (hi - lo))
        onset, release = np.array(onset), np.array(release)
        rows.append({
            "votes": n,
            "strict (cue labels)": strict.mean(), "strict std": strict.std(),
            f"with {GRACE_S:g} s grace": graced.mean(), "grace std": graced.std(),
            "grace worst subject": graced.min(),
            "windows removed by grace (%)": (~grace).mean() * 100,
            "onset latency median (s)": np.nanmedian(onset),
            "release latency median (s)": np.nanmedian(release),
            "gestures never recognised (%)": np.isnan(onset).mean() * 100,
            "flicker (changes/s)": np.mean(flicker),
            "classifier delay (ms)": controller_delay_ms(votes=n),
        })
        b = (s.t // 0.25) * 0.25
        curves[n] = s.assign(bin=b).groupby("bin").apply(lambda q: (q.y_true == q.y_pred).mean())
    return pd.DataFrame(rows), curves


def holm(pvalues) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (NaNs are left out and stay NaN)."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    order = ok[np.argsort(p[ok])]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * p[i]))
        out[i] = running
    return out


def mean_std(scores: pd.DataFrame, col="balanced_accuracy") -> pd.DataFrame:
    return scores.groupby(["protocol", "model"])[col].agg(["mean", "std"]).reset_index()


def mcu_cost(infos: pd.DataFrame, n_classes: int, n_features: int = 20, n_channels: int = 4,
             n_biquads: int = 9, cycles_per_op: float = 2.0, cpu_hz: float = 180e6,
             flash_kb: int = 512) -> pd.DataFrame:
    """Rough cost on the STM32F446 (float32, CMSIS-DSP), per second of operation.

    Rough assumption: ~2 CPU cycles per multiply-add including loads/loop
    overhead on the Cortex-M4F. Decisions every 50 ms = 20 per second.
    """
    K, F, dec_per_s = n_classes, n_features, 1000 / pp.STEP_MS
    win = pp.WINDOW_MS * FS // 1000
    rows = [
        {"block": f"Filter ({n_biquads} biquads x {n_channels} ch, every sample)",
         "stored_numbers": n_biquads * 5, "ops_per_s": n_biquads * 5 * n_channels * FS,
         "note": "CMSIS arm_biquad_cascade_df1_f32, one state per channel"},
        {"block": f"Features (5 x {n_channels} ch on {win}-sample windows)",
         "stored_numbers": 2 * F, "ops_per_s": n_channels * win * 15 * dec_per_s,
         "note": "~15 ops per sample for MAV+RMS+WL+ZC+SSC"},
        {"block": "LDA (scaler folded into W, b)", "stored_numbers": K * F + K,
         "ops_per_s": K * F * dec_per_s, "note": "scores = W x + b, then argmax"},
    ]
    for protocol, g in infos.groupby("protocol"):
        if "n_support_vectors" in g and g["n_support_vectors"].notna().any():
            n = int(g["n_support_vectors"].median())
            stored = n * F + n * (K - 1) + K * (K - 1) // 2 + 2 * F
            rows.append({"block": f"RBF SVM, {protocol} (median {n} SVs)", "stored_numbers": stored,
                         "ops_per_s": (n * F + n * (K - 1) + n * 25) * dec_per_s,
                         "note": "one exp() per SV (~25 ops); SVs from 2-rep training"})
        if "n_stored_windows" in g and g["n_stored_windows"].notna().any():
            n = int(g["n_stored_windows"].median())
            rows.append({"block": f"kNN, {protocol} ({n} stored windows)",
                         "stored_numbers": n * F + 2 * F, "ops_per_s": n * F * dec_per_s,
                         "note": "stores the whole training set"})
    df = pd.DataFrame(rows)
    df["flash_KB_float32"] = (df["stored_numbers"] * 4 / 1024).round(1)
    df["fits_in_512KB_flash"] = np.where(df["flash_KB_float32"] < flash_kb, "yes", "NO")
    df["CPU_share_%"] = (df["ops_per_s"] * cycles_per_op / cpu_hz * 100).round(3)
    return df


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def fig_models(scores, protocols, chance, path):
    models = [m for m in MODEL_NAMES if m != "Chance"]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    width = 0.8 / len(protocols)
    for i, p in enumerate(protocols):
        s = scores[scores.protocol == p]
        means = [s[s.model == m].balanced_accuracy.mean() * 100 for m in models]
        stds = [s[s.model == m].balanced_accuracy.std() * 100 for m in models]
        x = np.arange(len(models)) + (i - (len(protocols) - 1) / 2) * width
        ax.bar(x, means, width, yerr=stds, capsize=3, label=p)
        for xi, m in zip(x, models):  # one dot per subject
            v = s[s.model == m].balanced_accuracy * 100
            ax.plot(np.full(len(v), xi), v, ".", color="k", ms=3, alpha=0.5)
        if p in chance:
            ax.hlines(chance[p] * 100, x[0] - width / 2, x[-1] + width / 2, colors="grey",
                      linestyles=":")
    ax.set_xticks(range(len(models)), models)
    ax.set_ylabel("balanced accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Model comparison (offline, steady-state test pieces): bars = mean, "
                 "whiskers = std, dots = subjects, dotted = chance", fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_confusions(pred, panels, path):
    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 5.6))
    for ax, (protocol, model, classes) in zip(np.atleast_1d(axes), panels):
        g = pred[(pred.protocol == protocol) & (pred.model == model)]
        cm = confusion_matrix(g.y_true, g.y_pred, labels=classes, normalize="true") * 100
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        for i, j in itertools.product(range(len(classes)), repeat=2):
            ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > 60 else "black")
        ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{model}\n{protocol}", fontsize=10)
    fig.suptitle("Confusion matrices (% of each true class, all subjects pooled)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_per_subject(scores, protocol, models, path):
    s = scores[scores.protocol == protocol]
    order = s[s.model == "LDA"].sort_values("balanced_accuracy").subject.tolist()
    fig, ax = plt.subplots(figsize=(11, 4))
    width = 0.8 / len(models)
    for i, m in enumerate(models):
        v = s[s.model == m].set_index("subject").loc[order].balanced_accuracy * 100
        ax.bar(np.arange(len(order)) + (i - (len(models) - 1) / 2) * width, v, width, label=m)
    ax.set_xticks(range(len(order)), [f"S{x}" for x in order])
    ax.set_ylabel("balanced accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"{protocol}: per subject, sorted by LDA score")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_stream(stream_tbl, curves, path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    ax = axes[0]
    for n in (1, 5, 9):
        c = curves[n]
        ax.plot(c.index + 0.125, c.values * 100, marker=".", label=f"vote over {n}")
    ax.axvspan(0.75, 2.55, color="green", alpha=0.1, label="trimmed contraction (training)")
    ax.axvspan(4.0, 5.25, color="grey", alpha=0.2, label="trimmed rest (training)")
    for x0 in (0, 3):
        ax.axvline(x0, color="k", ls="--", lw=0.8)
    ax.set_xlabel("time after the 'contract' cue (s)   dashed: contract cue at 0 s, relax cue at 3 s")
    ax.set_ylabel("windows classified correctly (%)")
    ax.set_title("LDA on the continuous stream: accuracy collapses right after each cue")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8, loc="lower right")
    ax = axes[1]
    n = stream_tbl["votes"]
    ax.plot(n, stream_tbl[f"with {GRACE_S:g} s grace"] * 100, "o-", label=f"balanced accuracy, {GRACE_S:g} s grace (%)")
    ax.plot(n, stream_tbl["flicker (changes/s)"] * 100, "s-", label="flicker (output changes per 100 s)")
    ax.set_xlabel("decisions in the majority vote")
    ax.set_ylim(0, 100)
    ax2 = ax.twinx()
    ax2.plot(n, stream_tbl["classifier delay (ms)"], "^--", color="tab:red", label="classifier delay (ms)")
    ax2.plot(n, stream_tbl["onset latency median (s)"] * 1000, "v--", color="tab:purple",
             label="cue -> 3 correct decisions, median (ms)")
    ax2.set_ylabel("ms")
    ax2.set_ylim(0, 1000)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right")
    ax.set_title("Majority vote: steadier output, same accuracy, more delay")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_lines(df, x, xlabel, title, path, series_col="protocol"):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, g in df.groupby(series_col, sort=False):
        ax.errorbar(g[x], g["mean"] * 100, yerr=g["std"] * 100, marker="o", capsize=3, label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("balanced accuracy (%)")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------
def md_table(df: pd.DataFrame, floatfmt="{:.1f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, float) and not np.isnan(v) else
                 ("–" if isinstance(v, float) else str(v)) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def pct(df, cols=("mean", "std")):
    df = df.copy()
    for c in cols:
        df[c] = df[c] * 100
    return df


def git_version() -> str:
    try:
        run = lambda *a: subprocess.run(["git", *a], cwd=ds.PROJECT_DIR, capture_output=True,
                                        text=True, check=True).stdout.strip()
        dirty = run("status", "--porcelain", "ml")
        return run("rev-parse", "--short", "HEAD") + (" + uncommitted changes in ml/" if dirty else "")
    except Exception:  # not a git checkout
        return "unknown"


def mean_pm(s: pd.Series) -> str:
    return f"{s.mean() * 100:.1f} ± {s.std() * 100:.1f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="few subjects, to test the code")
    args = parser.parse_args()
    bio_subjects = range(1, 5) if args.quick else range(1, 21)
    zen_subjects = range(1, 4) if args.quick else range(1, 9)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("Loading and filtering ...")
    bio = ds.load_biopatrec(bio_subjects, transform=pp.make_filter(FS, ds.BIOPATREC_MAINS_HZ))
    zen = ds.load_zenodo(zen_subjects, transform=pp.make_filter(FS, ds.ZENODO_MAINS_HZ))
    zrest = ds.ZENODO_CLASSES[0]
    P_BW, P_ZW, P_BX = "BioPatRec within-subject", "Zenodo within-subject", "BioPatRec cross-subject"
    P_ZX = "Zenodo train early, test late"

    print("1/7 main comparison: within-subject BioPatRec, Zenodo; cross-subject BioPatRec ...")
    parts = [run_within(bio, "Rest", P_BW), run_within(zen, zrest, P_ZW), run_loso(bio, "Rest", P_BX)]
    pred = pd.concat([p[0] for p in parts], ignore_index=True)
    infos = pd.DataFrame([i for p in parts for i in p[1]])
    scores = subject_scores(pred)
    print(f"    done ({time.time() - t0:.0f} s)")

    print("2/7 continuous stream test + majority vote (LDA, BioPatRec) ...")
    stream = run_stream(bio, "LDA")
    stream_tbl, curves = stream_analysis(stream)

    print("3/7 Zenodo: train early / test late, and 4 gestures without file 0 ...")
    zx_pred, _ = run_within(zen, zrest, P_ZX, ["LDA"], splits=[([0, 1], [4])])
    zen_rows = []
    for prot, p in ((P_ZW, pred[(pred.protocol == P_ZW) & (pred.model == "LDA")]), (P_ZX, zx_pred)):
        all5 = subject_scores(p).balanced_accuracy
        four = subject_scores(p, exclude_classes=[zrest]).balanced_accuracy
        zen_rows.append({"split": prot, "5 classes": mean_pm(all5),
                         "4 real gestures (file 0 left out of scoring)": mean_pm(four)})
    zen_tbl = pd.DataFrame(zen_rows)

    print("4/7 window length (LDA) ...")
    win_rows = []
    for w in WINDOWS_MS:
        for segs, rest, prot in ((bio, "Rest", P_BW), (zen, zrest, P_ZW)):
            s = subject_scores(run_within(segs, rest, prot, ["LDA"], window_ms=w)[0])
            win_rows.append({"protocol": prot, "window_ms": w,
                             "classifier_delay_ms": controller_delay_ms(window_ms=w),
                             "mean": s.balanced_accuracy.mean(), "std": s.balanced_accuracy.std()})
    windows = pd.DataFrame(win_rows)

    print("5/7 channel subsets (LDA) ...")
    ch_rows = []
    for k in range(1, 5):
        for chans in itertools.combinations(range(4), k):
            s = subject_scores(run_within(bio, "Rest", P_BW, ["LDA"], channels=chans)[0])
            ch_rows.append({"n_channels": k, "channels": "+".join(f"ch{c + 1}" for c in chans),
                            "mean": s.balanced_accuracy.mean(), "std": s.balanced_accuracy.std()})
    channels = pd.DataFrame(ch_rows)

    print("6/7 leakage demonstration (LDA, shuffled windows) ...")
    leak_rows = []
    for segs, rest, prot in ((bio, "Rest", P_BW), (zen, zrest, P_ZW)):
        subjects = sorted({s.subject for s in segs})
        leaky = Parallel(n_jobs=-1)(delayed(_leaky_one)(s, segs, rest) for s in subjects)
        honest = scores[(scores.protocol == prot) & (scores.model == "LDA")].balanced_accuracy
        leak_rows += [{"protocol": prot, "split": "honest (by repetition / block)",
                       "mean": honest.mean(), "std": honest.std()},
                      {"protocol": prot, "split": "LEAKY (shuffled windows)",
                       "mean": np.mean(leaky), "std": np.std(leaky, ddof=1)}]
    leakage = pd.DataFrame(leak_rows)

    print("7/7 statistics, tables, figures ...")
    stat_rows = []
    for prot in (P_BW, P_ZW, P_BX):
        s = scores[scores.protocol == prot].pivot(index="subject", columns="model",
                                                  values="balanced_accuracy")
        rows = []
        for m in MODEL_NAMES:
            if m in ("LDA", "Chance"):
                continue
            diff = s[m] - s["LDA"]
            p = wilcoxon(s[m], s["LDA"]).pvalue if (diff != 0).any() and len(diff) >= 5 else np.nan
            rows.append({"protocol": prot, "model vs LDA": m,
                         "mean difference (points)": diff.mean() * 100,
                         "better in subjects": f"{(diff > 0).sum()}/{len(diff)}",
                         "Wilcoxon p": p})
        for r, ph in zip(rows, holm([r["Wilcoxon p"] for r in rows])):
            r["Holm-adjusted p"] = ph
        stat_rows += rows
    stats = pd.DataFrame(stat_rows)

    bio_classes, zen_classes = ds.BIOPATREC_CLASSES, ds.ZENODO_CLASSES
    recall = []
    for prot, classes in ((P_BW, bio_classes), (P_ZW, zen_classes), (P_BX, bio_classes)):
        g = pred[(pred.protocol == prot) & (pred.model == "LDA")]
        cm = confusion_matrix(g.y_true, g.y_pred, labels=classes, normalize="true")
        recall.append(pd.Series(np.diag(cm) * 100, index=classes, name=prot))
    recall = pd.concat(recall, axis=1).round(1).astype(object).where(lambda d: d.notna(), "–")

    cost = mcu_cost(infos, n_classes=len(bio_classes),
                    n_biquads=len(pp.design_filter(FS, ds.BIOPATREC_MAINS_HZ)))
    chance = {P_BW: 1 / len(bio_classes), P_ZW: 1 / len(zen_classes), P_BX: 1 / len(bio_classes)}

    # ---- save ----
    scores.to_csv(OUT / "scores_per_subject.csv", index=False)
    infos.to_csv(OUT / "hyperparameters.csv", index=False)
    pred.to_csv(OUT / "predictions.csv.gz", index=False)
    stream.to_csv(OUT / "stream_predictions.csv.gz", index=False)
    for name, df in (("stream", stream_tbl), ("zenodo_splits", zen_tbl), ("window_length", windows),
                     ("channels", channels), ("leakage", leakage), ("statistics", stats),
                     ("mcu_cost", cost)):
        df.to_csv(OUT / f"{name}.csv", index=False)
    for old in ("votes.csv", "4_vote.png"):  # replaced by the stream analysis
        (OUT / old).unlink(missing_ok=True)

    fig_models(scores, [P_BW, P_ZW, P_BX], chance, OUT / "1_models.png")
    # strongest challenger to the LDA baseline, for side-by-side figures
    best = (scores[(scores.protocol == P_BW) & ~scores.model.isin(["Chance", "LDA"])]
            .groupby("model").balanced_accuracy.mean().idxmax())
    fig_confusions(pred, [(P_BW, "LDA", bio_classes), (P_BW, best, bio_classes),
                          (P_BX, "LDA", bio_classes)], OUT / "2_confusion_biopatrec.png")
    fig_confusions(pred, [(P_ZW, "LDA", zen_classes)], OUT / "2_confusion_zenodo.png")
    fig_per_subject(scores, P_BW, ["LDA", best], OUT / "3_per_subject.png")
    fig_stream(stream_tbl, curves, OUT / "4_stream.png")
    fig_lines(windows, "window_ms", "window length (ms)   (classifier delay = window/2 + 25 ms)",
              "LDA: effect of window length", OUT / "5_window_length.png")
    best_ch = (channels.loc[channels.groupby("n_channels")["mean"].idxmax()]
               .assign(protocol="best subset (picked on test results: optimistic)"))
    mean_ch = (channels.groupby("n_channels")[["mean", "std"]].mean().reset_index()
               .assign(protocol="average over subsets"))
    fig_lines(pd.concat([best_ch, mean_ch]), "n_channels", "number of channels",
              "LDA, BioPatRec within-subject: effect of channel count", OUT / "6_channels.png")

    # ---- summary.md ----
    ms = pct(mean_std(scores))
    combo = ms.pivot(index="model", columns="protocol", values="mean").astype(object)
    sd = ms.pivot(index="model", columns="protocol", values="std")
    for c in combo.columns:
        combo[c] = [f"{m:.1f} ± {s:.1f}" for m, s in zip(combo[c], sd[c])]
    combo = combo.loc[MODEL_NAMES].reset_index()
    f1_tbl = (pct(mean_std(scores, "macro_f1")).pivot(index="model", columns="protocol", values="mean")
              .drop(index="Chance").loc[MODEL_NAMES[1:]].round(1))

    def describe(c):
        c = c.dropna()
        if c.empty:
            return ""
        if c.name in ("n_support_vectors", "n_stored_windows"):
            return f"median {c.median():.0f}"
        return ", ".join(f"{k:g}×{n}" for k, n in Counter(c).most_common(3))

    hp = infos.drop(columns=["subject", "fold"]).groupby(["protocol", "model"]).agg(describe)
    hp["grid searched"] = [", ".join(f"{k.replace('clf__', '')} {v}" for k, v in MODELS[m][1].items())
                           for _, m in hp.index]
    edge_rows = []
    for (prot, m), g in infos.groupby(["protocol", "model"]):
        for k, values in MODELS[m][1].items():
            col = k.replace("clf__", "")
            at_edge = g[col].isin([min(values), max(values)]).mean() * 100
            edge_rows.append({"protocol": prot, "model": m, "hyperparameter": col,
                              "folds at grid edge (%)": at_edge})
    edges = pd.DataFrame(edge_rows)

    lda = scores[scores.model == "LDA"]
    v1 = stream_tbl.iloc[0]
    tbl_stream = stream_tbl.copy()
    for c in ("strict (cue labels)", "strict std", f"with {GRACE_S:g} s grace", "grace std",
              "grace worst subject"):
        tbl_stream[c] = tbl_stream[c] * 100
    lines = [
        "# Evaluation results",
        "",
        f"Generated by `ml/evaluate.py` at code version `{git_version()}`"
        f"{' (QUICK RUN, few subjects)' if args.quick else ''}. "
        f"BioPatRec: {len(set(s.subject for s in bio))} subjects, 7 classes; "
        f"Zenodo: {len(set(s.subject for s in zen))} subjects, 5 classes. "
        "200 ms windows, 50 ms step, 20 features. Numbers are balanced accuracy in %, "
        "mean ± std over subjects. Chance = 14.3 % (7 classes) / 20 % (5 classes).",
        "",
        "## Headline (LDA, the chosen model)",
        "",
        "All BioPatRec numbers are **same-session**: trained and tested on one recording session "
        "of intact-limb subjects, electrodes not moved, 3 repetitions, someone else's hardware. "
        "They validate the pipeline; they do not predict our hand on another day or on an amputee.",
        "",
        "| What | Balanced accuracy (mean ± std) | Worst subject |",
        "|---|---|---|",
        f"| Steady-state test pieces (offline) | "
        f"{mean_pm(lda[lda.protocol == P_BW].balanced_accuracy)} | "
        f"{lda[lda.protocol == P_BW].balanced_accuracy.min() * 100:.1f} |",
        f"| **Continuous stream**, {GRACE_S:g} s reaction grace after each cue | "
        f"**{v1[f'with {GRACE_S:g} s grace'] * 100:.1f} ± {v1['grace std'] * 100:.1f}** | "
        f"{v1['grace worst subject'] * 100:.1f} |",
        f"| Continuous stream, strict cue labels | "
        f"{v1['strict (cue labels)'] * 100:.1f} ± {v1['strict std'] * 100:.1f} | – |",
        f"| Model trained on other people (new user) | "
        f"{mean_pm(lda[lda.protocol == P_BX].balanced_accuracy)} | "
        f"{lda[lda.protocol == P_BX].balanced_accuracy.min() * 100:.1f} |",
        "",
        f"- The stream test only contains transitions **to and from Rest** (each BioPatRec "
        f"movement is its own recording); gesture-to-gesture switches are not tested. The "
        f"{GRACE_S:g} s grace removes {v1['windows removed by grace (%)']:.0f} % of stream windows, "
        f"the hardest ones.",
        f"- A new gesture is recognised (3 consecutive correct decisions) a median "
        f"{v1['onset latency median (s)']:.2f} s after the cue: ~0.3 s is the person's reaction "
        f"time (ml/check_segmentation.py), the rest is mostly the onset ramp, which is not in "
        f"the training data (only steady pieces are), plus the classifier delay.",
        f"- Classifier delay with vote 3 is {controller_delay_ms(votes=3):.0f} ms, above the "
        f"100-125 ms optimum of Farrell & Weir (2007); Smith et al. (2011) found 150-250 ms "
        f"windows the best accuracy/delay trade-off. A 150 ms window with vote 3 gives "
        f"{controller_delay_ms(window_ms=150, votes=3):.0f} ms (accuracy in section 6). Motor "
        f"and tendon time come on top.",
        "- Zenodo results (one 20 s hold per gesture, unknown file mapping) are in section 5 "
        "and are an upper bound.",
        "",
        "## 1. Model comparison (steady-state test pieces)",
        md_table(combo),
        "",
        "Macro-F1 (%):",
        "",
        md_table(f1_tbl.reset_index()),
        "",
        "## 2. Is a model really better than LDA? (paired Wilcoxon over subjects)",
        "p < 0.05 means the difference is unlikely to be luck. Holm-adjusted p corrects for "
        "making 4 comparisons per protocol; use that column. With 8 Zenodo subjects the test is weak.",
        "",
        md_table(stats, "{:.3f}"),
        "",
        "## 3. LDA recall per class (% of that class's windows recognised, steady-state)",
        md_table(recall.reset_index().rename(columns={"index": "class"})),
        "",
        "## 4. Continuous stream and majority vote (LDA, BioPatRec within-subject)",
        "Trained on steady-state pieces, tested on every window of the held-out repetition "
        "(transitions included). The vote runs continuously, as on the hand. "
        f"'grace' leaves out windows ending within {GRACE_S:g} s after each cue (the person's "
        "reaction time). Flicker = output changes per second during steady phases. "
        "Classifier delay = window/2 + step/2 + (votes-1) x step/2 (Farrell & Weir 2007; "
        "recommended total ≤ 100-125 ms).",
        "",
        md_table(tbl_stream, "{:.2f}"),
        "",
        "## 5. Zenodo: how optimistic is leave-one-block-out?",
        "Every Zenodo gesture is ONE 20 s hold. Leave-one-block-out trains on blocks before and "
        "after the test block (interpolation). 'Train early, test late' trains on blocks 0-1 and "
        "tests on block 4. File 0 is probably rest (noise floor) and is recognised ~100 %, which "
        "pads the 5-class score.",
        "",
        md_table(zen_tbl),
        "",
        "## 6. Window length (LDA, steady-state)",
        md_table(pct(windows)),
        "",
        "## 7. Channel subsets (LDA, BioPatRec within-subject, steady-state)",
        "Choosing the 'best' subset from these test scores is itself optimistic; read the "
        "average over subsets of the same size as the fair number.",
        "",
        md_table(pct(channels).sort_values(["n_channels", "mean"], ascending=[True, False])),
        "",
        "## 8. Leakage demonstration (LDA)",
        "Same data, same model; only the way train and test are split differs.",
        "",
        md_table(pct(leakage)),
        "",
        "## 9. Chosen hyperparameters (most common per fold)",
        md_table(hp.reset_index()),
        "",
        "How often the chosen value is at the edge of its grid:",
        "",
        md_table(edges),
        "",
        "## 10. Cost on the STM32F446 (float32; ~2 cycles per operation assumed; 180 MHz; 512 KB flash)",
        md_table(cost.drop(columns=["stored_numbers"])),
        "",
        "## 11. Limitations (state these in the report)",
        "- **Class is confounded with recording.** Each BioPatRec movement and each Zenodo gesture "
        "was recorded as its own recording. In the audit, an LDA trained on Rest windows alone "
        "could tell which movement's recording they came from (48.7 % vs 16.7 % chance), so "
        "recording-specific signatures (hum, electrode contact) exist and may help the "
        "within-subject scores by an amount these datasets cannot measure. For our own data: "
        "randomise gesture order within each run, record ≥ 2 sessions with the electrodes "
        "removed and replaced, and test leave-one-session-out.",
        "- **Steady-state vs real time.** Section 1 tests only the steady middle of each "
        "contraction; section 4 is the realistic number.",
        "- **Zenodo is an upper bound** (one hold per gesture; file-to-gesture mapping unknown).",
        "- **Choices made on all subjects:** the ZC/SSC threshold k = 2 (worth ≤ ~1 point, see "
        "ml/features.py) and the trim points (defined from cue/envelope timing, not accuracy).",
        "- **Only 3 repetitions per movement** in BioPatRec: inner CV for hyperparameters trains "
        "on a single repetition, so SVM/kNN tuning is noisy.",
        "",
        f"Total run time: {time.time() - t0:.0f} s.",
    ]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"\nDone in {time.time() - t0:.0f} s. Start with {OUT / 'summary.md'}")
    print(combo.to_string(index=False))
    print(stream_tbl.round(3).to_string(index=False))
    print(zen_tbl.to_string(index=False))


if __name__ == "__main__":
    main()
