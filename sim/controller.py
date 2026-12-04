"""From EMG samples to motor commands: online classifier + grip controllers.

OnlineClassifier
    The same pipeline as firmware/emg/emg_classifier.c, in Python: continuous
    filter -> 200 ms window every 50 ms -> 20 features -> LDA (scaler folded
    in) -> optional confidence rejection -> causal majority vote.
    Confidence = LDA posterior of the winning class = softmax of the scores
    (sklearn's LDA computes predict_proba exactly this way). A decision below
    the threshold is replaced by Rest, i.e. "no new command" (selective
    classification, Scheme, Englehart & Hudgins 2011).

DirectController (the OLD plan, kept to show why it is unsafe)
    Every decision maps straight to a pose, including Rest -> relaxed pose.
    Relaxing while holding something opens the hand; every misclassification
    moves the fingers.

GripController (the proposed control layer)
    * Rest      = hold: the motors stop where they are. Relaxing keeps a grip.
    * Open Hand = open. If the hand is holding a grip, release needs
                  RELEASE_N consecutive Open decisions (an accidental Open
                  must not drop the object).
    * a grip    = selected after SELECT_N identical decisions in a row, and it
                  may still change to another confirmed grip while it is being
                  formed. It LOCKS after LOCK_N identical decisions in a row
                  (0.5 s of steady contraction). The first ~0.5 s of a
                  contraction is often misclassified (see evaluate.py stream
                  test); those runs are short, so they can move the hand
                  briefly but cannot lock a wrong grip. Once locked, other grip
                  classes are ignored until the hand is released with Open.
    Motion is rate-limited (SPEED, full range per second) like real motors.
    Not modelled yet: grip force limiting from motor current (INA219),
    proportional speed from EMG amplitude, lead-off detection.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.signal import sosfilt

from ml import features as ft
from ml import preprocess as pp
from sim.poses import POSES, SEQUENCE, pose


class OnlineClassifier:
    def __init__(self, W, b, classes, thr, sos, fs=1000, votes=3, reject_below=None):
        self.W, self.b, self.classes = np.asarray(W), np.asarray(b), list(classes)
        self.thr, self.sos, self.fs = np.asarray(thr), sos, fs
        self.votes, self.reject_below = votes, reject_below
        self.win = pp.WINDOW_MS * fs // 1000
        self.step = pp.STEP_MS * fs // 1000
        self.zi = np.zeros((len(sos), 2, len(self.thr)))
        self.buf = np.zeros((0, len(self.thr)))
        self.n = 0
        self.history: list[str] = []
        self.rest = self.classes.index("Rest")

    def push(self, x: np.ndarray):
        """Feed raw samples; returns a list of decisions made inside this block:
        (sample_index, raw_class, confidence, voted_class)."""
        y, self.zi = sosfilt(self.sos, x, axis=0, zi=self.zi)
        self.buf = np.vstack([self.buf, y])[-(self.win + len(x)):]
        out = []
        for i in range(len(x)):
            n = self.n + i + 1                           # samples seen after this one
            if n < self.win or (n - self.win) % self.step:
                continue
            end = len(self.buf) - (len(x) - 1 - i)       # buf index just after sample i
            w = self.buf[end - self.win:end][None]
            s = (ft.window_features(w, self.thr) @ self.W.T + self.b)[0]
            p = np.exp(s - s.max())
            p /= p.sum()
            k = int(np.argmax(s))
            conf = float(p[k])
            eff = self.classes[k]
            if self.reject_below is not None and conf < self.reject_below:
                eff = "Rest"
            self.history.append(eff)
            window = self.history[-self.votes:]
            counts = Counter(window)
            top = max(counts.values())
            voted = next(c for c in reversed(window) if counts[c] == top)
            out.append((n - 1, self.classes[k], conf, voted))
        self.n += len(x)
        return out


SEQ_TOL = 0.1


def move_towards(pos: np.ndarray, target: np.ndarray, max_step: float, grip: str | None = None):
    """Rate-limited motion with grip-dependent sequencing (sim/poses.SEQUENCE).

    Always: while the thumb is still rotating it may not bend further, or it
    swings into the index from the wrong side. Per grip: 'thumb_first' holds
    the fingers until the thumb is in place (pinch); 'fingers_first' holds the
    thumb flexion until the fingers are in place (power, key, point).
    Real multi-grip hands sequence their motors the same way.
    """
    step = np.clip(target - pos, -max_step, max_step)
    if abs(target[0] - pos[0]) > SEQ_TOL and step[1] > 0:
        step[1] = 0.0
    mode = SEQUENCE.get(grip)
    if mode == "thumb_first" and np.any(np.abs(target[:2] - pos[:2]) > 0.01):  # thumb fully placed
        step[2:] = np.minimum(step[2:], 0.0)        # fingers may open, not close
    if mode == "fingers_first" and np.any(np.abs(target[2:] - pos[2:]) > SEQ_TOL):
        step[1] = min(step[1], 0.0)                 # thumb may straighten, not bend
    return pos + step


class DirectController:
    """Old plan: class -> pose, Rest -> relaxed pose."""

    def __init__(self, speed=1.5, dt=pp.STEP_MS / 1000):
        self.pos = pose("Rest")
        self.target = self.pos.copy()
        self.max_step = speed * dt

    def update(self, decision: str) -> np.ndarray:
        self.target = pose(decision)
        self.pos = move_towards(self.pos, self.target, self.max_step, decision)
        return self.pos


class GripController:
    SELECT_N = 3           # identical decisions in a row to select a grip (150 ms)
    LOCK_N = 10            # identical decisions in a row to lock it (500 ms)
    RELEASE_N = 4          # consecutive Open decisions to release a locked grip (200 ms)

    def __init__(self, speed=1.5, dt=pp.STEP_MS / 1000):
        self.pos = pose("Rest")
        self.target = self.pos.copy()
        self.max_step = speed * dt
        self.active = None              # grip being formed or held, or None
        self.locked = False
        self.open_count = 0
        self.last, self.same_count = None, 0

    def update(self, decision: str) -> np.ndarray:
        self.same_count = self.same_count + 1 if decision == self.last else 1
        self.last = decision
        if decision == "Rest":
            self.target = self.pos.copy()                  # hold: motors stop
            self.open_count = 0
        elif decision == "Open Hand":
            self.open_count += 1
            if not self.locked or self.open_count >= self.RELEASE_N:
                self.active, self.locked = None, False
                self.target = pose("Open Hand")
        else:
            self.open_count = 0
            if not self.locked and self.same_count >= self.SELECT_N:
                self.active = decision                     # select / change while forming
            if self.active == decision:
                self.target = pose(decision)
                if self.same_count >= self.LOCK_N:
                    self.locked = True
            # else: unconfirmed, or another grip while locked -> ignored
        self.pos = move_towards(self.pos, self.target, self.max_step, self.active)
        return self.pos


assert set(POSES) >= {"Rest", "Open Hand"}
