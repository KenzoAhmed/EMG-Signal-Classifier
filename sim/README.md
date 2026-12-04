# Simulation: EMG → classifier → grip controller → MuJoCo hand

Replays held-out BioPatRec EMG through the same pipeline as the firmware and drives
the TetherIA Aero Hand Open model (MuJoCo Menagerie, Apache-2.0) with our 5-DOF
command layout.

## Run it

```bash
.venv/bin/python -m sim.run_sim --viewer --subject 1          # 3D window, real time, 60 s
.venv/bin/python -m sim.run_sim --viewer --subject 1 --controller direct   # old plan, for comparison
.venv/bin/python -m sim.run_sim --video results/sim/demo.gif  # render a clip (.mp4 needs imageio)
.venv/bin/python -m sim.evaluate_controller                   # controller metrics, all 20 subjects
```

Viewer: drag = rotate, right-drag = pan, scroll = zoom. The overlay shows what the
cue asked, the (voted) decision and the active grip. The terminal then prints the
time from each cue to the controller command and to the fingers reaching the pose.

Setup on a new machine (the model is not in git):

```bash
.venv/bin/pip install mujoco
mkdir -p third_party && cd third_party
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git
cd mujoco_menagerie && git sparse-checkout set tetheria_aero_hand_open
```

## Files

| File | What |
|---|---|
| `stream.py` | EMG source. `ReplayStream`: repetition 3 of one subject (never used for training) as a 60 s session: Open, Close, Open, Side, Open, Fine, Open, Pointer, Open, Agree, each 3 s contraction + 3 s relax. `SerialStream`: placeholder for the STM32. |
| `controller.py` | `OnlineClassifier` (same steps as `firmware/emg`; checked equal to the batch Python pipeline on every run), `DirectController` (old plan), `GripController` (proposed control layer). |
| `poses.py` | The 7 grip poses as 5 DOF, the 5 → 7 actuator mapping, motor sequencing per grip. |
| `evaluate_controller.py` | Controller testbench, writes `results/sim/controller_metrics.md` and timeline figures. |
| `run_sim.py` | Physics simulation, viewer / video, cue-to-fingers timing. |

## Model facts (measured, the model files are not modified)

- Finger tendon actuators: low end of `ctrlrange` = finger bent, high end = straight.
  Same for `th1` (thumb base) and `th2` (thumb tip joints).
- `right_thumb_A_cmc_abd` is a position actuator on the rotation joint (0 … 1.75 rad):
  0 = thumb in the palm plane beside the index, 1.75 = rotated across the palm.
- 5 DOF → 7 actuators: thumb rotation → `cmc_abd`; thumb flexion → `th1` + `th2`
  together; index; middle; ring + pinky → both tendons with one command.
- Pinch and key-grip poses were found by searching commands that bring the thumb tip to
  the index tip / the side of the index.

## The grip controller (answer to the professor's critical point C1)

- **Rest = hold.** The motors stop where they are; relaxing never drops an object.
- **Selecting a grip** needs 3 identical decisions in a row (150 ms). While it is being
  formed it may change to another confirmed grip, because the first ~0.5 s of every
  contraction is often misclassified. It **locks** after 10 identical decisions (0.5 s).
- **Release** of a locked grip needs 4 consecutive Open decisions (200 ms).
- Motion is rate-limited (full range in 0.67 s) and **sequenced**: for the pinch the
  thumb gets into place before the index closes; for power, key and point grips the
  fingers close before the thumb bends over them.
- Optional confidence rejection (LDA posterior below a threshold → treated as Rest).

Results (`results/sim/controller_metrics.md`, 20 subjects, held-out repetition):

| Pipeline | grip reached | grip kept while relaxing | unintended moves / min of rest |
|---|---|---|---|
| direct mapping, no vote (old plan) | 75 % | **1 %** | 11.3 |
| grip state machine, vote 3 | 78 % | **78 %** | **3.4** |
| state machine, vote 3, reject < 0.99 | 73 % | 73 % | 2.3 |

## Known limitations

- **Open loop.** Nobody corrects the hand, so this is a controller testbench, not a
  usability test. Next: live EMG from our own Pill + STM32 into this sim, with a
  Motion-Test / TAC-style task (completion rate and time).
- **Transitions** only go through Rest (BioPatRec never records one gesture directly after
  another); the replayed pieces are separate recordings spliced together.
- **Pinch contact** is fragile in the model: in the replay the thumb and index tips
  touch, then slide apart to ~2.5 cm while the thumb tendons are still settling. A
  sequencing rule based on the measured (not commanded) thumb position, or a
  pad-to-pad pose, should fix it.
- **Failure mode seen (subject 13):** that subject's Open is classified as Pointer, so a
  locked grip can never be released. The release gesture must be the most reliable
  class: check Open's accuracy for every user before anything else.
- No objects, grip force, tendon friction, motor stall or socket loading; the model's
  position actuators follow commands almost instantly, so motion time comes from the
  controller's speed limit, not from real N20 motors.
- The Python controller is not yet ported to C (`firmware/emg/README.md`).
