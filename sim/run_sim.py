"""Drive the MuJoCo Aero Hand with replayed EMG through our classifier and controller.

    .venv/bin/python -m sim.run_sim --viewer                 # interactive 3D window, real time
    .venv/bin/python -m sim.run_sim --video results/sim/demo.mp4   (or .gif)
    .venv/bin/python -m sim.run_sim                          # headless: timing report only
Options: --subject N (default 13, a weak subject; 1 is the best), --controller grip|direct,
         --votes 3, --reject 0.9

Pipeline per 10 ms physics step:
    10 raw EMG samples (ReplayStream, held-out repetition) -> OnlineClassifier
    (decision every 50 ms) -> GripController (5 DOF, rate-limited) -> dof_to_ctrl
    (7 Aero Hand actuators) -> mujoco.mj_step

What this shows: classification errors and flicker, what the control layer
does with them, and the delay from the cue to the fingers reaching the pose.
What it does not show: our own EMG, our motors, tendon friction, grip force
on real objects. This is open loop: nobody corrects the hand (see sim/README.md).
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import mujoco

from ml import datasets as ds
from sim.controller import DirectController, GripController, OnlineClassifier
from sim.evaluate_controller import train_subject_model
from sim.poses import ACTUATORS, POSES, dof_to_ctrl, pose
from sim.stream import ReplayStream

MODEL_XML = ds.PROJECT_DIR / "third_party" / "mujoco_menagerie" / "tetheria_aero_hand_open" / "scene_right.xml"
OUT = ds.PROJECT_DIR / "results" / "sim"
FS = ds.TARGET_FS
JOINT_TOL = 0.15  # rad: a pose is "physically reached" when every joint is within this
PINCH_MM = 15     # pinch reached when thumb and index tip centres are this close


def load_model():
    if not MODEL_XML.exists():
        raise SystemExit(f"{MODEL_XML} missing; see sim/README.md (git sparse checkout of mujoco_menagerie)")
    m = mujoco.MjModel.from_xml_path(str(MODEL_XML))
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in ACTUATORS]
    assert ids == list(range(m.nu)), "actuator order differs from sim/poses.ACTUATORS"
    return m


def settled_joint_poses(m):
    """Joint angles the hand settles at for each pose (reference for 'physically reached')."""
    d = mujoco.MjData(m)
    ref = {}
    for name in POSES:
        mujoco.mj_resetData(m, d)
        d.ctrl[:] = dof_to_ctrl(pose(name), m.actuator_ctrlrange)
        for _ in range(int(2.0 / m.opt.timestep)):
            mujoco.mj_step(m, d)
        ref[name] = d.qpos.copy()
    return ref


class Overlay:
    """Text drawn on video frames (Pillow)."""

    def __init__(self):
        from PIL import Image, ImageDraw, ImageFont
        self.Image, self.ImageDraw = Image, ImageDraw
        try:
            self.font = ImageFont.truetype("DejaVuSans.ttf", 18)
        except OSError:
            self.font = ImageFont.load_default()

    def draw(self, frame, lines, ok):
        im = self.Image.fromarray(frame)
        dr = self.ImageDraw.Draw(im)
        dr.rectangle([0, 0, im.width, 26 * len(lines) + 10], fill=(0, 0, 0))
        for i, (text, colour) in enumerate(lines):
            dr.text((10, 6 + 26 * i), text, fill=colour, font=self.font)
        dr.rectangle([im.width - 30, 8, im.width - 10, 28], fill=(40, 200, 60) if ok else (220, 50, 50))
        return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", type=int, default=13)
    ap.add_argument("--controller", choices=["grip", "direct"], default="grip")
    ap.add_argument("--votes", type=int, default=3)
    ap.add_argument("--reject", type=float, default=None)
    ap.add_argument("--viewer", action="store_true", help="open the interactive MuJoCo window")
    ap.add_argument("--video", type=str, default=None, help="write .mp4 (needs imageio) or .gif")
    ap.add_argument("--fps", type=int, default=20)
    args = ap.parse_args()

    m = load_model()
    d = mujoco.MjData(m)
    stream = ReplayStream(args.subject)
    W, b, thr, sos = train_subject_model(args.subject)
    clf = OnlineClassifier(W, b, ds.BIOPATREC_CLASSES, thr, sos, votes=args.votes,
                           reject_below=args.reject)
    ctl = GripController() if args.controller == "grip" else DirectController()
    ref = settled_joint_poses(m)
    mujoco.mj_resetData(m, d)
    d.ctrl[:] = dof_to_ctrl(ctl.pos, m.actuator_ctrlrange)
    for _ in range(int(1.0 / m.opt.timestep)):   # settle in the start pose before replaying
        mujoco.mj_step(m, d)
    tips = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n) for n in ("th_tip", "if_tip")]

    dt = m.opt.timestep
    chunk = int(round(dt * FS))
    stream.chunk = chunk
    decided, raw_dec, n_dec, n_ok = "Rest", "Rest", 0, 0
    frames, overlay, renderer, cam = [], None, None, None
    if args.video:
        overlay = Overlay()
        renderer = mujoco.Renderer(m, 480, 640)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = m.stat.center + np.array([0.0, 0.0, 0.05])
        cam.distance, cam.azimuth, cam.elevation = 0.48, 150, -30
    frame_every = max(1, int(round(1 / (args.fps * dt))))

    viewer = None
    if args.viewer:
        import mujoco.viewer as mj_viewer
        viewer = mj_viewer.launch_passive(m, d)
        viewer.cam.lookat[:] = m.stat.center + np.array([0.0, 0.0, 0.05])
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.48, 150, -30

    # timing per contraction: cue -> controller command at pose -> joints physically at pose
    seg_starts = {round(t0 * FS): mov for t0, mov in stream.segments}
    timing, current = [], None
    wall0 = time.time()
    for step, (x, y) in enumerate(stream.chunks()):
        i0 = step * chunk
        if i0 in seg_starts:
            current = {"movement": seg_starts[i0], "cue": i0 / FS, "cmd": np.nan, "phys": np.nan}
            timing.append(current)
        for _, raw, conf, voted in clf.push(x):
            raw_dec, decided = raw, voted
            pos = ctl.update(voted)
            d.ctrl[:] = dof_to_ctrl(pos, m.actuator_ctrlrange)
            n_dec += 1
            n_ok += raw == y[-1]
        mujoco.mj_step(m, d)
        t = (i0 + len(x)) / FS
        if current and t - current["cue"] <= stream.contraction_s + 0.5:
            target = pose(current["movement"])
            if np.isnan(current["cmd"]) and np.all(np.abs(ctl.pos - target) <= 0.05):
                current["cmd"] = t - current["cue"]
            at_pose = np.all(np.abs(d.qpos - ref[current["movement"]]) <= JOINT_TOL)
            if current["movement"] == "Fine Grip":  # tips press together: judge by contact
                at_pose = np.linalg.norm(d.site_xpos[tips[0]] - d.site_xpos[tips[1]]) < PINCH_MM / 1000
            if np.isnan(current["phys"]) and at_pose:
                current["phys"] = t - current["cue"]

        state = getattr(ctl, "active", None)
        lines = [(f"t = {t:5.2f} s   subject {args.subject}   {args.controller} controller, vote {args.votes}",
                  (230, 230, 230)),
                 (f"asked:    {y[-1]}", (120, 220, 255)),
                 (f"decision: {decided}   (raw LDA: {raw_dec})",
                  (140, 255, 140) if decided == y[-1] else (255, 140, 140)),
                 (f"grip: {state or '-'}{'  [locked]' if getattr(ctl, 'locked', False) else ''}",
                  (255, 220, 120))]
        if renderer and step % frame_every == 0:
            renderer.update_scene(d, cam)
            frames.append(overlay.draw(renderer.render(), lines, decided == y[-1]))
        if viewer:
            if not viewer.is_running():
                break
            with viewer.lock():
                try:
                    viewer.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                       "\n".join(l.split(":")[0] for l, _ in lines[1:]),
                                       "\n".join(l.split(":", 1)[1] for l, _ in lines[1:]))])
                except Exception:
                    pass
            viewer.sync()
            lag = t - (time.time() - wall0)
            if lag > 0:
                time.sleep(lag)

    print(f"subject {args.subject}: {stream.duration:.0f} s replayed, {n_dec} decisions, "
          f"raw LDA correct (cue labels) {100 * n_ok / max(n_dec, 1):.1f} %")
    print("\ncue -> controller at pose -> fingers physically at pose (s); NaN = not reached in 3.5 s")
    for r in timing:
        print(f"  {r['cue']:5.1f} s  {r['movement']:<11} command {r['cmd']:5.2f}   physical {r['phys']:5.2f}")
    cmd = np.array([r["cmd"] for r in timing])
    phys = np.array([r["phys"] for r in timing])
    print(f"median: command at pose {np.nanmedian(cmd):.2f} s, fingers at pose {np.nanmedian(phys):.2f} s "
          f"after the cue. The model's position actuators follow almost instantly, so the motion "
          f"time is set by the controller's speed limit (full range in {1 / 1.5:.2f} s).")

    if args.video and frames:
        path = ds.PROJECT_DIR / args.video if not args.video.startswith("/") else args.video
        path = __import__("pathlib").Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix != ".gif":
            try:
                import imageio.v2  # noqa: F401
            except ImportError:
                path = path.with_suffix(".gif")
                print(f"imageio not installed (pip install imageio imageio-ffmpeg): writing {path.name}")
        if path.suffix == ".gif":
            from PIL import Image
            ims = [Image.fromarray(f).resize((480, 360)).quantize(colors=128) for f in frames]
            ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(1000 / args.fps), loop=0)
        else:
            import imageio.v2 as imageio
            imageio.mimwrite(path, frames, fps=args.fps, quality=7)
        print(f"wrote {path} ({len(frames)} frames)")
    if viewer:
        viewer.close()


if __name__ == "__main__":
    main()
