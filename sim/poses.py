"""Grip poses for our 5-DOF hand and their mapping onto the Aero Hand's 7 actuators.

Our hand's 5 degrees of freedom, each a number from 0 to 1:
    thumb_rot   0 = thumb in the palm plane (beside the index, as for a key grip)
                1 = thumb rotated across the palm (opposition)
    thumb_flex  0 = thumb straight, 1 = thumb fully bent (drives th1 AND th2 together)
    index       0 = straight, 1 = fully bent
    middle      0 = straight, 1 = fully bent
    ring_pinky  0 = straight, 1 = fully bent (one motor for both fingers)

The Aero Hand model has 7 position actuators. Measured on the model
(sim/README.md): a finger tendon at the LOW end of its range bends the finger,
the HIGH end straightens it; same for the two thumb tendons (th1 = thumb base,
th2 = thumb tip joints); right_thumb_A_cmc_abd sets the rotation angle
directly (0 .. 1.75 rad). The model files are not modified.

The pinch and key-grip poses were found by searching thumb/index commands that
bring the thumb tip to the index tip (6 mm between tip centres with
thumb-first sequencing) and to the side of the index middle phalanx (14.8 mm).
"""

from __future__ import annotations

import numpy as np

DOF_NAMES = ["thumb_rot", "thumb_flex", "index", "middle", "ring_pinky"]

#                 thumb_rot thumb_flex index middle ring_pinky
POSES = {
    "Rest":       (0.5,      0.3,       0.3,  0.3,   0.3),   # relaxed hand (only used at start)
    "Open Hand":  (0.0,      0.0,       0.0,  0.0,   0.0),
    "Close Hand": (1.0,      0.7,       1.0,  1.0,   1.0),   # power grip, thumb over the fingers
    "Side Grip":  (0.3,      0.55,      0.7,  1.0,   1.0),   # key / lateral grip
    "Fine Grip":  (0.5,      0.5,       0.6,  0.0,   0.0),   # tip pinch thumb-index
    "Pointer":    (0.7,      0.8,       0.0,  1.0,   1.0),   # index pointing
    "Agree":      (0.0,      0.0,       1.0,  1.0,   1.0),   # thumbs up
}

# Order in which the motors move into a grip, so fingers do not collide:
#   thumb_first   : thumb rotates and bends into place, then the fingers close onto
#                   it (pinch: tips end 6 mm apart centre-to-centre = touching;
#                   moving everything at once leaves them 22-28 mm apart)
#   fingers_first : fingers close, then the thumb bends over / against them
SEQUENCE = {"Fine Grip": "thumb_first", "Close Hand": "fingers_first",
            "Side Grip": "fingers_first", "Pointer": "fingers_first"}

ACTUATORS = ["right_index_A_tendon", "right_middle_A_tendon", "right_ring_A_tendon",
             "right_pinky_A_tendon", "right_thumb_A_cmc_abd", "right_th1_A_tendon",
             "right_th2_A_tendon"]
THUMB_ROT_MAX_RAD = 1.75


def pose(name: str) -> np.ndarray:
    return np.array(POSES[name], dtype=float)


def dof_to_ctrl(dof: np.ndarray, ctrlrange: np.ndarray) -> np.ndarray:
    """5 DOF commands (0..1) -> 7 actuator commands, in ACTUATORS order.

    ctrlrange: the model's actuator_ctrlrange (7 x 2), in ACTUATORS order.
    """
    rot, flex, index, middle, ring_pinky = np.clip(dof, 0.0, 1.0)
    lo, hi = ctrlrange[:, 0], ctrlrange[:, 1]
    bend = lambda i, v: hi[i] - v * (hi[i] - lo[i])  # tendon: high = straight, low = bent
    return np.array([
        bend(0, index), bend(1, middle),
        bend(2, ring_pinky), bend(3, ring_pinky),    # one motor drives ring and pinky
        rot * THUMB_ROT_MAX_RAD,
        bend(5, flex), bend(6, flex),                # one motor drives both thumb tendons
    ])
