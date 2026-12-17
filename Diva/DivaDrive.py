from __future__ import annotations

import copy
import random
import string
from typing import Any, Sequence

import numpy as np
from numpy import random as np_random

# DivaDrive: a small, readable rule-based driver whose numbers are tuned by evolution.
#
# Sensors (in tiles): data[0] = right (-90 deg) ... data[4] = straight ahead ... data[8] = left (+90 deg).
# Steering: compare free space on the left with free space on the right and turn towards
#           the side with more room (three pairs of rays, each with its own weight).
# Speed:    the target speed grows with free space straight ahead, so the car slows
#           down before corners and speeds up on straights.
#
# Parameter vector `theta` (everything the next generation inherits):
PARAM_NAMES = [
    "w_side90",    # weight of (left90  - right90)
    "w_side45",    # weight of (left45  - right45)
    "w_side20",    # weight of (left20  - right20)
    "deadband",    # |steer signal| below this -> drive straight
    "v_base",      # target speed (px/s) when the wall ahead is very close
    "v_gain",      # extra target speed per tile of free space ahead
    "v_max",       # target speed cap (px/s)
    "brake_gap",   # brake only when speed exceeds target by more than this (px/s)
    "look20",      # the 20-degree rays also count as "ahead" (scaled by this; big = ignore)
    "corner_at",   # corner mode: when the wall ahead is closer than this (tiles) ...
    "corner_w45",  # ... steer by (left90 - right90) + corner_w45 * (left45 - right45), no deadband
    "v_corner",    # physics cap: speed allowed when the wall ahead is reached ...
    "decel",       # ... plus braking distance: v = sqrt(v_corner^2 + 2*decel*(gap ahead in px))
    "margin_px",   # ... gap ahead is measured minus this safety margin (px)
    "speed_steer", # 45-degree steering gets stronger with speed: w45 * (1 + speed_steer*speed/200)
]
DEFAULT_THETA = np.array([1.0, 1.0, 0.5, 0.15, 60.0, 60.0, 260.0, 10.0, 100.0, 0.0, 1.0,
                          100.0, 100.0, 20.0, 0.0])
N_PARAMS = len(PARAM_NAMES)
# Older files (8 or 11 numbers) load with neutral values for the newer rules,
# so they drive exactly as before.
NEUTRAL_EXTRA = np.array([100.0, 0.0, 1.0, 1000.0, 100.0, 0.0, 0.0])
TILE_PX = 80.0
# Mutation step for each parameter (scaled by sigma).
STEP = np.array([0.2, 0.2, 0.2, 0.05, 10.0, 10.0, 20.0, 5.0, 0.2, 0.1, 0.2, 15.0, 10.0, 5.0, 0.2])


class DivaDrive:
    def __init__(self) -> None:
        self.score = 0.0
        self.chars = string.ascii_letters + string.digits
        self.x = self.y = 0.0
        self.speed = 0.0
        self.init_param()

    def init_param(self) -> None:
        self.theta = DEFAULT_THETA.copy()
        self.sigma = 1.0
        self.NAME = "DivaDrive_" + "".join(random.choices(self.chars, k=4))
        self.store()

    # ---- driving -------------------------------------------------------
    def passcardata(self, x: float, y: float, speed: float) -> None:
        self.x, self.y, self.speed = x, y, speed

    def decide(self, data: Sequence[float]) -> np.ndarray:
        r = np.asarray(data, dtype=float).ravel()
        if r.size < 9 or not np.any(r):
            # First step: sensors are still zero, just roll forward.
            return np.array([1.0, 0.0, 0.0, 0.0])
        (w90, w45, w20, dead, v_base, v_gain, v_max, gap, look20, corner_at, corner_w45,
         v_corner, decel, margin_px, speed_steer) = self.theta

        front = min(r[3], r[4], r[5], look20 * r[2], look20 * r[6])

        if front < corner_at:
            # Corner mode: wall close ahead, commit to the more open side.
            steer = (r[8] - r[0]) + corner_w45 * (r[7] - r[1])
            left, right = steer > 0, steer < 0
        else:
            k45 = w45 * (1.0 + speed_steer * self.speed / 200.0)
            steer = w90 * (r[8] - r[0]) + k45 * (r[7] - r[1]) + w20 * (r[6] - r[2])
            left = steer > dead
            right = steer < -dead

        target = min(v_max, v_base + v_gain * front)
        # Physics: how fast can I go and still slow down to v_corner before the wall?
        room = max(0.0, front * TILE_PX - margin_px)
        target = min(target, float(np.sqrt(v_corner ** 2 + 2.0 * decel * room)))
        accelerate = self.speed < target
        brake = self.speed > target + gap

        return np.array([float(accelerate), float(brake), float(left), float(right)])

    def calculate_score(self, distance: float, time: float, no: int) -> None:
        # Distance alone rewards circling, but walls end the run on this track,
        # so distance travelled is a fair proxy for progress along the lap.
        self.score = float(distance)

    def getscore(self) -> float:
        return self.score

    # ---- evolution -----------------------------------------------------
    def mutate(self) -> None:
        # Self-adaptive mutation size, inherited by offspring.
        self.sigma = float(np.clip(self.sigma * np.exp(0.2 * np_random.randn()), 0.1, 3.0))
        self.theta = self.theta + self.sigma * STEP * np_random.randn(N_PARAMS)
        self.theta[3:10] = np.maximum(self.theta[3:10], 0.0)  # thresholds and speeds stay non-negative
        self.theta[11:14] = np.maximum(self.theta[11:14], 0.0)
        self.NAME += "_M" + "".join(random.choices(self.chars, k=2))
        self.NAME = self.NAME[-60:]
        self.store()

    def store(self) -> None:
        self.parameters = copy.deepcopy({
            "theta": self.theta,
            "sigma": np.float64(self.sigma),
            "NAME": self.NAME,
        })

    def get_parameters(self) -> dict[str, Any]:
        self.store()
        return copy.deepcopy(self.parameters)

    def set_parameters(self, parameters: Any) -> None:
        if "theta" not in parameters:
            raise ValueError("DivaDrive expects a 'theta' array in the NPZ file.")
        theta = np.array(parameters["theta"], dtype=float, copy=True).ravel()
        if theta.shape in ((8,), (11,)):
            theta = np.concatenate([theta, NEUTRAL_EXTRA[theta.size - 8:]])
        if theta.shape != (N_PARAMS,) or not np.isfinite(theta).all():
            raise ValueError(f"theta must contain {N_PARAMS} (or 8 / 11) finite numbers.")
        sigma = float(np.asarray(parameters["sigma"]).item()) if "sigma" in parameters else 1.0
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("sigma must be a positive finite number.")
        self.theta, self.sigma = theta, sigma
        if "NAME" in parameters:
            self.NAME = str(np.asarray(parameters["NAME"]).item())
        self.store()


if __name__ == "__main__":
    brain = DivaDrive()
    print(brain.decide(np.ones(9)))
