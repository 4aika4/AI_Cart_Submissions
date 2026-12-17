from __future__ import annotations

import copy
import math
import random
import string
from typing import Any, Sequence

import numpy as np
from numpy import random as np_random

try:
    from constants import TILESIZE, RAYCAST_ANGLES, TURN_SPEED, BREAK_SPEED, MAX_SPEED
except Exception:  # the race process has constants.py too; this is only a fallback
    TILESIZE, TURN_SPEED, BREAK_SPEED, MAX_SPEED = 80, 100, 100, 500
    RAYCAST_ANGLES = [-90, -45, -20, -5, 0, 5, 20, 45, 90]

# ----------------------------------------------------------------------------
# How this brain drives (version 2)
#
# 1. Driving rules (the tuned version 1): brake for the wall ahead, commit to a
#    turn when the road ahead closes, otherwise steer towards the more open side.
# 2. Map memory: walls only lie on tile edges, so every ray tells which edges
#    are walls and which are open. From that the brain learns, tile by tile,
#    where the road goes. A tile whose way out is not seen yet counts as a dead
#    end, so the brain never relies on road it has not seen.
# 3. Safety check: before each step the brain simulates the car exactly (same
#    physics and same collision rectangle as the game) and asks: after this
#    command, can the car still brake to a stop - steering if needed - without
#    touching a wall? If yes, the rule's command is used unchanged; if not, the
#    closest command that can is used instead. So the rules keep their speed,
#    and only the moves that would end in a crash are replaced.
# ----------------------------------------------------------------------------

T = float(TILESIZE)
GRID = 10
DT = 1.0 / 45.0                     # the game runs at 45 steps per second
DV = float(BREAK_SPEED) * DT        # speed change per step (braking = coasting = accelerating)
DA = float(TURN_SPEED) * DT         # heading change per step in degrees
DECEL = float(BREAK_SPEED)
RAYS = [math.radians(a) for a in RAYCAST_ANGLES]

SIDES = "TBLR"
VEC = {"T": (0.0, -1.0), "B": (0.0, 1.0), "L": (-1.0, 0.0), "R": (1.0, 0.0)}
STEP = {"T": (-1, 0), "B": (1, 0), "L": (0, -1), "R": (0, 1)}
OPP = {"T": "B", "B": "T", "L": "R", "R": "L"}

# Evolvable parameters: name -> (default, lower bound, upper bound).
PARAMS: dict[str, tuple[float, float, float]] = {
    # Free space (tiles) kept in front of the car centre when planning to stop.
    "margin": (0.62, 0.05, 2.0),
    # Scales the physically safe speed for the free space ahead (<1 = cautious).
    "brake_gain": (1.11, 0.20, 1.50),
    # Absolute speed cap in px/s (game max is 500).
    "v_max": (331.0, 60.0, 500.0),
    # Below this speed the car always accelerates, so it never stalls in a bend.
    "v_min": (66.0, 10.0, 150.0),
    # Left/right difference (tiles) ignored on straights, to stop zig-zagging.
    "deadband": (0.03, 0.0, 1.0),
    # Weight of the 20-degree rays relative to the 45-degree rays when steering.
    "w_mid": (0.0, 0.0, 2.0),
    # Side clearance (tiles, at 90 degrees) that triggers steering away from a wall.
    "side_min": (0.19, 0.05, 1.0),
    # Free space ahead (tiles) below which the car commits to a turn.
    "turn_dist": (0.68, 0.30, 3.0),
    # The turn ends once the space ahead exceeds turn_dist * turn_exit.
    "turn_exit": (1.23, 1.0, 4.0),
    # Lowest speed (px/s) held during a committed turn.
    "v_turn": (66.0, 10.0, 200.0),
    # Extra distance (px) the safety check keeps between the car and a wall.
    "sh_margin": (0.0, 0.0, 8.0),
    # Mutation size as a fraction of each parameter's range. It is inherited too.
    "sigma": (0.03, 0.005, 0.30),
}

# Added in version 2. A save from version 1 has no value for them, so they get
# the value that drives exactly like version 1.
NEW_IN_V2 = {"v_turn": lambda p: p["v_min"], "sh_margin": lambda p: 0.0}


def _escape_plans(max_steps: int = 240) -> np.ndarray:
    """Steering patterns tried while braking to a stop: +1 left, -1 right, 0 straight.

    Straight for a while, then one turn; or a turn followed by a turn the other
    way (an S-bend).
    """
    plans = [np.zeros(max_steps)]
    for side in (1.0, -1.0):
        for wait in (0, 3, 7, 12, 18, 27, 40, 55, 75):
            for turn in (4, 8, 13, 20, 28, 40, 60, max_steps):
                s = np.zeros(max_steps)
                s[wait:wait + turn] = side
                plans.append(s)
        for wait in (0, 7, 18, 40):
            for turn in (8, 13, 20, 28, 40):
                for back in (13, 28, 45, max_steps):
                    s = np.zeros(max_steps)
                    s[wait:wait + turn] = side
                    s[wait + turn:wait + turn + back] = -side
                    plans.append(s)
    return np.array(plans)


ESCAPES = _escape_plans()


def edge_key(r: int, c: int, side: str) -> tuple[int, int, int]:
    """(0, row, col): horizontal edge at y=row*T; (1, row, col): vertical edge at x=col*T."""
    if side == "T":
        return (0, r, c)
    if side == "B":
        return (0, r + 1, c)
    if side == "L":
        return (1, r, c)
    return (1, r, c + 1)


class MujMozek:
    NAME: str
    score: float

    def __init__(self) -> None:
        self.score = 0.0
        self.chars = string.ascii_letters + string.digits
        self.x = 0.0
        self.y = 0.0
        self.speed = 0.0
        self._reset_drive()
        self.init_param()

    # ----- parameters -------------------------------------------------------

    def init_param(self) -> None:
        self.p = {k: v[0] for k, v in PARAMS.items()}
        self.NAME = "MujMozek_" + "".join(random.choices(self.chars, k=4))
        self._perturb(self.p["sigma"])
        self.store()

    def _perturb(self, sigma: float) -> None:
        for key, (_, lo, hi) in PARAMS.items():
            if key == "sigma":
                continue
            self.p[key] = float(np.clip(self.p[key] + np_random.normal(0.0, sigma * (hi - lo)), lo, hi))

    def store(self) -> None:
        params: dict[str, Any] = {k: np.float64(v) for k, v in self.p.items()}
        params["NAME"] = self.NAME
        self.parameters = copy.deepcopy(params)

    def get_parameters(self) -> dict[str, Any]:
        self.store()
        return copy.deepcopy(self.parameters)

    def set_parameters(self, parameters: Any) -> None:
        loaded = {}
        for key, (_, lo, hi) in PARAMS.items():
            if key not in parameters and key in NEW_IN_V2:
                continue
            if key not in parameters:
                raise ValueError(f"MujMozek: parameter {key!r} is missing from the NPZ.")
            value = np.asarray(parameters[key], dtype=float)
            if value.shape != () or not math.isfinite(float(value)):
                raise ValueError(f"MujMozek: {key!r} must be one finite number.")
            value = float(value)
            if not lo <= value <= hi:
                raise ValueError(f"MujMozek: {key!r}={value} is outside [{lo}, {hi}].")
            loaded[key] = value
        for key, value_for in NEW_IN_V2.items():
            if key not in loaded:
                _, lo, hi = PARAMS[key]
                loaded[key] = float(min(max(value_for(loaded), lo), hi))
        self.p = loaded
        if "NAME" in parameters:
            self.NAME = str(np.asarray(parameters["NAME"]))
        self.store()

    def mutate(self) -> None:
        _, lo, hi = PARAMS["sigma"]
        self.p["sigma"] = float(np.clip(self.p["sigma"] * math.exp(np_random.normal(0.0, 0.2)), lo, hi))
        self._perturb(self.p["sigma"])
        self.NAME = self.NAME.split("_MUT")[0] + "_MUT_" + "".join(random.choices(self.chars, k=3))
        self.store()

    # ----- memory of one drive ----------------------------------------------

    def _reset_drive(self) -> None:
        self.prev: tuple[float, float] | None = None
        self.heading = 180.0          # degrees, game convention (0 = right, 90 = up)
        self.heading_known = False
        self.edges: dict[tuple[int, int, int], int] = {}
        for i in range(GRID):         # the map border is always closed
            self.edges[(0, 0, i)] = -1
            self.edges[(0, GRID, i)] = -1
            self.edges[(1, i, 0)] = -1
            self.edges[(1, i, GRID)] = -1
        self.chain: list[list] = []   # [row, col, entry side, exit side or None]
        self.cells: set[tuple[int, int]] = set()
        self.closed = False
        self.idx = 0
        self.version = 0              # bumps whenever the known road changes
        self.turn_dir = 0             # +1 committed left turn, -1 committed right turn
        self.wall_key: tuple = ()
        self.wall_rects = np.zeros((0, 4))
        self.backup: list[tuple[float, float, float]] = []   # the escape being followed
        self.last_plan: np.ndarray | None = None
        self.interventions = 0        # how often the safety check replaced a command
        self.visited: set[tuple[int, int]] = set()
        self.t_last_new = 0.0
        self.score = 0.0

    def passcardata(self, x: float, y: float, speed: float) -> None:
        x, y = float(x), float(y)
        if self.prev is not None:
            dx, dy = x - self.prev[0], y - self.prev[1]
            if dx * dx + dy * dy > 1e-18:
                self.heading = math.degrees(math.atan2(-dy, dx))
                self.heading_known = True
        self.prev = (x, y)
        self.x, self.y, self.speed = x, y, float(speed)

    # ----- learning the road from the rays ------------------------------------

    def _observe(self, data: list[float]) -> None:
        x, y = self.x, self.y
        h = math.radians(self.heading)
        edges = self.edges
        for rel, dist in zip(RAYS, data):
            steps = round(dist * T)
            if steps < 2 or steps > 1200:
                continue
            a = h + rel
            dx, dy = math.cos(a), -math.sin(a)
            hx, hy = x + steps * dx, y + steps * dy
            if 0.0 <= hx < GRID * T and 0.0 <= hy < GRID * T:
                gx, gy = round(hx / T), round(hy / T)
                ex, ey = abs(hx - gx * T), abs(hy - gy * T)
                if ey <= 2.5 and ex >= 3.5:
                    edges[(0, gy, int(hx // T))] = -1
                elif ex <= 2.5 and ey >= 3.5:
                    edges[(1, int(hy // T), gx)] = -1
            tmax = steps - 2.5
            # Edges the ray passed through are open.
            if abs(dx) > 1e-9:
                xe = x + tmax * dx
                for k in range(math.ceil(min(x, xe) / T), math.floor(max(x, xe) / T) + 1):
                    t = (k * T - x) / dx
                    if 0.0 < t < tmax:
                        yc = y + t * dy
                        if abs(yc - round(yc / T) * T) >= 3.5 and 0 <= yc < GRID * T:
                            edges[(1, int(yc // T), k)] = 1
            if abs(dy) > 1e-9:
                ye = y + tmax * dy
                for k in range(math.ceil(min(y, ye) / T), math.floor(max(y, ye) / T) + 1):
                    t = (k * T - y) / dy
                    if 0.0 < t < tmax:
                        xc = x + t * dx
                        if abs(xc - round(xc / T) * T) >= 3.5 and 0 <= xc < GRID * T:
                            edges[(0, k, int(xc // T))] = 1

    def _exit_of(self, r: int, c: int, entry: str) -> str | None:
        cands = [s for s in SIDES if s != entry]
        states = [self.edges.get(edge_key(r, c, s), 0) for s in cands]
        opened = [s for s, v in zip(cands, states) if v > 0]
        if len(opened) == 1:
            return opened[0]
        if opened:
            return None
        unknown = [s for s, v in zip(cands, states) if v == 0]
        if len(unknown) == 1:
            return unknown[0]
        # Deduction: the road never enters a tile it already used, and a lap
        # must still be able to get back to the start.
        possible = [s for s in unknown if self._can_continue(r, c, s)]
        return possible[0] if len(possible) == 1 else None

    def _can_continue(self, r: int, c: int, side: str) -> bool:
        dr, dc = STEP[side]
        n = (r + dr, c + dc)
        if not (0 <= n[0] < GRID and 0 <= n[1] < GRID):
            return False
        first = self.chain[0]
        if n == (first[0], first[1]):
            return side == OPP[first[2]]
        if n in self.cells:
            return False
        er, ec = STEP[first[2]]
        goal = (first[0] + er, first[1] + ec)
        if goal in self.cells:
            return False
        seen, stack = {n}, [n]
        while stack:
            cur = stack.pop()
            if cur == goal:
                return True
            for dr, dc in STEP.values():
                nb = (cur[0] + dr, cur[1] + dc)
                if 0 <= nb[0] < GRID and 0 <= nb[1] < GRID and nb not in seen and nb not in self.cells:
                    seen.add(nb)
                    stack.append(nb)
        return False

    def _check_chain(self) -> None:
        """Cut the chain where new ray readings contradict it."""
        for i in range(max(self.idx - 1, 0), len(self.chain)):
            r, c, e, x = self.chain[i]
            if x is None:
                return
            bad = self.edges.get(edge_key(r, c, x), 0) < 0 or any(
                self.edges.get(edge_key(r, c, s), 0) > 0 for s in SIDES if s not in (e, x))
            if bad:
                for t in self.chain[i + 1:]:
                    self.cells.discard((t[0], t[1]))
                del self.chain[i + 1:]
                self.chain[i][3] = None
                self.closed = False
                self.version += 1
                return

    def _start_chain(self, r: int, c: int, entry: str) -> None:
        self.chain = [[r, c, entry, None]]
        self.cells = {(r, c)}
        self.closed = False
        self.idx = 0
        self.version += 1

    def _extend_chain(self) -> None:
        cells = self.cells
        while not self.closed and len(self.chain) < 110:
            last = self.chain[-1]
            if last[3] is None:
                last[3] = self._exit_of(last[0], last[1], last[2])
                if last[3] is None:
                    return
                self.version += 1
            dr, dc = STEP[last[3]]
            nr, nc = last[0] + dr, last[1] + dc
            if not (0 <= nr < GRID and 0 <= nc < GRID):
                return
            first = self.chain[0]
            if (nr, nc) == (first[0], first[1]):
                if first[2] == OPP[last[3]]:
                    self.closed = True
                    self.version += 1
                return
            if (nr, nc) in cells:
                return
            self.chain.append([nr, nc, OPP[last[3]], None])
            cells.add((nr, nc))

    def _tile(self, i: int) -> list | None:
        n = len(self.chain)
        if i < 0:
            return None
        if i < n:
            return self.chain[i]
        return self.chain[i % n] if self.closed else None

    def _locate(self) -> bool:
        """Keep self.idx on the chain tile the car is in. False if the car got lost."""
        here = (int(self.y // T), int(self.x // T))
        for k in (0, 1, 2, -1, 3, -2, 4, -3):
            t = self._tile(self.idx + k)
            if t is not None and (t[0], t[1]) == here:
                self.idx += k
                if self.closed and self.idx >= 2 * len(self.chain):
                    self.idx -= len(self.chain)
                return True
        return False

    def _moving_side(self) -> str:
        hd = math.radians(self.heading)
        return max(VEC, key=lambda s: VEC[s][0] * math.cos(hd) - VEC[s][1] * math.sin(hd))

    # ----- driving ----------------------------------------------------------

    def decide(self, data: Sequence[float]) -> list[float]:
        d = [float(v) for v in data]
        if not any(d):
            # A new car (the game sends nine zeros first): forget the last drive.
            self._reset_drive()
            return [1.0, 0.0, 0.0, 0.0]
        want = self._rules(d)
        try:
            return self._safe(d, want)
        except Exception:
            return want

    def _rules(self, d: list[float]) -> list[float]:
        """Version-1 ray rules: brake for the wall ahead, turn towards open space."""
        p = self.p
        front = min(d[3], d[4], d[5])
        room = max(front - p["margin"], 0.0) * T
        v_target = min(math.sqrt(2.0 * DECEL * room) * p["brake_gain"], p["v_max"])
        if self.turn_dir == 0 and front < p["turn_dist"]:
            self.turn_dir = 1 if d[8] + d[7] > d[0] + d[1] else -1
        elif self.turn_dir != 0 and front > p["turn_dist"] * p["turn_exit"]:
            self.turn_dir = 0
        floor = p["v_turn"] if self.turn_dir != 0 else p["v_min"]
        accelerate = self.speed < max(v_target, floor)
        brake = not accelerate and self.speed > v_target
        if self.turn_dir != 0:
            left, right = self.turn_dir > 0, self.turn_dir < 0
        else:
            diff = d[7] + p["w_mid"] * d[6] - d[1] - p["w_mid"] * d[2]
            left, right = diff > p["deadband"], diff < -p["deadband"]
        if d[0] < p["side_min"] and d[8] > d[0]:
            left, right = True, False
        elif d[8] < p["side_min"] and d[0] > d[8]:
            left, right = False, True
        return [float(accelerate), float(brake), float(left), float(right)]

    # ----- safety check -------------------------------------------------------

    def _learn(self, d: list[float]) -> None:
        self._observe(d)
        try:
            if not self.chain:
                r, c = int(self.y // T), int(self.x // T)
                self._start_chain(r, c, "R" if (r, c) == (8, 4) else OPP[self._moving_side()])
            self._check_chain()
            self._extend_chain()
            if not self._locate():
                self._start_chain(int(self.y // T), int(self.x // T), OPP[self._moving_side()])
                self._extend_chain()
        except Exception:
            self.chain, self.cells, self.idx = [], set(), 0

    def _walls(self) -> np.ndarray:
        """Known walls as rectangles [x0, y0, x1, y1) like the game draws them (3 px thick)."""
        key = (len(self.edges), sum(self.edges.values()), self.version, len(self.chain),
               self.chain[-1][3] if self.chain else None)
        if key == self.wall_key:
            return self.wall_rects
        walls = {k for k, v in self.edges.items() if v < 0}
        for r, c, e, x in self.chain:
            if x is not None:
                for s in SIDES:
                    if s != e and s != x:
                        walls.add(edge_key(r, c, s))
            else:
                # Where this tile leads is not seen yet: count it as a dead end.
                # Escapes then stay on road already seen, so a wall found later
                # can never be in the way of one.
                for s in SIDES:
                    if s != e:
                        walls.add(edge_key(r, c, s))
        rects = []
        for o, r, c in walls:
            if o == 0:   # horizontal edge at y = r*T, from x = c*T
                rects.append((c * T, r * T - 1.0, c * T + T, r * T + 2.0))
            else:        # vertical edge at x = c*T, from y = r*T
                rects.append((c * T - 1.0, r * T, c * T + 2.0, r * T + T))
        self.wall_key = key
        self.wall_rects = np.array(rects, dtype=float).reshape(-1, 4)
        return self.wall_rects

    @staticmethod
    def _step(x, y, v, a, acc, brk, steer):
        """One game step for arrays of cars (same order of operations as AI_car.update)."""
        v = v + DV * acc - DV * brk
        v = np.maximum(v, 0.0)
        coast = (acc == 0) & (brk == 0)
        v = np.where(coast, np.maximum(v - DV, 0.0), v)
        v = np.minimum(v, float(MAX_SPEED))
        a = np.where(v > 0.0, a + DA * steer, a)
        rad = np.radians(a)
        x = x + np.cos(rad) * v * DT
        y = y - np.sin(rad) * v * DT
        return x, y, v, a

    def _hits(self, x, y, a, walls, m) -> np.ndarray:
        """Does the car touch a wall? The car's rectangle is computed exactly as the
        game gets it: the 10x20 sprite rotated by pygame (size cut to whole pixels),
        centred on the position cut to whole pixels."""
        rad = np.radians(a)
        s, c = np.abs(np.sin(rad)), np.abs(np.cos(rad))
        w = np.floor(10.0 * s + 20.0 * c + 1e-6)
        h = np.floor(10.0 * c + 20.0 * s + 1e-6)
        # A position a hair from a whole pixel may round either way: take both.
        x0 = np.trunc(x - 1e-6) - np.floor(w / 2.0) - m
        x1 = np.trunc(x + 1e-6) - np.floor(w / 2.0) + w + m
        y0 = np.trunc(y - 1e-6) - np.floor(h / 2.0) - m
        y1 = np.trunc(y + 1e-6) - np.floor(h / 2.0) + h + m
        x0, x1, y0, y1 = x0[..., None], x1[..., None], y0[..., None], y1[..., None]
        ov = (x0 < walls[:, 2]) & (x1 > walls[:, 0]) & (y0 < walls[:, 3]) & (y1 > walls[:, 1])
        return ov.any(axis=-1)

    def _escape(self, x, y, v, a, walls, m) -> np.ndarray | None:
        """A steering pattern that brakes to a stop without touching a wall, or None.

        While braking the speed falls by the same amount every step, so all the
        tried patterns can be rolled out at once with running sums.
        """
        n = int(math.ceil(v / DV - 1e-9))
        if n <= 0:
            return np.zeros(1)
        vs = np.maximum(v - DV * np.arange(1, n + 1), 0.0)
        moving = vs > 0.0
        for plans in (self.last_plan, ESCAPES):
            if plans is None:
                continue
            steer = plans[:, :n] * moving
            if steer.shape[1] < n:
                continue
            ang = a + DA * np.cumsum(steer, axis=1)
            rad = np.radians(ang)
            xs = x + DT * np.cumsum(np.cos(rad) * vs, axis=1)
            ys = y - DT * np.cumsum(np.sin(rad) * vs, axis=1)
            ok = ~self._hits(xs, ys, ang, walls, m).any(axis=1)
            if ok.any():
                return plans[int(np.argmax(ok))]
        return None

    def _safe(self, d: list[float], want: list[float]) -> list[float]:
        if not self.heading_known:
            return want
        self._learn(d)
        walls = self._walls()
        x, y, v, a = self.x, self.y, self.speed, self.heading
        reach = v * v / (2.0 * DECEL) + 40.0
        near = walls[(walls[:, 2] > x - reach) & (walls[:, 0] < x + reach)
                     & (walls[:, 3] > y - reach) & (walls[:, 1] < y + reach)]
        m = self.p["sh_margin"]
        acc, brk, left, right = want
        steer = (left > 0.5) - (right > 0.5)
        tries = [(acc, brk, steer)]
        if v < 15.0:
            # Nearly stopped: first look for a way to keep moving, so the car cannot get stuck.
            for s in (steer, 0, 1, -1):
                if (1.0, 0.0, s) not in tries:
                    tries.append((1.0, 0.0, s))
        for s in (steer, 0, 1, -1):
            if (0.0, 1.0, s) not in tries:
                tries.append((0.0, 1.0, s))
        for ta, tb, ts in tries:
            nx, ny, nv, na = self._step(np.array([x]), np.array([y]), np.array([v]), np.array([a]),
                                        np.array([ta]), np.array([tb]), np.array([float(ts)]))
            if self._hits(nx, ny, na, near, m)[0]:
                continue
            plan = self._escape(float(nx[0]), float(ny[0]), float(nv[0]), float(na[0]), near, m)
            if plan is not None:
                self.last_plan = np.concatenate([plan[1:], [0.0]])[None, :] if len(plan) > 1 else None
                if (ta, tb, ts) != tries[0]:
                    self.interventions += 1
                self.backup = [(0.0, 1.0, float(s)) for s in plan]
                return [float(ta), float(tb), float(ts > 0), float(ts < 0)]
        # Nothing checked out: keep following the last escape that did.
        self.interventions += 1
        if self.backup:
            ta, tb, ts = self.backup.pop(0)
            return [ta, tb, float(ts > 0), float(ts < 0)]
        return [0.0, 1.0, want[2], want[3]]

    # ----- training score -----------------------------------------------------

    def calculate_score(self, distance: float, time: float, no: int) -> None:
        # Progress = number of different tiles reached; ties go to the faster car.
        tile = (int(self.y // T), int(self.x // T))
        if tile not in self.visited:
            self.visited.add(tile)
            self.t_last_new = time
        self.score = 10.0 * len(self.visited) - min(self.t_last_new, 99.0) * 0.1

    def getscore(self) -> float:
        return self.score


if __name__ == "__main__":
    brain = MujMozek()
    print(brain.NAME, brain.decide(np.ones(9)))
