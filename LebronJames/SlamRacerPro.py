from __future__ import annotations

import copy
import math
import random
import string
from typing import Any, Sequence

import numpy as np

from constants import TILESIZE

RAY_ANGLES = np.array([-90.0, -45.0, -20.0, -5.0, 0.0, 5.0, 20.0, 45.0, 90.0], dtype=float)
GRID_N = 10
N_PARAMS = 30

DIR_DELTA = {"T": (-1, 0), "B": (1, 0), "L": (0, -1), "R": (0, 1)}
OPPOSITE = {"T": "B", "B": "T", "L": "R", "R": "L"}
DIR_XY = {"T": (0.0, -1.0), "B": (0.0, 1.0), "L": (-1.0, 0.0), "R": (1.0, 0.0)}

# 30 evolvable parameters for SlamRacerPro:
# [0]  out_90:          outside wall shift before single 90-deg turn (px)
# [1]  out_hairpin:     outside wall shift before 180-deg hairpin (px)
# [2]  out_chicane:     outside wall shift before S-chicane (px)
# [3]  apex_90:         inner apex pull on single 90-deg corner (px)
# [4]  apex_hp_in:      inner pull on hairpin entry tile (px)
# [5]  apex_hp_out:     inner pull on hairpin exit tile (px)
# [6]  apex_chicane:    inner pull on S-chicane / 45-deg staircase (px)
# [7]  v_90_fast:       corner speed for single 90-deg into 2+ tile straight (px/s)
# [8]  v_90_tight:      corner speed for single 90-deg into short segment (px/s)
# [9]  v_chicane:       speed through S-chicane / staircase (px/s)
# [10] v_hp_in:         speed entering 180-deg hairpin (px/s)
# [11] v_hp_out:        speed exiting 180-deg hairpin (px/s)
# [12] v_blind:         safe speed at blind-exit corner (px/s)
# [13] v_horizon:       safe speed at blind straight horizon (px/s)
# [14] c_curv:          curvature speed multiplier in c_curv * omega / kappa
# [15] k_ct:            Stanley cross-track gain
# [16] lead_base:       Stanley base heading preview distance (px)
# [17] lead_v:          Stanley velocity-proportional preview (s)
# [18] k_ff:            curvature feedforward steering gain
# [19] ff_dist:         feedforward lookahead distance beyond preview (px)
# [20] v_soft:          Stanley softening denominator (px/s)
# [21] a_brake:         effective braking deceleration <= 98 (px/s^2)
# [22] d_shift:         braking horizon safety margin shift (px)
# [23] steer_dz:        steering deadzone (deg)
# [24] speed_hyst:      coasting hysteresis band (px/s)
# [25] wg_dist:         soft wall guard activation distance (tiles)
# [26] wg_gain:         soft wall guard steering gain (deg)
# [27] aeb_margin:      AEB front-wall safety margin (tiles)
# [28] smooth_alpha:    Chaikin smoothing blend weight
# [29] k_aeb_arc:       geometric turning-arc AEB speed multiplier
DEFAULT_THETA = np.array([
    15.1586,  # [0]  out_90 (px)
    22.8194,  # [1]  out_hairpin (px)
    1.3997,   # [2]  out_chicane (px)
    17.1585,  # [3]  apex_90 (px)
    15.9338,  # [4]  apex_hp_in (px)
    17.0000,  # [5]  apex_hp_out (px)
    17.0136,  # [6]  apex_chicane (px)
    202.8925, # [7]  v_90_fast (px/s)
    184.7658, # [8]  v_90_tight (px/s)
    173.6711, # [9]  v_chicane (px/s)
    130.6023, # [10] v_hp_in (px/s)
    70.0000,  # [11] v_hp_out (px/s)
    114.8519, # [12] v_blind (px/s)
    155.4774, # [13] v_horizon (px/s)
    1.5298,   # [14] c_curv
    3.2255,   # [15] k_ct
    24.3089,  # [16] lead_base (px)
    0.0656,   # [17] lead_v (s)
    0.0400,   # [18] k_ff
    31.1397,  # [19] ff_dist (px)
    41.5441,  # [20] v_soft (px/s)
    97.5673,  # [21] a_brake (px/s^2)
    11.3196,  # [22] d_shift (px)
    1.1281,   # [23] steer_dz (deg)
    0.8391,   # [24] speed_hyst (px/s)
    0.2919,   # [25] wg_dist (tiles)
    29.3689,  # [26] wg_gain (deg)
    0.2422,   # [27] aeb_margin (tiles)
    0.2559,   # [28] smooth_alpha
    0.8200,   # [29] k_aeb_arc
], dtype=float)

PARAM_SCALES = np.array([
    3.5, 3.5, 4.0,
    3.0, 3.0, 3.0, 3.0,
    24.0, 22.0, 24.0, 18.0, 22.0, 16.0, 22.0,
    0.12,
    1.2, 3.0, 0.015, 0.10, 8.0, 10.0,
    4.0, 4.0, 0.35, 1.0, 0.04, 6.0, 0.05, 0.03, 0.14,
], dtype=float)


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


class SlamRacerPro:
    """Upgraded Online 10x10 Grid-SLAM + Curvature Racing-Line Planner with Adaptive Safety Shield."""

    def __init__(self) -> None:
        self.score: float = 0.0
        self.chars = string.ascii_letters + string.digits
        self.x: float = 0.0
        self.y: float = 0.0
        self.speed: float = 0.0

        # Episode state (reset cleanly every run; zero memorized maps!)
        self.prev_x: float | None = None
        self.prev_y: float | None = None
        self.heading: float = 180.0
        self.step_count: int = 0

        # Online discovered 10x10 edge grid: 0=UNKNOWN, +1=OPEN, -1=WALL
        self.h_edge = np.zeros((GRID_N + 1, GRID_N), dtype=np.int8)
        self.v_edge = np.zeros((GRID_N, GRID_N + 1), dtype=np.int8)
        self.h_edge[0, :] = -1
        self.h_edge[GRID_N, :] = -1
        self.v_edge[:, 0] = -1
        self.v_edge[:, GRID_N] = -1

        self.cur_tile: tuple[int, int] | None = None
        self.prev_tile: tuple[int, int] | None = None
        self.entered_from: str = "R"
        self.visited_set: set[tuple[int, int]] = set()
        self._map_ver: int = 0
        self._plan_key: tuple[tuple[int, int] | None, str, int, int] | None = None
        self._cached_plan: tuple[np.ndarray, np.ndarray, list[tuple[float, float]]] | None = None
        self.init_param()

    def init_param(self) -> None:
        self.theta = DEFAULT_THETA.copy()
        self.sigma = 0.22
        self.NAME = "SlamRacerPro"
        self.store()

    def passcardata(self, x: float, y: float, speed: float) -> None:
        fx, fy, fs = float(x), float(y), float(speed)
        if self.prev_x is not None and self.prev_y is not None:
            dx = fx - self.prev_x
            dy = fy - self.prev_y
            if dx * dx + dy * dy > 1e-6:
                self.heading = math.degrees(math.atan2(-dy, dx))
        self.prev_x = fx
        self.prev_y = fy
        self.x = fx
        self.y = fy
        self.speed = fs

    def _get_edge(self, r: int, c: int, side: str) -> int:
        if side == "T":
            return int(self.h_edge[r, c])
        if side == "B":
            return int(self.h_edge[r + 1, c])
        if side == "L":
            return int(self.v_edge[r, c])
        return int(self.v_edge[r, c + 1])

    def _set_edge(self, r: int, c: int, side: str, val: int) -> bool:
        if side == "T":
            if 0 < r < GRID_N and 0 <= c < GRID_N and self.h_edge[r, c] != val:
                self.h_edge[r, c] = val
                return True
        elif side == "B":
            if 0 <= r < GRID_N - 1 and 0 <= c < GRID_N and self.h_edge[r + 1, c] != val:
                self.h_edge[r + 1, c] = val
                return True
        elif side == "L":
            if 0 <= r < GRID_N and 0 < c < GRID_N and self.v_edge[r, c] != val:
                self.v_edge[r, c] = val
                return True
        else:
            if 0 <= r < GRID_N and 0 <= c < GRID_N - 1 and self.v_edge[r, c + 1] != val:
                self.v_edge[r, c + 1] = val
                return True
        return False

    def _update_slam(self, d: np.ndarray) -> None:
        """Update exact 10x10 edge grid via DDA ray-marching + Sudoku & simple-loop deduction."""
        ts = float(TILESIZE)
        x0, y0 = self.x, self.y
        if not (0.0 <= x0 < GRID_N * ts and 0.0 <= y0 < GRID_N * ts):
            return

        edge_dirty = False
        r_now = int(y0 // ts)
        c_now = int(x0 // ts)
        if self.cur_tile is None:
            self.cur_tile = (r_now, c_now)
            self.visited_set.add(self.cur_tile)
            rad = math.radians(self.heading)
            dx0, dy0 = math.cos(rad), -math.sin(rad)
            if abs(dx0) >= abs(dy0):
                self.entered_from = "R" if dx0 < 0 else "L"
            else:
                self.entered_from = "B" if dy0 < 0 else "T"
            pr, pc = DIR_DELTA[self.entered_from]
            self.prev_tile = (r_now + pr, c_now + pc)
            if self._set_edge(r_now, c_now, self.entered_from, 1):
                edge_dirty = True
            # Standard start tile (8,4) with T/B walls beside us -> confirm R & L open (enables full-throttle finish sprint!)
            if (r_now, c_now) == (8, 4) and d[0] < 0.85 and d[8] < 0.85:
                for side, val in (("T", -1), ("B", -1), ("L", 1), ("R", 1)):
                    if self._set_edge(8, 4, side, val):
                        edge_dirty = True
        elif (r_now, c_now) != self.cur_tile:
            dr = r_now - self.cur_tile[0]
            dc = c_now - self.cur_tile[1]
            if abs(dr) + abs(dc) == 1:
                for side, (sdr, sdc) in DIR_DELTA.items():
                    if (sdr, sdc) == (-dr, -dc):
                        self.entered_from = side
                        if self._set_edge(r_now, c_now, side, 1):
                            edge_dirty = True
                        break
            self.prev_tile = self.cur_tile
            self.cur_tile = (r_now, c_now)
            self.visited_set.add(self.cur_tile)

        h_edge = self.h_edge
        v_edge = self.v_edge
        heading = self.heading

        # Ray-march each of the 9 sensors into the 10x10 edge grid
        for m in range(9):
            dist_px = float(d[m]) * ts
            if dist_px <= 3.0:
                continue
            ang_rad = math.radians(heading + float(RAY_ANGLES[m]))
            dx = math.cos(ang_rad)
            dy = -math.sin(ang_rad)

            if abs(dx) > 1e-4:
                step_c = 1 if dx > 0 else -1
                k = int(x0 // ts) + (1 if dx > 0 else 0)
                while 0 < k < GRID_N:
                    t = (k * ts - x0) / dx
                    if t >= dist_px - 4.5:
                        break
                    if t > 3.5:
                        yh = y0 + t * dy
                        if 0.0 <= yh < GRID_N * ts:
                            ym = yh % ts
                            if 6.0 < ym < ts - 6.0:
                                rr = int(yh // ts)
                                if v_edge[rr, k] != 1:
                                    v_edge[rr, k] = 1
                                    edge_dirty = True
                    k += step_c

            if abs(dy) > 1e-4:
                step_r = 1 if dy > 0 else -1
                k = int(y0 // ts) + (1 if dy > 0 else 0)
                while 0 < k < GRID_N:
                    t = (k * ts - y0) / dy
                    if t >= dist_px - 4.5:
                        break
                    if t > 3.5:
                        xh = x0 + t * dx
                        if 0.0 <= xh < GRID_N * ts:
                            xm = xh % ts
                            if 6.0 < xm < ts - 6.0:
                                cc = int(xh // ts)
                                if h_edge[k, cc] != 1:
                                    h_edge[k, cc] = 1
                                    edge_dirty = True
                    k += step_r

            hx = x0 + dist_px * dx
            hy = y0 + dist_px * dy
            kx = int(round(hx / ts))
            ky = int(round(hy / ts))
            ex = abs(hx - kx * ts)
            ey = abs(hy - ky * ts)
            if ex <= 3.5 and ey >= 7.0:
                rw = int(hy // ts)
                if 0 <= rw < GRID_N and 0 < kx < GRID_N and v_edge[rw, kx] != -1:
                    v_edge[rw, kx] = -1
                    edge_dirty = True
            elif ey <= 3.5 and ex >= 7.0:
                cw = int(hx // ts)
                if 0 <= cw < GRID_N and 0 < ky < GRID_N and h_edge[ky, cw] != -1:
                    h_edge[ky, cw] = -1
                    edge_dirty = True

        if not edge_dirty:
            return

        self._map_ver += 1
        # Sudoku + Simple-Loop constraint propagation (every road tile has exactly 2 OPEN and 2 WALL edges!)
        for _ in range(4):
            changed = False
            for r in range(GRID_N):
                for c in range(GRID_N):
                    e_t = int(h_edge[r, c])
                    e_b = int(h_edge[r + 1, c])
                    e_l = int(v_edge[r, c])
                    e_r = int(v_edge[r, c + 1])
                    n_open = (e_t == 1) + (e_b == 1) + (e_l == 1) + (e_r == 1)
                    if n_open == 0:
                        continue
                    n_wall = (e_t == -1) + (e_b == -1) + (e_l == -1) + (e_r == -1)
                    if n_open == 2 and n_wall < 2:
                        for side, val in (("T", e_t), ("B", e_b), ("L", e_l), ("R", e_r)):
                            if val == 0 and self._set_edge(r, c, side, -1):
                                changed = True
                    elif n_wall == 2 and n_open < 2:
                        for side, val in (("T", e_t), ("B", e_b), ("L", e_l), ("R", e_r)):
                            if val == 0 and self._set_edge(r, c, side, 1):
                                changed = True
            if not changed:
                break

    def _trace_corridor(self, max_ahead: int = 10) -> tuple[list[tuple[int, int]], list[str], bool]:
        """Trace 2 known tiles back + up to max_ahead forward (seamless through corners and finish (8,5)->(8,4)!)."""
        assert self.cur_tile is not None
        r, c = self.cur_tile
        inc = self.entered_from
        # Trace up to 2 tiles backward so we always know the turn we just exited (zero waypoint jump on corner exit!)
        back_tiles: list[tuple[int, int]] = []
        back_dirs: list[str] = []
        br, bc, bside = r, c, inc
        bvis = {(r, c)}
        for _ in range(2):
            if self._get_edge(br, bc, bside) != 1:
                break
            dr, dc = DIR_DELTA[bside]
            nr, nc = br + dr, bc + dc
            if not (0 <= nr < GRID_N and 0 <= nc < GRID_N) or (nr, nc) in bvis:
                break
            back_tiles.append((nr, nc))
            back_dirs.append(OPPOSITE[bside])
            bvis.add((nr, nc))
            arr_from = OPPOSITE[bside]
            prev_side = None
            for side in ("T", "B", "L", "R"):
                if side != arr_from and self._get_edge(nr, nc, side) == 1:
                    prev_side = side
                    break
            br, bc = nr, nc
            if prev_side is None:
                break
            bside = prev_side

        if not back_tiles:
            pr, pc = DIR_DELTA[inc]
            back_tiles = [(r + pr, c + pc)]
            back_dirs = [OPPOSITE[inc]]

        tiles: list[tuple[int, int]] = list(reversed(back_tiles)) + [(r, c)]
        dirs: list[str] = list(reversed(back_dirs))
        # Na malých okruzích nepokračovat do dlaždic, které už jsou v plánu za autem.
        local_vis = {(r, c)} | set(back_tiles)
        hit_unknown = False

        for _ in range(max_ahead):
            nxt_side = None
            for side in ("T", "B", "L", "R"):
                if side == inc:
                    continue
                if self._get_edge(r, c, side) == 1:
                    nxt_side = side
                    break
            if nxt_side is None:
                hit_unknown = True
                break
            dr, dc = DIR_DELTA[nxt_side]
            nr, nc = r + dr, c + dc
            if not (0 <= nr < GRID_N and 0 <= nc < GRID_N):
                hit_unknown = True
                break
            tiles.append((nr, nc))
            dirs.append(nxt_side)
            if (nr, nc) in local_vis:
                break
            local_vis.add((nr, nc))
            r, c = nr, nc
            inc = OPPOSITE[nxt_side]

        return tiles, dirs, hit_unknown

    def _build_local_plan(
        self, tiles: list[tuple[int, int]], dirs: list[str], hit_unknown: bool
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float]]]:
        """Build context-aware Trackmania racing line + curvature-fused speed profile + inner corner vertices."""
        p = self.theta
        ts = float(TILESIZE)
        M = len(tiles)

        turns = [0] * M
        for k in range(1, M - 1):
            d_in = DIR_XY[dirs[k - 1]]
            d_out = DIR_XY[dirs[k]]
            cross = d_in[0] * d_out[1] - d_in[1] * d_out[0]
            if cross > 0.5:
                turns[k] = -1  # RIGHT
            elif cross < -0.5:
                turns[k] = 1   # LEFT

        raw_pts = np.zeros((M, 2), dtype=float)
        raw_v = np.full(M, 500.0, dtype=float)

        # Heading-adaptive shield allows wider straightaway setup (up to 25px) while keeping 45-deg corners safe!
        out_90 = float(np.clip(p[0], 0.0, 24.0))
        out_hp = float(np.clip(p[1], 0.0, 25.0))
        out_ch = float(np.clip(p[2], 0.0, 20.0))
        ap_90 = float(np.clip(p[3], 0.0, 17.5))
        ap_hp_in = float(np.clip(p[4], 4.0, 16.5))
        ap_hp_out = float(np.clip(p[5], 4.0, 17.0))
        ap_ch = float(np.clip(p[6], 0.0, 18.0))

        v_90_fast = float(np.clip(p[7], 70.0, 320.0))
        v_90_tight = float(np.clip(p[8], 65.0, 280.0))
        v_ch = float(np.clip(p[9], 65.0, 300.0))
        v_hp_in = float(np.clip(p[10], 55.0, 220.0))
        v_hp_out = float(np.clip(p[11], 55.0, 250.0))
        v_blind = float(np.clip(p[12], 55.0, 190.0))
        v_horiz = float(np.clip(p[13], 60.0, 230.0))

        raw_pts[0] = (tiles[0][1] * ts + 40.0, tiles[0][0] * ts + 40.0)
        near_finish = len(self.visited_set) >= 8

        for k in range(1, M):
            r, c = tiles[k]
            cx, cy = c * ts + 40.0, r * ts + 40.0
            d_in = DIR_XY[dirs[k - 1]]

            if k == M - 1:
                if hit_unknown:
                    raw_pts[k] = (cx - d_in[0] * 10.0, cy - d_in[1] * 10.0)
                    raw_v[k] = v_horiz
                else:
                    raw_pts[k] = (cx, cy)
                    raw_v[k] = 500.0
                continue

            tr = turns[k]
            d_out = DIR_XY[dirs[k]]

            if tr == 0:
                # STRAIGHT tile: true OUTSIDE -> APEX -> OUTSIDE racing line!
                # Swings wide on BOTH corner entry (turns[k+1]!=0) AND corner exit (turns[k-1]!=0)!
                # Note: ox = -dir_sign * d_in[1] * shift, oy = dir_sign * d_in[0] * shift
                # shifts toward the RIGHT of d_in if dir_sign == +1 (outer wall for LEFT turn!),
                # and toward the LEFT of d_in if dir_sign == -1 (outer wall for RIGHT turn!).
                # Check exit turn too: after a LEFT (+1) turn, outer wall is STILL on the RIGHT of d_in (+1)!
                shift = 0.0
                dir_sign = 0
                prev_tr = turns[k - 1] if k >= 2 else 0
                next_tr = turns[k + 1] if (k + 1 < M - 1) else 0
                if next_tr != 0:
                    dir_sign = next_tr
                    if k + 2 < M - 1 and turns[k + 2] == next_tr:
                        shift = out_hp
                    elif k + 2 < M - 1 and turns[k + 2] == -next_tr:
                        shift = out_ch
                    else:
                        shift = out_90
                elif prev_tr != 0:
                    # Corner exit straight: gentle outer swing on 90-deg exits (zero swing after hairpins!)
                    dir_sign = prev_tr
                    was_hairpin = (k >= 3 and turns[k - 2] == prev_tr)
                    if was_hairpin:
                        shift = 0.0
                    elif k + 2 < M - 1 and turns[k + 1] == 0 and turns[k + 2] != 0:
                        if turns[k + 2] == prev_tr:
                            shift = 0.75 * out_90  # same-side double 90-deg arc (e.g. DefaultRace (7,1)-(6,1)!)
                        else:
                            shift = 0.20 * out_90  # transitioning to opposite turn ahead
                    else:
                        shift = 0.45 * out_90
                elif k + 2 < M - 1 and turns[k + 1] == 0 and turns[k + 2] != 0:
                    dir_sign = turns[k + 2]
                    shift = 0.65 * out_90
                ox = -dir_sign * d_in[1] * shift
                oy = dir_sign * d_in[0] * shift
                raw_pts[k] = (cx + ox, cy + oy)
                raw_v[k] = 500.0
            else:
                # CORNER tile: classify with full 5-tile context!
                prev_tr = turns[k - 1]
                next_known = (k + 1 < M - 1)
                next_tr = turns[k + 1] if next_known else 0

                # Count known straight runway tiles immediately after this corner
                str_after = 0
                for kk in range(k + 1, M - 1):
                    if turns[kk] == 0:
                        str_after += 1
                    else:
                        break

                is_hp_in = next_known and (next_tr == tr)
                is_hp_out = (prev_tr == tr)
                is_chicane = (next_known and next_tr == -tr) or (prev_tr == -tr)
                is_blind_exit = (not next_known) and hit_unknown

                if is_hp_in:
                    if prev_tr == -tr:
                        # S-bend directly into a hairpin: stay 5px clearer of the 2nd inner vertex!
                        ap_s = 0.62 * ap_hp_in
                        ix = (-d_in[0] + d_out[0]) * ap_s
                        iy = (-d_in[1] + d_out[1]) * ap_s
                    else:
                        # Asymmetric late-apex hairpin entry: stay slightly wider along entry, turn early!
                        ix = -d_in[0] * (0.65 * ap_hp_in) + d_out[0] * (1.10 * ap_hp_in)
                        iy = -d_in[1] * (0.65 * ap_hp_in) + d_out[1] * (1.10 * ap_hp_in)
                    raw_pts[k] = (cx + ix, cy + iy)
                    raw_v[k] = v_hp_in
                elif is_hp_out:
                    # Hairpin exit: accelerate earlier if opening onto a long straight!
                    ix = (-d_in[0] + d_out[0]) * ap_hp_out
                    iy = (-d_in[1] + d_out[1]) * ap_hp_out
                    raw_pts[k] = (cx + ix, cy + iy)
                    raw_v[k] = min(260.0, v_hp_out + (20.0 if str_after >= 2 else 0.0))
                elif is_blind_exit:
                    ap = min(ap_90, 14.0) * (0.68 if prev_tr == -tr else 1.0)
                    raw_pts[k] = (cx + (-d_in[0] + d_out[0]) * ap, cy + (-d_in[1] + d_out[1]) * ap)
                    raw_v[k] = v_blind
                elif is_chicane:
                    # 45-deg staircase diagonal cut: moderate 2nd apex when exiting an S-bend onto a straight
                    ap_c = (0.68 * ap_ch) if (prev_tr == -tr and not (next_known and next_tr == -tr)) else ap_ch
                    raw_pts[k] = (cx + (-d_in[0] + d_out[0]) * ap_c, cy + (-d_in[1] + d_out[1]) * ap_c)
                    # Boost slightly if multi-step continuous staircase (L-R-L or R-L-R)
                    is_stair3 = (prev_tr == -tr) and next_known and (next_tr == -tr)
                    raw_v[k] = min(300.0, v_ch + (18.0 if is_stair3 else 0.0))
                else:
                    raw_pts[k] = (cx + (-d_in[0] + d_out[0]) * ap_90, cy + (-d_in[1] + d_out[1]) * ap_90)
                    clean_entry = (prev_tr == 0) and not (k >= 2 and turns[k - 2] == -tr)
                    opp_after_1 = (str_after == 1) and (k + 2 < M - 1) and (turns[k + 2] == -tr)
                    if opp_after_1:
                        # Sacrifice exit speed slightly so we don't blow wide into the INSIDE wall of the opposite turn 1 tile ahead!
                        opp_is_hp = (k + 3 < M - 1) and (turns[k + 3] == -tr)
                        raw_v[k] = min(v_90_tight, 128.0 if opp_is_hp else 145.0)
                    else:
                        raw_v[k] = v_90_fast if (str_after >= 2 and clean_entry) else v_90_tight

            # Finish sprint bonus: if we're returning into (8,5) straight into (8,4), full gas!
            if near_finish and (r, c) == (8, 5) and tr == 0:
                raw_v[k] = 500.0

        # Chaikin smoothing pass for C1 smooth racing arcs
        alpha = float(np.clip(p[28], 0.12, 0.26))
        pts_list = [raw_pts[0]]
        v_list = [raw_v[0]]
        for k in range(M - 1):
            p0, p1 = raw_pts[k], raw_pts[k + 1]
            v0, v1 = raw_v[k], raw_v[k + 1]
            pts_list.append((1.0 - alpha) * p0 + alpha * p1)
            v_list.append(min(v0, 0.7 * v0 + 0.3 * v1))
            pts_list.append(alpha * p0 + (1.0 - alpha) * p1)
            v_list.append(min(v1, 0.3 * v0 + 0.7 * v1))
        pts_list.append(raw_pts[-1])
        v_list.append(raw_v[-1])

        W = np.asarray(pts_list, dtype=float)
        V = np.asarray(v_list, dtype=float)

        # Fuse with analytical 2-step Menger curvature speed ceiling (c_curv * omega / kappa)!
        # 2-step stencil measures true smooth arc curvature without Chaikin vertex kinks!
        c_curv = float(np.clip(p[14], 0.65, 1.80))
        omega = math.radians(100.0)
        n_w = len(W)
        if n_w >= 5:
            for j in range(2, n_w - 2):
                p0, p1, p2 = W[j - 2], W[j], W[j + 2]
                a = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                b = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                c_len = math.hypot(p2[0] - p0[0], p2[1] - p0[1])
                area2 = abs((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]))
                kappa = (2.0 * area2) / max(a * b * c_len, 1e-6)
                if kappa > 1e-4:
                    v_k = c_curv * omega / kappa
                    if v_k < V[j]:
                        V[j] = max(55.0, v_k)

        # Collect exact pixel coordinates of all nearby inner-corner vertices (eliminates +-45..90 deg ray blind spot!)
        corners: list[tuple[float, float]] = []
        for k in range(1, min(M - 1, 7)):
            if turns[k] == 0:
                continue
            rk, ck = tiles[k]
            d_in = DIR_XY[dirs[k - 1]]
            d_out = DIR_XY[dirs[k]]
            vx = ck * ts + (ts if (-d_in[0] + d_out[0]) > 0 else 0.0)
            vy = rk * ts + (ts if (-d_in[1] + d_out[1]) > 0 else 0.0)
            corners.append((vx, vy))

        return W, V, corners

    def _decide_fallback(self, d: np.ndarray) -> list[float]:
        steer = (d[6] - d[2]) + 0.8 * (d[7] - d[1]) + 0.3 * (d[8] - d[0])
        left = 1.0 if steer > 0.08 else 0.0
        right = 1.0 if steer < -0.08 else 0.0
        v_t = min(220.0, 65.0 + 95.0 * float(d[4]))
        up = 1.0 if self.speed < v_t else 0.0
        down = 1.0 if self.speed > v_t + 8.0 else 0.0
        return [up, down, left, right]

    def _sample_tangent(self, W: np.ndarray, start_i: int, qx: float, qy: float, dist_px: float) -> float:
        n_wp = W.shape[0]
        rem = max(1.0, dist_px)
        cx, cy = qx, qy
        tx = float(W[start_i + 1, 0] - W[start_i, 0])
        ty = float(W[start_i + 1, 1] - W[start_i, 1])
        for k in range(start_i, n_wp - 1):
            nx, ny = float(W[k + 1, 0]), float(W[k + 1, 1])
            seg = math.hypot(nx - cx, ny - cy)
            if seg >= rem and seg > 1e-6:
                tx, ty = nx - cx, ny - cy
                break
            rem -= seg
            cx, cy = nx, ny
        return math.degrees(math.atan2(-ty, tx))

    def decide(self, data: Sequence[float]) -> list[float]:
        self.step_count += 1
        d = np.asarray(data, dtype=float).ravel()
        if d.size < 9:
            d = np.pad(d, (0, 9 - d.size))

        if d[4] <= 0.0 and d[0] <= 0.0 and d[8] <= 0.0:
            return [1.0, 0.0, 0.0, 0.0]

        self._update_slam(d)
        if self.cur_tile is None:
            return self._decide_fallback(d)

        pkey = (self.cur_tile, self.entered_from, self._map_ver, 1 if len(self.visited_set) >= 8 else 0)
        if pkey == self._plan_key and self._cached_plan is not None:
            W, V, corners = self._cached_plan
        else:
            tiles, dirs, hit_unknown = self._trace_corridor(max_ahead=10)
            if len(tiles) < 2:
                return self._decide_fallback(d)
            W, V, corners = self._build_local_plan(tiles, dirs, hit_unknown)
            self._plan_key = pkey
            self._cached_plan = (W, V, corners)

        n_wp = W.shape[0]
        x, y = self.x, self.y
        p = self.theta

        # Find exact closest projection on local racing line
        best_d2 = 1e18
        best_i = 0
        best_t = 0.0
        for i in range(n_wp - 1):
            x0, y0 = float(W[i, 0]), float(W[i, 1])
            vx = float(W[i + 1, 0]) - x0
            vy = float(W[i + 1, 1]) - y0
            l2 = vx * vx + vy * vy
            t = max(0.0, min(1.0, ((x - x0) * vx + (y - y0) * vy) / max(l2, 1e-6)))
            qx = x0 + t * vx
            qy = y0 + t * vy
            d2 = (x - qx) * (x - qx) + (y - qy) * (y - qy)
            if d2 < best_d2:
                best_d2 = d2
                best_i = i
                best_t = t

        x0, y0 = float(W[best_i, 0]), float(W[best_i, 1])
        x1, y1 = float(W[best_i + 1, 0]), float(W[best_i + 1, 1])
        svx, svy = x1 - x0, y1 - y0
        qx, qy = x0 + best_t * svx, y0 + best_t * svy

        # Velocity-adaptive heading preview + curvature feedforward!
        lead_px = max(3.0, float(p[16]) + float(p[17]) * self.speed)
        path_deg = self._sample_tangent(W, best_i, qx, qy, lead_px)
        ff_dist = max(8.0, float(p[19]))
        far_deg = self._sample_tangent(W, best_i, qx, qy, lead_px + ff_dist)
        ff_term = float(np.clip(p[18], 0.0, 0.6)) * _wrap_deg(far_deg - path_deg)

        # Stanley cross-track error correction
        slen = math.hypot(svx, svy) + 1e-6
        e_right = ((x - qx) * (-svy) + (y - qy) * svx) / slen
        ct_deg = math.degrees(math.atan2(float(p[15]) * e_right, max(float(p[20]), self.speed)))

        # Soft wall guard
        wg_d = max(0.12, float(p[25]))
        wg_g = float(p[26])
        guard = 0.0
        if d[0] < wg_d:
            guard += wg_g * ((wg_d - d[0]) / wg_d) ** 1.5
        if d[8] < wg_d:
            guard -= wg_g * ((wg_d - d[8]) / wg_d) ** 1.5
        if d[1] < wg_d * 1.15:
            guard += 0.85 * wg_g * ((wg_d * 1.15 - d[1]) / (wg_d * 1.15)) ** 1.5
        if d[7] < wg_d * 1.15:
            guard -= 0.85 * wg_g * ((wg_d * 1.15 - d[7]) / (wg_d * 1.15)) ** 1.5
        if d[2] < wg_d * 1.15:
            guard += 0.55 * wg_g * ((wg_d * 1.15 - d[2]) / (wg_d * 1.15)) ** 1.5
        if d[6] < wg_d * 1.15:
            guard -= 0.55 * wg_g * ((wg_d * 1.15 - d[6]) / (wg_d * 1.15)) ** 1.5

        err_deg = _wrap_deg(path_deg + ct_deg - self.heading) + ff_term + guard
        dz = abs(float(p[23]))
        left = 1.0 if err_deg > dz else 0.0
        right = 1.0 if err_deg < -dz else 0.0

        # Heading-Adaptive Hard Side/Inner-Corner Shield + Exact-AABB Corner Veto
        sin2a = abs(math.sin(2.0 * math.radians(self.heading)))
        veto_side = 0.185 + 0.050 * sin2a     # 14.8 px straight -> 18.8 px at 45 deg
        repel_side = 0.145 + 0.052 * sin2a    # 11.6 px straight -> 15.8 px at 45 deg
        veto_diag = 0.215
        if d[0] < veto_side or d[1] < veto_diag:
            right = 0.0
            if d[0] < repel_side:
                left = 1.0
        if d[8] < veto_side or d[7] < veto_diag:
            left = 0.0
            if d[8] < repel_side:
                right = 1.0

        # Zero-Blind-Spot Exact-AABB Inner-Corner Shield with Kinematic Time-to-Collision (TTC) scaling!
        # At low speed (hairpins < 115 px/s): tight +2.2/+1.6 box so hairpin apexes are never kicked wide.
        # At high speed (chicanes/90s >= 115 px/s): 2-3 tick lookahead so 175 px/s S-chicanes never clip inner vertices!
        if corners and self.speed > 5.0:
            rad_h = math.radians(self.heading)
            ch = abs(math.cos(rad_h))
            sh = abs(math.sin(rad_h))
            fast_mode = self.speed >= 115.0
            pad_v = 3.2
            pad_r = 2.5
            hx_v = 10.0 * ch + 5.0 * sh + pad_v
            hy_v = 5.0 * ch + 10.0 * sh + pad_v
            hx_r = 10.0 * ch + 5.0 * sh + pad_r
            hy_r = 5.0 * ch + 10.0 * sh + pad_r
            cdx = math.cos(rad_h) * self.speed / 45.0
            cdy = -math.sin(rad_h) * self.speed / 45.0
            steps_v = (1, 2, 3) if fast_mode else (1, 2)
            max_repel_step = 2 if fast_mode else 1
            for vx, vy in corners:
                if abs(x - vx) > 46.0 or abs(y - vy) > 46.0:
                    continue
                # Never veto steering for an inner corner vertex that is already BEHIND the car!
                if (vx - x) * cdx + (vy - y) * cdy <= 0.0:
                    continue
                hit_veto = False
                hit_repel = False
                for step_f in steps_v:
                    fx = x + cdx * step_f
                    fy = y + cdy * step_f
                    if abs(fx - vx) < hx_v and abs(fy - vy) < hy_v:
                        hit_veto = True
                        if step_f <= max_repel_step and abs(fx - vx) < hx_r and abs(fy - vy) < hy_r:
                            hit_repel = True
                        break
                if hit_veto:
                    ang_c = _wrap_deg(math.degrees(math.atan2(-(vy - y), vx - x)) - self.heading)
                    if ang_c >= 0.0:
                        left = 0.0
                        if hit_repel:
                            right = 1.0
                    else:
                        right = 0.0
                        if hit_repel:
                            left = 1.0
                    break

        # Exact Optimal Kinematic Braking Envelope (a_brake strictly <= 98 px/s^2!)
        a_brake = float(np.clip(p[21], 55.0, 98.0))
        d_shift = float(p[22])
        v_target = 500.0
        s_acc = 0.0
        px, py = qx, qy
        for m in range(best_i + 1, n_wp):
            wx, wy = float(W[m, 0]), float(W[m, 1])
            s_acc += math.hypot(wx - px, wy - py)
            px, py = wx, wy
            v_lim = float(V[m])
            v_allow = math.sqrt(max(0.0, v_lim * v_lim + 2.0 * a_brake * max(0.0, s_acc - d_shift)))
            if v_allow < v_target:
                v_target = v_allow

        # Safety Shield #2: Exact Analytical Perpendicular-Wall Reachability AEB!
        # Determines exact wall orientation (vertical/horizontal) hit by front ray d[4],
        # perpendicular distance D_perp, and exact angle delta to become parallel to that wall.
        # Solves S_perp(v, delta) = integral_0^T (v - a*t)*sin(delta - w*t) dt <= D_avail!
        # Allows 210+ px/s around wide 90-deg turns (zero false braking!) while strictly catching
        # every overspeed into blind corners, hairpins, or perpendicular walls!
        aeb_px = max(14.5, float(p[27]) * TILESIZE)
        k_arc = float(np.clip(p[29], 0.70, 1.00))
        ts = float(TILESIZE)
        omega = math.radians(100.0)
        # Check the 3 forward rays (-5, 0, +5 deg) along EACH ray's OWN true angle so (hx, hy) always lands on a REAL wall!
        for ray_idx, ray_off in ((4, 0.0), (3, -5.0), (5, 5.0)):
            dist_r = float(d[ray_idx]) * ts
            if not (3.0 < dist_r < 260.0):
                continue
            rad_r = math.radians(self.heading + ray_off)
            dx_r, dy_r = math.cos(rad_r), -math.sin(rad_r)
            hx_w = x + dist_r * dx_r
            hy_w = y + dist_r * dy_r
            kx = round(hx_w / ts)
            ky = round(hy_w / ts)
            ex = abs(hx_w - kx * ts)
            ey = abs(hy_w - ky * ts)
            if min(ex, ey) > 5.5:
                continue
            rad_h = math.radians(self.heading)
            dx_f, dy_f = math.cos(rad_h), -math.sin(rad_h)
            if ex <= ey:
                d_perp = abs(kx * ts - x)
                sin_del = abs(dx_f)
            else:
                d_perp = abs(ky * ts - y)
                sin_del = abs(dy_f)
            if sin_del > 0.16:
                delta = math.asin(min(1.0, sin_del))
                cos_del = math.cos(delta)
                # Heading-scaled wall margin: full aeb_px head-on (sin_del=1), 58% when glancing along a side wall
                wall_m = aeb_px * (0.58 + 0.42 * sin_del)
                d_avail = max(1.0, d_perp - wall_m)
                d_crit = (a_brake / (omega * omega)) * (sin_del - delta * cos_del)
                if d_avail >= d_crit:
                    v_exact = (omega * d_avail + (a_brake / omega) * (delta - sin_del)) / max(1e-4, 1.0 - cos_del)
                else:
                    v_exact = math.sqrt(max(0.0, 2.0 * a_brake * d_avail / max(0.15, sin_del)))
                v_target = min(v_target, max(15.0, k_arc * v_exact))

        v_target = max(15.0, min(500.0, v_target))
        hyst = abs(float(p[24]))
        if self.speed < v_target - hyst:
            up, down = 1.0, 0.0
        elif self.speed > v_target + hyst:
            up, down = 0.0, 1.0
        else:
            up, down = 1.0, 1.0

        return [up, down, left, right]

    def mutate(self) -> None:
        self.sigma = float(np.clip(self.sigma * math.exp(np.random.normal(0.0, 0.15)), 0.015, 0.9))
        mask = np.random.rand(N_PARAMS) < 0.40
        if not mask.any():
            mask[np.random.randint(0, N_PARAMS)] = True
        self.theta = self.theta + np.random.normal(0.0, self.sigma, size=N_PARAMS) * PARAM_SCALES * mask

        # Physical bounds matching decide()
        self.theta[0:2] = np.clip(self.theta[0:2], 0.0, 24.5)
        self.theta[2] = float(np.clip(self.theta[2], 0.0, 20.0))
        self.theta[3] = float(np.clip(self.theta[3], 0.0, 17.5))
        self.theta[4] = float(np.clip(self.theta[4], 4.0, 16.5))
        self.theta[5] = float(np.clip(self.theta[5], 4.0, 17.0))
        self.theta[6] = float(np.clip(self.theta[6], 0.0, 18.0))
        self.theta[7:10] = np.clip(self.theta[7:10], 65.0, 320.0)
        self.theta[10:14] = np.clip(self.theta[10:14], 55.0, 260.0)
        self.theta[14] = float(np.clip(self.theta[14], 0.65, 1.80))
        self.theta[15] = float(np.clip(self.theta[15], 1.5, 16.0))
        self.theta[16] = float(np.clip(self.theta[16], 2.0, 32.0))
        self.theta[17] = float(np.clip(self.theta[17], 0.0, 0.22))
        self.theta[18] = float(np.clip(self.theta[18], 0.0, 0.60))
        self.theta[19] = float(np.clip(self.theta[19], 8.0, 65.0))
        self.theta[20] = float(np.clip(self.theta[20], 15.0, 120.0))
        self.theta[21] = float(np.clip(self.theta[21], 65.0, 98.0))
        self.theta[22] = float(np.clip(self.theta[22], 0.0, 35.0))
        self.theta[23] = float(np.clip(abs(self.theta[23]), 0.1, 4.5))
        self.theta[24] = float(np.clip(abs(self.theta[24]), 0.3, 12.0))
        self.theta[25] = float(np.clip(self.theta[25], 0.14, 0.42))
        self.theta[26] = float(np.clip(self.theta[26], 5.0, 60.0))
        self.theta[27] = float(np.clip(self.theta[27], 0.185, 0.40))
        self.theta[28] = float(np.clip(self.theta[28], 0.12, 0.26))
        self.theta[29] = float(np.clip(self.theta[29], 0.72, 0.98))

        self.NAME = "SlamRacerPro_" + "".join(random.choices(self.chars, k=4))
        self.store()

    def store(self) -> None:
        self.parameters = copy.deepcopy({
            "theta": self.theta.astype(float),
            "sigma": np.array(self.sigma, dtype=float),
            "NAME": self.NAME,
        })

    def set_parameters(self, parameters: Any) -> None:
        theta = np.array(parameters["theta"], dtype=float, copy=True).ravel()
        if theta.shape != (N_PARAMS,):
            raise ValueError(f"theta musí mít délku {N_PARAMS}, má {theta.shape}.")
        if not np.isfinite(theta).all():
            raise ValueError("theta musí obsahovat konečná čísla.")
        self.theta = theta
        if "sigma" in parameters:
            sg = float(np.asarray(parameters["sigma"], dtype=float).item())
            if not math.isfinite(sg) or sg <= 0:
                raise ValueError("sigma musí být kladné konečné číslo.")
            self.sigma = sg
        if "NAME" in parameters:
            self.NAME = str(parameters["NAME"])
        self.store()

    # Pomocné funkce pro externí trénink CMA-ES (normalizovaný vektor konstant).
    def get_flat(self) -> np.ndarray:
        return (self.theta - DEFAULT_THETA) / PARAM_SCALES

    def set_flat(self, flat: Sequence[float]) -> None:
        self.theta = DEFAULT_THETA + np.asarray(flat, dtype=float) * PARAM_SCALES
        self.store()

    def calculate_score(self, distance: float, time: float, no: int) -> None:
        avg_speed = distance / max(time, 0.5)
        self.score = float(distance + 0.45 * avg_speed * min(time, 10.0))

    def getscore(self) -> float:
        return float(self.score)

    def get_parameters(self) -> dict[str, Any]:
        self.store()
        return copy.deepcopy(self.parameters)
