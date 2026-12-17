"""NavigatorDuo: a universal model (Navigator_ga) + a DefaultRace specialist.
The specialist takes over only when everything observed by the rays matches the DefaultRace layout and at least
72 edges have been observed (none of 1450 other maps matched for more than 66). On any other map only the universal
model drives. The agent never reads map files - it uses only its rays and position.

Generated automatically from nav5_core.py. In the game it uses only numpy and the standard library.
Inherited (NPZ): parameters from PARAM_SPEC, sigma and NAME.
"""
from __future__ import annotations

import copy
import math
import random
import string
from typing import Any, Sequence

import numpy as np
from numpy import random as np_random

# ---- NAV5 (DUO) CORE (shared code: numba in training, plain Python in the game) ----
import math

REL = (-90.0, -45.0, -20.0, -5.0, 0.0, 5.0, 20.0, 45.0, 90.0)
OMEGA = 100.0 * math.pi / 180.0       # rad/s: the car turns at this rate at any speed
DECEL = 100.0                          # px/s^2: braking and coasting
# Layout of the state array S
I_TICK, I_ANGLE, I_LEFT, I_RIGHT, I_NROUTE, I_CUR, I_DONE, I_DT = 0, 1, 2, 3, 4, 5, 6, 7
H0, V0, R0, Q0 = 100, 300, 500, 1000   # edges H (11x10), V (10x11), route (4 numbers per tile), polyline
STATE_SIZE = 1400
N_PARAMS = 15


def rot(angle):
    """Same as pygame Vector2(1, 0).rotate(angle), including the exact 0/90/180/270 cases."""
    eps = 1e-6
    a = angle % 360.0
    if a < 0:
        a += 360.0
    if (a + eps) % 90.0 < 2 * eps:
        k = int((a + eps) / 90.0)
        if k == 0 or k == 4:
            return 1.0, 0.0
        if k == 1:
            return 0.0, 1.0
        if k == 2:
            return -1.0, 0.0
        return 0.0, -1.0
    r = a * math.pi / 180.0
    return math.cos(r), math.sin(r)


def edge_idx(r, c, side):
    # side: 0 L, 1 R, 2 T, 3 B
    if side == 0:
        return V0 + r * 11 + c
    if side == 1:
        return V0 + r * 11 + c + 1
    if side == 2:
        return H0 + r * 10 + c
    return H0 + (r + 1) * 10 + c


def mark(S, idx, status):
    if S[idx] == 0.0:
        S[idx] = status


def init_state(S):
    for i in range(STATE_SIZE):
        S[i] = 0.0
    S[I_ANGLE] = 180.0
    S[I_CUR] = -1.0
    for c in range(10):                      # the map border is always a wall
        S[H0 + c] = 2.0
        S[H0 + 100 + c] = 2.0
    for r in range(10):
        S[V0 + r * 11] = 2.0
        S[V0 + r * 11 + 10] = 2.0
    S[edge_idx(8, 4, 2)] = 2.0               # start tile road_dirt42: walls on top and bottom
    S[edge_idx(8, 4, 3)] = 2.0
    S[edge_idx(8, 4, 0)] = 1.0
    S[edge_idx(8, 4, 1)] = 1.0
    S[R0] = 8.0; S[R0 + 1] = 3.0; S[R0 + 2] = 1.0; S[R0 + 3] = -1.0   # first tile (8,3), entered from the right
    S[I_NROUTE] = 1.0


def update_map(S, rays, x0, y0, angle):
    for i in range(9):
        n = rays[i] * 80.0
        if n < 1.5:
            continue
        dx, dy = rot(-(angle + REL[i]))
        tmax = n - 2.5
        if dx > 1e-9 or dx < -1e-9:
            if dx > 0:
                k = int(math.floor(x0 / 80.0)) + 1
                st = 1
            else:
                k = int(math.ceil(x0 / 80.0)) - 1
                st = -1
            while 0 <= k <= 10:
                t = (80.0 * k - x0) / dx
                if t > tmax:
                    break
                if t > 0.5:
                    yc = y0 + t * dy
                    row = int(math.floor(yc / 80.0))
                    off = yc - 80.0 * row
                    if 0 <= row < 10 and 4.0 <= off <= 76.0:
                        mark(S, V0 + row * 11 + k, 1.0)
                k += st
        if dy > 1e-9 or dy < -1e-9:
            if dy > 0:
                k = int(math.floor(y0 / 80.0)) + 1
                st = 1
            else:
                k = int(math.ceil(y0 / 80.0)) - 1
                st = -1
            while 0 <= k <= 10:
                t = (80.0 * k - y0) / dy
                if t > tmax:
                    break
                if t > 0.5:
                    xc = x0 + t * dx
                    col = int(math.floor(xc / 80.0))
                    off = xc - 80.0 * col
                    if 0 <= col < 10 and 4.0 <= off <= 76.0:
                        mark(S, H0 + k * 10 + col, 1.0)
                k += st
        if n < 1130.0:
            hx = x0 + n * dx
            hy = y0 + n * dy
            kx = int(math.floor(hx / 80.0 + 0.5))
            ky = int(math.floor(hy / 80.0 + 0.5))
            ex = abs(hx - 80.0 * kx)
            ey = abs(hy - 80.0 * ky)
            if ex <= 2.6 and ey > 3.5:
                row = int(math.floor(hy / 80.0))
                if 0 <= row < 10 and 0 <= kx <= 10:
                    mark(S, V0 + row * 11 + kx, 2.0)
            elif ey <= 2.6 and ex > 3.5:
                col = int(math.floor(hx / 80.0))
                if 0 <= col < 10 and 0 <= ky <= 10:
                    mark(S, H0 + ky * 10 + col, 2.0)


def tile_exit(S, r, c, entry):
    nwall = 0
    nunk = 0
    unk = -1
    for s in range(4):
        if s == entry:
            continue
        st = S[edge_idx(r, c, s)]
        if st == 1.0:
            return s
        if st == 2.0:
            nwall += 1
        else:
            nunk += 1
            unk = s
    if nwall == 2 and nunk == 1:
        return unk
    return -1


def update_route(S):
    n = int(S[I_NROUTE])
    while n < 100 and S[I_DONE] == 0.0:
        b = R0 + 4 * (n - 1)
        r = int(S[b]); c = int(S[b + 1]); ent = int(S[b + 2]); ex = int(S[b + 3])
        if ex < 0:
            ex = tile_exit(S, r, c, ent)
            if ex < 0:
                break
            S[b + 3] = ex
            S[edge_idx(r, c, ex)] = 1.0
        nr = r; nc = c
        if ex == 0:
            nc = c - 1
        elif ex == 1:
            nc = c + 1
        elif ex == 2:
            nr = r - 1
        else:
            nr = r + 1
        if nr == 8 and nc == 4:
            S[I_DONE] = 1.0
            break
        if nr < 0 or nr > 9 or nc < 0 or nc > 9:
            break
        nb = R0 + 4 * n
        S[nb] = nr; S[nb + 1] = nc
        S[nb + 2] = ex ^ 1          # opposite side: L<->R (0,1), T<->B (2,3)
        S[nb + 3] = -1.0
        n += 1
    S[I_NROUTE] = n


def side_mid(r, c, s):
    if s == 0:
        return 80.0 * c, 80.0 * r + 40.0
    if s == 1:
        return 80.0 * c + 80.0, 80.0 * r + 40.0
    if s == 2:
        return 80.0 * c + 40.0, 80.0 * r
    return 80.0 * c + 40.0, 80.0 * r + 80.0


def wrap(a):
    while a > 180.0:
        a -= 360.0
    while a < -180.0:
        a += 360.0
    return a


def perceive(p, S, rays, x, y, speed):
    # p: 0 L0, 1 L1, 2 dz, 3 C0, 4 C1, 5 C2, 6 C3, 7 kd, 8 margin, 9 end_slack, 10 vmax, 11 apex, 12 vmin
    if S[I_TICK] == 0.0:
        init_state(S)
    tick = S[I_TICK] + 1.0
    S[I_TICK] = tick
    # heading: repeat the game's formula for the previous step
    if tick > 1.0 and speed > 0:
        if S[I_LEFT] > 0.5:
            S[I_ANGLE] += 100.0 * S[I_DT]
        if S[I_RIGHT] > 0.5:
            S[I_ANGLE] -= 100.0 * S[I_DT]
    S[I_DT] = tick / 45.0 - (tick - 1.0) / 45.0
    if tick > 1.0:
        mx = x - S[10]; my = y - S[11]
        if mx * mx + my * my > 1e-6:
            dh = wrap(math.atan2(-my, mx) * 180.0 / math.pi - S[I_ANGLE])
            if dh > 0.01 or dh < -0.01:
                S[I_ANGLE] += dh
    S[10] = x; S[11] = y
    angle = S[I_ANGLE]
    if tick > 1.0:
        update_map(S, rays, x, y, angle)
    update_route(S)
    return angle


def control(p, S, x, y, speed, angle, out):
    n = int(S[I_NROUTE])
    # current route tile
    rt = int(y // 80.0); ct = int(x // 80.0)
    cur = int(S[I_CUR])
    j0 = cur if cur > 0 else 0
    for j in range(j0, min(j0 + 4, n)):
        b = R0 + 4 * j
        if int(S[b]) == rt and int(S[b + 1]) == ct:
            cur = j
            break
    S[I_CUR] = cur
    # polyline: Q[0] = entry of the current tile, then midpoints of the exits
    m = 0
    if cur < 0:
        S[Q0] = 400.0; S[Q0 + 1] = 680.0
        S[Q0 + 2] = 320.0; S[Q0 + 3] = 680.0
        m = 2
        jstart = 0
    else:
        b = R0 + 4 * cur
        qx, qy = side_mid(int(S[b]), int(S[b + 1]), int(S[b + 2]))
        S[Q0] = qx; S[Q0 + 1] = qy
        m = 1
        jstart = cur
    for j in range(jstart, n):
        b = R0 + 4 * j
        ex = int(S[b + 3])
        if ex < 0:
            break
        qx, qy = side_mid(int(S[b]), int(S[b + 1]), ex)
        if j < 47:                                   # shift of the exit point along the edge (specialist only)
            if ex <= 1:
                qy += S[OFS0 + j]
            else:
                qx += S[OFS0 + j]
        S[Q0 + 2 * m] = qx; S[Q0 + 2 * m + 1] = qy
        m += 1
        if m >= 180:
            break
    if m < 2:
        S[Q0 + 2] = 80.0 * ct + 40.0; S[Q0 + 3] = 80.0 * rt + 40.0
        m = 2
    complete = S[I_DONE] > 0.5
    known_to_end = complete and (jstart + m - 1 >= n)
    # shift points towards the inside of the turn (apex)
    apex = p[11]
    if apex != 0.0:
        for k in range(1, m - 1):
            ax = S[Q0 + 2 * k] - S[Q0 + 2 * k - 2]; ay = S[Q0 + 2 * k + 1] - S[Q0 + 2 * k - 1]
            bx = S[Q0 + 2 * k + 2] - S[Q0 + 2 * k]; by = S[Q0 + 2 * k + 3] - S[Q0 + 2 * k + 1]
            la = math.sqrt(ax * ax + ay * ay) + 1e-9; lb = math.sqrt(bx * bx + by * by) + 1e-9
            ix = bx / lb - ax / la; iy = by / lb - ay / la
            if ix * ix + iy * iy < 0.05:
                continue
            if True:
                # the edge is vertical if the point lies on x divisible by 80
                if abs(S[Q0 + 2 * k] % 80.0) < 1e-6:
                    if iy > 0:
                        S[Q0 + 2 * k + 1] += apex
                    else:
                        S[Q0 + 2 * k + 1] -= apex
                else:
                    if ix > 0:
                        S[Q0 + 2 * k] += apex
                    else:
                        S[Q0 + 2 * k] -= apex
    # steering: pure pursuit of the point at distance L along the polyline
    L = (p[0] + p[1] * speed) * S[LKM]
    tx = S[Q0 + 2]; ty = S[Q0 + 3]
    px = x; py = y
    acc = 0.0
    for k in range(1, m):
        qx = S[Q0 + 2 * k]; qy = S[Q0 + 2 * k + 1]
        seg = math.sqrt((qx - px) ** 2 + (qy - py) ** 2)
        if acc + seg >= L:
            f = (L - acc) / seg if seg > 1e-9 else 0.0
            tx = px + (qx - px) * f; ty = py + (qy - py) * f
            break
        acc += seg
        tx = qx; ty = qy
        px = qx; py = qy
    phi = math.atan2(-(ty - y), tx - x) * 180.0 / math.pi
    e = wrap(phi - angle)
    # speed: limits from the turns ahead + the ability to stop
    vt = p[10]
    erad = abs(e) * math.pi / 180.0
    if erad > 1e-3:
        vt = min(vt, p[3] * OMEGA * L / erad)
    a2 = 2.0 * DECEL * p[7]
    s = math.sqrt((S[Q0 + 2] - x) ** 2 + (S[Q0 + 3] - y) ** 2)   # distance to Q[1]
    for k in range(1, m - 1):
        # turning over windows of 1..3 segments after vertex k
        th0 = math.atan2(S[Q0 + 2 * k + 1] - S[Q0 + 2 * k - 1], S[Q0 + 2 * k] - S[Q0 + 2 * k - 2])
        l0 = math.sqrt((S[Q0 + 2 * k] - S[Q0 + 2 * k - 2]) ** 2 + (S[Q0 + 2 * k + 1] - S[Q0 + 2 * k - 1]) ** 2)
        arc = 0.5 * l0
        vl = 1e9
        for w in range(1, 4):
            q = k + w - 1
            if q + 1 >= m:
                break
            th = math.atan2(S[Q0 + 2 * q + 3] - S[Q0 + 2 * q + 1], S[Q0 + 2 * q + 2] - S[Q0 + 2 * q])
            lq = math.sqrt((S[Q0 + 2 * q + 2] - S[Q0 + 2 * q]) ** 2 + (S[Q0 + 2 * q + 3] - S[Q0 + 2 * q + 1]) ** 2)
            dth = abs(wrap((th - th0) * 180.0 / math.pi)) * math.pi / 180.0
            if dth > 1e-3:
                v = p[3 + w] * OMEGA * (arc + 0.5 * lq) / dth
                if v < vl:
                    vl = v
            arc += lq
        if vl < 1e8:
            free = s - p[8]
            if free < 0.0:
                free = 0.0
            v = math.sqrt(vl * vl + a2 * free)
            if v < vt:
                vt = v
        s += math.sqrt((S[Q0 + 2 * k + 2] - S[Q0 + 2 * k]) ** 2 + (S[Q0 + 2 * k + 3] - S[Q0 + 2 * k + 1]) ** 2)
    if not known_to_end:
        free = s + p[9] - p[8]
        if free < 0.0:
            free = 0.0
        v = math.sqrt(a2 * free)
        if v < vt:
            vt = v
    vt = vt * p[15]
    if vt < p[12]:
        vt = p[12]
    gas = speed < vt
    brake = (not gas) and speed > 0
    left = e > p[2]
    right = e < -p[2]
    out[0] = 1.0 if gas else 0.0
    out[1] = 1.0 if brake else 0.0
    out[2] = 1.0 if left else 0.0
    out[3] = 1.0 if right else 0.0


def rect_size(angle):
    a = angle - 90.0
    if a % 90.0 == 0.0:
        k = int(a // 90.0)
        if k % 2 != 0:
            return 20, 10
        return 10, 20
    r = a * .01745329251994329
    sa = math.sin(r); ca = math.cos(r)
    cx = ca * 10.0; cy = ca * 20.0; sx = sa * 10.0; sy = sa * 20.0
    nx = int(max(max(max(abs(cx + sy), abs(cx - sy)), abs(-cx + sy)), abs(-cx - sy)))
    ny = int(max(max(max(abs(sx + cy), abs(sx - cy)), abs(-sx + cy)), abs(-sx - cy)))
    return nx, ny


def hits_map(S, x, y, angle, infl):
    w, h = rect_size(angle)
    rx = int(x) - w // 2 - infl; ry = int(y) - h // 2 - infl
    rw = w + 2 * infl; rh = h + 2 * infl
    if rx < 1 or ry < 1 or rx + rw > 799 or ry + rh > 799:
        return True
    r0 = ry // 80; r1 = (ry + rh - 1) // 80
    c0 = rx // 80; c1 = (rx + rw - 1) // 80
    for k in range(c0, c1 + 2):
        if 80 * k - 1 < rx + rw and 80 * k + 2 > rx:
            for r in range(r0, r1 + 1):
                if S[V0 + r * 11 + k] != 1.0:
                    return True
    for k in range(r0, r1 + 2):
        if 80 * k - 1 < ry + rh and 80 * k + 2 > ry:
            for c in range(c0, c1 + 1):
                if S[H0 + k * 10 + c] != 1.0:
                    return True
    return False


def drive(p, S, x, y, speed, angle, out):
    # p[0..12] as in Navigator; p[13] prediction horizon, p[14] wall margin, p[15] speed multiplier
    cur0 = S[I_CUR]
    control(p, S, x, y, speed, angle, out)
    g0 = out[0]; b0 = out[1]; l0 = out[2]; r0 = out[3]
    cur1 = S[I_CUR]
    H = int(p[13])
    if H > 0 and g0 > 0.5:
        # prediction: the same driving for H steps on the known map
        px = x; py = y; ps = speed; pa = angle
        o = out
        crash = False
        for h in range(H):
            if h > 0:
                control(p, S, px, py, ps, pa, o)
            dt = 1.0 / 45.0
            if o[0] > 0.5:
                ps += 100.0 * dt
            if o[1] > 0.5:
                ps -= 100.0 * dt
            if ps < 0:
                ps = 0.0
            if o[0] <= 0.5 and o[1] <= 0.5 and ps > 0:
                ps -= 100.0 * dt
                if ps < 0:
                    ps = 0.0
            if ps > 500.0:
                ps = 500.0
            if ps > 0:
                if o[2] > 0.5:
                    pa += 100.0 * dt
                if o[3] > 0.5:
                    pa -= 100.0 * dt
            dx, dy = rot(-pa)
            px += dx * ps * dt
            py += dy * ps * dt
            if hits_map(S, px, py, pa, int(p[14])):
                crash = True
                break
        S[I_CUR] = cur1
        out[0] = g0; out[1] = b0; out[2] = l0; out[3] = r0
        if crash:
            out[0] = 0.0
            out[1] = 1.0 if speed > 0 else 0.0
    S[I_LEFT] = out[2]
    S[I_RIGHT] = out[3]


# DefaultRace layout: edge states (2 wall, 1 open), H 11x10 and V 10x11
DR_H = (2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 2, 1, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 1, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 1, 2, 2, 2, 1, 2, 2, 2, 2, 2, 1, 2, 1, 1, 1, 2, 1, 2, 2, 2, 2, 2, 1, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 1, 2, 2, 1, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2)
DR_V = (2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 1, 1, 1, 1, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2)
I_MODE = 12          # 1 = looks like DefaultRace, 0 = another map (permanent)
DR_CONFIRM = 72      # the specialist starts only after >= 72 observed edges have matched
                     # (none of 1450 other maps matched DefaultRace for more than 66 edges)
PP = 3000            # working parameter vector (16 numbers)
OFS0 = 3100          # exit point shifts for the DefaultRace tiles (47 numbers, px)
LKM = 3200           # look-ahead multiplier for the current tile
N_TILES_DR = 47


def is_default_race(S):
    """True only if everything observed matches DefaultRace and at least DR_CONFIRM edges have been observed."""
    if S[I_MODE] < 0.5:
        return False
    known = 0
    for i in range(110):
        st = S[H0 + i]
        if st != 0.0:
            known += 1
            if st != DR_H[i]:
                S[I_MODE] = 0.0
                return False
        st = S[V0 + i]
        if st != 0.0:
            known += 1
            if st != DR_V[i]:
                S[I_MODE] = 0.0
                return False
    return known >= DR_CONFIRM


def nav_decide(p, S, rays, x, y, speed, out):
    """p: 0..14 universal, 15..29 DefaultRace specialist, 30..76 speed multipliers,
    77..123 exit point shifts (px), 124..170 look-ahead multipliers - per DefaultRace tile."""
    angle = perceive(p, S, rays, x, y, speed)
    if S[I_TICK] == 1.0:
        S[I_MODE] = 1.0
    j = int(S[I_CUR])
    if j < 0:
        j = 0
    if j > N_TILES_DR - 1:
        j = N_TILES_DR - 1
    if is_default_race(S):
        for i in range(15):
            S[PP + i] = p[15 + i]
        S[PP + 15] = p[30 + j]
        for i in range(N_TILES_DR):
            S[OFS0 + i] = p[77 + i]
        S[LKM] = p[124 + j]
    else:
        for i in range(15):
            S[PP + i] = p[i]
        S[PP + 15] = 1.0
        for i in range(N_TILES_DR):
            S[OFS0 + i] = 0.0
        S[LKM] = 1.0
    drive(S[PP:PP + 16], S, x, y, speed, angle, out)


# ---- END NAV5 (DUO) CORE ----


# name: (default value, minimum, maximum)
PARAM_SPEC = {
    'u_L0': (32.70606767414462, 32.70606767414462, 32.70606767414462),
    'u_L1': (0.13170326379891756, 0.13170326379891756, 0.13170326379891756),
    'u_dz': (4.418335719621115, 4.418335719621115, 4.418335719621115),
    'u_C0': (0.6790270570150316, 0.6790270570150316, 0.6790270570150316),
    'u_C1': (1.3396843184264455, 1.3396843184264455, 1.3396843184264455),
    'u_C2': (1.1375699768350152, 1.1375699768350152, 1.1375699768350152),
    'u_C3': (1.7166408151105115, 1.7166408151105115, 1.7166408151105115),
    'u_kd': (0.9948346143419882, 0.9948346143419882, 0.9948346143419882),
    'u_margin': (19.818237590797544, 19.818237590797544, 19.818237590797544),
    'u_end_slack': (29.668894010469543, 29.668894010469543, 29.668894010469543),
    'u_vmax': (444.2119176113253, 444.2119176113253, 444.2119176113253),
    'u_apex': (8.411653327351493, 8.411653327351493, 8.411653327351493),
    'u_vmin': (43.31653137840897, 43.31653137840897, 43.31653137840897),
    'u_H': (0.0, 0.0, 0.0),
    'u_infl': (0.0, 0.0, 0.0),
    'd_L0': (56.35315648772365, 5, 150),
    'd_L1': (0.0013131309758696865, 0, 0.6),
    'd_dz': (3.6311649446674377, 0, 8),
    'd_C0': (3.4202659152267136, 0.1, 4),
    'd_C1': (1.2043766062899874, 0.1, 4),
    'd_C2': (3.2222829238464348, 0.1, 4),
    'd_C3': (3.9215026410220206, 0.1, 4),
    'd_kd': (0.8457327756798894, 0.3, 1.0),
    'd_margin': (42.30250078271878, -60, 80),
    'd_end_slack': (72.77159539912275, 0, 120),
    'd_vmax': (383.65655665118084, 150, 500),
    'd_apex': (11.783086431631304, -25, 30),
    'd_vmin': (29.283399740897096, 10, 120),
    'd_H': (34.34102931160695, 0, 90),
    'd_infl': (0.11689216409963485, 0, 3),
    'm00': (1.4803801190123045, 0.5, 2.5),
    'm01': (1.0834809641694818, 0.5, 2.5),
    'm02': (0.8816027057108815, 0.5, 2.5),
    'm03': (1.9808128203543904, 0.5, 2.5),
    'm04': (0.9436136733675448, 0.5, 2.5),
    'm05': (1.7166075047481013, 0.5, 2.5),
    'm06': (2.013866366786262, 0.5, 2.5),
    'm07': (1.226030111892094, 0.5, 2.5),
    'm08': (0.771030713879407, 0.5, 2.5),
    'm09': (0.8450702377670335, 0.5, 2.5),
    'm10': (1.5685509425013713, 0.5, 2.5),
    'm11': (1.4919040619648603, 0.5, 2.5),
    'm12': (1.2090371638921158, 0.5, 2.5),
    'm13': (0.9298363129560137, 0.5, 2.5),
    'm14': (0.5581036111951245, 0.5, 2.5),
    'm15': (1.2333302656508525, 0.5, 2.5),
    'm16': (0.7534737526928845, 0.5, 2.5),
    'm17': (1.406976260632768, 0.5, 2.5),
    'm18': (0.865972437097068, 0.5, 2.5),
    'm19': (1.6063452017395345, 0.5, 2.5),
    'm20': (1.3794781155258753, 0.5, 2.5),
    'm21': (1.103968838853308, 0.5, 2.5),
    'm22': (0.5194165343128299, 0.5, 2.5),
    'm23': (0.7863144411690478, 0.5, 2.5),
    'm24': (0.6432811996138126, 0.5, 2.5),
    'm25': (0.5004463832796645, 0.5, 2.5),
    'm26': (1.3559737163347394, 0.5, 2.5),
    'm27': (1.3247901903116777, 0.5, 2.5),
    'm28': (1.0212380231080234, 0.5, 2.5),
    'm29': (0.5016170315064674, 0.5, 2.5),
    'm30': (1.8590460172343768, 0.5, 2.5),
    'm31': (2.1850297998788863, 0.5, 2.5),
    'm32': (1.204681057228853, 0.5, 2.5),
    'm33': (0.777735921200705, 0.5, 2.5),
    'm34': (0.5011880884868279, 0.5, 2.5),
    'm35': (0.8054570463450725, 0.5, 2.5),
    'm36': (0.7640326076508324, 0.5, 2.5),
    'm37': (0.5933977928225799, 0.5, 2.5),
    'm38': (0.5193159590555154, 0.5, 2.5),
    'm39': (0.9489039547088489, 0.5, 2.5),
    'm40': (1.3740029229803632, 0.5, 2.5),
    'm41': (1.133242341440364, 0.5, 2.5),
    'm42': (1.3712636998695467, 0.5, 2.5),
    'm43': (1.1686052517650913, 0.5, 2.5),
    'm44': (1.1007778851901366, 0.5, 2.5),
    'm45': (0.9224661043040933, 0.5, 2.5),
    'm46': (1.9803787936437338, 0.5, 2.5),
    'o00': (-5.829769817883754, -30.0, 30.0),
    'o01': (-4.2357245740682465, -30.0, 30.0),
    'o02': (-3.7025003872977003, -30.0, 30.0),
    'o03': (19.159376680446684, -30.0, 30.0),
    'o04': (-10.949708312199924, -30.0, 30.0),
    'o05': (20.274675942159377, -30.0, 30.0),
    'o06': (0.732622777304698, -30.0, 30.0),
    'o07': (15.47085763475328, -30.0, 30.0),
    'o08': (18.614459478123152, -30.0, 30.0),
    'o09': (3.4729714069848683, -30.0, 30.0),
    'o10': (-2.6855233819329953, -30.0, 30.0),
    'o11': (9.136590883402263, -30.0, 30.0),
    'o12': (9.454190031573695, -30.0, 30.0),
    'o13': (4.456699540075427, -30.0, 30.0),
    'o14': (-12.817476044257706, -30.0, 30.0),
    'o15': (3.0439300766970945, -30.0, 30.0),
    'o16': (-2.6867231379715157, -30.0, 30.0),
    'o17': (-10.514825213961256, -30.0, 30.0),
    'o18': (0.4685139893119157, -30.0, 30.0),
    'o19': (6.216970587771307, -30.0, 30.0),
    'o20': (6.105969348254234, -30.0, 30.0),
    'o21': (-13.950928005682865, -30.0, 30.0),
    'o22': (-11.146782847189417, -30.0, 30.0),
    'o23': (-10.506649029081448, -30.0, 30.0),
    'o24': (-5.459102915896324, -30.0, 30.0),
    'o25': (-13.804811199012015, -30.0, 30.0),
    'o26': (-5.577028056026723, -30.0, 30.0),
    'o27': (5.354219900101015, -30.0, 30.0),
    'o28': (-21.6267002901643, -30.0, 30.0),
    'o29': (6.027069893793126, -30.0, 30.0),
    'o30': (-12.839563052173624, -30.0, 30.0),
    'o31': (4.04561014686886, -30.0, 30.0),
    'o32': (-1.2090843567755591, -30.0, 30.0),
    'o33': (23.405257387672712, -30.0, 30.0),
    'o34': (29.98588975083065, -30.0, 30.0),
    'o35': (-19.394271957399035, -30.0, 30.0),
    'o36': (17.701675037330574, -30.0, 30.0),
    'o37': (8.90115854817217, -30.0, 30.0),
    'o38': (-20.408517578204552, -30.0, 30.0),
    'o39': (10.933377396036256, -30.0, 30.0),
    'o40': (-3.956702440140507, -30.0, 30.0),
    'o41': (1.5483595553623672, -30.0, 30.0),
    'o42': (4.846212208818713, -30.0, 30.0),
    'o43': (-0.38874497399335795, -30.0, 30.0),
    'o44': (-17.42375939873302, -30.0, 30.0),
    'o45': (9.127541312671006, -30.0, 30.0),
    'o46': (5.3843268378730755, -30.0, 30.0),
    'l00': (0.9620576316085825, 0.5, 2.0),
    'l01': (1.3772902236479954, 0.5, 2.0),
    'l02': (0.6534799353767698, 0.5, 2.0),
    'l03': (1.4790892539229112, 0.5, 2.0),
    'l04': (0.6294792931676494, 0.5, 2.0),
    'l05': (0.5244524254950147, 0.5, 2.0),
    'l06': (1.358468845833114, 0.5, 2.0),
    'l07': (1.026967844451646, 0.5, 2.0),
    'l08': (1.1323958398456697, 0.5, 2.0),
    'l09': (1.0290648294765876, 0.5, 2.0),
    'l10': (0.6392814635391193, 0.5, 2.0),
    'l11': (0.711825886870534, 0.5, 2.0),
    'l12': (0.983109773354799, 0.5, 2.0),
    'l13': (1.0587670588764384, 0.5, 2.0),
    'l14': (0.7976693567416161, 0.5, 2.0),
    'l15': (1.221074605274246, 0.5, 2.0),
    'l16': (1.4732164388855056, 0.5, 2.0),
    'l17': (1.03154823913604, 0.5, 2.0),
    'l18': (1.1069592993914767, 0.5, 2.0),
    'l19': (1.0582944322500323, 0.5, 2.0),
    'l20': (0.9574449762698689, 0.5, 2.0),
    'l21': (0.6933296165478607, 0.5, 2.0),
    'l22': (1.2312746574652311, 0.5, 2.0),
    'l23': (0.950426259426189, 0.5, 2.0),
    'l24': (0.7677795760714493, 0.5, 2.0),
    'l25': (1.491236333800999, 0.5, 2.0),
    'l26': (0.5223500636461059, 0.5, 2.0),
    'l27': (0.7872805889077945, 0.5, 2.0),
    'l28': (1.375569353466943, 0.5, 2.0),
    'l29': (1.5747971347546532, 0.5, 2.0),
    'l30': (1.2974249122256327, 0.5, 2.0),
    'l31': (1.086184238020786, 0.5, 2.0),
    'l32': (1.2600169506438212, 0.5, 2.0),
    'l33': (1.1561135608417767, 0.5, 2.0),
    'l34': (1.3278544037663285, 0.5, 2.0),
    'l35': (0.8917333300849497, 0.5, 2.0),
    'l36': (1.0593272494538755, 0.5, 2.0),
    'l37': (0.8897864680682765, 0.5, 2.0),
    'l38': (0.9913869566042454, 0.5, 2.0),
    'l39': (0.8145365331299872, 0.5, 2.0),
    'l40': (1.0483257478705537, 0.5, 2.0),
    'l41': (0.9022530859538495, 0.5, 2.0),
    'l42': (1.296174587329743, 0.5, 2.0),
    'l43': (1.052032498020996, 0.5, 2.0),
    'l44': (1.4107151275840168, 0.5, 2.0),
    'l45': (0.9761547799096382, 0.5, 2.0),
    'l46': (0.9870665200459257, 0.5, 2.0),
}
SIGMA_INIT, SIGMA_MIN, SIGMA_MAX = 0.05, 0.005, 0.3   # fraction of the range
TILE_PX = 80.0
LAP_MIN_TILES = 8


class NavigatorDuo:
    def __init__(self) -> None:
        super().__init__()
        self.score = 0.0
        self.chars = string.ascii_letters + string.digits
        self.x = self.y = self.speed = 0.0
        self.visited: set[tuple[int, int]] = set()
        self.start_tile = None
        self.prev_tile = None
        self.t_last_new = 0.0
        self._new_tile = False
        self.lap_time = None
        self._lap_done = False
        self.init_param()

    # ---------- parameters ----------
    def _reset_drive(self) -> None:
        self.S = [0.0] * 4096
        self.out = [0.0, 0.0, 0.0, 0.0]
        self.pv = [float(self.p[k]) for k in PARAM_SPEC]

    def init_param(self) -> None:
        self.p = {k: float(v[0]) for k, v in PARAM_SPEC.items()}
        self.sigma = SIGMA_INIT
        self.NAME = "NavigatorDuo_" + "".join(random.choices(self.chars, k=4))
        self._reset_drive()
        self.store()

    def store(self) -> None:
        params: dict[str, Any] = {k: np.float64(v) for k, v in self.p.items()}
        params["sigma"] = np.float64(self.sigma)
        params["NAME"] = self.NAME
        self.parameters = copy.deepcopy(params)

    def get_parameters(self) -> dict[str, Any]:
        self.store()
        return copy.deepcopy(self.parameters)

    def set_parameters(self, parameters: Any) -> None:
        new = {}
        for k, (_d, lo, hi) in PARAM_SPEC.items():
            if k not in parameters:
                raise ValueError(f"Parameter {k!r} is missing in the NPZ: this file is not from NavigatorDuo.")
            a = np.asarray(parameters[k], dtype=float)
            if a.shape != () or not math.isfinite(float(a)):
                raise ValueError(f"{k} must be a single finite number.")
            new[k] = float(min(max(float(a), lo), hi))
        sigma = float(np.asarray(parameters["sigma"]).item()) if "sigma" in parameters else SIGMA_INIT
        self.p = new
        self.sigma = float(min(max(sigma, SIGMA_MIN), SIGMA_MAX)) if math.isfinite(sigma) else SIGMA_INIT
        if "NAME" in parameters:
            self.NAME = str(np.asarray(parameters["NAME"]).item())
        self._reset_drive()
        self.store()

    # ---------- evolution in the game (self-adaptive mutation) ----------
    def mutate(self) -> None:
        self.sigma = float(min(max(self.sigma * math.exp(0.2 * np_random.randn()), SIGMA_MIN), SIGMA_MAX))
        for k, (_d, lo, hi) in PARAM_SPEC.items():
            self.p[k] = float(min(max(self.p[k] + np_random.randn() * self.sigma * (hi - lo), lo), hi))
        self.NAME += "_M" + "".join(random.choices(self.chars, k=2))
        if len(self.NAME) > 60:
            self.NAME = self.NAME[:20] + "~" + self.NAME[-30:]
        self._reset_drive()
        self.store()

    # ---------- driving ----------
    def passcardata(self, x: float, y: float, speed: float) -> None:
        self.x, self.y, self.speed = float(x), float(y), float(speed)
        tile = (int(self.y // TILE_PX), int(self.x // TILE_PX))
        if self.start_tile is None:
            self.start_tile = tile
        if tile != self.start_tile and tile not in self.visited:
            self.visited.add(tile)
            self._new_tile = True
        st = self.start_tile
        if (self.lap_time is None and tile == st and self.prev_tile == (st[0], st[1] + 1)
                and len(self.visited) >= LAP_MIN_TILES):
            self._lap_done = True
        self.prev_tile = tile

    def decide(self, data: Sequence[float]) -> list[float]:
        rays = [float(v) for v in list(data)[:9]]
        if len(rays) < 9:
            rays += [0.0] * (9 - len(rays))
        nav_decide(self.pv, self.S, rays, self.x, self.y, self.speed, self.out)
        return [float(v) for v in self.out]

    # ---------- fitness (selection during in-game training) ----------
    def calculate_score(self, distance: float, time: float, no: int) -> None:
        if self._new_tile:
            self.t_last_new = float(time)
            self._new_tile = False
        if self._lap_done:
            self.lap_time = float(time)
            self._lap_done = False
        if self.lap_time is not None:
            self.score = 1000.0 + 1000.0 / self.lap_time
        else:
            self.score = len(self.visited) - 0.01 * self.t_last_new

    def getscore(self) -> float:
        return self.score
