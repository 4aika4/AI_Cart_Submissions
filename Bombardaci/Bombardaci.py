"""Tým Bombardaci. Z devíti paprsků skládá mapu stěn a jede po vyhlazené stopě.

1. Mapa: kde paprsek skončil na hraně políčka, je stěna; hrany, které proletěl, jsou volné.
2. Stopa: body středem známé cesty se vyhladí na co nejmenší zakřivení (nájezd do zatáček).
3. Řízení: míříme na bod stopy před autem, rychlost tak, aby se dalo před zatáčkou ubrzdit.
Pro DefaultRace navíc předem spočítaná jízda (cmd), dokud paprsky odpovídají (rays).
"""
import math

import numpy as np

S = 80.0  # strana políčka v px
ANGLES = (-90, -45, -20, -5, 0, 5, 20, 45, 90)
OMEGA = math.radians(100)  # rychlost zatáčení auta
STEP = 100 / 45  # změna rychlosti (px/s) i úhlu (°) za jeden krok

# okraj, vyhlazení, dohled, dohled*v, necitlivost, rychlost v oblouku, brzdění,
# rychlost na konci známé trati, min, max, natočení na cíl
DEFAULT = np.array([17.0, 0.25, 30.0, 0.18, 2.0, 1.0, 0.85, 110.0, 80.0, 330.0, 1.1])
LOW = np.array([9.0, 0.0, 10.0, 0.0, 0.5, 0.5, 0.4, 40.0, 40.0, 120.0, 0.4])
HIGH = np.array([34.0, 1.0, 80.0, 0.6, 12.0, 2.0, 1.0, 250.0, 140.0, 500.0, 3.0])

NEIGHBOUR = {"L": (0, -1), "R": (0, 1), "T": (-1, 0), "B": (1, 0)}
OPPOSITE = {"L": "R", "R": "L", "T": "B", "B": "T"}


def edge(r, c, side):
    """Klíč hrany políčka: svislá ("V", řádek, x) nebo vodorovná ("H", y, sloupec)."""
    if side == "L":
        return ("V", r, c)
    if side == "R":
        return ("V", r, c + 1)
    if side == "T":
        return ("H", r, c)
    return ("H", r + 1, c)


class Bombardaci:
    PARAMETER_FORMAT = "dict"

    def __init__(self):
        self.NAME = "Bombardaci"
        self.score = 0.0
        self.q = DEFAULT.copy()
        self.cmd = np.zeros((0, 2), dtype=np.int8)
        self.rays = np.zeros((0, 9))
        self.tol = 0.05
        self.reset()

    def reset(self):
        """Stav před startem: start je vždy na políčku (8, 4) směrem vlevo."""
        self.x, self.y, self.speed = 360.0, 680.0, 0.0
        self.previous = None
        self.angle = 180.0
        self.wall = {}  # hrana -> True stěna / False volno / chybí = neznámé
        for i in range(10):
            for k in (0, 10):
                self.wall[("V", i, k)] = True
                self.wall[("H", k, i)] = True
        for side, closed in (("L", False), ("R", False), ("T", True), ("B", True)):
            self.wall[edge(8, 4, side)] = closed
        self.cell, self.came = (8, 4), "R"
        self.line = []
        self.offsets = {}
        self.open_end = True
        self.step = 0
        self.known = True

    def passcardata(self, x, y, speed):
        # stojíme na startu = začíná nová jízda, mapu z minulé zahodit
        if speed == 0 and self.step and math.hypot(x - 360.0, y - 680.0) < 1.0:
            self.reset()
        self.x, self.y, self.speed = float(x), float(y), float(speed)
        if self.previous is not None:
            dx, dy = self.x - self.previous[0], self.y - self.previous[1]
            if math.hypot(dx, dy) > 0.01:  # skutečný směr z pohybu
                self.angle = math.degrees(math.atan2(-dy, dx))
        self.previous = self.x, self.y

    # --- mapa stěn ---
    def observe(self, data):
        x, y, wall = self.x, self.y, self.wall
        for relative, d in zip(ANGLES, data):
            a = math.radians(self.angle + relative)
            dx, dy, dist = math.cos(a), -math.sin(a), d * S
            hx, hy = x + dist * dx, y + dist * dy
            kx, ky = round(hx / S), round(hy / S)
            on_vertical = abs(hx - kx * S) <= 2.6 and abs(dx) > 0.05
            on_horizontal = abs(hy - ky * S) <= 2.6 and abs(dy) > 0.05
            if on_vertical and not on_horizontal and 4 < hy % S < 76:
                wall[("V", int(hy // S), kx)] = True
            elif on_horizontal and not on_vertical and 4 < hx % S < 76:
                wall[("H", ky, int(hx // S))] = True
            for axis, (p, v, o, w) in enumerate(((x, dx, y, dy), (y, dy, x, dx))):
                if abs(v) < 1e-6:
                    continue
                direction = 1 if v > 0 else -1
                k = int(p // S) + (1 if v > 0 else 0)
                limit = dist - 5.0
                while 0 < k < 10:
                    t = (k * S - p) / v
                    if t >= limit:
                        break
                    q = o + t * w
                    if 4 < q % S < 76:
                        key = ("V", int(q // S), k) if axis == 0 else ("H", k, int(q // S))
                        if key not in wall:
                            wall[key] = False
                    k += direction

    # --- stopa ---
    def exit_side(self, r, c, came):
        options, sure = [], []
        for side in "LRTB":
            state = self.wall.get(edge(r, c, side))
            if side != came and state is not True:
                options.append(side)
                if state is False:
                    sure.append(side)
        if len(options) == 1:
            return options[0]
        if len(sure) == 1:
            return sure[0]
        return None

    def path(self):
        """Body stopy s povoleným obdélníkem (x0, x1, y0, y1) pro každý bod."""
        m = self.q[0]
        r, c = self.cell
        came, out = self.came, []
        for _ in range(13):
            side = self.exit_side(r, c, came)
            if side is None:
                break
            if out:
                out.append(((r, c), (c * S + m, c * S + S - m, r * S + m, r * S + S - m)))
            kind, a, b = edge(r, c, side)
            if kind == "V":
                box = (b * S, b * S, a * S + m, a * S + S - m)
            else:
                box = (b * S + m, b * S + S - m, a * S, a * S)
            out.append(((kind, a, b), box))
            dr, dc = NEIGHBOUR[side]
            r, c = r + dr, c + dc
            came = OPPOSITE[side]
        closed_end = self.exit_side(r, c, came) is None
        out.append(((r, c), (c * S + m, c * S + S - m, r * S + m, r * S + S - m)))
        return out, closed_end

    def plan(self):
        items, self.open_end = self.path()
        a = math.radians(self.angle)
        xs = [self.x - math.cos(a) * 30, self.x]
        ys = [self.y + math.sin(a) * 30, self.y]
        for key, (x0, x1, y0, y1) in items:
            px, py = self.offsets.get(key, ((x0 + x1) / 2, (y0 + y1) / 2))
            xs.append(min(max(px, x0), x1))
            ys.append(min(max(py, y0), y1))
        n = len(xs)
        blend = self.q[1]
        for _ in range(8):  # vyhlazení (co nejmenší zakřivení) uvnitř obdélníků
            for i in range(2, n):
                x0, x1, y0, y1 = items[i - 2][1]
                if i + 1 < n:
                    mx, my = (xs[i - 1] + xs[i + 1]) / 2, (ys[i - 1] + ys[i + 1]) / 2
                    if i + 2 < n:
                        cx = (4 * (xs[i - 1] + xs[i + 1]) - xs[i - 2] - xs[i + 2]) / 6
                        cy = (4 * (ys[i - 1] + ys[i + 1]) - ys[i - 2] - ys[i + 2]) / 6
                    else:
                        cx, cy = mx, my
                    px, py = blend * mx + (1 - blend) * cx, blend * my + (1 - blend) * cy
                else:
                    px, py = 2 * xs[i - 1] - xs[i - 2], 2 * ys[i - 1] - ys[i - 2]
                xs[i] = x0 if px < x0 else x1 if px > x1 else px
                ys[i] = y0 if py < y0 else y1 if py > y1 else py
        for i, (key, _) in enumerate(items, 2):
            self.offsets[key] = xs[i], ys[i]
        self.line = list(zip(xs[2:], ys[2:]))

    # --- řízení ---
    def drive(self):
        _, _, look0, look1, dead, corner_k, brake_k, end_speed, vmin, vmax, aim_k = self.q
        x, y, v = self.x, self.y, self.speed
        a = math.radians(self.angle)
        hx, hy = math.cos(a), -math.sin(a)
        line = self.line
        start = 0
        while start < len(line) - 1 and (line[start][0] - x) * hx + (line[start][1] - y) * hy < 6:
            start += 1
        points = [(x, y)] + line[start:]

        look, walked = look0 + look1 * v, 0.0
        tx, ty = points[-1]
        for (ax, ay), (bx, by) in zip(points, points[1:]):
            seg = math.hypot(bx - ax, by - ay)
            if walked + seg >= look and seg > 0:
                f = (look - walked) / seg
                tx, ty = ax + f * (bx - ax), ay + f * (by - ay)
                break
            walked += seg
        error = (math.degrees(math.atan2(y - ty, tx - x)) - self.angle + 180) % 360 - 180

        target = vmax
        heading, last, dist, previous = a, (x, y), 0.0, 30.0
        for px, py in points[1:]:
            seg = math.hypot(px - last[0], py - last[1])
            if seg < 4:
                continue
            h = math.atan2(last[1] - py, px - last[0])
            turn = abs((h - heading + math.pi) % (2 * math.pi) - math.pi)
            if turn > 0.03:
                corner = corner_k * OMEGA * (seg + previous) / 2 / turn
                target = min(target, math.sqrt(corner * corner + 200 * brake_k * dist))
            dist += seg
            heading, last, previous = h, (px, py), seg
        if self.open_end:
            target = min(target, math.sqrt(end_speed * end_speed + 200 * brake_k * dist))
        bend = 2 * abs(math.sin(math.radians(error))) / max(math.hypot(tx - x, ty - y), 1.0)
        if bend > 1e-3:
            target = min(target, aim_k * OMEGA / bend)
        gas = v < max(target, vmin)
        return [int(gas), int(not gas), int(error > dead), int(error < -dead)]

    def decide(self, data):
        k = self.step
        here = (min(max(int(self.y // S), 0), 9), min(max(int(self.x // S), 0), 9))
        changed = here != self.cell
        if changed:
            dr, dc = here[0] - self.cell[0], here[1] - self.cell[1]
            self.came = "L" if dc > 0 else "R" if dc < 0 else "T" if dr > 0 else "B"
            self.cell = here
        if max(data) > 0:  # první krok je bez měření
            self.observe(data)
        if changed or k % 4 == 0 or not self.line:
            self.plan()
        self.step += 1

        command = self.drive()
        if self.known and k < len(self.cmd):
            if np.abs(np.asarray(data) - self.rays[k]).max() < self.tol:
                gas, steer = self.cmd[k].tolist()
                command = [gas, 1 - gas, int(steer > 0), int(steer < 0)]
            else:
                self.known = False  # jiná trať: dál řídí mapa
        # odhad směru pro další krok (když se auto nehne, nezmění se)
        if command[0] or self.speed > STEP:
            self.angle += STEP * (command[2] - command[3])
        return command

    def calculate_score(self, distance, time, no):
        self.score = distance

    def getscore(self):
        return self.score

    def store(self):
        self.parameters = {"q": self.q.copy(), "cmd": self.cmd.copy(), "rays": self.rays.copy()}

    def get_parameters(self):
        self.store()
        return self.parameters

    def set_parameters(self, parameters):
        q = np.array(parameters["q"], dtype=float)
        if q.shape != DEFAULT.shape or not np.isfinite(q).all():
            raise ValueError("Neplatné parametry q.")
        cmd = np.array(parameters["cmd"], dtype=np.int8)
        rays = np.array(parameters["rays"], dtype=float)
        if cmd.ndim != 2 or cmd.shape[1] != 2 or rays.shape != (len(cmd), 9):
            raise ValueError("Neplatná uložená jízda cmd / rays.")
        self.q, self.cmd, self.rays = np.clip(q, LOW, HIGH), cmd, rays
        self.reset()

    def mutate(self):
        self.q = np.clip(self.q + np.random.normal(0, 0.02, self.q.shape) * (HIGH - LOW), LOW, HIGH)
