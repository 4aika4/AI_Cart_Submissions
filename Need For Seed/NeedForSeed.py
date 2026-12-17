"""Naučená hodnotová funkce (Bellmanova rovnice) + krátké plánování. Jen numpy.

1. Z paprsků a polohy si mozek skládá mapu: které hrany dlaždic jsou volné a které zeď.
2. Tabulka V z NPZ říká, kolik kroků hry zbývá z daného místa, natočení a rychlosti,
   když se vyjíždí rovně, vlevo nebo vpravo. Naučila se hodnotovou iterací na dílcích trati,
   ne na konkrétní mapě, proto platí pro libovolnou trať.
3. Každé tři kroky mozek odjede v hlavě tisíce krátkých manévrů přesnou fyzikou hry
   a vybere ten s nejmenším součtem "uplynulé kroky + V na konci manévru".
4. Než vjede k dlaždici, do které ještě nevidí, ověří stejnou fyzikou, že má únik
   pro každý její možný výjezd. Ověřený únik si pamatuje jako záložní plán.

Kdyby plán selhal, řídí malá neuronová síť (váhy W1, W2).
"""
from __future__ import annotations

import time

import numpy as np

TILE = 80
UNIT = 100 / 45                      # změna rychlosti (px/s) i úhlu (stupně) za krok
REL = np.radians([-90, -45, -20, -5, 0, 5, 20, 45, 90])
START = (8, 4)                       # pravidla hry, skutečný start se čte z první polohy auta
MOVES = ((0, -1), (-1, 0), (0, 1), (1, 0))   # strany 0 L, 1 T, 2 R, 3 B, protější je (s + 2) % 4
ANG = np.pi + np.radians(np.arange(162) * UNIT)
COS, SIN = np.cos(ANG), np.sin(ANG)
FORWARD = np.array([180., 90., 0., 270.])    # úhel jízdy směrem ke straně
NP, NH, NV = 16, 37, 46              # mřížka tabulky: poloha 5 px, úhel 6,67 st., rychlost 6,67 px/s
SHAPE = {"V": 9, "V1": 1, "V2": 3}
DEAD = 400.
DEEP = 1                             # kolik dalších neviděných dlaždic se ověřuje přesnou fyzikou
STRICT = .9                           # při ověřování úniku musí být bezpečné skoro celé okolí stavu
TOP = np.array([[NP], [NP], [NH], [NV]], np.float32) - 1.001
CORNER = np.array([((a * NP + b) * NH + c) * NV + d for a in (0, 1) for b in (0, 1) for c in (0, 1) for d in (0, 1)], np.int32)


def edge(cell, side):
    """Hrana dlaždice: (svislá?, index čáry, index řádku nebo sloupce)."""
    r, c = cell
    return (1, c + (side == 2), r) if side in (0, 2) else (0, r + (side == 3), c)


def turn(entry, out):
    """0 rovně, 1 vlevo, 2 vpravo."""
    return {0: 0, 3: 1, 1: 2}.get((out - entry - 2) % 4, 0)


def shift(cell, side):
    return cell[0] + MOVES[side][0], cell[1] + MOVES[side][1]


class NeedForSeed:
    def __init__(self) -> None:
        self.NAME = "Bellman"
        self.score = 0.0
        self.sigma = 0.02
        self.W1 = np.random.normal(0, 0.3, (16, 11))
        self.W2 = np.random.normal(0, 0.3, (2, 17))
        self.box = np.full((162, 2), 22)
        self.V = self.V1 = self.V2 = self.raw = None
        # úrovně, kroků na úroveň, cena pole navíc, přirážka blízko smrtelných stavů, rezerva u zdi v px,
        # šířka hledání, časový limit v s
        self.plan = np.array([20, 3, 21.3, 10.0, 0.0, 150, 0.2])
        self.x = self.y = None
        self.v = 0.0
        self.k = 0
        self._place(START)
        self.tick = 0
        self.trim = 1.0                          # zúžení hledání na pomalém počítači
        self.queue, self.old = [], None          # zbytek manévru a minulý plán
        self.escape = None                       # neviděná dlaždice a ověřené manévry pro každý její výjezd
        self.failed = 0
        self.done = self.finished = False
        self.store()

    def _place(self, home) -> None:
        """Auto stojí na home a míří doleva, silnice sem vede zprava. Cíl okruhu je pole těsně před startem."""
        self.home, self.finish = home, shift(home, 2)
        self.cell, self.came, self.path = home, 2, [home]
        self.known = {edge(home, 0): 1, edge(home, 2): 1, edge(home, 1): 0, edge(home, 3): 0}

    # ---------- vstupy ze hry ----------
    def passcardata(self, x, y, speed) -> None:
        if self.x is not None and (x != self.x or y != self.y):
            ang = np.degrees(np.arctan2(self.y - y, x - self.x))
            self.k = int(np.rint(((ang - 180) % 360) / UNIT)) % 162
        here = (int(y // TILE), int(x // TILE))
        if self.x is None and here != self.home:
            self._place(here)
        self.x, self.y, self.v = float(x), float(y), float(speed)
        if here != self.cell:
            if len(self.path) > 1 and here == self.path[-2]:
                self.path.pop()                   # přejel zpátky přes hranu, směr trati se nemění
            else:
                self.path.append(here)
                if here == self.finish and not self.done:
                    self.done = True
                    self.finished = len(self.path) > 3
            self.cell, self.came = here, 2
            if len(self.path) > 1:
                prev = self.path[-2]; step = (here[0] - prev[0], here[1] - prev[1])
                if step in MOVES:
                    self.came = (MOVES.index(step) + 2) % 4

    def decide(self, data):
        rays = np.asarray(data, dtype=float)
        action = None
        if rays.any() and self.V is not None:     # v prvním kroku hra posílá samé nuly
            try:
                self._look(rays)
                action = self._think()
            except Exception:                     # plán nesmí shodit jízdu, dál řídí síť
                self.failed += 1; self.queue, self.old, self.escape = [], None, None
        if action is None:
            action = self._net(rays) if rays.any() else 7
        self.tick += 1
        st, dv = action % 3 - 1, action // 3 - 1
        return [float(dv >= 0), float(dv <= 0), float(st > 0), float(st < 0)]

    def _net(self, rays):
        z = np.r_[np.minimum(rays, 6.0) / 2.0, self.v / 150.0, 1.0]
        o = self.W2[:, :-1] @ np.tanh(self.W1 @ z) + self.W2[:, -1]
        st, dv = (int(q > .3) - int(q < -.3) for q in o)
        return (dv + 1) * 3 + st + 1

    # ---------- mapa ----------
    def _look(self, rays) -> None:
        ang = ANG[self.k] + REL
        for d, dx, dy in zip(rays, np.cos(ang), -np.sin(ang)):
            n = round(d * TILE)
            for vertical, p, q, dp, dq in ((1, self.x, self.y, dx, dy), (0, self.y, self.x, dy, dx)):
                if abs(dp) < 1e-9:
                    continue
                line = int(p // TILE) + (dp > 0)
                while 0 < line < 10:
                    t = (line * TILE - p) / dp
                    if t * abs(dp) > n * abs(dp) - 3:
                        break
                    w = q + t * dq
                    if 3 < w % TILE < 77:
                        self.known[(vertical, line, int(w // TILE))] = 1
                    line += 1 if dp > 0 else -1
            px, py = np.floor(self.x + n * dx), np.floor(self.y + n * dy)
            nx, ny = min(px % TILE, TILE - px % TILE) <= 2, min(py % TILE, TILE - py % TILE) <= 2
            if nx and not ny:
                self.known.setdefault((1, int(np.rint(px / TILE)), int(py // TILE)), 0)
            elif ny and not nx:
                self.known.setdefault((0, int(np.rint(py / TILE)), int(px // TILE)), 0)

    def _exits(self, cell, entry, seen):
        """Možné výjezdy: jeden jistý, nebo všechny, které mapa nevylučuje."""
        options = []
        for s in range(4):
            if s == entry:
                continue
            state = self.known.get(edge(cell, s)); nxt = shift(cell, s)
            if state == 1:
                return [s]
            if state is None and 0 <= nxt[0] < 10 and 0 <= nxt[1] < 10 and nxt not in seen and nxt != self.home:
                options.append(s)
        return options

    def _route(self):
        """Jistá cesta před autem (buňka, vjezd, výjezd). Poslední pole může mít výjezd None."""
        route, cell, entry, seen = [], self.cell, self.came, set(self.path)
        while len(route) < 12:
            if cell == self.finish and len(self.path) > 1:
                route.append((cell, entry, None)); break
            out = self._exits(cell, entry, seen)
            if len(out) != 1:
                route.append((cell, entry, None)); break
            route.append((cell, entry, out[0])); seen.add(cell)
            cell, entry = shift(cell, out[0]), (out[0] + 2) % 4
        return route

    def _patterns(self, cell, entry, seen, depth=3):
        """Pravděpodobnosti tvarů (zatáčka teď, další, přespříští)."""
        if depth == 0:
            return {(): 1.0}
        if cell == self.finish:
            return {(0,) * depth: 1.0}
        out = self._exits(cell, entry, seen) or [(entry + 2) % 4]
        result = {}
        for o in out:
            for rest, p in self._patterns(shift(cell, o), (o + 2) % 4, seen | {cell}, depth - 1).items():
                key = (turn(entry, o),) + rest; result[key] = result.get(key, 0) + p / len(out)
        return result

    # ---------- hodnota stavu ----------
    def _value(self, table, cell, entry, pattern, x, y, k, u, pen, worst=False):
        """Zbývající kroky z tabulky, lineárně mezi uzly mřížky, průměr přes možné tvary."""
        f = (entry + 2) % 4; fx = x - cell[1] * TILE; fy = y - cell[0] * TILE
        X, Y = ((TILE - fy, TILE - fx), (fx, TILE - fy), (fy, fx), (TILE - fx, fy))[f]
        phi = (180 + k * UNIT - FORWARD[f] + 180) % 360 - 180
        # poloha v mřížce: (Y, X, úhel, rychlost), celá část a zlomek
        G = np.empty((4, len(x)), np.float32)
        G[0] = (Y - 2.5) / 5; G[1] = (X - 2.5) / 5; G[2] = (phi + 120) / (3 * UNIT); G[3] = u / 3
        lost = (G[2] < 0) | (G[2] > NH - 1)
        G = np.minimum(np.maximum(G, 0), TOP); I = G.astype(np.int32); r = G - I
        # váhy šestnácti rohů postupným násobením, stejné pořadí jako CORNER
        w = np.stack([1 - r[3], r[3]], 1)
        for q in (2, 1, 0):
            w = np.concatenate([w * (1 - r[q])[:, None], w * r[q][:, None]], 1)
        idx = (((I[0] * NP + I[1]) * NH + I[2]) * NV + I[3])[:, None] + CORNER
        total = np.zeros(len(x))
        for (e0, *rest), p in pattern.items():
            col = rest[0] * 3 + rest[1] if table is self.V else rest[0] if table is self.V2 else 0
            t = table[e0, col].take(idx); ok = t < 15000; W = (w * ok).sum(1)
            out = np.where(W > (STRICT if worst else .3), (w * t * ok).sum(1) / np.maximum(W, 1e-6) + pen * (1 - W), DEAD); out[lost] = DEAD
            total = np.maximum(total, out) if worst else total + p * np.minimum(out, DEAD)
        return total

    # ---------- plán ----------
    def _think(self):
        """Manévr trvá několik kroků, pak se plánuje znovu z čerstvých paprsků."""
        if not self.queue:
            route = self._route()
            # odkryla se dlaždice, pro kterou máme ověřenou únikovou cestu: navážeme na ni
            if self.old is not None and self.escape:
                for cell, _, out in route:
                    if cell == self.escape[0] and out in self.escape[1]:
                        self.old = np.concatenate([self.old, self.escape[1][out]]); self.escape = None
                        break
            chosen = self._search(route, self.x, self.y, int(round(self.v / UNIT)), self.k)
            if chosen is None:
                self.old = None
                return None
            self.old = chosen[1:]; self.queue = [int(chosen[0])] * int(self.plan[1])
        return self.queue.pop()

    def _move(self, wall, which, x, y, u, k, act):
        """Jeden krok hry pro všechna auta najednou. Vrací i náraz do zdi z mapy číslo which."""
        margin = int(self.plan[4]); u = np.clip(u + act // 3 - 1, 0, 225); k = np.where(u > 0, k + act % 3 - 1, k) % 162
        x = x + COS[k] * u * (UNIT / 45); y = y - SIN[k] * u * (UNIT / 45)
        b = self.box[k]; L = np.floor(x).astype(int) - b[:, 0] // 2; U = np.floor(y).astype(int) - b[:, 1] // 2; R = L + b[:, 0]; B = U + b[:, 1]
        bad = np.zeros(len(x), bool)
        for vertical, lo, hi, a0, a1 in ((1, L, R, U, B), (0, U, B, L, R)):
            line = (lo + hi + TILE) // (2 * TILE); near = (lo < line * TILE + 2 + margin) & (hi > line * TILE - 1 - margin)
            line = np.clip(line, 0, 10)
            bad |= near & (wall[which, vertical, line, np.clip(a0 // TILE, 0, 9)] | wall[which, vertical, line, np.clip((a1 - 1) // TILE, 0, 9)])
        return x, y, u, k, bad, (np.clip(y // TILE, 0, 9) * 10 + np.clip(x // TILE, 0, 9)).astype(int)

    @staticmethod
    def _bins(x, y, u, k, size=3):
        return ((x / size).astype(np.int64) * 300 + (y / size).astype(np.int64)) * 162 * 80 + (k // 2) * 80 + u // 3

    def _verify(self, cell, entry, seen, wall, states, deep, until):
        """Pro každý stav na kraji neviděné dlaždice hledá přesnou fyzikou cestu ven všemi možnými výjezdy.
        Vrací seznam: slovník výjezd -> manévr, nebo None, když některý výjezd nejde projet.
        S deep > 0 musí z konce manévru jít stejně ověřit i následující neviděná dlaždice."""
        hold, pen = int(self.plan[1]), self.plan[3]; outs = self._exits(cell, entry, seen) or [(entry + 2) % 4]
        m, n = len(states[0]), len(outs); walls = np.repeat(wall[None], n, 0); goals = []; here = cell[0] * 10 + cell[1]; pats = []
        for i, o in enumerate(outs):
            walls[(i,) + edge(cell, o)] = False; nxt = shift(cell, o); goals.append(nxt[0] * 10 + nxt[1])
            pats.append((nxt, (o + 2) % 4, self._patterns(nxt, (o + 2) % 4, seen | {cell}),
                         {(turn(entry, o),) + q[:2]: 0. for q in self._patterns(nxt, (o + 2) % 4, seen | {cell}, 2)}))
        for _, _, _, d in pats:
            for q in d:
                d[q] = 1 / len(d)
        goals = np.array(goals)
        who = np.repeat(np.arange(m), n); opt = np.tile(np.arange(n), m); x, y, u, k = (np.repeat(q, n) for q in states)
        seq = np.zeros((m * n, 0), int); found = [dict() for _ in range(m)]; open_ = np.ones((m, n), bool)
        for level in range(16):
            if time.perf_counter() > until:         # nestihli jsme to, neověřené plány se nepoužijí
                break
            rep = np.repeat(np.arange(len(x)), 9); act = np.tile(np.arange(9), len(x))
            x, y, u, k, who, opt = (q[rep] for q in (x, y, u, k, who, opt)); seq = np.concatenate([seq[rep], act[:, None]], 1)
            good = ~((u == 0) & (act // 3 < 2)); out = np.zeros(len(x), bool)
            for i in range(hold):
                x, y, u, k, bad, q = self._move(walls, opt, x, y, u, k, act)
                out |= q == goals[opt]; good &= ~bad & ((q == here) | (q == goals[opt]))
            x, y, u, k, who, opt, seq, out = (q[good] for q in (x, y, u, k, who, opt, seq, out))
            value = np.full(len(x), DEAD)
            for i in range(n):
                nxt, side, pattern, inside = pats[i]
                j = np.nonzero(out & (opt == i))[0]
                if len(j):
                    worst = np.zeros(len(j)) if nxt == self.finish else self._value(self.V, nxt, side, pattern, x[j], y[j], k[j], u[j], pen, True)
                    for q in np.argsort(worst):             # pár nejbezpečnějších konců manévru
                        if worst[q] >= .75 * DEAD:
                            break
                        c = j[q]; ends = found[who[c]].setdefault(outs[i], [])
                        if len(ends) < 4:
                            ends.append((seq[c], (x[c], y[c], u[c], k[c]))); open_[who[c], i] = False
                j = np.nonzero(~out & (opt == i))[0]
                if len(j):
                    value[j] = self._value(self.V, cell, entry, inside, x[j], y[j], k[j], u[j], pen)
            # z každé dvojice (stav, výjezd) jde dál nejlepších osm různých
            j = np.nonzero(~out & open_[who, opt])[0]
            if not len(j):
                break
            j = j[np.argsort(value[j], kind="stable")]; group = who[j] * n + opt[j]
            _, one = np.unique(group * (1 << 45) + self._bins(x[j], y[j], u[j], k[j]), return_index=True); j = j[np.sort(one)]; group = who[j] * n + opt[j]
            by = np.argsort(group, kind="stable"); g = group[by]; first = np.r_[0, np.nonzero(np.diff(g))[0] + 1]
            rank = np.arange(len(g)) - np.repeat(first, np.diff(np.r_[first, len(g)])); j = j[by[rank < 8]]
            x, y, u, k, who, opt, seq = (q[j] for q in (x, y, u, k, who, opt, seq))
        result = []
        for f in found:
            f = f if len(f) == n else None
            if f is not None and deep:
                for i, o in enumerate(outs):
                    nxt, side = pats[i][:2]
                    good = [True] if nxt == self.finish else self._verify(nxt, side, seen | {cell}, walls[i], [np.array(q) for q in zip(*(e[1] for e in f[o]))], deep - 1, until)
                    f[o] = next((e for e, g in zip(f[o], good) if g), None)
                    if f[o] is None:
                        f = None
                        break
                    f[o] = [f[o]]
            result.append(None if f is None else {o: e[0][0] for o, e in f.items()})
            if f is not None and deep:              # první úplně ověřený stav stačí
                break
        return result + [None] * (m - len(result))

    def _search(self, route, x, y, u, k):
        """Paprskové hledání: v každé úrovni devět akcí, dál jdou jen nejslibnější různé stavy."""
        t0 = time.perf_counter()
        levels, hold, rho, pen, _, width, limit = self.plan; levels, hold, width = int(levels), int(hold), int(width * self.trim)
        wall = np.ones((2, 11, 10), bool)
        for c, a, b in route:
            wall[edge(c, a)] = False
            if b is not None:
                wall[edge(c, b)] = False
        for a, b in zip(self.path[-5:-1], self.path[-4:]):           # průjezdy, kterými auto právě projelo
            step = (b[0] - a[0], b[1] - a[1])
            if step in MOVES:
                wall[edge(a, MOVES.index(step))] = False
        order = np.full(100, -1)
        for n, (c, _, _) in enumerate(route):
            order[c[0] * 10 + c[1]] = n
        goal = len(route) - 1 if route[-1][0] == self.finish else 99      # za kolik polí je cíl
        fog = len(route) - 1 if goal == 99 else 99                   # první pole s neznámým výjezdem
        seen = set(self.path); patterns = []
        for p, (cell, entry, _) in enumerate(route):
            before = (seen | {c for c, _, _ in route[:p]}) - {cell}
            patterns.append(self._patterns(cell, entry, before))
        x, y, u, k = (np.array([q]) for q in (x, y, u, k))
        seq = np.zeros((1, 0), int); old = self.old if self.old is not None else np.zeros(0, int); on = np.ones(1, bool)
        best = (np.inf, None); fallback = kept = None; leaves = []
        for level in range(levels):
            n = len(x); act = np.tile(np.arange(9), n); rep = np.repeat(np.arange(n), 9)
            x, y, u, k = x[rep], y[rep], u[rep], k[rep]; seq = np.concatenate([seq[rep], act[:, None]], 1)
            on = on[rep] & (act == old[level]) if level < len(old) else np.zeros(len(act), bool)
            good = ~((u == 0) & (act // 3 < 2))
            for i in range(hold):
                x, y, u, k, bad, q = self._move(wall[None], 0, x, y, u, k, act)
                pos = order[q]; good &= ~bad & (pos >= 0)
                hit = good & (pos == goal) & (goal > 0)
                if hit.any():                       # projel cílem, dál už na něm nezáleží
                    j = np.nonzero(hit)[0]; cost = level * hold + i + 1 - u[j] * 1e-3 - (rho * goal if goal > 2 else 0); j0 = int(cost.argmin())
                    if cost[j0] < best[0]:
                        best = (cost[j0], seq[j[j0]].copy())
                    good &= ~hit
            if not good.any():
                break
            x, y, u, k, pos, seq, on = (q[good] for q in (x, y, u, k, pos, seq, on)); value = np.full(len(x), np.inf)
            for p in np.unique(pos):
                j = np.nonzero(pos == p)[0]; cell, entry, _ = route[p]; left = goal - p
                table, extra = (self.V1, 0.) if left == 1 and goal <= 2 else (self.V2, 0.) if left == 2 and goal <= 2 else (self.V, -rho * p)
                value[j] = extra + self._value(table, cell, entry, patterns[p], x[j], y[j], k[j], u[j], pen)
            spent = (level + 1) * hold; fallback = seq[int(value.argmin())]
            if on.any():
                kept = seq[int(np.nonzero(on)[0][0])]
            stop = (pos == fog) & (fog > 0)
            if stop.any():                          # kraj neviděné dlaždice: kandidáti k ověření
                j = np.nonzero(stop)[0]; j = j[np.argsort(value[j], kind="stable")]
                _, one = np.unique(self._bins(x[j], y[j], u[j], k[j], 6), return_index=True); j = j[np.sort(one)[:24]]
                if on[stop].any():
                    j = np.union1d(j, np.nonzero(on & stop)[0])
                leaves += [(spent + value[q], x[q], y[q], u[q], k[q], seq[q], on[q]) for q in j]
            if level == levels - 1 or time.perf_counter() - t0 > limit:
                free = np.where(stop, np.inf, value); j0 = int(free.argmin())
                if spent + free[j0] < best[0]:
                    best = (spent + free[j0], seq[j0].copy())
                break
            # dál jen nejlepší stavy, z každého malého okolí jeden, a vždy i minulý plán
            rank = np.argsort(value, kind="stable"); rank = rank[~stop[rank]]
            _, one = np.unique(self._bins(x[rank], y[rank], u[rank], k[rank]), return_index=True); keep = rank[np.sort(one)[:width]]
            keep = np.union1d(keep, np.nonzero(on & ~stop)[0])
            if not len(keep):
                break
            x, y, u, k, seq, on = (q[keep] for q in (x, y, u, k, seq, on))
        # kandidáty od nejlepšího ověřujeme, dokud jeden nemá únik pro všechny možné výjezdy
        sure = self.escape is not None and self.escape[0] == route[-1][0]
        known = next((q for q in leaves if sure and q[6] and len(q[5]) == len(old)), None)
        leaves.sort(key=lambda q: q[0]); leaves = [q for q in leaves if q[0] < best[0]]; escape = None; tested = 0
        guess = leaves[0][5] if leaves else None
        slow = time.perf_counter() - t0 > limit     # pomalý počítač: užší hledání, pak se zase rozšíří
        self.trim = max(.1, self.trim * .7) if slow else min(1., self.trim * 1.03)
        mine = [q for q in leaves if q[6]]          # pokračování minulého plánu ověřit hned v první dávce
        leaves = leaves[:3] + [q for q in mine if not any(q is z for z in leaves[:3])] + [q for q in leaves[3:] if not q[6]]
        while leaves and escape is None and tested < 60:
            first = leaves[0]
            if known is not None and first[0] > known[0] - 1:
                best, escape = (known[0], known[5]), self.escape; break      # ověřeno už minule a skoro stejně dobré
            size = 4 if not tested else 8; batch, leaves = leaves[:size], leaves[size:]; tested += size
            cell, entry, _ = route[-1]
            checked = self._verify(cell, entry, seen | {c for c, _, _ in route[:-1]}, wall, [np.array(q) for q in zip(*(b[1:5] for b in batch))], int(DEEP), t0 + 2 * limit)
            for b, f in zip(batch, checked):
                if f is not None:
                    best, escape = (b[0], b[5]), (route[-1][0], f); break
            if time.perf_counter() - t0 > 2 * limit:
                break
        if escape is None and known is not None and known[0] < best[0]:
            best, escape = (known[0], known[5]), self.escape                 # na lepší nezbyl čas, platí minulý plán
        chosen = best[1]
        if chosen is None:                          # nic ověřeného: minulý plán, nebo aspoň nejlepší odhad
            chosen, escape = (kept, self.escape) if kept is not None and len(kept) == len(old) > 0 else (guess, None)
            chosen = fallback if chosen is None else chosen
        self.escape = escape; self.dbg = best[0]
        return chosen

    # ---------- skóre a parametry ----------
    def calculate_score(self, distance, time, no) -> None:
        if self.done:
            if self.finished and self.score < 1:
                self.score = 1.0 + 2.0 * max(0.0, 50.0 - time) / 50.0
            return
        self.score = (len(set(self.path)) - 1) / 100.0

    def getscore(self):
        return self.score

    def mutate(self) -> None:
        """Tabulka se učí hodnotovou iterací. Evoluce ladí, jak se s ní plánuje, a záložní síť."""
        self.plan = self.plan.copy()
        self.plan[2] = np.clip(self.plan[2] + np.random.normal(0, 0.8), 15, 28)           # cena pole navíc
        self.plan[3] = np.clip(self.plan[3] * np.exp(np.random.normal(0, 0.4)), 1, 80)    # přirážka za riziko
        self.W1 = self.W1 + np.random.normal(0, self.sigma, self.W1.shape)
        self.W2 = self.W2 + np.random.normal(0, self.sigma, self.W2.shape)
        self.store()

    def store(self) -> None:
        self.parameters = {"W1": self.W1.copy(), "W2": self.W2.copy(), "box": self.box.copy(), "plan": self.plan.copy(),
                           "sigma": float(self.sigma), "NAME": self.NAME,
                           "tables": int(self.V is not None)}
        if self.V is not None:
            self.parameters.update(self.raw)

    def get_parameters(self):
        self.store()
        return dict(self.parameters)

    def set_parameters(self, parameters) -> None:
        missing = [q for q in ("W1", "W2", "box", "plan", "sigma", "NAME") if q not in parameters]
        if missing:
            raise ValueError(f"V souboru chybí {', '.join(missing)}.")
        W1, W2, box, plan = (np.array(parameters[q]) for q in ("W1", "W2", "box", "plan"))
        if W1.shape != (16, 11) or W2.shape != (2, 17) or box.shape != (162, 2) or plan.shape != (7,):
            raise ValueError("Nečekané tvary parametrů.")
        if not all(np.isfinite(q).all() for q in (W1, W2, plan)):
            raise ValueError("Parametry musí být konečná čísla.")
        tables = {q: np.array(parameters[q]) for q in SHAPE if q in parameters}
        for q, t in tables.items():
            if t.shape != (3, NP * NP * NH * NV, SHAPE[q]):
                raise ValueError(f"Nečekaný tvar tabulky {q}: {t.shape}.")
            if not (np.isfinite(t).all() and t.min() >= 0):
                raise ValueError(f"Tabulka {q} musí mít konečné nezáporné hodnoty.")
        # nový mozek z tlačítka START tabulky nemá a přizná to hodnotou tables = 0
        expected = int(parameters["tables"]) if "tables" in parameters else 1
        if len(tables) != (3 if expected else 0):
            raise ValueError("V souboru chybí tabulky V, V1 a V2.")
        if tables:
            self.raw = tables                        # takhle se tabulky ukládají
            # pro jízdu rychlejší uspořádání (výjezd, další tvary, stavy)
            self.V, self.V1, self.V2 = (np.ascontiguousarray(tables[q].transpose(0, 2, 1).astype(np.float32)) for q in ("V", "V1", "V2"))
        self.W1, self.W2, self.box, self.plan = W1.astype(float), W2.astype(float), box.astype(int), plan.astype(float)
        self.sigma = float(parameters["sigma"]); self.NAME = str(parameters["NAME"])
        self.store()
