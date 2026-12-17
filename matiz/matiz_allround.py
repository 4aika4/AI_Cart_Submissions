"""
MATIZ ALLROUND - a rule-based racing car whose numbers are tuned by evolution.

Every step the car does two things:
  1. STEERING  compare free space on the left and right, turn to the open side.
               A short memory tells it how that difference is changing, which
               fine-tunes when a turn starts and how long it is held.
  2. SPEED     estimate a safe speed from the space around it. Slower than that: gas.
               Faster than that: brake.
It uses only the distance sensors and its speed, so it can drive on new tracks.
The rules are fixed. Training only changes the twelve numbers in START.
"""
import numpy as np

TILE = 80  # one tile is 80 pixels

# name: (starting value, size of a typical mutation, minimum, maximum)
START = {
    # steering
    "near_turn": (0.0, 0.30, -2.0, 2.0),   # weight of the 20 degree rays (45 degree rays have weight 1)
    "tolerance": (0.20, 0.10, 0.0, 1.0),   # ignore left/right differences smaller than this
    "view": (3.0, 0.60, 0.8, 8.0),         # do not look further than this many tiles when steering
    # safe speed, (v / 100) squared = base + weights * free space
    "base": (-1.0, 0.80, -12.0, 3.0),
    "front": (0.4, 0.15, 0.0, 3.0),        # ray straight ahead
    "front_5": (0.2, 0.15, 0.0, 3.0),      # shorter of the two 5 degree rays
    "side_20": (0.5, 0.40, 0.0, 6.0),      # longer of the two 20 degree rays
    "side_45": (0.3, 0.25, -2.0, 4.0),     # longer of the two 45 degree rays
    "min_speed": (50.0, 8.0, 20.0, 120.0), # px/s, never slower, a standing car cannot turn
    # short memory
    "trend": (-1.0, 0.8, -8.0, 8.0),       # below zero: start turning a bit later and hold the turn longer
    "opening": (0.3, 0.25, -3.0, 3.0),     # extra safe speed when one side is clearly open
    "closing": (0.0, 0.6, -10.0, 10.0),    # change the safe speed when the space ahead is changing
}


class matiz_allround:
    def __init__(self):
        self.NAME = "matiz_allround"
        self.score = 0.0
        self.x = self.y = self.speed = 0.0
        self.start_tile = None
        self.visited = set()
        self.finished = False
        # short memory, starts empty in every race
        self.steps = 0
        self.last_diff = self.last_front = 0.0
        self.diff_trend = self.front_trend = 0.0
        self.init_param()

    def init_param(self):
        # every new car starts near the hand-picked values, but a bit different
        self.p = {name: value for name, (value, _, _, _) in START.items()}
        self._change(1.0, 1.0)
        self.store()

    # ---------- driving ----------
    def passcardata(self, x, y, speed):
        self.x, self.y, self.speed = x, y, speed
        tile = (int(y // TILE), int(x // TILE))
        if self.start_tile is None:
            self.start_tile = tile
        elif tile != self.start_tile:
            self.visited.add(tile)

    def decide(self, data):
        p = self.p
        # rays go from right to left: -90 -45 -20 -5 0 5 20 45 90 degrees
        r45, r20, r5, front, l5, l20, l45 = data[1:8]

        # 1. steering: positive = more space on the right
        view = p["view"]
        diff = min(r45, view) - min(l45, view)
        diff += p["near_turn"] * (min(r20, view) - min(l20, view))
        self._remember(diff, front)
        aim = diff + p["trend"] * self.diff_trend
        right = aim > p["tolerance"]
        left = aim < -p["tolerance"]

        # 2. speed: braking distance grows with speed squared, so compare squares
        safe = (p["base"] + p["front"] * front + p["front_5"] * min(r5, l5)
                + p["side_20"] * max(r20, l20) + p["side_45"] * max(r45, l45)
                + p["opening"] * abs(diff) + p["closing"] * self.front_trend)
        target = max(100.0 * max(safe, 0.0) ** 0.5, p["min_speed"])
        gas = self.speed < target

        return [int(gas), int(not gas), int(left), int(right)]

    def _remember(self, diff, front):
        """Smoothed change of both values from step to step."""
        self.steps += 1
        ready = self.steps > 2               # the first sensor reading is all zeros
        change = min(max(diff - self.last_diff, -0.5), 0.5) if ready else 0.0
        self.diff_trend = 0.7 * self.diff_trend + 0.3 * change
        change = min(max(front - self.last_front, -0.3), 0.3) if ready else 0.0
        self.front_trend = 0.7 * self.front_trend + 0.3 * change
        self.last_diff, self.last_front = diff, front

    # ---------- training score ----------
    def calculate_score(self, distance, time, no):
        if self.finished:
            return  # the first lap decides, what happens later does not matter
        tiles = len(self.visited)
        finish = (self.start_tile[0], self.start_tile[1] + 1)
        here = (int(self.y // TILE), int(self.x // TILE))
        if tiles > 10 and here == finish:
            self.finished = True
            self.score = 1000.0 - time   # any finished lap beats any crash, faster is better
        else:
            self.score = float(tiles)    # one point for every new tile

    def getscore(self):
        return self.score

    # ---------- evolution ----------
    def _change(self, chance, size):
        for name, (_, step, low, high) in START.items():
            if np.random.rand() < chance:
                value = self.p[name] + np.random.normal(0.0, step * size)
                self.p[name] = float(np.clip(value, low, high))

    def mutate(self):
        # sometimes a big jump, sometimes a tiny correction
        self._change(0.5, 10 ** np.random.uniform(-1.5, 0.3))
        self.store()

    def store(self):
        self.parameters = dict(self.p)

    def get_parameters(self):
        self.store()
        return dict(self.parameters)

    def set_parameters(self, parameters):
        new = {}
        for name, (_, _, low, high) in START.items():
            value = np.asarray(parameters[name], dtype=float)
            if value.shape != () or not np.isfinite(value) or not low <= value <= high:
                raise ValueError(f"matiz_allround: parameter {name} is missing or out of range.")
            new[name] = float(value)
        self.p = new
        self.store()


if __name__ == "__main__":
    car = matiz_allround()
    print(car.p)
    print(car.decide([1.0] * 9))
