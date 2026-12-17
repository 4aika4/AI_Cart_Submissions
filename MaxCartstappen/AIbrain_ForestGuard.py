"""Sensor-based steering with a NumPy random forest and a speed governor."""
import numpy as np
from constants import TILESIZE, FRICTION_SPEED, SPEED, FPS, TURN_SPEED


def features(rays):
    x = np.asarray(rays, dtype=float)
    return np.concatenate((x, x[..., :4] - x[..., :4:-1]), axis=-1)


def local_observation(rays, speed):
    """Relative clearances reduce sensitivity to a common sensor offset."""
    x = np.asarray(rays, dtype=float)
    return np.append(x - x.mean(), speed / 70.)


class AIbrain_ForestGuard:
    NAME = "ForestGuard"

    def __init__(self):
        self.speed = self.score = 0
        self.init_param()

    def init_param(self):
        # START seeds each car with different left/right clearance rules.
        # A negative difference means more room on the left. Columns are
        # feature, threshold (or leaf vote), left child, right child.
        self.trees = np.tile(np.array([
            [9., -.1, 1, 2], [-1, 1, 0, 0], [9, .1, 3, 4],
            [-1, 0, 0, 0], [-1, -1, 0, 0],
        ]), (15, 1, 1))
        sensors = np.random.randint(9, 13, size=15)
        self.trees[:, 0, 0] = self.trees[:, 2, 0] = sensors
        margin = np.random.uniform(.025, .32, size=15)
        self.trees[:, 0, 1] = -margin
        self.trees[:, 2, 1] = margin
        self.racing_line = False
        self.position = (0., 0.)
        self.speed_map = np.zeros((10, 10))
        self.local_limit = 0.
        self.margin, self.gain = 1.2, 1.4
        self.exit_clearance, self.exit_boost = 2., 0.
        self.corner_control = np.empty(0)
        self.prediction = np.empty(0)
        self.corrections = np.empty((0, 12))
        self.recovery = 0
        self.last_side = self.turn_trend = 0.
        self.straight_limit = 0.
        self.limit = np.random.uniform(70, 90)
        self.store()

    def passcardata(self, x, y, speed):
        self.position = (x, y)
        self.speed = speed
        row, col = int(y // TILESIZE), int(x // TILESIZE)
        self.local_limit = self.speed_map[row, col] if 0 <= row < 10 and 0 <= col < 10 else 0.

    def _votes(self, x):
        throttle = 0
        votes = [0, 0, 0]
        for tree in self.trees:
            node = 0
            while tree[node, 0] >= 0:
                feature, threshold, left, right = tree[node]
                node = int(left if x[int(feature)] <= threshold else right)
            votes[int(tree[node, 1])+1] += 1
            if self.racing_line:
                throttle += tree[node, 2]
        return votes, throttle

    def decide(self, data):
        action = self._drive(data)
        # During sustained turns a diagonal ray can see the next straight
        # before the nose clears the corner. Coast until the front opens.
        side = max(data[0], data[8])
        diagonal = max(data[1], data[7])
        if (self.speed > 70 and abs(self.turn_trend) > .8
                and max(data[2:7]) < 1.25 < side
                and diagonal > max(1.5, side)):
            action[0] = 0.
        return action

    def _drive(self, data):
        if self.speed == 0:
            self.turn_trend = self.last_side = 0.
            self.recovery = 0
        previous = self.turn_trend
        action = self._forest_action(data)
        if not self.corrections.size:
            return action
        if self.recovery:
            self.recovery -= 1
            return action

        # Local imitation of the teacher's changes to the base policy.
        # There is no ordering or track position associated with these clusters.
        delta = self.corrections[:, :10] - local_observation(data, self.speed)
        distances = np.einsum("ij,ij->i", delta, delta)
        nearest = distances.argmin()
        if distances[nearest] > .12**2:
            # Give the predictive controller time to stabilize before retrying.
            self.recovery = 12
            return action
        gas, _, left, right = action
        add_gas, add_turn = self.corrections[nearest, 10:]
        turn = left - right + add_turn
        gas += add_gas
        if abs(turn) > 1 or not 0 <= gas <= 1:
            return action
        self.turn_trend = previous + .16 * (turn - previous)
        return [float(gas), 0., float(turn > 0), float(turn < 0)]

    def _forest_action(self, data):
        x = features(data)
        # Racing-line models also learn throttle (leaf column 2).
        if self.racing_line:
            x = np.append(x, (*self.position, self.speed))
        (right, straight, left), throttle = self._votes(x)
        if self.racing_line:
            return [float(throttle > len(self.trees)/2), 0.,
                    float(left > max(right, straight)), float(right > max(left, straight))]
        speed_adjustment = 0.
        if self.prediction.size:
            speed_adjustment, forecast = self._forecast(data)
        target = self.speed_target(data, speed_adjustment)
        if self.corner_control.size:
            # A second vote with mirrored rays cancels left/right bias.
            (mr, ms, ml), _ = self._votes(features(data[::-1]))
            right, straight, left = (right+ml)/2, (straight+ms)/2, (left+mr)/2
            # Bias the forest vote towards an opening. Reflecting the inputs
            # reverses steering without changing the speed controller.
            w45, w20, w90, deadband = self.corner_control[5:]
            def balance(i, bound):
                return max(-bound, min(bound, data[8-i] - data[i]))
            bias = w45*balance(1, 1.) + w20*balance(2, 1.) + w90*balance(0, .5)
            steer = left - right + bias
            threshold = max(0., straight - (right if steer > 0 else left) + deadband)
            if self.prediction.size:
                # The engine applies acceleration before steering.
                next_speed = max(0., self.speed + (SPEED if self.speed < target else -FRICTION_SPEED)/FPS)
                correction, urgency, slope, diagonal, risk, straight_room = forecast
                p = self.prediction
                steer += correction + (next_speed/100-1) * (p[17]*slope + p[18]*diagonal)
                threshold = max(0., threshold + p[19]*urgency + p[20]*abs(self.turn_trend))
                threshold = max(0., threshold + p[29]*risk + p[30]*straight_room)
                turn = float(steer > threshold) - float(steer < -threshold)
                self.turn_trend += .16 * (turn - self.turn_trend)
            return [float(self.speed < target), 0.,
                    float(steer > threshold), float(steer < -threshold)]
        return [float(self.speed < target), 0.,
                float(left > max(right, straight)), float(right > max(left, straight))]

    def _forecast(self, rays):
        """Project front clearance and lateral imbalance using only local observations."""
        p = self.prediction
        if self.speed == 0:
            self.last_side = self.turn_trend = 0.

        def unit(value):
            return min(1., max(0., value))

        front = rays[4]
        d20, d45 = max(rays[2], rays[6]), max(rays[1], rays[7])
        open_edge = max(rays[3], rays[5])
        diagonal = max(-1., min(1., rays[7]-rays[1]))
        slope = max(-1., min(1., rays[6]-rays[2]))
        side = unit(rays[8]) - unit(rays[0])
        drift = max(-.12, min(.12, side-self.last_side))
        self.last_side = side
        projected = side + drift*p[0]*FPS
        urgency = unit(1.6 - (front - self.speed*p[0]/TILESIZE))
        radius = self.speed / (TILESIZE*np.deg2rad(TURN_SPEED))
        tight = unit(radius + .55 - front)
        speed = p[1:9] @ (
            tight, unit(d45-1.6)*unit(d20-1.2), unit(open_edge-front),
            abs(self.turn_trend), unit(d45-front), unit(d20-front),
            unit(1.2-d45), unit(open_edge-2.))
        correction = p[9:17] @ (
            diagonal*urgency, tight*diagonal, tight*slope, projected, self.turn_trend,
            urgency*side, max(-1., min(1., rays[5]-rays[3])),
            unit(rays[7]-1.4)-unit(rays[1]-1.4))
        # A constant-speed turn of angle A has a chord of length
        # 2*radius*sin(A/2) along the A/2 ray. Sample 40 and 90 degrees.
        mid, end = radius*.68404028665, radius*1.41421356237
        left = unit(rays[6]-mid-.2) * unit(rays[7]-end-.2)
        right = unit(rays[2]-mid-.2) * unit(rays[1]-end-.2)
        straight_room = unit(front - self.speed*90/(TURN_SPEED*TILESIZE) - .2)
        gap = left - right
        risk = 1 - max(straight_room, left, right)
        speed += p[21:25] @ (risk, max(left, right), straight_room, gap*self.turn_trend)
        correction += p[25:29] @ (
            gap, gap*(1-straight_room), risk*self.turn_trend,
            unit(rays[6]-mid-.3)-unit(rays[2]-mid-.3))
        return speed, (correction, urgency, slope, diagonal, risk, straight_room)

    def speed_target(self, data, speed_adjustment=0.):
        target = self.limit
        if self.local_limit:
            target = self.local_limit
        elif self.straight_limit:
            # Keep a steering margin before the obstacle seen straight ahead.
            room = max(0., data[4] - self.margin) * TILESIZE
            speed_squared = target**2 + self.gain * FRICTION_SPEED * room
            if self.corner_control.size:
                # Adjust the exit boost for the width and direction of the bend.
                angle_weight, w45, w20, w90, front = self.corner_control[:5]
                d45 = max(data[1], data[7])
                d20 = max(data[2], data[6])
                d90 = max(data[0], data[8])
                clear = max(d45, angle_weight*d20)
                speed_squared += self.exit_boost * min(1., max(0., clear-self.exit_clearance))
                speed_squared += w45 * min(1., max(0., d45-1.3))
                speed_squared += w20 * min(1., max(0., d20-1.4))
                speed_squared += w90 * min(1., max(0., d90-.55))
                speed_squared += front * min(.65, max(0., data[4]-.6))
                speed_squared = max(0., speed_squared + speed_adjustment)
            elif self.exit_boost:
                # The exit may be visible at 20 or 45 degrees before it is
                # visible straight ahead. Saturate after one extra tile.
                clear = max(data[1], data[2], data[6], data[7])
                speed_squared += self.exit_boost * min(1., max(0., clear - self.exit_clearance))
            target = min(self.straight_limit, speed_squared**.5)
        return target

    def set_parameters(self, parameters):
        trees = np.array(parameters["trees"], dtype=float, copy=True)
        if trees.ndim != 3 or trees.shape[2] != 4 or not np.isfinite(trees).all():
            raise ValueError("Invalid forest")
        # Forward-only child links guarantee termination even for bad files.
        racing_line = bool(parameters.get("racing_line", False))
        internal = trees[:, :, 0] >= 0
        _, parents = np.nonzero(internal)
        branches = trees[internal]
        children = branches[:, 2:]
        if (not trees.shape[0] or not trees.shape[1]
                or np.any(branches[:, 0] >= (16 if racing_line else 13))
                or np.any(children <= parents[:, None])
                or np.any(children >= trees.shape[1])
                or not np.isin(trees[~internal][:, 1], [-1, 0, 1]).all()):
            raise ValueError("Invalid tree nodes")
        limit = float(parameters["limit"])
        if not np.isfinite(limit) or limit <= 0:
            raise ValueError("Invalid speed limit")
        self.margin = float(parameters.get("margin", 1.2))
        self.gain = float(parameters.get("gain", 1.4))
        self.exit_clearance = float(parameters.get("exit_clearance", 2.))
        self.exit_boost = float(parameters.get("exit_boost", 0.))
        self.corner_control = np.array(parameters.get("corner_control", []), dtype=float, copy=True)
        if self.corner_control.shape not in ((0,), (9,)) or not np.isfinite(self.corner_control).all():
            raise ValueError("Invalid corner controller")
        self.prediction = np.array(parameters.get("prediction", []), dtype=float, copy=True)
        self.corrections = np.array(parameters.get("corrections", np.empty((0, 12))), dtype=float, copy=True)
        if (self.corrections.ndim != 2 or self.corrections.shape[1] != 12
                or not np.isfinite(self.corrections).all()
                or not np.isin(self.corrections[:, 10], (-1, 0, 1)).all()
                or not np.isin(self.corrections[:, 11], (-2, -1, 0, 1, 2)).all()):
            raise ValueError("Invalid steering corrections")
        self.recovery = 0
        if self.prediction.shape not in ((0,), (31,)) or not np.isfinite(self.prediction).all():
            raise ValueError("Invalid forecast parameters")
        self.last_side = self.turn_trend = 0.
        if not (0 <= self.exit_clearance < np.inf and 0 <= self.exit_boost < np.inf):
            raise ValueError("Invalid corner exit parameters")
        if not (0 <= self.margin < np.inf and 0 < self.gain < np.inf):
            raise ValueError("Invalid speed governor")
        self.straight_limit = float(parameters.get("straight_limit", 0.))
        if not np.isfinite(self.straight_limit) or self.straight_limit < 0:
            raise ValueError("Invalid straight speed limit")
        self.speed_map = np.array(parameters.get("speed_map", np.zeros((10, 10))), dtype=float, copy=True)
        if self.speed_map.shape != (10, 10) or not np.isfinite(self.speed_map).all() or (self.speed_map < 0).any():
            raise ValueError("Invalid speed map")
        self.local_limit = 0.
        self.racing_line = racing_line
        self.trees, self.limit = trees, limit
        self.store()

    def store(self):
        self.parameters = self.get_parameters()

    def get_parameters(self):
        return dict(NAME=self.NAME, trees=self.trees.copy(), limit=self.limit, straight_limit=self.straight_limit,
                    speed_map=self.speed_map.copy(), racing_line=self.racing_line,
                    margin=self.margin, gain=self.gain, exit_clearance=self.exit_clearance,
                    exit_boost=self.exit_boost, corner_control=self.corner_control.copy(),
                    prediction=self.prediction.copy(), corrections=self.corrections.copy())

    def mutate(self):
        # Follow actual links so unused padding in the saved forest is skipped.
        # Change only a few trees per offspring to preserve useful majorities.
        for i in np.random.choice(len(self.trees), min(3, len(self.trees)), replace=False):
            tree = self.trees[i]
            node = 0
            path = []
            while tree[node, 0] >= 0:
                path.append(node)
                node = int(tree[node, np.random.randint(2, 4)])
            if path:
                branch = tree[np.random.choice(path)]
                if branch[0] >= 13:
                    branch[1] += np.random.normal(0, .8)
                elif np.random.random() < .12:
                    # Swap sensors within the same units and range.
                    low, high = (0, 9) if branch[0] < 9 else (9, 13)
                    branch[0] = low + (branch[0] - low + np.random.randint(1, high-low)) % (high-low)
                branch[1] += np.random.normal(0, .04)
            if not path or np.random.random() < .3:
                vote = tree[node, 1]
                tree[node, 1] = np.random.choice([v for v in (-1, 0, 1) if v != vote])
            if self.racing_line and np.random.random() < .3:
                tree[node, 2] = 1 - tree[node, 2]
        if self.racing_line:
            self.store()
            return
        if self.speed_map.any():
            tiles = np.flatnonzero(self.speed_map)
            k = np.random.choice(tiles)
            self.speed_map.flat[k] = np.clip(self.speed_map.flat[k] + np.random.normal(0, 4), 60, 300)
        elif np.random.random() < .5:
            self.limit = np.clip(self.limit + np.random.normal(0, 2), 60, 120)
        self.store()

    def calculate_score(self, distance, time, no):
        self.score = distance

    def getscore(self):
        return self.score
