"""A NumPy driving agent trained by the game's selection and mutation loop."""

import numpy as np


class k_bigbrain:
    """Use a 20-neuron hidden layer to choose a target speed and steering."""

    def __init__(self):
        """Start with basic driving skills that evolution can refine."""
        self.NAME = "k_bigbrain"
        self.score = 0.0
        self.x = self.y = self.speed = 0.0

        # The first nine neurons each watch one ray. tanh makes nearby walls
        # matter more than differences between two already long distances.
        hidden_size = 20
        self.w1 = np.random.normal(0, 0.3, (hidden_size, 9))
        self.w1[:9] = 1.5 * np.eye(9)
        self.w1[4, 4] = 0.65
        self.b1 = np.zeros(hidden_size)

        # The other 11 neurons learn combinations of rays. They start disconnected
        # from the outputs so random weights don't overwhelm the initial policy.
        self.w2 = np.zeros((2, hidden_size))
        # Multiply the first output by 100 to get a target of 58 pixels/s
        # in a tight bend, rising towards 123 pixels/s on a straight.
        self.speed_control = True
        self.b2 = np.array([0.58, 0.0])
        self.w2[0, 4] = 0.65

        # Rays run from right to left. Mirrored weights steer towards open
        # space, with the strongest response to the two 45-degree rays.
        self.w2[1, :9] = [0.2, 1, 0.4, 0, 0, 0, -0.4, -1, -0.2]
        self.store()

    def decide(self, data):
        """Return four buttons in game order: accelerate, brake, left, right."""
        inputs = np.array(data, dtype=float)
        if self.speed_control:
            # Reserve one tile of the forward ray as room to turn.
            inputs[4] = max(0.0, inputs[4] - 1.0)

        # @ computes weighted sums. tanh bounds each hidden value to [-1, 1].
        hidden = np.tanh(self.w1 @ inputs + self.b1)
        throttle, steering = self.w2 @ hidden + self.b2
        if self.speed_control:
            # Accelerate below the target speed and brake above it.
            throttle = throttle * 100 - self.speed

        # A small neutral zone around zero lets the car drive straight.
        return np.array(
            [throttle > 0, throttle < 0, steering < -0.1, steering > 0.1],
            dtype=float,
        )

    def mutate(self):
        """Mostly fine-tune the parent, occasionally try a larger change."""
        strength = np.random.choice([0.005, 0.02, 0.05], p=[0.6, 0.3, 0.1])
        for array in (self.w1, self.b1, self.w2, self.b2):
            # Leave most connections intact so a useful turn isn't easily lost.
            mask = np.random.random(array.shape) < 0.2
            array += mask * np.random.normal(0, strength, array.shape)
        self.store()

    def store(self):
        """Snapshot the network for inheritance or saving, excluding car state."""
        self.parameters = {
            "w1": self.w1.copy(),
            "b1": self.b1.copy(),
            "w2": self.w2.copy(),
            "b2": self.b2.copy(),
            "NAME": self.NAME,
            "speed_control": self.speed_control,
        }

    def get_parameters(self):
        """Return a fresh snapshot so later mutations cannot change saved values."""
        self.store()
        return self.parameters.copy()

    def set_parameters(self, parameters):
        """Copy and validate the entire network before the game closes the NPZ."""
        loaded = {}
        # Older saves used 8 or 18 hidden neurons. Zero weights keep the new
        # neurons silent until mutation, preserving the original decisions.
        width = np.size(parameters["b1"])
        if width not in (8, 18, self.b1.size):
            raise ValueError(f"Unsupported hidden layer size: {width}")
        shapes = {"w1": (width, 9), "b1": (width,), "w2": (2, width), "b2": (2,)}
        for key in ("w1", "b1", "w2", "b2"):
            values = np.array(parameters[key], dtype=float, copy=True)
            target = getattr(self, key)
            shape = shapes[key]
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"{key} must contain finite numbers with shape {shape}.")
            padding = [(0, new - old) for old, new in zip(shape, target.shape)]
            loaded[key] = np.pad(values, padding)

        # Old networks predicted throttle directly and used the raw forward ray.
        mode = np.asarray(parameters.get("speed_control", False))
        if mode.shape != () or mode.dtype != np.bool_:
            raise ValueError("speed_control must be a single boolean.")
        self.speed_control = bool(mode)
        self.w1, self.b1 = loaded["w1"], loaded["b1"]
        self.w2, self.b2 = loaded["w2"], loaded["b2"]
        self.store()

    def calculate_score(self, distance, time, no):
        """Reward tiles travelled, regardless of time or car number."""
        self.score = distance

    def passcardata(self, x, y, speed):
        """Record the current speed for feedback before each decision."""
        self.x, self.y, self.speed = x, y, speed

    def getscore(self):
        """Return the latest training score."""
        return self.score


if __name__ == "__main__":
    print(k_bigbrain().decide(np.zeros(9)))
