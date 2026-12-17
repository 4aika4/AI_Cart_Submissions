from __future__ import annotations

import copy
import random
import string
from typing import Any, Sequence

import numpy as np

try:
    from constants import TILESIZE
except ImportError:  # přímé spuštění souboru mimo složku hry
    TILESIZE = 80

# Neuronová síť se skrytou vrstvou a přímým lineárním spojením:
# výstup = W @ vstupy + V @ tanh(U @ vstupy)
# Vstupy: 9 paprsků, odmocnina vzdálenosti vpředu, rychlost / 100, konstanta 1.
N_RAYS = 9
N_FEATURES = N_RAYS + 3
N_HIDDEN = 8
N_ACTIONS = 4  # plyn, brzda, doleva, doprava


def default_weights() -> np.ndarray:
    """Lineární část začíná jako rozumný řidič, skrytá vrstva se přidá učením."""
    W = np.zeros((N_ACTIONS, N_FEATURES))
    front, speed, one = N_RAYS, N_RAYS + 1, N_RAYS + 2
    c0, c1 = -0.2, 1.1
    W[0, [front, speed, one]] = 2 * c1, -2.0, 0.5 + 2 * c0
    W[1, [front, speed, one]] = -2 * c1, 2.0, 0.5 - 2 * c0 - 0.3
    for left, right, weight in ((7, 1, 1.0), (6, 2, 0.5), (8, 0, 0.3)):
        W[2, [left, right]] = weight, -weight
        W[3, [left, right]] = -weight, weight
    W[2:, one] = 0.45
    return W


class skoda_octavia:
    def __init__(self) -> None:
        self.score = 0.0
        self.x = self.y = self.speed = 0.0
        # Krátkodobá paměť jedné jízdy, nedědí se.
        self.tiles: list[tuple[int, int]] = []
        self.progress = 0
        self.progress_time = 0.0
        self.init_param()

    def init_param(self) -> None:
        self.W = default_weights()
        self.U = 0.3 * np.random.randn(N_HIDDEN, N_FEATURES)
        self.V = np.zeros((N_ACTIONS, N_HIDDEN))
        self.sigma = 0.05
        self.NAME = "skoda_octavia"
        self.store()

    def decide(self, data: Sequence[float]) -> np.ndarray:
        rays = np.zeros(N_RAYS)
        values = np.asarray(data, dtype=float).ravel()[:N_RAYS]
        rays[:values.size] = values
        features = np.concatenate([rays, [np.sqrt(max(rays[4], 0.0)), self.speed / 100.0, 1.0]])
        return self.W @ features + self.V @ np.tanh(self.U @ features)

    def mutate(self) -> None:
        self.sigma = float(np.clip(self.sigma * np.exp(0.3 * np.random.randn()), 0.002, 0.3))
        for key in ("W", "U", "V"):
            value = getattr(self, key)
            setattr(self, key, value + self.sigma * np.random.randn(*value.shape))
        self.NAME = "skoda_octavia_" + "".join(random.choices(string.ascii_letters + string.digits, k=4))
        self.store()

    def store(self) -> None:
        self.parameters = copy.deepcopy({"W": self.W, "U": self.U, "V": self.V,
                                         "sigma": self.sigma, "NAME": self.NAME})

    def get_parameters(self) -> dict[str, Any]:
        self.store()
        return copy.deepcopy(self.parameters)

    def set_parameters(self, parameters: Any) -> None:
        shapes = {"W": (N_ACTIONS, N_FEATURES), "U": (N_HIDDEN, N_FEATURES), "V": (N_ACTIONS, N_HIDDEN)}
        loaded = {key: np.array(parameters[key], dtype=float, copy=True) for key in shapes}
        for key, shape in shapes.items():
            if loaded[key].shape != shape or not np.isfinite(loaded[key]).all():
                raise ValueError(f"{key} musí být konečná matice tvaru {shape}.")
        sigma = float(np.asarray(parameters["sigma"]))
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("sigma musí být kladné konečné číslo.")
        self.W, self.U, self.V = loaded["W"], loaded["U"], loaded["V"]
        self.sigma, self.NAME = sigma, str(parameters["NAME"])
        self.store()

    def passcardata(self, x: float, y: float, speed: float) -> None:
        self.x, self.y, self.speed = x, y, speed

    def calculate_score(self, distance: float, time: float, no: int) -> None:
        # Odměňujeme nové dlaždice. Při shodě vyhrává rychlejší auto.
        tile = (int(self.y // TILESIZE), int(self.x // TILESIZE))
        if tile not in self.tiles[-2:]:
            if self.tiles:
                self.progress += 1
                self.progress_time = time
            self.tiles = self.tiles[-1:] + [tile]
        self.score = self.progress - 0.001 * self.progress_time

    def getscore(self) -> float:
        return self.score


if __name__ == "__main__":
    brain = skoda_octavia()
    brain.V += 0.1
    other = skoda_octavia()
    other.set_parameters(brain.get_parameters())
    for i in range(3):
        rays = [float(i)] * N_RAYS
        assert np.array_equal(brain.decide(rays), other.decide(rays))
    print(brain.decide(np.ones(N_RAYS)))
