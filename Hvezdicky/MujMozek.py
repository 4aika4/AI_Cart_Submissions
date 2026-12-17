import numpy as np


class MujMozek:
    NAME = "MujMozek"

    # Převod brzdné dráhy z dlaždic na px: 2 × 100 px/s² × 80 px.
    BRAKING_PER_TILE = 2.0 * 100.0 * 80.0

    # Výchozí hodnota, povolené minimum a maximum, velikost mutace.
    PARAMETER_LIMITS = {
        "straight_speed": (186.198, 100.0, 500.0, 7.0),
        "corner_speed": (66.9619, 35.0, 115.0, 3.0),
        "brake_margin": (0.7364, 0.25, 2.4, 0.025),
        "centering": (0.0, 0.0, 2.0, 0.045),
        "steering_deadband": (0.1028, 0.04, 0.24, 0.008),
        "diagonal_limit": (2.2162, 1.0, 3.0, 0.06),
        "brake_efficiency": (0.994469025, 0.5, 1.0, 0.025),
        "wall_avoidance": (0.1634, 0.0, 4.0, 0.12),
        "corner_steering": (1.9516, 0.0, 4.0, 0.12),
    }

    def __init__(self) -> None:
        self.score = 0.0
        self.speed = 0.0
        self._defaults = {name: limits[0] for name, limits in self.PARAMETER_LIMITS.items()}
        self.set_parameters(self._defaults)

    def decide(self, data) -> list[int]:
        # První krok je bez měření. Krátké popojetí umožní řídit podle senzorů.
        if not any(data):
            return [1, 0, 0, 0]

        (
            right, diagonal_right, ahead_right, near_right, front,
            near_left, ahead_left, diagonal_left, left,
        ) = data

        # Směřuj do volnějšího prostoru, na rovince se drž uprostřed.
        steer = min(self.diagonal_limit, diagonal_left) - min(self.diagonal_limit, diagonal_right)
        steer += self.centering * (min(0.7, left) - min(0.7, right))
        steer += self.wall_avoidance * (max(0.0, 0.27 - right) - max(0.0, 0.27 - left))

        # Když se před autem blíží zeď, využij otevřený výjezd přímo po boku.
        side_opening = max(0.0, left - 0.85) - max(0.0, right - 0.85)
        steer += self.corner_steering * max(0.0, 1.3 - front) * side_opening

        # Z brzdné dráhy odvoď rychlost, ze které ještě stihneš zpomalit do zatáčky.
        clearance = min(near_right, front, near_left)
        room_to_brake = max(0.0, clearance - self.brake_margin)
        target_speed = np.sqrt(
            self.corner_speed ** 2 + self.BRAKING_PER_TILE * self.brake_efficiency * room_to_brake
        )
        target_speed = min(self.straight_speed, target_speed)

        # Slepý konec. Nechej před zdí rezervu pro délku auta.
        side_clearance = max(right, diagonal_right, ahead_right, ahead_left, diagonal_left, left)
        if clearance < 0.6 and side_clearance < 0.85:
            stop_speed = np.sqrt(self.BRAKING_PER_TILE * max(0.0, clearance - 0.17))
            target_speed = min(target_speed, stop_speed)

        return [
            int(self.speed < target_speed),
            int(self.speed >= target_speed),
            int(steer > self.steering_deadband),
            int(steer < -self.steering_deadband),
        ]

    def mutate(self) -> None:
        for name, (_, lower, upper, step) in self.PARAMETER_LIMITS.items():
            candidate = getattr(self, name) + np.random.normal(0.0, step)
            setattr(self, name, float(min(upper, max(lower, candidate))))
        self.store()

    def calculate_score(self, distance: float, time: float, no: int) -> None:
        self.score = distance

    def getscore(self) -> float:
        return self.score

    def passcardata(self, x: float, y: float, speed: float) -> None:
        self.speed = speed

    def store(self) -> None:
        self.parameters = {name: getattr(self, name) for name in self.PARAMETER_LIMITS}

    def get_parameters(self) -> dict[str, float]:
        self.store()
        return self.parameters.copy()

    @staticmethod
    def _parameter(value: object, name: str, lower: float, upper: float) -> float:
        number = np.asarray(value, dtype=float)
        if number.shape != () or not np.isfinite(number):
            raise ValueError(f"Parametr {name} musí být konečné číslo.")
        result = float(number)
        if not lower <= result <= upper:
            raise ValueError(f"Parametr {name} musí být mezi {lower:g} a {upper:g}.")
        return result

    def set_parameters(self, parameters) -> None:
        if "mez" in parameters and not any(name in parameters for name in self.PARAMETER_LIMITS):
            # Starý model uchovával pouze okamžik brzdění. Ostatní hodnoty doplníme.
            legacy = self._parameter(parameters["mez"], "mez", 0.2, 6.0)
            values = self._defaults.copy()
            margin = values["brake_margin"] + 0.8 * (legacy - 1.15)
            _, lower, upper, _ = self.PARAMETER_LIMITS["brake_margin"]
            values["brake_margin"] = min(upper, max(lower, margin))
        else:
            values = {}
            for name, (_, lower, upper, _) in self.PARAMETER_LIMITS.items():
                if name not in parameters:
                    raise ValueError(f"V modelu chybí parametr {name}.")
                values[name] = self._parameter(parameters[name], name, lower, upper)
        for name, value in values.items():
            setattr(self, name, value)
        self.store()
