
import copy
import math

import numpy as np

DLAZDICE = 80    # px
SKRYTE = 6       # neurony
VSTUPY = 17

# Pravidla: (jméno, výchozí odhad, dolní mez, horní mez, velikost mutace)
PARAMETRY = [
    ("w90", 0.3, -5, 5, 0.1),            # váhy rozdílu vpravo − vlevo
    ("w45", 1.0, -5, 5, 0.1),
    ("w20", 0.6, -5, 5, 0.1),
    ("w5", 0.3, -5, 5, 0.1),
    ("strop", 2.0, 0.8, 12, 0.2),        # dál než sem se paprsek nepočítá
    ("tolerance", 0.15, 0, 2, 0.03),     # malé rozdíly ignorovat
    ("v_zaklad", 30, 15, 200, 4),        # cílová rychlost při nulovém volnu
    ("v_vpredu", 35, -150, 200, 4),
    ("v_max", 120, 40, 500, 10),
    ("pamet", 0, -1, 1, 0.03),           # vliv minulého zatočení
    ("tol_rychlost", 0, -1, 1, 0.03),    # tolerance podle rychlosti
    ("v_odmocnina", 0, -200, 200, 4),
    ("v_sikmo20", 0, -200, 200, 4),
    ("v_sikmo45", 0, -200, 200, 4),
    ("v_zataceni", 0, -200, 200, 4),
]
VYCHOZI, DOLNI, HORNI, MUTACE = (np.array(s, dtype=float) for s in list(zip(*PARAMETRY))[1:])

# Zrcadlení vstupů sítě: levá a pravá strana se prohodí, liché vstupy změní znaménko.
# Síť díky tomu zatáčí doleva přesně stejně dobře jako doprava.
ZRCADLO = np.array([8, 7, 6, 5, 4, 3, 2, 1, 0, 9, 10, 11, 12, 13, 14, 15, 16])
ZNAMENKO = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, 1, -1, -1, 1, 1, 1], dtype=float)


class RidicMozek:
    """Řidič pro libovolnou trať: pravidla + malá neuronová síť.

    Rozhoduje jen podle senzorů, rychlosti, natočení, polohy uvnitř dlaždice
    a posledního zatočení. Žádnou trať ani předem vypočítanou stopu v sobě nemá.
    """

    def __init__(self):
        self.score = 0
        self.NAME = "RidicMozek"
        self.p = VYCHOZI.copy()
        self.sit = np.random.normal(0, 0.25, (SKRYTE, VSTUPY))  # vstupy -> neurony
        self.vystup = np.zeros((2, SKRYTE))                     # neurony -> směr, rychlost
        # Krátkodobá paměť jízdy
        self.x = self.y = self.speed = 0.0
        self.minule = None                # poloha v minulém kroku
        self.cos, self.sin = -1.0, 0.0    # start směřuje doleva
        self.smer = 0                     # poslední zatočení: +1 vpravo, −1 vlevo
        self._zmen(2.0)
        self.store()

    def passcardata(self, x, y, speed):
        self.x, self.y, self.speed = x, y, speed
        # Natočení hra neposílá. Poznáme ho z posledního pohybu.
        if self.minule is not None:
            dx, dy = x - self.minule[0], y - self.minule[1]
            n = math.hypot(dx, dy)
            if n > 1e-6:
                self.cos, self.sin = dx / n, -dy / n
        self.minule = (x, y)

    def decide(self, data):
        (w90, w45, w20, w5, strop, tolerance, v_zaklad, v_vpredu, v_max, pamet,
         tol_rychlost, v_odmocnina, v_sikmo20, v_sikmo45, v_zataceni) = self.p
        d = [min(x, strop) for x in data]

        # 1. Směr: na které straně je víc místa? Kladné číslo = vpravo.
        rozdil = (w90 * (d[0] - d[8]) + w45 * (d[1] - d[7]) + w20 * (d[2] - d[6])
                  + w5 * (d[3] - d[5]) + pamet * self.smer)
        # 2. Cílová rychlost podle volného místa vpředu a šikmo.
        volno = min(data[3], data[4], data[5])
        cil = (v_zaklad + v_vpredu * volno + v_odmocnina * math.sqrt(volno)
               + v_sikmo20 * max(d[2], d[6]) + v_sikmo45 * max(d[1], d[7])
               + v_zataceni * abs(rozdil))
        # 3. Malá síť obojí doladí podle celé situace.
        vstup = self._vstupy(data)
        a = np.tanh(self.sit @ vstup)
        b = np.tanh(self.sit @ (ZNAMENKO * vstup[ZRCADLO]))
        rozdil += self.vystup[0] @ (a - b)
        cil += 50 * (self.vystup[1] @ (a + b))

        tol = tolerance + tol_rychlost * self.speed / 100
        plyn = int(self.speed < max(min(cil, v_max), 15))
        vlevo, vpravo = int(rozdil < -tol), int(rozdil > tol)
        self.smer = vpravo - vlevo
        return [plyn, 1 - plyn, vlevo, vpravo]

    def _vstupy(self, data):
        # Poloha uvnitř dlaždice z pohledu auta: dopředu a doprava.
        fx = self.x / DLAZDICE - math.floor(self.x / DLAZDICE) - 0.5
        fy = self.y / DLAZDICE - math.floor(self.y / DLAZDICE) - 0.5
        c, s = self.cos, self.sin
        s2, c2 = 2 * s * c, c * c - s * s
        return np.array([math.log(x + 0.1) for x in data] + [
            self.speed / 150, self.smer,
            2 * (fx * c - fy * s), 2 * (fx * s + fy * c),
            2 * s2 * c2, c2 * c2 - s2 * s2,  # natočení vůči osám trati
            min(data[4], 6) / 3, 1.0])

    # --- evoluce --------------------------------------------------------------
    def calculate_score(self, distance, time, no):
        # Ve stejném čase ujede nejdál auto, které jede rychle a nenarazí.
        self.score = distance

    def getscore(self):
        return self.score

    def _zmen(self, sila):
        self.p = np.clip(self.p + np.random.normal(0, sila, self.p.size) * MUTACE, DOLNI, HORNI)

    def mutate(self):
        sila = 0.3 if np.random.rand() < 0.6 else 1.5
        self._zmen(sila)
        self.sit = self.sit + np.random.normal(0, 0.03 * sila, self.sit.shape)
        self.vystup = self.vystup + np.random.normal(0, 0.03 * sila, self.vystup.shape)
        self.store()

    def store(self):
        self.parameters = {k: getattr(self, k).copy()
                           for k in ("p", "sit", "vystup")}
        self.parameters["NAME"] = self.NAME

    def get_parameters(self):
        self.store()
        return copy.deepcopy(self.parameters)

    def set_parameters(self, parameters):
        tvary = {"p": VYCHOZI.shape, "sit": (SKRYTE, VSTUPY), "vystup": (2, SKRYTE)}
        nove = {k: np.array(parameters[k], dtype=float, copy=True) for k in tvary}
        for k, tvar in tvary.items():
            if nove[k].shape != tvar or not np.isfinite(nove[k]).all():
                raise ValueError(f"RidicMozek: pole {k} musí mít tvar {tvar} a konečná čísla.")
        for k, hodnota in nove.items():
            setattr(self, k, hodnota)
        self.store()


if __name__ == "__main__":
    m = RidicMozek()
    m.p = VYCHOZI.copy()
    m.passcardata(360, 680, 10)
    assert m.decide([2, 2, 2, 3, 3, 3, 1, 1, 1]) == [1, 0, 0, 1]  # víc místa vpravo
    m.smer = 0
    assert m.decide([1, 1, 1, 3, 3, 3, 2, 2, 2]) == [1, 0, 1, 0]  # zrcadlově vlevo
    m.passcardata(350, 680, 300)
    assert m.decide([0.5] * 9)[:2] == [0, 1]                      # rychle u stěny = brzda
    print("OK")
