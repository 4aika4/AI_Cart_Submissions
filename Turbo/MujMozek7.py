"""Uložená stopa pro DefaultRace a neuronová síť pro ostatní mapy.

Na DefaultRace agent podle x, y sleduje uloženou stopu. Jakmile senzory
nesedí s tím, co má na stopě vidět, jde o jinou mapu a do konce jízdy
řídí síť. Začátek stopy je stejný, jako by jela síť, takže ji síť na
jiné mapě bezpečně převezme. Rychlejší část stopy přijde až potom.

Síť 25 -> 32 -> 6 (tanh) vidí senzory, rychlost, poslední povely a čtyři
čísla vlastní paměti. Nejprve napodobovala ručně napsaná pravidla, potom
ji zlepšila evoluce na asi 740 náhodných mapách.
"""
import numpy as np

KROK = 100 / 45  # změna rychlosti (px/s) i úhlu (stupně) za jeden krok

# Ladění sledování: (start, minimum, maximum, velikost mutace)
PARAMS = {
    "k_bok":   (4.0, 0.0, 20.0, 0.2),    # stupně opravy směru na px odchylky
    "max_uhel": (25.0, 5.0, 60.0, 1.0),  # největší oprava směru ve stupních
    "k_brzda": (3.0, 0.0, 20.0, 0.2),    # zpomalení v px/s na px odchylky
}

# Rozpoznání jiné mapy
PRAH = 0.1   # rozdíl paprsku proti stopě v dlaždicích
PAPRSKU = 1  # kolik paprsků musí nesedět
KROKU = 1    # kolik kroků za sebou

N_PAMET = 4
N_VSTUP = 9 + 9 + 1 + N_PAMET + 2
N_SKRYTE = 32
N_VYSTUP = 2 + N_PAMET
MUTACE_SITE = 0.01


def rozdil_uhlu(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


class MujMozek7:
    def __init__(self):
        self.NAME = "MujMozek7"
        self.score = 0.0
        self.x = self.y = self.speed = 0.0
        self.p = {k: v[0] for k, v in PARAMS.items()}
        # poslední sloupec obou matic jsou posuny
        self.W1 = np.random.normal(0, 0.3, (N_SKRYTE, N_VSTUP + 1))
        self.W2 = np.random.normal(0, 0.3, (N_VYSTUP, N_SKRYTE + 1))
        self.trat = np.zeros((0, 4))     # x, y, úhel, rychlost pro každý krok
        self.paprsky = np.zeros((0, 9))  # co mají na stopě vidět senzory
        # paměť jedné jízdy, nedědí se
        self.minula_poloha = None
        self.uhel = 180.0
        self.i = 0
        self.na_stope = True
        self.pamet = np.zeros(N_PAMET)
        self.smer = self.tempo = 0.0  # poslední povely: -1, 0 nebo 1
        self.neshody = 0
        self.jina_mapa = False

    def passcardata(self, x, y, speed):
        if self.minula_poloha is not None:
            dx, dy = x - self.minula_poloha[0], y - self.minula_poloha[1]
            if dx * dx + dy * dy > 1e-6:
                self.uhel = float(np.degrees(np.arctan2(-dy, dx)))
        self.minula_poloha = (x, y)
        self.x, self.y, self.speed = x, y, speed

    def decide(self, data):
        # Síť počítá pořád, aby měla paměť připravenou, kdyby měla převzít řízení.
        povely = self._podle_site(data)
        if not self.jina_mapa and self._najdi_bod():
            self._over_mapu(data)
            if not self.jina_mapa:
                povely = self._podle_stopy()
        plyn, brzda, vlevo, vpravo = povely
        self.tempo, self.smer = float(plyn - brzda), float(vpravo - vlevo)
        return povely

    def _over_mapu(self, data):
        if self.i == 0:
            return  # při prvním rozhodnutí jsou senzory nulové
        rozdil = np.abs(np.minimum(data, 5.0) - np.minimum(self.paprsky[self.i], 5.0))
        if np.sort(rozdil)[-PAPRSKU] > PRAH:
            self.neshody += 1
        else:
            self.neshody = 0
        self.jina_mapa = self.neshody >= KROKU

    def _najdi_bod(self):
        """Najde nejbližší bod stopy. False znamená, že auto na stopě není."""
        t = self.trat
        if len(t) < 2:
            return False
        if self.na_stope:
            od = max(0, self.i - 5)
            usek = t[od:self.i + 16]
            d2 = (usek[:, 0] - self.x) ** 2 + (usek[:, 1] - self.y) ** 2
            j = int(np.argmin(d2))
            self.i = od + j
            self.na_stope = bool(d2[j] < 25.0 ** 2) and self.i < len(t) - 1
        else:
            d2 = (t[:-1, 0] - self.x) ** 2 + (t[:-1, 1] - self.y) ** 2
            spatne = ((np.abs(rozdil_uhlu(t[:-1, 2], self.uhel)) > 20)
                      | (self.speed > t[:-1, 3] + 10))
            d2 = np.where(spatne, np.inf, d2)
            j = int(np.argmin(d2))
            if d2[j] < 8.0 ** 2:
                self.i, self.na_stope = j, True
        return self.na_stope

    def _podle_stopy(self):
        tx, ty, tu, _ = self.trat[self.i]
        _, _, uhel, rychlost = self.trat[self.i + 1]
        # kladná odchylka = auto je vlevo od stopy (osa y míří dolů)
        a = np.radians(tu)
        bok = -(self.x - tx) * np.sin(a) - (self.y - ty) * np.cos(a)
        oprava = np.clip(self.p["k_bok"] * bok, -self.p["max_uhel"], self.p["max_uhel"])
        du = rozdil_uhlu(uhel - oprava, self.uhel)
        dv = rychlost - self.p["k_brzda"] * max(0.0, abs(bok) - 0.5) - self.speed
        if self.speed < 20:
            dv = KROK  # vždy se rozjet, stojící auto nejde otočit
        # Plyn i brzda naráz se vyruší a auto drží rychlost.
        return [int(dv > -KROK / 2), int(dv < KROK / 2),
                int(du > KROK / 2), int(du < -KROK / 2)]

    def _podle_site(self, data):
        d = np.asarray(data, dtype=float)
        vstup = np.concatenate([
            np.minimum(d, 5.0) / 5.0,   # volné místo do 5 dlaždic
            0.3 / (d + 0.3),            # zvýrazní blízké stěny
            [self.speed / 200.0],
            self.pamet,
            [self.smer, self.tempo],
            [1.0],                      # posun
        ])
        skryte = np.tanh(self.W1 @ vstup)
        vystup = self.W2 @ np.append(skryte, 1.0)
        self.pamet = np.tanh(vystup[2:])
        smer, tempo = vystup[0], vystup[1]
        # Malý výstup tempa znamená držet rychlost: plyn a brzda se vyruší.
        return [int(tempo >= -0.1), int(tempo <= 0.1), int(smer < -0.1), int(smer > 0.1)]

    def mutate(self):
        # Mění se sledování stopy a síť, samotná stopa zůstává stejná.
        for k, (_, lo, hi, krok) in PARAMS.items():
            self.p[k] = float(np.clip(self.p[k] + np.random.normal(0, krok), lo, hi))
        self.W1 = self.W1 + np.random.normal(0, MUTACE_SITE, self.W1.shape)
        self.W2 = self.W2 + np.random.normal(0, MUTACE_SITE, self.W2.shape)

    def calculate_score(self, distance, time, no):
        self.score = distance

    def getscore(self):
        return self.score

    def store(self):
        pass

    def get_parameters(self):
        return {**self.p, "trat": self.trat.copy(), "paprsky": self.paprsky.copy(),
                "W1": self.W1.copy(), "W2": self.W2.copy()}

    def set_parameters(self, parameters):
        nove = {k: float(parameters[k]) for k in PARAMS}
        for k, (_, lo, hi, _) in PARAMS.items():
            if not np.isfinite(nove[k]) or not lo <= nove[k] <= hi:
                raise ValueError(f"Parametr {k} je mimo povolený rozsah.")
        trat = np.array(parameters["trat"], dtype=float, copy=True)
        if trat.ndim != 2 or trat.shape[1] != 4 or not np.isfinite(trat).all():
            raise ValueError("Stopa musí mít tvar (počet kroků, 4) a konečná čísla.")
        paprsky = np.array(parameters["paprsky"], dtype=float, copy=True)
        if paprsky.shape != (len(trat), 9) or not np.isfinite(paprsky).all():
            raise ValueError("Paprsky musí mít tvar (počet kroků, 9) a konečná čísla.")
        W1 = np.array(parameters["W1"], dtype=float, copy=True)
        W2 = np.array(parameters["W2"], dtype=float, copy=True)
        if W1.shape != (N_SKRYTE, N_VSTUP + 1) or W2.shape != (N_VYSTUP, N_SKRYTE + 1):
            raise ValueError("Váhy sítě mají nesprávný tvar.")
        if not np.isfinite(W1).all() or not np.isfinite(W2).all():
            raise ValueError("Váhy sítě musí být konečná čísla.")
        self.p, self.trat, self.paprsky = nove, trat, paprsky
        self.W1, self.W2 = W1, W2
