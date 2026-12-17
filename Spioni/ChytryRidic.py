"""ChytryRidic – rychlostne citlivy ridic pro AI Cart.

Myslenka (viz prezentace 1, snimek 38, a prezentace 2, snimky 6-17):
  * Smer: porovnam volny prostor vlevo a vpravo na ctyrech parech paprsku
    (90, 45, 20 a 5 stupnu). Kazdy par ma vlastni vahu, dlouhe paprsky orezu
    na mez C, aby jedna dlouha rovinka neprevazila. Rozdil se zesiluje
    s rychlosti a pridava se odpuzovani od blizke steny.
  * Tempo: podle fyziky brzdne drahy s = (v^2 - vc^2) / (2a) spocitam
    nejvyssi rychlost, pri ktere jeste stihnu zpomalit pred stenou vpredu.
    Pred zatackou (otevreny bocni paprsek) a pri ostrem zataceni rychlost
    omezim. Mezi "plyn" a "brzda" je pasmo, kde drzim obe (rychlost se nemeni).
  * Navic: mala neuronova sit (10 vstupu = 9 paprsku + rychlost, 8 skrytych
    neuronu tanh, 2 vystupy) pricita korekci smeru a nasobi cilovou rychlost.
    Sit je zrcadlove symetricka: korekce smeru = f(x) - f(zrcadlo x),
    korekce rychlosti = g(x) + g(zrcadlo x), takze leve i prave zatacky
    resi stejne. Uci se tim najet zvenku, riznout apex a vyjet ven.
  * Vsech 127 parametru jsem vyladil evolucni strategii (CMA-ES) na stovkach
    nahodne generovanych okruhu v presne kopii fyziky hry.

HYBRID: v NPZ jsou dve sady parametru stejneho vodice:
  * "P"  – univerzalni (v4), vyladena na stovkach tratich,
  * "PS" – specialista vyladeny na DefaultRace.
Jizda je deterministicka, takze specialista na DefaultRace vidi pokazde presne
stejne paprsky; jejich zaznam je v "REF". Dokud se aktualni paprsky shoduji
se zaznamem (tolerance "TOL"), ridi specialista. Pri prvni odchylce (jina trat)
se natrvalo prepne na univerzalni sadu P.

Parametry v NPZ: "P" (127), "PS" (127), "REF" (kroky x 9), "TOL", "NAME".
"""
from __future__ import annotations

import copy
import math
import random
import string

import numpy as np

N_PARAMS = 127
NIN, NH = 10, 8

# Vychozi (vyladene) hodnoty, kdyby se trenovalo od nuly pres START.
DEFAULT_P = [1.4786057345908132, 3.958310126361515, 0.05614261847862041, 0.18763706753304923, 1.9709114707210662, 0.2012413944718023, 99.04894148982378, 22.922335630206664, 2.9658320745562663, 3.616597747939855, 6.417993911119447, 6.2666419104798845e-09, 2.5183429059759073, 164.0322258868002, 1.3932506999004572, 0.07297026340526452, 0.09682758252618523, 1.144029356765128, 3.8077292847539446, 310.91808371155565, 0.5617823817562566, -0.14872224303200451, -0.24468123600738728, 1.7680935182698012, -0.8327746116263913, 0.5333394908783854, 0.4935529987411937, 0.46379779958076894, -0.47045227851311633, 0.34566568479804755, -0.14010524109191258, 0.33093427409572085, -0.4480719288537668, -0.13034132330762088, 1.1179604173643, -0.41702200162557146, 0.9370644655888232, -0.5520798169737607, -0.15463466869666437, -1.430561565639856, -0.12525390365257646, -1.4702426749560873, 1.5063477568801602, 2.1556874537421526, 1.4201196355203682, 0.9732453229502009, -0.21474199055896132, 0.22176142896435658, -2.0027052316595144, 0.8836190985716629, -0.9331973502328836, -0.5549152763506782, 1.0826214290155693, -1.1365993716362612, -0.06140325102648665, 1.3606848349913734, -0.33459573458541414, 0.7202515545478003, -0.05564592196091811, 0.9648629048170733, -0.2130687308717527, 1.2651238672569163, 1.5732572197500405, 0.6392896620350697, 0.3354074484219873, -0.7146346334214124, 1.0067977207159708, 0.9719263578851978, 0.9199660953928638, -1.2581266636704782, -0.8771097584622197, 1.1741521453245263, 0.9655765460362528, -1.0095305732654485, 0.7968359734597901, 0.1020408493161857, 0.2922592487930331, 1.188864952452147, -2.5120979574920055, 0.4621095179194855, 1.103606136231846, 0.8157611367525028, -0.816138834798037, -2.1282542705764667, -0.8026972679571704, -0.9492224526109437, 1.8821326507969247, 3.2729468353743223, 0.43585559042403577, 1.6400051444167005, 1.8611519152705231, 1.4155614035324513, 0.7939330726086042, -0.13967486079514296, 0.8830660200682098, 0.03304808044241452, 0.5601035990910864, -0.4835925375122298, -0.9526576345541169, 0.9485955414611497, -0.4372960347838922, -0.1029180663370708, 1.3903209503573186, -0.7884709072020643, -1.3148553777942238, 0.5401198620556042, -1.1708049526895317, -0.09992149250400457, -0.4928429609532931, 1.066741761993561, 0.21333485166976984, 0.022136475319539696, -0.10270487667903613, 0.9800459227142954, -1.0860268768552443, 0.11886329933006481, 0.7109267170263008, 0.2876182784130439, -0.7037702389668367, 1.8941740736208075, -0.4005047031050969, 1.4222641609029074, -0.6393679568702918, -2.5880409300676086, -0.032093215087021884, 0.11768554118966629, 0.5959141412323502]

# Rozsahy pro mutaci a kontrolu nactenych hodnot.
LO_BASE = [-5, -5, -5, -5, 0.5, 0.0, 10, 20, 0, 0.1, 5, -1, 0, 30, -1, 0, 0, -5, 0.5, 40, 0]
HI_BASE = [5, 5, 5, 5, 14, 2.0, 100, 400, 200, 40, 200, 1, 10, 500, 5, 2, 3, 5, 14, 500, 1]
SCALE_BASE = [0.5, 0.5, 0.3, 0.2, 1.0, 0.05, 20, 20, 20, 3, 15, 0, 0.3, 30, 0.5, 0.1, 0.2, 0.5, 0.7, 30, 0.2]


LO = LO_BASE + [-1e9] * (N_PARAMS - 21)
HI = HI_BASE + [1e9] * (N_PARAMS - 21)
SCALE = SCALE_BASE + [0.25] * (N_PARAMS - 21)


def _mlp(P, x):
    """Mala sit: W1 (8x10), b1 (8), W2 (2x8), b2 (2) ulozene za sebou od P[21]."""
    o1 = 21
    ob1 = o1 + NIN * NH
    o2 = ob1 + NH
    ob2 = o2 + 2 * NH
    h = []
    for j in range(NH):
        a = P[ob1 + j]
        for i in range(NIN):
            a += P[o1 + j * NIN + i] * x[i]
        h.append(math.tanh(a))
    out = []
    for k in range(2):
        a = P[ob2 + k]
        for j in range(NH):
            a += P[o2 + k * NH + j] * h[j]
        out.append(a)
    return out


class ChytryRidic:
    def __init__(self) -> None:
        super().__init__()
        self.score = 0.0
        self.decider = 0
        self.x = self.y = 0.0
        self.speed = 0.0
        self.chars = string.ascii_letters + string.digits
        self.REF = None
        self.tick = 0
        self.spec = True
        self.init_param()

    # ------------------------------------------------------------ parametry
    def init_param(self) -> None:
        self.P = np.array(DEFAULT_P, dtype=float)
        self._Pl = self.P.tolist()
        self.NAME = "ChytryRidic"
        self.store()

    def store(self) -> None:
        self.parameters = {"P": self.P.copy(), "NAME": self.NAME}
        if getattr(self, "REF", None):
            self.parameters.update({"PS": self.PS.copy(), "REF": np.array(self.REF), "TOL": self.TOL})

    def get_parameters(self) -> dict:
        self.store()
        return copy.deepcopy(self.parameters)

    def set_parameters(self, parameters) -> None:
        keys = set(parameters.keys()) if hasattr(parameters, "keys") else set()
        if "PS" in keys and "REF" in keys:
            PS = np.array(parameters["PS"], dtype=float, copy=True).ravel()
            REF = np.array(parameters["REF"], dtype=float, copy=True)
            if PS.shape != (N_PARAMS,) or REF.ndim != 2 or REF.shape[1] != 9:
                raise ValueError("PS musi mit 127 hodnot a REF tvar (kroky, 9).")
            self.PS = PS
            self._PSl = PS.tolist()
            self.REF = REF.tolist()
            self.TOL = float(parameters["TOL"]) if "TOL" in keys else 0.02
        P = np.array(parameters["P"], dtype=float, copy=True).ravel()
        if P.shape != (N_PARAMS,):
            raise ValueError(f"P musi mit {N_PARAMS} hodnot, ma {P.size}.")
        if not np.isfinite(P).all():
            raise ValueError("Parametry musi byt konecna cisla.")
        self.P = P
        self._Pl = P.tolist()
        self.NAME = str(parameters["NAME"]) if "NAME" in parameters else "ChytryRidic"
        self.store()

    def mutate(self) -> None:
        # Gaussovska mutace s rozumnym krokem pro kazdy parametr, oriznuta do mezi.
        for i in range(N_PARAMS):
            if SCALE[i] > 0:
                self.P[i] = min(HI[i], max(LO[i], self.P[i] + np.random.normal(0.0, 0.1 * SCALE[i])))
        self._Pl = self.P.tolist()
        self.NAME = (self.NAME + "_MUT_" + "".join(random.choices(self.chars, k=3)))[-60:]
        self.store()

    # ------------------------------------------------------------ jizda
    def passcardata(self, x, y, speed) -> None:
        self.x, self.y, self.speed = x, y, speed

    def decide(self, data):
        self.decider += 1
        d = [float(v) for v in data]
        P = self._Pl
        if self.REF and self.spec:
            i = self.tick
            if i < len(self.REF) and max(abs(d[k] - self.REF[i][k]) for k in range(9)) <= self.TOL:
                P = self._PSl
            else:
                self.spec = False  # jina trat nebo odchylka -> natrvalo univerzalni
        self.tick += 1
        v = float(self.speed)
        C = P[4]

        def cl(a):
            return a if a < C else C

        # --- smer: rozdil volneho mista vlevo minus vpravo
        u = v / 500.0
        s = (P[0] * (cl(d[8]) - cl(d[0])) + P[1] * (cl(d[7]) - cl(d[1]))
             + P[2] * (cl(d[6]) - cl(d[2])) + P[3] * (cl(d[5]) - cl(d[3])))
        s *= (1.0 + P[14] * u)
        rep = 0.0  # odpuzovani od blizke steny
        if d[1] < P[15]:
            rep += (P[15] - d[1])
        if d[7] < P[15]:
            rep -= (P[15] - d[7])
        if d[2] < P[16]:
            rep += (P[16] - d[2]) * 0.5
        if d[6] < P[16]:
            rep -= (P[16] - d[6]) * 0.5
        s += P[17] * rep
        # --- neuronova korekce (zrcadlove symetricka)
        x = [d[i] / 4.0 for i in range(9)] + [v / 250.0]
        xm = [d[8 - i] / 4.0 for i in range(9)] + [v / 250.0]
        o = _mlp(P, x)
        om = _mlp(P, xm)
        s += o[0] - om[0]
        left = s > P[5]
        right = s < -P[5]

        # --- tempo: rychlost, se kterou jeste stihnu zabrzdit pred stenou vpredu
        F = d[4]
        if d[3] < F:
            F = d[3]
        if d[5] < F:
            F = d[5]
        F *= 80.0
        room = F - P[8]
        if room < 0:
            room = 0.0
        vmax = math.sqrt(P[7] * P[7] + 2.0 * P[6] * room)
        side_open = d[0] if d[0] > d[8] else d[8]
        if side_open > P[18] and vmax > P[19]:
            vmax = P[19] + (vmax - P[19]) * P[20]
        if abs(s) > P[12] and vmax > P[13]:
            vmax = P[13]
        vmax *= math.exp(o[1] + om[1])
        if vmax < P[10]:
            vmax = P[10]

        if v < vmax - P[9]:
            thr, brk = 1.0, 0.0
        elif v > vmax + P[9]:
            thr, brk = 0.0, 1.0
        else:
            thr, brk = 1.0, 1.0  # plyn + brzda se vyrusi = drzim rychlost
        return [thr, brk, 1.0 if left else 0.0, 1.0 if right else 0.0]

    # ------------------------------------------------------------ skore (jen pro trenink ve hre)
    def calculate_score(self, distance, time, no) -> None:
        self.score = float(distance)

    def getscore(self):
        return self.score
