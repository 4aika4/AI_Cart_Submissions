"""Helecore V17 – sledování středu silnice s proměnným předstihem."""
import math
import cmath
import numpy as np

# Souřadnice v pixelech, imaginární osa míří nahoru. Otočení je násobení.
RAYS = tuple(cmath.rect(1, math.radians(a)) for a in (-90,-45,-20,-5,0,5,20,45,90))
# Předstih a brzdná rezerva se mění podle návaznosti zatáček.
DEFAULT = np.array([73.236, 67.682, 100.0, 44.904, 195.518, 44.974, 65.071, 95.694, 0.779, 74.614, 77.0, 90.0, 11.979, 0.667, 106.232, 45.611, 82.448, 0.298, 180.0, 84.661, 87.739, 119.691, 11.7, 0.693, 154.953, 13.958, 0.197, 118.441, 0.157, 118.68, 0.605, 106.108, 71.653, 66.827, -54.64, 10.851, 2.0, 20.317, 148.478, 12.151, -1.78, 9.96, -20.409, -0.701], dtype=float)
# Směrodatné odchylky mutací. Nula zachová pevné bezpečnostní parametry.
SIGMA = np.array([.8,1,1,1.3,0,2,0,4,1,1.2,1.4,2,0,.03,4,3,3,.04,5,2,1.8,4,0,.05,6,.25,.03,2,.03,2,.03,2,1,1,1,1,.5,2,2,1,.2,1,1,1])
LOW = np.array([50, 60, 75, 35, 100, 0, 45, 80, 0, 60, 60, 68, 9, .5, 85, 45, 50, .1, 120, 72, 74, 100, 11, .45, 110, 12, 0, 95, .08, 90, .3, 80, 60, 55, -58, 0, -4, 0, 0, 0, -2, 0, -25, -14])
HIGH = np.array([76, 85, 100, 65, 200, 50, 66, 115, 10, 77, 77, 90, 15, .95, 120, 100, 100, .9, 180, 90, 90, 170, 15, 1, 160, 20, 4, 130, .55, 125, .9, 120, 85, 75, 0, 20, 6, 70, 165, 24, 3, 16, 0, 8])

# ---------------------------------------------------------------- ODMĚNY
# Skóre rozhoduje JEN o tom, kdo v tréninku postoupí jako rodič. Na jízdu
# (decide) ani na soubor .npz nemá vliv. Profil vyber zde a hru restartuj.
#
#   dlazdice   body za každou NOVĚ projetou dlaždici (postup po trati,
#              kroužení ani couvání se nepočítá; další kolo se počítá znovu)
#   vzdalenost body za každou ujetou dlaždici dráhy (počítá se i kličkování)
#   rychlost   body za průměrnou rychlost v dlaždicích/s
#   cas        TREST za každou sekundu, než auto dojelo na poslední novou
#              dlaždici (dřív = lépe); kladné číslo = trest
#   preziti    body za každou sekundu bez nárazu (havárie zastaví hodiny)
#   zed        TREST za každou sekundu jízdy blíž ke zdi než ZED_PRAH dlaždic
#              (V17 tam bývá jen 0–3 % času; pomáhá mít rezervu na cizí mapě)
#   rizeni     TREST za každou změnu směru zatáčení (V17 jich dělá ~4 za s)
#
PROFIL = "rychlost"
PROFILY = {
    #                 dlazdice vzdalenost rychlost  cas   preziti  zed  rizeni
    "puvodni":    dict(dlazdice=0, vzdalenost=1.0, rychlost=0, cas=0,    preziti=0.05, zed=0,   rizeni=0),
    "rychlost":   dict(dlazdice=1, vzdalenost=0.2, rychlost=0, cas=0.05, preziti=0,    zed=0,   rizeni=0),
    "bezpecnost": dict(dlazdice=1, vzdalenost=0.2, rychlost=0, cas=0,    preziti=0.2,  zed=2.0, rizeni=0.002),
    "vyvazeny":   dict(dlazdice=1, vzdalenost=0.2, rychlost=0, cas=0.02, preziti=0.05, zed=0.5, rizeni=0.001),
}
ZED_PRAH = 0.2          # dlaždice (16 px) od středu auta k nejbližší zdi
NEDAVNE_DLAZDICE = 20   # kolik naposledy projetých dlaždic se nepočítá znovu


class HelecoreV17:
    NAME = "HelecoreV17"

    def __init__(self):
        self.p = DEFAULT.copy()
        self.score = self.speed = 0.0
        self.pos = self.cell = None
        self.incoming = self.previous = self.heading = -1
        self.roads = {}
        # Paměť pro odměny (jen pro tuto jízdu, nedědí se).
        self.vaha = dict(PROFILY[PROFIL])
        self.tiles_new = 0
        self.last_new_time = 0.0
        self.recent = []
        self.score_tile = None
        self.wall_steps = 0
        self.steer_changes = 0
        self.last_steer = 0
        self.score_parts = {}

    def passcardata(self, x, y, speed):
        pos = complex(x, -y)
        if self.pos is not None and abs(pos-self.pos) > 1e-6:
            self.heading = (pos-self.pos)/abs(pos-self.pos)
        self.pos, self.speed = pos, speed
        cell = complex(x//80*80+40, -(y//80*80+40))
        if self.cell != cell:
            self.previous = self.incoming
            if self.cell is not None:
                self.incoming = (cell-self.cell)/80
            self.cell = cell

    def scan(self, data):
        # Když paprsek překročí hranu dlaždice, je zde průjezd.
        # Rezerva 2 px omezuje vliv zaokrouhlení senzoru u zdi.
        for ray, distance in zip(RAYS, data):
            v = ray*self.heading
            horizontal = 1 if v.real > 0 else -1
            vertical = 1j if v.imag > 0 else -1j
            q = self.cell
            for _ in range(12):
                offset = q-self.pos
                tx = (offset.real+40*horizontal)/v.real if abs(v.real)>1e-6 else math.inf
                ty = (offset.imag+40*vertical.imag)/v.imag if abs(v.imag)>1e-6 else math.inf
                if min(tx, ty) > 80*distance-2:
                    break
                step = horizontal if tx < ty else vertical
                self.roads.setdefault(q, set()).add(step)
                q += 80*step
                self.roads.setdefault(q, set()).add(-step)

    def path(self):
        q, u = self.cell, self.incoming
        path = [u]
        for _ in range(4):
            exits = self.roads.get(q, set()) - {-u}
            if len(exits) != 1:
                break
            u = next(iter(exits))
            path.append(u)
            q += 80*u
        return path

    def aim(self, path, look):
        # Pure pursuit: průsečík kružnice kolem auta a osy silnice před ním.
        q = target = self.cell
        for direction in path[1:] + [path[-1]]:
            delta = (q-self.pos)/direction
            if abs(delta.imag) < look:
                step = math.sqrt(look**2-delta.imag**2)-delta.real
                if step >= 0:
                    target = q+direction*step
                if step <= 80:
                    break
            q += 80*direction
        return target


    def protect(self, path, steer):
        u=path[0]
        if len(path)<2:
            return steer
        # Přiblížení k rohu dalšího políčka v esíčku.
        if len(path)>2 and path[1]!=u and path[2]==u:
            corner=self.cell+40*(u+path[1])
        elif len(path)>1 and self.previous==path[1] and u!=path[1]:
            corner=self.cell+40*(path[1]-u)
        else:
            return steer
        d=corner-self.pos
        if abs(d)>self.speed*.35+18 or (d/self.heading).real<0:
            return steer
        best=-1e9
        # Pro každý směr odhadneme polohu na oblouku při současné rychlosti.
        # Ponecháme původní povel, jestliže má dostatečnou rezervu.
        for turn in dict.fromkeys((steer,0,-1,1)):
            gap=100
            for ticks in (3,6,9,12,15):
                yaw=turn*math.radians(100)*ticks/45
                rel=d-self.heading*(self.speed*ticks/45)*cmath.exp(.5j*yaw)
                gap=min(gap,max(abs(rel.real),abs(rel.imag)))
            if gap>=self.p[22]:
                return turn
            if gap>best:
                best,choice=gap,turn
        return choice


    def plan(self, path, steer):
        """Porovnáme až šest manévrů a provedeme jen první krok vítěze."""
        pad, bias, cap = self.p[25:28].tolist()
        # Souřadnice v ose výjezdu, počátek ve středu zatáčky.
        shift = 1 if path[1]==path[0] else 0
        if len(path)<3 or path[shift+1]==path[shift]:
            return False,steer
        axis = path[1+shift]
        if shift and (len(path)<4 or path[3]!=axis):
            return False, steer
        z = (self.pos-self.cell-80*shift*path[0])/axis
        h = self.heading/axis
        if self.speed**2 > cap**2 + 195*(30-z.real):
            return False,steer
        bend = (path[0]/axis).imag
        if not bend or self.previous == -axis or h.real < -.05 or h.real > .98:
            return False, steer
        best = -1e9
        result = False, steer
        # Horizont 10 úseků po třech krocích hry (2/3 sekundy).
        # Po úvodním povelu počítáme s brzděním a korekcí směru.
        for gas in (True, False):
            for first in dict.fromkeys((steer,0,-1,1)):
                pos, heading, v = z, h, self.speed
                penalty = 0
                for j in range(10):
                    # Po prvním manévru pokračujeme k ose výjezdu.
                    u = first if j==0 else max(-1,min(1, -6*heading.imag - pos.imag*.05))
                    dv = 100/15 if gas and j < 1 else -100/15
                    rot = cmath.exp(1j*u*math.radians(100)/30)
                    pos += (v+dv*2/3)*heading*rot/15
                    heading *= rot*rot
                    v += dv
                    if pos.real > 40 and pos.imag*bend < -26:
                        penalty+=1000
                    # Vnější stěna a vnitřní roh.
                    if pos.imag*bend > 40-pad or max(40-pos.real,40+pos.imag*bend)<pad:
                        penalty += 1000
                value = pos.real - .32*abs(pos.imag) - 25*abs(heading.imag) - penalty
                if first!=steer:value -= bias
                if value>best:
                    best=value
                    result=gas,first
        return result if best>-500 else (False,steer)

    def decide(self, data):
        if not any(data):
            return [1, 0, 0, 0]
        exit_cos, push, wide, long_look, min_speed = self.p[17:22].tolist()
        self.scan(data)
        path = self.path()
        u = path[0]
        look, speed, brake, margin, horizon, bonus, tight, fast, exit_bonus, far, zig, zig_speed, pad = self.p[:13].tolist()
        if self.previous == u and (self.heading/u).real > .91:
            margin -= bonus
        straight = len(path)>2 and path[1]==path[2]
        # Na potvrzené rovince po oblouku můžeme začít zrychlovat dřív.
        if straight and self.previous != -path[1]:
            margin -= exit_bonus
        if straight and path[1]!=u:
            speed = fast
        # Dvě navazující zatáčky stejným směrem tvoří vracečku.
        if len(path)>1 and self.previous == -path[1]:
            speed, look = 72, tight
        if len(path)>2 and path[2] == -u:
            look = tight
        # Na rovném nájezdu se díváme dál. V esíčku míříme přes obě
        # zatáčky, pokud zrovna nedokončujeme vracečku.
        if self.previous == u and (self.heading/u).real > .96:
            look = far
        if len(path)>2 and path[2]==u and path[1]!=u and self.previous != -path[1]:
            look, speed = zig, zig_speed
        look = min(look, 66) if self.speed < 77 else look
        if straight and path[1]!=u and self.previous != -path[1]:
            look = wide
        # Na rychlé rovince míříme dále za vrchol zatáčky.
        if self.previous == u and (self.heading/u).real>.88 and self.speed > min_speed and len(path)>1:
            look = long_look
        # Jiný předstih při nájezdu z rovinky a při výjezdu z vracečky.
        if len(path)>2 and path[2]==-u and self.previous==u:
            look = self.p[32]
        if len(path)>1 and self.previous==-path[1] and u!=path[1]:
            look=self.p[33]
        # Esíčko umožní rychlejší průjezd než vracečka. Úprava nájezdu
        # platí až po potvrzení směru druhého oblouku ze senzorů.
        if len(path)>2 and path[1]!=u:
            if path[2]==u and self.previous != -path[1]:
                speed += self.p[35]
            elif path[2]==-u and self.previous==u:
                speed += self.p[34]
        # Po změně směru rozlišíme návrat do původního směru (esíčko)
        # a otočení do protisměru (vracečka).
        if len(path)>1 and path[1]!=u:
            if self.previous == -path[1]:
                look += self.p[43]
            elif self.previous==path[1]:
                look += self.p[41]
        target = self.aim(path, look)
        # Na rovince mírně posuneme cíl ve směru viditelné zatáčky.
        if len(path)>2 and path[1]==u and path[2]!=u:
            target += path[2]*self.p[40]
        # Pokud ještě neznáme pokračování za zatáčkou, míříme blíž
        # k vnitřnímu okraji. Následující kontrola chrání vnitřní roh.
        if len(path)==2 and path[1]!=u and self.previous != -path[1]:
            target -= u*self.p[39]
        # Omezíme směr k cíli tak, aby mířil za vnitřní hranu zatáčky.
        if len(path)>2 and path[1]==u and path[2]!=u:
            corner = self.cell + (u+path[2])*40
            safe = corner + (u-path[2])*pad
            if abs(safe-self.pos)>1e-8 and cmath.phase((target-self.pos)/(safe-self.pos))*(path[2]/u).imag > 0:
                target = safe
        if len(path)>1 and u != path[1]:
            corner = self.cell + (path[1]-u)*40
            rel = (corner-self.pos)/u
            sign = (path[1]/u).imag
            if rel.real > -4 and rel.imag*sign > 0:
                safe = corner + (u-path[1])*pad
                if abs(safe-self.pos)>1e-8 and cmath.phase((target-self.pos)/(safe-self.pos))*sign > 0:
                    target = safe
        angle = cmath.phase((target-self.pos)/self.heading)
        clear = min(data[4], data[3]+.35, data[5]+.35)*80
        if straight and self.previous != -path[1]:
            length = 200 if len(path)>3 and path[3]==path[2] else 120
            clear = max(clear, min(horizon, length)-((self.pos-self.cell)/path[1]).real)
        # Dvě těsné zatáčky po sobě omezují prostor pro korekci stopy.
        if self.previous != u and not straight and (len(path)<2 or path[1]!=u):
            clear = min(clear, 120)
            speed = min(speed,72+self.p[36])
        # Nájezd z rovinky. Dokud senzory nevidí za roh, ponecháme
        # si větší rezervu pro případ navazující vracečky.
        if len(path)==2 and path[1]!=u and self.previous==u:
            margin += self.p[37]
        # Na krátké rovince mezi dvěma viditelnými zatáčkami
        # upravíme rezervu, aby auto po výjezdu hned zbytečně nebrzdilo.
        if len(path)>2 and path[1]==u and path[2]!=u and self.previous != u:
            margin += self.p[42]
        # Z rovnice pro brzdnou dráhu odvodíme rychlost před zatáčkou.
        limit = min(260, math.sqrt(speed**2+2*brake*max(0, clear-40-margin)))

        # Na potvrzené rovince předpovíme rychlost a dojezd po jednom
        # kroku s plynem. Pokud by nezbylo místo, platí původní limit.
        align, corner_speed, reserve, turn_space = self.p[13:17]
        if straight and (self.heading/path[1]).real > align and self.speed >= limit:
            forward = path[1]
            length = 200 if len(path)>3 and path[3]==forward else 120
            room = length - ((self.pos-self.cell)/forward).real
            turn_time = abs(cmath.phase(self.heading/forward)) / math.radians(100)
            future = self.speed + 100/45
            braking = max(0, (future**2-corner_speed**2)/200)
            if future/45 + braking + reserve <= room and future*turn_time < turn_space:
                limit = future

        # Výjezd po oblouku do volného prostoru.
        if straight and self.previous != -path[1]:
            yaw = (self.heading/path[1]).real
            if path[1]!=u and yaw>exit_cos:
                limit = max(limit, push)
            if path[1]==u and self.previous!=u and yaw>.8:
                limit = max(limit, push)
        if straight and self.previous == -path[1] and (self.heading/path[1]).real > self.p[23]:
            limit = max(limit, self.p[24])
        steer = self.protect(path,int(angle>.025)-int(angle<-.025))
        gas = self.speed < limit
        if len(path)>2 and (straight or path[1]==path[0]) and not gas and self.speed<190:
            gas,steer=self.plan(path,steer)


        # Při výjezdu z vracečky odhadneme zbývající brzdnou dráhu.
        if straight and self.previous == -path[1] and u!=path[1]:
            forward = path[1]
            yaw = (self.heading/forward).real
            if yaw>self.p[28]:
                length = 200 if len(path)>3 and path[3]==forward else 120
                room = length-((self.pos-self.cell)/forward).real
                bound = math.sqrt(self.p[29]**2+200*max(0,room-85))
                if self.speed < bound:
                    gas = True

        # Když je za vracečkou další zatáčka, zrychlíme až po natočení do výjezdu.
        if len(path)>2 and self.previous == -path[1] and u!=path[1] and not straight:
            facing = (self.heading/path[1]).real
            if facing > self.p[30] and path[2]==u and self.speed<self.p[31]:
                gas = True
        # V potvrzeném esíčku můžeme po natočení do prvního oblouku
        # zrychlit. Tohle pravidlo nepoužíváme na výjezdu z vracečky.
        if len(path)>2 and path[1]!=u and path[2]==u and self.previous != -path[1]:
            if (self.heading/path[1]).real > .45 and self.speed < self.p[38]:
                gas = True
        # Vracečka: kolik prostoru zbývá k vnější zdi, než se srovnáme?
        # Integrál boční složky rychlosti při plném rejdu a přidání plynu.
        if gas and len(path)>1 and self.previous == -path[1] and u!=path[1]:
            forward = path[1]
            rel = self.heading/forward
            if rel.real>0:
                omega = math.radians(100)
                theta = abs(cmath.phase(rel))
                drift = self.speed*(1-rel.real)/omega + 100*(theta-abs(rel.imag))/omega**2
                offset = ((self.pos-self.cell)/u).real
                if (self.heading/u).real>0 and offset+drift>27:
                    gas = False
        # Údaje pro odměny: blízkost zdi a změny řízení.
        if min(data) < ZED_PRAH:
            self.wall_steps += 1
        steer_now = int(steer > 0) - int(steer < 0)
        if steer_now != self.last_steer:
            self.steer_changes += 1
            self.last_steer = steer_now
        return [int(gas),int(not gas),
                int(steer>0), int(steer<0)]

    def calculate_score(self, distance, time, no):
        # Postup po trati podle dlaždic (stejné jako ve hře: 80 px).
        if self.pos is not None:
            tile = (int(self.pos.real // 80), int(-self.pos.imag // 80))
            if tile != self.score_tile:
                if self.score_tile is not None and tile not in self.recent:
                    self.tiles_new += 1
                    self.last_new_time = time
                self.score_tile = tile
                self.recent = (self.recent + [tile])[-NEDAVNE_DLAZDICE:]
        w = self.vaha
        parts = {
            "dlazdice": w["dlazdice"] * self.tiles_new,
            "vzdalenost": w["vzdalenost"] * distance,
            "rychlost": w["rychlost"] * (distance / time if time > 0 else 0.0),
            "cas": -w["cas"] * self.last_new_time,
            "preziti": w["preziti"] * time,
            "zed": -w["zed"] * self.wall_steps / 45,
            "rizeni": -w["rizeni"] * self.steer_changes,
        }
        self.score_parts = parts
        self.score = float(sum(parts.values()))

    def getscore(self):
        return self.score

    def mutate(self):
        # Změníme jen část parametrů, jinak se osvědčené kombinace rozpadají.
        mask = np.random.random(self.p.size) < .33
        noise = np.random.normal(size=self.p.size) * SIGMA * mask
        self.p = np.clip(self.p + noise, LOW, HIGH).round(3)

    def store(self):
        self.parameters = self.get_parameters()

    def get_parameters(self):
        return {"hc17": self.p.copy()}

    def set_parameters(self, parameters):
        p = np.array(parameters["hc17"], dtype=float, copy=True)
        if p.shape != DEFAULT.shape or not np.isfinite(p).all() or (p<LOW).any() or (p>HIGH).any():
            raise ValueError("Neplatné parametry HelecoreV17")
        self.p = p
