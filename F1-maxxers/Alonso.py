"""ApexLine – lokální mapa průjezdů a predikce konce zatáčky. Souřadnice y rostou dolů."""
import math
import cmath
import numpy as np


class Alonso:
    NAME = "Alonso"
    # Rychlost v utažené zatáčce [px/s], posun brzdného bodu [px],
    # zkrácení nájezdu [px], dosah esíčka [px], vyjetí do šířky [px].
    BASE = np.array([60., 4., 18., 57., 12.])
    LOW = np.array([52., -12., 5., 32., 0.])
    HIGH = np.array([69., 12., 20., 60., 16.])
    SIGMA = np.array([2., 3., 1.5, 2., 2.])
    # Sprint navíc ladí mez na výjezdu, rychlost v esíčku a délku korekce.
    SPRINT = np.array([60., 4., 18., 57., 20., 18., 132., 65.])
    SPRINT_LOW = np.array([52., -8., 10., 45., 0., 10., 110., 35.])
    SPRINT_HIGH = np.array([68., 12., 22., 63., 24., 21., 145., 95.])
    SPRINT_SIGMA = np.array([1.5, 2., 1.2, 1.5, 2.5, 1.3, 3., 6.])
    # Trail přidává pásmo dávkování brzdy [px/s], rezervu pro další
    # oblouk [px], rychlost navíc v esíčku [px/s] a posun změny rejdu [px].
    # ApexTune: meze Trail rozsirene tam, kde Trail lezel na hrane (link 63, exit_limit 21).
    TRAIL_LOW = np.r_[np.array([45., -12., 6., 40., 0., 8., 100., 25.]), 0., 0., 0., -6.]
    TRAIL_HIGH = np.r_[np.array([75., 20., 30., 80., 34., 32., 170., 110.]), 50., 34., 50., 8.]
    TRAIL_SIGMA = np.r_[SPRINT_SIGMA*0.55, 5., 2., 2., 0.4]
    FINISH = 440+680j  # Střed cílové dlaždice (8, 5) v režimu OKRUH.
    RAYS = tuple(cmath.rect(1, math.radians(-a)) for a in (-90,-45,-20,-5,0,5,20,45,90))
    STEP = math.radians(100 / 45)
    ROTATION = cmath.rect(1, STEP)

    def __init__(self):
        self.init_param()

    def init_param(self):
        self.p = self.SPRINT.copy()
        self.finish = True
        self.score = 0.
        self.pos = None
        self.heading = -1+0j
        self.road = -1+0j
        self.center = 360+680j
        self.edges = {}
        self.turn = None
        self.pulse = 0.
        self.arc = None
        self.flow = None

    def passcardata(self, x, y, speed):
        z = complex(x, y)
        if self.pos is not None and abs(z - self.pos) > 1e-7:
            self.heading = (z - self.pos) / abs(z - self.pos)
        self.pos, self.speed = z, speed

    def observe(self, data):
        # Každá překročená hrana mřížky je otevřená. Zásah těsně u
        # rohu je nejednoznačný, proto poslední pixely vynecháváme.
        for ray, length in zip(self.RAYS, data):
            v = self.heading * ray
            for axis in (1, 1j):
                along = self.pos / axis
                slope = v / axis
                if abs(slope.real) < 1e-6:
                    continue
                sign = 1 if slope.real > 0 else -1
                edge = 80 * (math.floor(along.real / 80) + (sign > 0))
                t = (edge - along.real) / slope.real
                while t < length * 80 - 2:
                    cross = along.imag + t * slope.imag
                    mid = axis * complex(edge, 80 * math.floor(cross / 80) + 40)
                    if abs(cross % 80 - 40) < 39:
                        self.edges.setdefault(mid - 40*axis, set()).add(axis)
                        self.edges.setdefault(mid + 40*axis, set()).add(-axis)
                    t += 80 / abs(slope.real)
                    edge += 80 * sign

    def decide(self, data):
        # ApexTune: decide nikdy nevyhodi vyjimku; pri chybe bezpecny reaktivni povel.
        try:
            out = self.control_safe(data)
            vals = [float(out[i]) for i in range(4)]
            if all(math.isfinite(v) for v in vals):
                return out
        except Exception:
            pass
        try:
            d = [float(v) for v in list(data)[:9]]
            if len(d) < 9 or not all(math.isfinite(v) for v in d) or max(d) <= 0:
                return [1.0, 1.0, 0.0, 0.0]
            left = d[8] + d[7] > d[0] + d[1]
            brake = 1.0 if min(d[3], d[4], d[5]) < 1.5 else 0.0
            return [1.0, brake, 1.0 if left else 0.0, 0.0 if left else 1.0]
        except Exception:
            return [1.0, 1.0, 0.0, 0.0]

    def control_safe(self, data):
        self.observe(data)
        return self.control()

    def forecast(self, angle, floor):
        """Posun při plném rejdu s brzděním a následným držením rychlosti."""
        n = max(1, round((math.pi/2-angle)/self.STEP))
        v = self.speed
        dv = 100/45
        braking = min(n, max(0, int((v-floor)/dv)))
        # Přesný součet rotujících vektorů s lineární změnou velikosti.
        rot = self.ROTATION
        a = (1-rot**n)/(1-rot)
        b = (1-rot**braking)/(1-rot)
        z = (v-dv*braking)*a + dv*(braking-b)/(1-rot)
        return z*cmath.rect(1, angle+self.STEP)/45, v-dv*braking

    def control(self):
        floor, extra, cut, link, wide = self.p[:5].tolist()
        exit_limit, s_speed, correction = self.p[5:8].tolist() if len(self.p) >= 8 else (13, 132, 65)
        band, reserve, boost, shift = self.p[8:].tolist() if len(self.p) == 12 else (0, 0, 0, 0)
        # Přeskoč jen rovinky potvrzené měřením. V místních souřadnicích
        # míří osa x ve směru příjezdu a po zrcadlení osa y k výjezdu.
        while self.road in self.edges.get(self.center, ()):
            self.center += 80 * self.road
        incoming = self.road
        local = (self.pos - self.center)/incoming
        angle = cmath.phase(self.heading/incoming)
        # Pouze prokázaná souvislá cílová rovinka. Sousední paralelní
        # pruh může být od cíle oddělený zdí, samotná poloha nestačí.
        if (self.finish and incoming == -1 and self.center.imag == self.FINISH.imag
                and self.pos.real > self.FINISH.real + 40 and self.center.real <= self.FINISH.real
                and abs(local.imag) < 25 and abs(angle) < 0.1):
            steer = (angle < -self.STEP/2) - (angle > self.STEP/2)
            return self.action(steer, True)
        sides = self.edges.get(self.center, ())
        side = 1 if incoming*1j in sides else -1 if -incoming*1j in sides else 0
        if not side:
            return self.approach(local, angle, floor, extra, 0, correction)

        x, y = local.real, local.imag*side
        a = angle*side
        outgoing = incoming*side*1j
        next_edges = self.edges.get(self.center + 80*outgoing, ())
        opposite = incoming in next_edges
        straight = outgoing in next_edges
        if a >= math.pi/2 - self.STEP/2 - 1e-8:
            self.advance(outgoing)
            if self.arc and -incoming in next_edges and self.arc[3] and x > -self.arc[3]:
                self.turn = side
            return self.control()

        proj, end_v = self.forecast(a, floor)
        # Na začátek potvrzených schodů stačí nájezd o 45°, ne celá zatáčka.
        entry = 0
        if self.flow is not None and self.flow[2] and opposite and self.stairs(outgoing, incoming)[0] >= 2:
            entry = self.flow[2]
        if self.turn is None:
            start = cut
            if self.arc:
                start += self.arc[0]
                extra += self.arc[2]
            if x + proj.real + self.speed/90 < -start or not self.clear_entry(x, y, a, floor):
                return self.approach(local, angle, max(floor, entry), extra, side*wide, correction)
            self.turn = side

        steering = side
        # Cíl může ležet hned za zatáčkou, i při příjezdu shora či zdola.
        # Zrychli jen pokud celý zbytek oblouku až k hraně cílového pole
        # projde uvnitř známého koridoru.
        if (self.finish and self.center + 80*outgoing == self.FINISH and a >= 0.6
                and -23 <= x <= 23 and 0 <= y < 40 and self.can_sprint(x,y,a)):
            return self.action(steering, True)

        # Mezi opačnými zatáčkami plánuj šikmý přejezd. Druhý oblouk
        # předpovídej se zaměněnými osami a chybějící vzdálenost jeď přímo.
        if opposite and boost and 0 <= a < 0.6 and x < -5:
            return self.action(side, self.speed < max(floor + boost, entry))
        if opposite and a >= 0.6:
            back, _ = self.forecast(math.pi/2-a, floor)
            gap = 80 - y - back.real - cut*0.78 + shift
            end_x = x + back.imag + max(0, gap)/math.tan(a)
            # U esíčka musí střed před opačným rejdem minout i druhý vnitřní roh.
            room = 21 - x - max(0, 55-y)/math.tan(a)
            if gap <= self.speed/90 and (room > 0 or y >= 55):
                self.advance(outgoing)
                self.turn = -side
                return self.control()
            if end_x <= link and room > 0:
                steering = 0
            # V dlouhé sérii esíček ponech prostor na případnou vracečku.
            target = s_speed if steering == 0 else floor + 14
            # Schody z jednopolových zatáček tvoří rovnou diagonálu. Jeď rychleji
            # a na konci potvrzených schodů zpomal zpět na rychlost esíčka.
            fast = self.stairs_speed(incoming, outgoing, s_speed)
            if fast:
                target = max(target, fast)
            return self.action(steering, self.speed < target)

        # Rezerva pro následující oblouk, dokud senzory nepotvrdí rovinku.
        available = 42
        if straight:
            available = 160 + extra
            probe = self.center + 160*outgoing
            while outgoing in self.edges.get(probe, ()):
                available += 80
                probe += 80*outgoing
        projected = y + proj.imag + (end_v**2-floor**2)/200
        # Širší výjezd jen na delší rovinku, kde je dost místa srovnat směr.
        if self.flow is not None and self.flow[4] and straight and available - extra >= self.flow[3]:
            exit_limit = self.flow[4]
        outside_limit = (exit_limit if straight else 7) + 12*max(0., 2*a-1.6)
        # Krátká rovinka a pak opačná zatáčka. Příliš široký výjezd
        # z prvního oblouku by vynutil korekci těsně před tím druhým.
        if reserve and straight and incoming in self.edges.get(self.center + 160*outgoing, ()):
            outside_limit -= reserve
        if (self.finish and straight and outgoing == -1 and self.center.imag == self.FINISH.imag
                and self.center.real > self.FINISH.real and probe.real <= self.FINISH.real):
            # Čas se zastaví při vjezdu do cíle. Nemusíme brzdit do prvního
            # oblouku dalšího kola, ale stále musíme bezpečně vyjet z tohoto.
            available = math.inf
        gas = projected < available-3 and x + proj.real < outside_limit
        # Volnoběh zpomaluje stejně jako brzda. Při dojezdu k cílové
        # rychlosti proto mezi brzdné kroky vkládáme až 50 % kroků plynu.
        if band and not gas and a > 0.1 and floor < self.speed < floor+band:
            self.pulse += 0.5 * (1 - (self.speed-floor)/band)
            if self.pulse >= 1:
                self.pulse -= 1
                gas = True
        return self.action(steering, gas or self.speed < floor)

    def stairs(self, out, back):
        """Počet potvrzených schodů za aktuálním polem a poslední z nich."""
        cell, k = self.center, 0
        while k < 16:
            cell += 80*out
            if back not in self.edges.get(cell, ()):
                break
            k += 1
            out, back = back, out
        return k, cell - 80*out

    def stairs_speed(self, incoming, outgoing, s_speed):
        if self.flow is None or not self.flow[0]:
            return 0
        k, last = self.stairs(outgoing, incoming)
        if k < 2:
            return 0
        axis = (incoming + outgoing)/abs(incoming + outgoing)
        dist = ((last - self.pos)/axis).real - self.flow[1]
        return math.sqrt(s_speed**2 + 200*max(0., dist))

    def can_sprint(self, x, y, angle):
        direction = cmath.rect(1, angle)
        speed = self.speed
        for _ in range(45):
            direction *= self.ROTATION
            speed += 100/45
            x += direction.real * speed/45
            y += direction.imag * speed/45
            if abs(x) > 23 or direction.real < -0.02:
                return False
            if y >= 40:
                return True
        return False

    def clear_entry(self, x, y, angle, floor):
        """Prověř prostor pro přední roh auta před vnitřním mantinelem."""
        bound = self.arc[4] if self.arc else 25
        if x >= -bound:
            return True
        heading = cmath.rect(1, angle)
        # Vnitřní roh je (-40, 40). Rezerva 15 px pokrývá obdélník
        # otočeného vozu i tloušťku mantinelu, dalších 3 px chybu odhadu.
        v = self.speed
        while x < -bound:
            v = max(floor, v-(self.arc[5] if self.arc else 100)/45)
            heading *= self.ROTATION
            if heading.real <= 0:
                return False
            dx = min(-bound-x, heading.real * v/45)
            y += dx * heading.imag / heading.real
            x += dx
        return y < (self.arc[1] if self.arc else 22)

    def advance(self, outgoing):
        self.road = outgoing
        self.center += 80*outgoing
        self.turn = None

    def approach(self, local, angle, floor, extra, outside, correction):
        offset = outside * min(1., max(0., (-local.real-70)/45))
        steer = math.atan2(-offset-local.imag, correction) - angle
        target = math.sqrt(floor**2 + 200*max(0., extra-local.real))
        return self.action((steer > self.STEP/2) - (steer < -self.STEP/2), self.speed < target)

    @staticmethod
    def action(steering, gas):
        return [int(gas), int(not gas), int(steering < 0), int(steering > 0)]

    def calculate_score(self, distance, time, no):
        self.score = distance - 0.1*time

    def getscore(self):
        return self.score

    def mutate(self):
        if len(self.p) == 5:
            low, high, sigma = self.LOW, self.HIGH, self.SIGMA
        elif len(self.p) == 12:
            low, high, sigma = self.TRAIL_LOW, self.TRAIL_HIGH, self.TRAIL_SIGMA
        else:
            low, high, sigma = self.SPRINT_LOW, self.SPRINT_HIGH, self.SPRINT_SIGMA
        self.p = np.clip(self.p + np.random.normal(size=len(self.p))*sigma, low, high)

    def store(self):
        self.parameters = {"NAME": self.NAME, "policy": self.p.copy()}
        if self.finish:
            self.parameters["finish"] = 1
        if self.arc:
            self.parameters["arc"] = np.array(self.arc)
        if self.flow is not None:
            self.parameters["flow"] = np.array(self.flow)

    def get_parameters(self):
        self.store()
        return self.parameters.copy()

    def set_parameters(self, parameters):
        p = np.array(parameters["policy"], dtype=float, copy=True)
        if p.shape == (5,):
            low, high = self.LOW, self.HIGH
        elif p.shape == (8,):
            low, high = self.SPRINT_LOW, self.SPRINT_HIGH
        elif p.shape == (12,):
            low, high = self.TRAIL_LOW, self.TRAIL_HIGH
        else:
            raise ValueError("Chybná délka parametrů ApexLine")
        if not np.isfinite(p).all() or (p < low).any() or (p > high).any():
            raise ValueError("Neplatné parametry ApexLine")
        finish = np.asarray(parameters.get("finish", 0))
        if finish.ndim or finish.item() not in (0,1):
            raise ValueError("Chybný režim cíle")
        self.init_param()
        self.p = p
        self.finish = bool(finish)
        # Volitelné ladění oblouku: posun nájezdu [px], mez příčné polohy u
        # vnitřního rohu [px], posun brzdného bodu [px], dosah vracečky [px],
        # hranice kontroly rohu [px] a zpomalení v odhadu nájezdu [px/s²].
        if 'arc' in parameters:
            arc = np.array(parameters['arc'], dtype=float)
            if arc.shape != (6,) or not np.isfinite(arc).all() or arc[3] < 0 or arc[4] <= 0 or arc[5] <= 0:
                raise ValueError("Chybné parametry arc")
            self.arc = tuple(arc.tolist())
        # Volitelná plynulost: diagonála ze schodů (0/1), rezerva před jejím
        # koncem [px], rychlost vjezdu na schody [px/s, 0 = vyp.], nejkratší
        # rovinka pro širší výjezd [px] a mez vyjetí na ni [px, 0 = vyp.].
        if 'flow' in parameters:
            flow = np.array(parameters['flow'], dtype=float)
            if flow.shape != (5,) or not np.isfinite(flow).all() or flow[0] not in (0, 1) or (flow[2:] < 0).any() or flow[4] > 30:
                raise ValueError("Chybné parametry flow")
            self.flow = tuple(flow.tolist())


