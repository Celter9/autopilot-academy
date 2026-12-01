"""The driving world: generated roads in five settings, traffic both ways, a simple car,
an expert driver, and weather. Drawing lives in scene.py.

The road has four lanes, two each way, and traffic keeps left (as in India): your two
lanes are left of the centre line and oncoming cars use the two on the right. You
overtake in the right-hand (inner) lane. Crossing the centre line counts as a crash.
"""
from dataclasses import dataclass

import numpy as np

# Road geometry (metres)
LANE_W = 3.2
ROAD_HALF = 2 * LANE_W        # the road is four lanes wide
INNER, OUTER = -1.6, -4.8     # centres of your two lanes (left of the centre line)
OUR_LANES = (INNER, OUTER)
ONCOMING_LANES = (1.6, 4.8)
CENTRE_LIMIT = -0.2           # a car centred further right than this is over the centre line
DS = 0.5                      # track sample spacing
VIEW = 300.0                  # how far ahead the road is computed

# Camera (a chase camera behind the car)
CAM_HEIGHT = 2.3
CAM_BACK = 7.0

# Car and traffic
SPEED = 16.0                  # m/s, about 58 km/h
MAX_CURV = 0.06               # tightest turn the car can make (1/m)
STEER_RATE = 5.0              # how fast the wheel can turn (full lock per second)
DT = 1 / 30
CAR_LEN, CAR_W = 4.2, 1.8
LANE_SPEEDS = {INNER: 12.0, OUTER: 9.5, ONCOMING_LANES[0]: -13.0, ONCOMING_LANES[1]: -10.5}
N_COLOURS = 8                 # traffic colour slots (the palette is chosen by the renderer)

# The settings. "night" is the city after dark. Each has its own scenery, road shape
# and traffic; the physics and the driving are the same everywhere.
ENVS = ("city", "night", "highway", "suburbs", "countryside")
ENV_NAMES = {"city": "City", "night": "Night", "highway": "Highway", "suburbs": "Suburbs",
             "countryside": "Country"}
ENV_TRAFFIC = {"city": 1.8, "night": 1.4, "highway": 1.5, "suburbs": 1.1, "countryside": 0.9}
ENV_CURVES = {"city": 1.0, "night": 1.0, "highway": 0.6, "suburbs": 1.15, "countryside": 1.2}

# Roadside layout (metres from the road centre to where things start)
KERB_W = 0.25
PAVE_W = 4.6                  # city pavement
FRONT = ROAD_HALF + KERB_W + PAVE_W
FLOOR = 3.2                   # storey height
LAMP_LAT = ROAD_HALF + 0.7    # street lamps stand by the kerb
LAMP_STEP = {"city": 25.0, "night": 25.0, "suburbs": 34.0, "highway": 50.0}
SHOULDER = 3.0                # highway hard shoulder
VERGE = 1.2                   # grass or gravel verge on country and suburban roads
RAIL_LAT = ROAD_HALF + 1.5    # guardrails on the highway and in the country
RAIL_STEP = 5.0

FOG_LEVELS = {0: 0.0, 1: 0.035, 2: 0.08}
HAZE = 0.006

_IDX = np.arange(int(VIEW / DS) + 1)


def _curvature(rng, n, scale):
    """Straights and smooth bends of random length and sharpness."""
    kappa = np.zeros(n)
    i, end_straight = int(60 / DS), n - int(80 / DS)
    while i < end_straight:
        seg = int(rng.uniform(40, 140) / DS)
        k = 0.0 if rng.random() < 0.3 else rng.choice([-1, 1]) * rng.uniform(0.008, 0.035) * scale
        ramp = max(1, min(int(20 / DS), seg // 3))
        profile = np.ones(seg)
        profile[:ramp] = np.linspace(0, 1, ramp)
        profile[-ramp:] = np.linspace(1, 0, ramp)
        end = min(i + seg, end_straight)
        kappa[i:end] = k * profile[:end - i]
        i = end
    return kappa


def _rows(rng, length, gap_chance, gap, size, spacing):
    """Plots along both sides of the road: (start, length, side) with occasional gaps."""
    plots = []
    for side in (-1, 1):
        s = float(rng.uniform(0, 10))
        while s < length - 20:
            if rng.random() < gap_chance:
                s += float(rng.uniform(*gap))
                continue
            size_s = float(rng.uniform(*size))
            plots.append((s, size_s, side))
            s += size_s + float(rng.uniform(*spacing))
    return plots


class Track:
    """A long road of straights and smooth bends, with the scenery of one setting.

    Scenery is stored as plain arrays (positions along the road, sides, sizes) that the
    renderer turns into buildings, houses, trees and so on.
    """

    def __init__(self, seed, env="city", length=4000.0):
        assert env in ENVS, env
        rng = np.random.default_rng(seed)
        self.seed, self.env = seed, env
        n = int(length / DS)
        self.kappa = _curvature(rng, n, ENV_CURVES[env])
        self.n = n
        self.length = n * DS
        self.heading = np.cumsum(self.kappa) * DS
        kind = "city" if env == "night" else env
        self.buildings = self.houses = None
        self.trees = {"s": np.zeros(0), "lat": np.zeros(0), "size": np.zeros(0), "kind": np.zeros(0, int)}

        if kind == "city":
            rows = [(s, ln, side, FRONT + float(rng.uniform(0.5, 4.0)), float(rng.uniform(10, 20)),
                     int(rng.integers(2, 8)) if rng.random() < 0.85 else int(rng.integers(9, 20)),
                     int(rng.integers(0, 7)))
                    for s, ln, side in _rows(rng, self.length, 0.12, (8, 16), (12, 40), (0, 2))]
            self.buildings = self._table(rows, ("s", "len", "side", "front", "depth", "floors", "colour"))
            self._trees(rng, every=14, lat=(ROAD_HALF + KERB_W + 2.2,) * 2, size=(0.65, 0.85), kinds=(1,))
        elif kind == "suburbs":
            # Detached houses set back behind a pavement and a front garden
            front = ROAD_HALF + KERB_W + 2.5
            rows = [(s, ln, side, front + float(rng.uniform(5, 9)), float(rng.uniform(8, 11)),
                     int(rng.integers(1, 3)), int(rng.integers(0, 7)), int(rng.integers(0, 4)))
                    for s, ln, side in _rows(rng, self.length, 0.1, (6, 14), (9, 14), (4, 9))]
            self.houses = self._table(rows, ("s", "len", "side", "front", "depth", "floors", "colour", "roof"))
            self._trees(rng, every=9, lat=(ROAD_HALF + 4.0, ROAD_HALF + 22), size=(0.7, 1.2), kinds=(1, 1, 0))
        elif kind == "highway":
            self._trees(rng, every=16, lat=(RAIL_LAT + 6, RAIL_LAT + 45), size=(0.9, 1.4), kinds=(0, 1))
        else:   # countryside
            self._trees(rng, every=7, lat=(RAIL_LAT + 2.5, RAIL_LAT + 18), size=(0.8, 1.25), kinds=(0, 0, 0, 1, 3))

    @staticmethod
    def _table(rows, names):
        a = np.array(rows, np.float64).reshape(-1, len(names))
        return {name: a[:, i].astype(int) if name in ("side", "floors", "colour", "roof") else a[:, i]
                for i, name in enumerate(names)}

    def _trees(self, rng, every, lat, size, kinds):
        m = int(self.length / every)
        self.trees = {"s": rng.uniform(0, self.length, m),
                      "lat": rng.choice([-1, 1], m) * rng.uniform(lat[0], lat[1], m),
                      "size": rng.uniform(*size, m),
                      "kind": rng.choice(kinds, m)}       # 0 conifer, 1 broadleaf, 3 shrub

    def ahead(self, s, count):
        """Curvature of the next `count` samples starting at distance s."""
        return self.kappa[(int(np.floor(s / DS)) + _IDX[:count]) % self.n]


class Traffic:
    """Cars in your two lanes, slower than you, and oncoming cars in the other two.

    Each lane moves at one speed, so cars in a lane never catch each other.
    """

    def __init__(self, track, density=None, seed=0):
        density = ENV_TRAFFIC[track.env] if density is None else density
        rng = np.random.default_rng(seed + 9000)
        s, lane = [], []
        for lane_x in OUR_LANES + ONCOMING_LANES:
            pos = float(rng.uniform(30, 120))
            spacing = (70, 200) if lane_x < 0 else (60, 180)
            while pos < track.length - 40:
                s.append(pos)
                lane.append(lane_x)
                pos += float(rng.uniform(*spacing)) / density
        self.length = track.length
        self.s = np.array(s)
        self.x = np.array(lane, np.float64)
        self.speed = np.array([LANE_SPEEDS[x] for x in lane])
        self.oncoming = self.speed < 0
        self.colour = rng.integers(0, N_COLOURS, len(s))
        self.kind = (rng.random(len(s)) < 0.3).astype(int)        # 0 saloon, 1 SUV

    def step(self, dt):
        self.s = (self.s + self.speed * dt) % self.length

    def gaps(self, s):
        """Distance from s to every car along the road, in (-length/2, length/2]."""
        return (self.s - s + self.length / 2) % self.length - self.length / 2

    def blocked(self, s, lane_x, behind, ahead):
        """Is a car going your way in this lane between `behind` and `ahead` metres?"""
        d = self.gaps(s)
        return bool(np.any(~self.oncoming & (np.abs(self.x - lane_x) < 0.5) & (d > -behind) & (d < ahead)))


@dataclass
class Car:
    s: float = 0.0
    x: float = OUTER          # metres right of the road centre (your lanes are negative)
    psi: float = 0.0          # heading relative to the road, radians, positive = right
    steer: float = 0.0        # current wheel position, -1 (left) to 1 (right)
    v: float = SPEED
    cam_psi: float = 0.0      # the camera turns a little behind the car, so you see it steer

    def respawn(self, traffic=None):
        self.x, self.psi, self.steer, self.v, self.cam_psi = OUTER, 0.0, 0.0, SPEED * 0.6, 0.0
        if traffic is not None:
            if traffic.blocked(self.s, OUTER, 10, 30):
                self.x = INNER
            d = traffic.gaps(self.s)
            clash = ~traffic.oncoming & (np.abs(d) < 30) & (np.abs(traffic.x - self.x) < 0.5)
            traffic.s[clash] = (traffic.s[clash] + 60) % traffic.length


@dataclass
class Weather:
    fog: int = 0              # 0 off, 1 light, 2 heavy
    rain: bool = False
    faded: bool = False       # lane lines worn away
    tint: float = 1.0         # overall brightness
    look: bool = False        # draw the world in a look no network trained on (scene.NEW_LOOK)

    @property
    def clear(self):
        return self.fog == 0 and not self.rain and not self.faded and not self.look


CRASHES = {"road": "left the road", "centre": "crossed the centre line", "car": "hit a car"}


def step(track, car, command, traffic=None, dt=DT):
    """Move the car (and traffic) one tick. Returns "road", "centre" or "car" on a crash.

    Speed is not learned: a simple cruise control slows down behind a car in the same
    lane, like driver-assist. The network only steers.
    """
    target = SPEED
    if traffic is not None:
        traffic.step(dt)
        d = traffic.gaps(car.s)
        same_lane = ~traffic.oncoming & (np.abs(traffic.x - car.x) < CAR_W)
        if np.any(same_lane & (np.abs(d) < CAR_LEN)):
            return "car"
        close = same_lane & (d > 0) & (d < 24)
        if close.any():
            j = int(np.argmin(np.where(close, d, np.inf)))
            target = traffic.speed[j] * (1.0 if d[j] > 10 else 0.7)
    car.v += float(np.clip(target - car.v, -6 * dt, 3 * dt))
    command = float(np.clip(command, -1, 1))
    car.steer += float(np.clip(command - car.steer, -STEER_RATE * dt, STEER_RATE * dt))
    k = track.kappa[int(car.s / DS) % track.n]
    car.psi += car.v * (car.steer * MAX_CURV - k) * dt
    car.x += car.v * np.sin(car.psi) * dt
    car.s = (car.s + car.v * np.cos(car.psi) * dt) % track.length
    car.cam_psi += (car.psi - car.cam_psi) * min(1.0, 4 * dt)
    if car.x < -(ROAD_HALF + 0.4) or abs(car.psi) > 1.0:
        return "road"
    if car.x > CENTRE_LIMIT:
        return "centre"
    return None


def bend(track, s, count):
    """Sideways offset of the road centre from a straight line, for each distance ahead."""
    theta = np.cumsum(track.ahead(s, count)) * DS
    return np.cumsum(theta) * DS


def expert_lane(car, traffic):
    """Stay in the nearer of your two lanes, but move over if a car is close ahead and the
    other lane is free."""
    lane_x = INNER if abs(car.x - INNER) < abs(car.x - OUTER) else OUTER
    other = OUTER if lane_x == INNER else INNER
    if traffic is not None and traffic.blocked(car.s, lane_x, 0, 38) and not traffic.blocked(car.s, other, 7, 34):
        lane_x = other
    return lane_x


def expert_steer(track, car, traffic=None):
    """The right steering for this moment, from the true road shape and traffic (pure pursuit).

    This is the "teacher" that labels training data. It never sees the image.
    """
    look = 8.0 + 0.3 * SPEED
    count = int(look / DS) + 1
    target = bend(track, car.s, count)[-1] + expert_lane(car, traffic) - car.x - car.psi * look
    return float(np.clip(2 * target / (look * look) / MAX_CURV, -1, 1))


def visible_plots(table, length, cam_s, near=0.3, far=170.0):
    """Indices and [start, end] distances of plots (buildings, houses) at least partly in view."""
    if table is None or len(table["s"]) == 0:
        return np.zeros(0, int), np.zeros(0), np.zeros(0)
    rel = (table["s"] - cam_s + length / 2) % length - length / 2
    end = rel + table["len"]
    idx = np.nonzero((end > near) & (rel < far))[0]
    return idx, rel[idx], end[idx]
