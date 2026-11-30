"""The driving world: a generated two-lane city avenue, traffic, a simple car, an expert
driver, weather, and a 2.5D renderer.

The road surface is drawn the way arcade racers do it ("pseudo-3D"): every screen row
below the horizon is a fixed distance ahead, so the ground is computed row by row with
numpy. Cars, buildings, trees and street lamps are real 3D shapes projected through the
same camera. The camera follows behind the car. The network sees this image at a quarter
of the resolution.
"""
import math
import os
from dataclasses import dataclass

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame                     # noqa: E402
from pygame import gfxdraw        # noqa: E402

# Camera and road geometry (metres and pixels)
W, H = 640, 320
HORIZON = 118
FOCAL = 330.0
CAM_HEIGHT = 2.1
CAM_BACK = 7.0                # the camera follows this far behind the car
ROAD_HALF = 3.2
DS = 0.5                      # track sample spacing
VIEW = 300.0                  # how far ahead the road is computed
AI_SCALE = 4                  # the network sees a 160 x 80 image

# Car and traffic
SPEED = 16.0                  # m/s, about 58 km/h
MAX_CURV = 0.06               # tightest turn the car can make (1/m)
STEER_RATE = 5.0              # how fast the wheel can turn (full lock per second)
DT = 1 / 30
LANE = 1.6                    # lane centres are this far either side of the road centre
CAR_LEN, CAR_W = 4.2, 1.8
LANE_SPEEDS = {-1: 12.0, 1: 9.5}
CITY_TRAFFIC = 1.8            # traffic density: city streets are busy
CAR_COLOURS = np.array([[172, 176, 182], [74, 78, 86], [222, 224, 226], [46, 60, 88],
                        [118, 36, 40], [168, 158, 136], [104, 112, 120]], np.float32)
PLAYER_COLOUR = np.array([52, 92, 140], np.float32)

# Weather
FOG_LEVELS = {0: 0.0, 1: 0.035, 2: 0.08}
HAZE = 0.006

# Colours (muted, like a driving dataset rather than a cartoon)
SKY_TOP = np.array([150, 176, 204], np.float32)
SKY_LOW = np.array([212, 220, 226], np.float32)
FOG_COL = np.array([206, 210, 212], np.float32)
SKYLINE_FAR = np.array([150, 160, 174], np.float32)
SKYLINE_NEAR = np.array([116, 124, 136], np.float32)
ROAD = np.array([78, 80, 84], np.float32)
LINE = np.array([226, 226, 222], np.float32)
KERB = np.array([178, 176, 170], np.float32)
PAVEMENT = np.array([168, 166, 160], np.float32)
PLAZA = np.array([128, 128, 126], np.float32)        # paving beyond the pavement, between buildings
GLASS = np.array([58, 70, 84], np.float32)
WINDOW = np.array([104, 118, 134], np.float32)
LAMP = np.array([72, 76, 82], np.float32)
BUILDINGS = np.array([[176, 170, 158], [196, 186, 164], [142, 88, 72], [112, 74, 64],
                      [96, 114, 134], [134, 138, 142], [206, 198, 178]], np.float32)
PAVE_W = 4.6                  # pavement width beyond the kerb (m)
KERB_W = 0.25
FRONT = ROAD_HALF + KERB_W + PAVE_W   # building fronts start here
LAMP_LAT = ROAD_HALF + 0.7    # street lamps stand on the pavement by the kerb
LAMP_STEP = 25.0
FLOOR = 3.2                   # storey height (m)

_D = np.arange(int(VIEW / DS) + 1) * DS
_IDX = np.arange(len(_D))

# The ground is computed at half resolution, then smoothly scaled up
GW, GH = W // 2, (H - HORIZON) // 2
_Z = (CAM_HEIGHT * FOCAL / (2 * np.arange(GH) + 1.0)).astype(np.float32)   # distance of each row
_ZC = np.minimum(_Z, VIEW)
_PX = (2 * _Z / FOCAL)[:, None]                                            # metres per pixel
_COLS = (np.arange(GW) * 2 + 1 - W / 2).astype(np.float32)
_DETAIL = np.exp(-_Z / 18)[:, None]             # texture fades with distance (no shimmer)
_JOINT = np.exp(-_Z / 25)[:, None]              # paving joints fade sooner
_GROUND_FADE = {level: (1 - np.exp(-(HAZE + dens) * np.minimum(_Z, 220)))[:, None, None]
                for level, dens in FOG_LEVELS.items()}


def _smooth_noise(rng, size, blur):
    noise = rng.standard_normal((size, size))
    r = int(np.ceil(3 * blur))
    k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * blur * blur))
    k /= k.sum()
    f = np.fft.fft(np.pad(k, (0, size - len(k))))
    noise = np.real(np.fft.ifft(np.fft.fft(noise, axis=0) * f[:, None], axis=0))
    noise = np.real(np.fft.ifft(np.fft.fft(noise, axis=1) * f[None, :], axis=1))
    return (noise / noise.std()).astype(np.float32)


def skyline(rng, width, low, high, wide=(18, 70), gap=0.15):
    """Heights of a city skyline: blocks of random width and height across the panorama."""
    heights = np.zeros(width, np.float32)
    x = 0
    while x < width:
        w = int(rng.integers(*wide))
        heights[x:x + w] = 0 if rng.random() < gap else rng.uniform(low, high) * (1.6 if rng.random() < 0.1 else 1)
        x += w
    return heights


def _sky_panorama(rng, width=4096):
    """Sky, clouds and the distant city skyline for a full turn, made once and slid sideways."""
    rows = np.arange(HORIZON, dtype=np.float32)[:, None]
    cols = np.arange(width, dtype=np.float32)[None, :]
    t = (rows / (HORIZON - 1)) ** 0.7
    img = (SKY_TOP + (SKY_LOW - SKY_TOP) * t[..., None]) * np.ones((1, width, 1), np.float32)
    cloud = np.zeros((HORIZON, width), np.float32)
    for _ in range(60):
        cx, cy = rng.uniform(0, width), rng.uniform(6, 60)
        rx, ry, a = rng.uniform(120, 320), rng.uniform(6, 14), rng.uniform(0.12, 0.3)
        dx = (cols - cx + width / 2) % width - width / 2
        cloud = np.maximum(cloud, a * np.exp(-(dx / rx) ** 2 - ((rows - cy) / ry) ** 2))
    img += (np.array([252, 253, 255], np.float32) - img) * cloud[..., None]
    for heights, colour, haze in ((skyline(rng, width, 14, 40), SKYLINE_FAR, 0.5),
                                  (skyline(rng, width, 6, 22, (10, 40), 0.1), SKYLINE_NEAR, 0.3)):
        top = HORIZON - heights[None, :]
        cover = np.clip(rows - top + 0.5, 0, 1)
        col = colour * (1 - haze) + SKY_LOW * haze
        img += (col - img) * cover[..., None]
    return img


_rng = np.random.default_rng(7)
_TEX = _smooth_noise(_rng, 256, 1.2)
_PANO = _sky_panorama(_rng)
_RAIN = [(int(_rng.integers(0, W)), int(_rng.integers(0, H * 2)), float(_rng.uniform(0.6, 1.0))) for _ in range(220)]


class Track:
    """A long city avenue of straights and smooth curves, lined with buildings and trees."""

    def __init__(self, seed, length=4000.0):
        rng = np.random.default_rng(seed)
        self.seed = seed
        n = int(length / DS)
        kappa = np.zeros(n)
        i, end_straight = int(60 / DS), n - int(80 / DS)
        while i < end_straight:
            seg = int(rng.uniform(40, 140) / DS)
            k = 0.0 if rng.random() < 0.3 else rng.choice([-1, 1]) * rng.uniform(0.008, 0.035)
            ramp = max(1, min(int(20 / DS), seg // 3))
            profile = np.ones(seg)
            profile[:ramp] = np.linspace(0, 1, ramp)
            profile[-ramp:] = np.linspace(1, 0, ramp)
            end = min(i + seg, end_straight)
            kappa[i:end] = k * profile[:end - i]
            i = end
        self.kappa = kappa
        self.n = n
        self.length = n * DS
        self.heading = np.cumsum(kappa) * DS

        # Buildings: a row on each side, with the odd gap for a side street
        rows = []
        for side in (-1, 1):
            s = float(rng.uniform(0, 10))
            while s < self.length - 20:
                if rng.random() < 0.12:
                    s += float(rng.uniform(8, 16))
                    continue
                length_b = float(rng.uniform(12, 40))
                floors = int(rng.integers(2, 8)) if rng.random() < 0.85 else int(rng.integers(9, 20))
                rows.append((s, length_b, side, FRONT + float(rng.uniform(0.5, 4.0)), float(rng.uniform(10, 20)),
                             floors, int(rng.integers(0, len(BUILDINGS)))))
                s += length_b + float(rng.uniform(0, 2))
        b = np.array(rows)
        self.b_s, self.b_len, self.b_side, self.b_front, self.b_depth = b[:, 0], b[:, 1], b[:, 2], b[:, 3], b[:, 4]
        self.b_floors, self.b_colour = b[:, 5].astype(int), b[:, 6].astype(int)
        # Street trees in the pavement
        m = int(self.length / 14)
        self.tree_s = rng.uniform(0, self.length, m)
        self.tree_side = rng.choice([-1, 1], m) * (ROAD_HALF + KERB_W + 2.2)
        self.tree_size = rng.uniform(0.65, 0.85, m)

    def ahead(self, s, count):
        """Curvature of the next `count` samples starting at distance s."""
        return self.kappa[(int(np.floor(s / DS)) + _IDX[:count]) % self.n]


class Traffic:
    """Slower cars in both lanes. Each lane moves at one speed, so cars never catch each other."""

    def __init__(self, track, density=CITY_TRAFFIC, seed=0):
        rng = np.random.default_rng(seed + 9000)
        s, lane = [], []
        for side in (-1, 1):
            pos = float(rng.uniform(30, 120))
            while pos < track.length - 40:
                s.append(pos)
                lane.append(side)
                pos += float(rng.uniform(70, 200)) / density
        self.length = track.length
        self.s = np.array(s)
        self.x = np.array(lane, np.float64) * LANE
        self.speed = np.array([LANE_SPEEDS[l] for l in lane])
        self.colour = rng.integers(0, len(CAR_COLOURS), len(s))

    def step(self, dt):
        self.s = (self.s + self.speed * dt) % self.length

    def gaps(self, s):
        """Distance from s to every car along the road, in (-length/2, length/2]."""
        return (self.s - s + self.length / 2) % self.length - self.length / 2

    def blocked(self, s, lane_x, behind, ahead):
        d = self.gaps(s)
        return bool(np.any((np.abs(self.x - lane_x) < 0.5) & (d > -behind) & (d < ahead)))


@dataclass
class Car:
    s: float = 0.0
    x: float = LANE           # metres right of the road centre
    psi: float = 0.0          # heading relative to the road, radians, positive = right
    steer: float = 0.0        # current wheel position, -1 (left) to 1 (right)
    v: float = SPEED
    cam_psi: float = 0.0      # the camera turns a little behind the car, so you see it steer

    def respawn(self, traffic=None):
        self.x, self.psi, self.steer, self.v, self.cam_psi = LANE, 0.0, 0.0, SPEED * 0.6, 0.0
        if traffic is not None:
            if traffic.blocked(self.s, LANE, 10, 30):
                self.x = -LANE
            d = traffic.gaps(self.s)
            clash = (np.abs(d) < 30) & (np.abs(traffic.x - self.x) < 0.5)
            traffic.s[clash] = (traffic.s[clash] + 60) % traffic.length


@dataclass
class Weather:
    fog: int = 0              # 0 off, 1 light, 2 heavy
    rain: bool = False
    faded: bool = False       # lane lines worn away
    tint: float = 1.0         # overall brightness
    look: bool = False        # draw the world in a look no network trained on (NEW_LOOK)

    @property
    def clear(self):
        return self.fog == 0 and not self.rain and not self.faded and not self.look


class Style:
    """How the world looks: colours and car shapes. Nothing here changes the road or physics.

    The default style is the one every saved version was trained on. Random styles are
    used to train V6 (domain randomization): if the look keeps changing, the network can
    only rely on what actually matters for steering, the road and the traffic.
    """

    # Car shape: half width, body top width, body height, cabin half width, cabin top
    # width, cabin height, cabin half length, tail light x0/x1, tail light y0/y1, tyre offset
    DEFAULT_SHAPE = (0.9, 0.86, 0.92, 0.82, 0.62, 1.42, 1.15, 0.86, 0.5, 0.74, 0.83, 0.76)

    def __init__(self, name="Default", road=ROAD, line=LINE, kerb=KERB, pavement=PAVEMENT, plaza=PLAZA,
                 buildings=BUILDINGS, window=WINDOW, lamp=LAMP, sky=None, foliage=None,
                 player=PLAYER_COLOUR, traffic=CAR_COLOURS, player_shape=DEFAULT_SHAPE, traffic_shape=DEFAULT_SHAPE):
        self.name = name
        self.road, self.line, self.kerb, self.pavement, self.plaza = road, line, kerb, pavement, plaza
        self.buildings, self.window, self.lamp = buildings, window, lamp
        self.sky = sky                # per-channel tint of the sky panorama (None: unchanged)
        self.foliage = foliage        # per-channel tint of trees (None: unchanged)
        self.player, self.traffic = player, traffic
        self.player_shape, self.traffic_shape = player_shape, traffic_shape


def _shape(rng):
    """A random car shape: lower or taller, wider or narrower, long or short cabin."""
    w = rng.uniform(0.82, 0.98)
    body = rng.uniform(0.72, 1.1)
    cabin = body + rng.uniform(0.32, 0.75)
    light = rng.uniform(0.07, 0.14)
    return (w, w - rng.uniform(0.0, 0.08), body, w - 0.08, w - rng.uniform(0.18, 0.4), cabin,
            rng.uniform(0.8, 1.45), w - 0.04, w - rng.uniform(0.25, 0.6), body - 0.09 - light, body - 0.07,
            w - 0.14)


def random_style(rng):
    """A random look for domain randomization."""
    def tint(colour, amount):
        return np.clip(colour * rng.uniform(1 - amount, 1 + amount, np.shape(colour)), 0, 255).astype(np.float32)

    grey = rng.uniform(0.7, 1.3)
    return Style(
        name="Random",
        road=tint(ROAD * grey, 0.1), line=np.clip(LINE * rng.uniform(0.85, 1.1), 0, 255).astype(np.float32),
        kerb=tint(KERB, 0.25), pavement=tint(PAVEMENT * rng.uniform(0.75, 1.2), 0.25),
        plaza=tint(PLAZA * rng.uniform(0.7, 1.3), 0.25),
        buildings=rng.uniform(40, 230, (len(BUILDINGS), 3)).astype(np.float32),
        window=tint(WINDOW * rng.uniform(0.6, 1.6), 0.3), lamp=tint(LAMP, 0.4),
        sky=rng.uniform(0.7, 1.2, 3).astype(np.float32), foliage=rng.uniform(0.6, 1.4, 3).astype(np.float32),
        player=rng.uniform(20, 235, 3).astype(np.float32),
        traffic=rng.uniform(20, 235, (len(CAR_COLOURS), 3)).astype(np.float32),
        player_shape=_shape(rng), traffic_shape=_shape(rng))


DEFAULT_STYLE = Style()
# A hand-made look that no network trained on: a dusk sky, warm sandstone and terracotta
# buildings and a low red coupe. Used to test whether a network copes with a world that
# looks different.
NEW_LOOK = Style(
    name="New look",
    road=np.array([64, 60, 62], np.float32), line=np.array([236, 226, 200], np.float32),
    kerb=np.array([196, 180, 156], np.float32), pavement=np.array([170, 150, 124], np.float32),
    plaza=np.array([120, 104, 90], np.float32),
    buildings=np.array([[214, 186, 140], [184, 118, 84], [150, 96, 70], [226, 206, 170], [120, 84, 70],
                        [196, 160, 120], [160, 140, 120]], np.float32),
    window=np.array([44, 40, 52], np.float32), lamp=np.array([60, 48, 40], np.float32),
    sky=np.array([1.18, 0.9, 0.72], np.float32), foliage=np.array([1.25, 1.0, 0.7], np.float32),
    player=np.array([178, 32, 38], np.float32),
    traffic=np.array([[230, 230, 226], [30, 32, 36], [60, 110, 150], [200, 170, 60], [90, 96, 104],
                      [130, 70, 120], [40, 90, 70]], np.float32),
    player_shape=(0.95, 0.9, 0.74, 0.87, 0.6, 1.16, 0.95, 0.91, 0.45, 0.6, 0.68, 0.81),
    traffic_shape=(0.93, 0.92, 1.05, 0.85, 0.76, 1.72, 1.4, 0.89, 0.6, 0.85, 0.96, 0.79))


def step(track, car, command, traffic=None, dt=DT):
    """Move the car (and traffic) one tick. Returns "road" or "car" on a crash, else None.

    Speed is not learned: a simple cruise control slows down behind a car in the same
    lane, like driver-assist. The network only steers.
    """
    target = SPEED
    if traffic is not None:
        traffic.step(dt)
        d = traffic.gaps(car.s)
        same_lane = np.abs(traffic.x - car.x) < CAR_W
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
    if abs(car.x) > ROAD_HALF + 0.4 or abs(car.psi) > 1.0:
        return "road"
    return None


def _bend(track, s, count):
    """Sideways offset of the road centre from a straight line, for each distance ahead."""
    theta = np.cumsum(track.ahead(s, count)) * DS
    return np.cumsum(theta) * DS


def expert_lane(car, traffic):
    """Stay in the nearest lane, but move over if a car is close ahead and the other lane is free."""
    lane_x = LANE if car.x >= 0 else -LANE
    if traffic is not None and traffic.blocked(car.s, lane_x, 0, 38) \
            and not traffic.blocked(car.s, -lane_x, 7, 34):
        lane_x = -lane_x
    return lane_x


def expert_steer(track, car, traffic=None):
    """The right steering for this moment, from the true road shape and traffic (pure pursuit).

    This is the "teacher" that labels training data. It never sees the image.
    """
    look = 8.0 + 0.3 * SPEED
    count = int(look / DS) + 1
    target = _bend(track, car.s, count)[-1] + expert_lane(car, traffic) - car.x - car.psi * look
    return float(np.clip(2 * target / (look * look) / MAX_CURV, -1, 1))


def visible_buildings(track, cam_s, near=1.0, far=170.0):
    """Indices and [start, end] distances of buildings at least partly between near and far."""
    rel = (track.b_s - cam_s + track.length / 2) % track.length - track.length / 2
    end = rel + track.b_len
    idx = np.nonzero((end > near) & (rel < far))[0]
    return idx, rel[idx], end[idx]


# ----- rendering -------------------------------------------------------------------

class _Camera:
    def __init__(self, track, car):
        self.s = (car.s - CAM_BACK) % track.length
        self.x = car.x - CAM_BACK * np.sin(car.cam_psi)
        self.psi = car.cam_psi
        self.bend = _bend(track, self.s, len(_D))
        self._bend_list = self.bend.tolist()       # plain floats: fast for the many scalar lookups
        self.turn = track.heading[int(self.s / DS) % track.n] + self.psi

    def project(self, d, lat, y):
        d = max(d, 0.6)
        k = d / DS
        i = min(int(k), len(self._bend_list) - 2)
        b0 = self._bend_list[i]
        bend = b0 + (self._bend_list[i + 1] - b0) * (k - i)
        scale = FOCAL / d
        return W / 2 + (bend + lat - self.x - self.psi * d) * scale, HORIZON + (CAM_HEIGHT - y) * scale

    def column(self, d, lat):
        """Screen x and scale of a vertical edge at distance d, offset lat; a point at
        height y on it is at y_screen = HORIZON + (CAM_HEIGHT - y) * scale."""
        d = max(d, 0.6)
        k = d / DS
        i = min(int(k), len(self._bend_list) - 2)
        b0 = self._bend_list[i]
        scale = FOCAL / d
        return W / 2 + (b0 + (self._bend_list[i + 1] - b0) * (k - i) + lat - self.x - self.psi * d) * scale, scale


def _quad(c0, c1, ya, yb):
    """A wall patch between two projected vertical edges, from height ya to yb."""
    (x0, s0), (x1, s1) = c0, c1
    ha, hb = CAM_HEIGHT - ya, CAM_HEIGHT - yb
    return [(x0, HORIZON + ha * s0), (x1, HORIZON + ha * s1), (x1, HORIZON + hb * s1), (x0, HORIZON + hb * s0)]


def _fogged(col, dist, weather):
    f = 1 - math.exp(-(HAZE + FOG_LEVELS[weather.fog]) * dist)
    fog = SKY_LOW if weather.fog == 0 else FOG_COL
    return tuple(min(255, max(0, int(c * (1 - f) + g * f))) for c, g in zip(col, fog))


def _coverage(inside):
    """Anti-aliasing: how much of each pixel lies inside an edge (inside = signed metres)."""
    return np.clip(inside / _PX + 0.5, 0, 1)[..., None]


def _ground(cam, weather, style):
    centre = (np.interp(_ZC, _D, cam.bend) - cam.x - cam.psi * _ZC).astype(np.float32)
    lat = _COLS[None, :] * _PX - centre[:, None]
    alat = np.abs(lat)
    ws = (cam.s + _Z)[:, None]
    u = (lat * 7).astype(np.int32) & 255
    v = (ws * 7).astype(np.int32) & 255
    noise = _TEX[v, u] * _DETAIL

    # Paving slabs: faint joints running along the pavement
    joints = _coverage(np.abs(((alat - ROAD_HALF) % 1.2) - 0.6) - 0.56)[..., 0] * _JOINT
    plaza = style.plaza * (1 + 0.06 * noise)[..., None]
    pavement = style.pavement * ((1 + 0.04 * noise) * (1 - 0.12 * joints))[..., None]
    # Tyre tracks: slightly darker, polished bands in each lane; a darker gutter by the kerb
    wear = sum(np.exp(-((alat - c) ** 2) / 0.05) for c in (LANE - 0.75, LANE + 0.75))
    gutter = np.exp(-((alat - (ROAD_HALF - 0.12)) ** 2) / 0.01)
    road = style.road * ((1 + 0.03 * noise) * (1 - 0.07 * wear - 0.18 * gutter))[..., None]
    img = plaza + (pavement - plaza) * _coverage(FRONT - alat)
    img += (style.kerb * (1 + 0.03 * noise)[..., None] - img) * _coverage(ROAD_HALF + KERB_W - alat)
    img += (road - img) * _coverage(ROAD_HALF - alat)
    if not weather.faded:
        edge = _coverage(0.07 - np.abs(alat - (ROAD_HALF - 0.35)))
        dash = ((ws % 12) < 4.0)[..., None]
        centre_line = _coverage(0.06 - alat) * dash
        img += (style.line - img) * np.maximum(edge, centre_line)

    fade = _GROUND_FADE[weather.fog]
    fog = SKY_LOW if weather.fog == 0 else FOG_COL
    return img * (1 - fade) + fog * fade


def _sky(cam, weather, style):
    cols = (np.arange(W) + int(cam.turn * 220)) % _PANO.shape[1]
    img = _PANO[:, cols]
    if style.sky is not None:
        img = np.minimum(img * style.sky, 255)
    sky_fog = (0.0, 0.8, 0.97)[weather.fog]
    return img * (1 - sky_fog) + FOG_COL * sky_fog if sky_fog else img


def _poly(surf, pts, col, aa=True):
    pts = [(int(x + 0.5), int(y + 0.5)) for x, y in pts]
    if len(col) == 4:
        gfxdraw.filled_polygon(surf, pts, col)
    else:
        pygame.draw.polygon(surf, col, pts)
        if aa:
            gfxdraw.aapolygon(surf, pts, col)


def _box(surf, cam, d, lat, yaw, half_len, half_w, y0, y1, faces, weather, top_w=None):
    """A box centred at distance d and offset lat, turned by yaw. faces: colours for
    'side', 'top', 'rear' (or None to skip). top_w narrows the top (a tapered cabin)."""
    top_w = half_w if top_w is None else top_w

    def corner(dz, lx, y):
        return cam.project(d + dz, lat + lx + dz * yaw, y)

    hl = half_len
    rear_left, rear_right = corner(-hl, -half_w, y0), corner(-hl, half_w, y0)
    if faces.get("side") is not None:
        if rear_left[0] > W / 2:
            side = [rear_left, corner(hl, -half_w, y0), corner(hl, -top_w, y1), corner(-hl, -top_w, y1)]
            _poly(surf, side, _fogged(faces["side"], d, weather))
        if rear_right[0] < W / 2:
            side = [rear_right, corner(hl, half_w, y0), corner(hl, top_w, y1), corner(-hl, top_w, y1)]
            _poly(surf, side, _fogged(faces["side"], d, weather))
    if faces.get("top") is not None and y1 < CAM_HEIGHT:
        top = [corner(-hl, -top_w, y1), corner(-hl, top_w, y1), corner(hl, top_w, y1), corner(hl, -top_w, y1)]
        _poly(surf, top, _fogged(faces["top"], d, weather))
    if faces.get("rear") is not None:
        rear = [rear_left, rear_right, corner(-hl, top_w, y1), corner(-hl, -top_w, y1)]
        _poly(surf, rear, _fogged(faces["rear"], d, weather))


def _shadow(surf, cam, d, lat, yaw, half_len, half_w, alpha):
    pts = [cam.project(d + dz, lat + lx + dz * yaw, 0.0)
           for dz, lx in ((-half_len, -half_w), (-half_len, half_w), (half_len, half_w), (half_len, -half_w))]
    _poly(surf, pts, (18, 20, 16, alpha))


def _rear_quad(cam, d, lat, yaw, lx0, lx1, y0, y1):
    """A flat rectangle on the back face of a car (lights, plate, bumper)."""
    rd, off = d - 2.11, lat - 2.11 * yaw
    return [cam.project(rd, off + lx0, y0), cam.project(rd, off + lx1, y0),
            cam.project(rd, off + lx1, y1), cam.project(rd, off + lx0, y1)]


def _draw_car(surf, cam, d, lat, yaw, colour, weather, brake=False, shape=Style.DEFAULT_SHAPE):
    w, body_w, body, cab_w, cab_top_w, cab, cab_len, lx0, lx1, ly0, ly1, tyre_x = shape
    _shadow(surf, cam, d, lat, yaw, 2.3, 1.0, 60)
    tyre = {"side": np.array([26, 26, 28.0]), "rear": np.array([32, 32, 34.0])}
    for dz in (-1.35, 1.35):
        for lx in (-tyre_x, tyre_x):
            _box(surf, cam, d + dz, lat + lx + dz * yaw, yaw, 0.33, 0.12, 0.0, 0.64, tyre, weather)
    _box(surf, cam, d, lat, yaw, 2.1, w, 0.28, body,
         {"side": colour * 0.74, "top": np.minimum(colour * 1.06, 255), "rear": colour * 0.9}, weather, top_w=body_w)
    glass = GLASS * 0.8 + colour * 0.2
    _box(surf, cam, d - 0.2, lat - 0.2 * yaw, yaw, cab_len, cab_w, body, cab,
         {"side": glass, "top": colour * 0.96, "rear": glass * 1.08}, weather, top_w=cab_top_w)
    _poly(surf, _rear_quad(cam, d, lat, yaw, -w, w, 0.28, 0.4), _fogged(colour * 0.55, d, weather))
    light = np.array([235, 52, 44.0]) if brake else np.array([150, 34, 34.0])
    for a, b in ((-lx0, -lx1), (lx1, lx0)):
        _poly(surf, _rear_quad(cam, d, lat, yaw, a, b, ly0, ly1), _fogged(light, d, weather))
    _poly(surf, _rear_quad(cam, d, lat, yaw, -0.22, 0.22, 0.45, 0.57), _fogged(np.array([214, 214, 208.0]), d, weather))


def _leaf(colour, foliage):
    return colour if foliage is None else np.minimum(colour * foliage, 255)


def _draw_tree(surf, cam, d, lat, size, weather, foliage=None):
    """A street tree: a trunk and a cluster of foliage."""
    _shadow(surf, cam, d + 0.4, lat + 0.5, 0, 1.0 * size, 1.2 * size, 40)
    bx0, by0 = cam.project(d, lat - 0.14 * size, 0)
    bx1, by1 = cam.project(d, lat + 0.14 * size, 2.2 * size)
    _poly(surf, [(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1)], _fogged(np.array([78, 64, 50.0]), d, weather))
    for ox, oy, rr, col in ((-0.7, 3.4, 1.2, (56, 76, 50)), (0.7, 3.5, 1.15, (50, 68, 46)),
                            (0.0, 4.2, 1.3, (64, 86, 56))):
        cx, cy = cam.project(d, lat + ox * size, oy * size)
        r = max(int(rr * size * FOCAL / d), 1)
        c = _fogged(_leaf(np.array(col, np.float32), foliage), d, weather)
        gfxdraw.filled_circle(surf, int(cx), int(cy), r, c)
        gfxdraw.aacircle(surf, int(cx), int(cy), r, c)


def _draw_lamp(surf, cam, d, side, weather, style):
    """A street lamp at the kerb: a pole and an arm reaching over the road."""
    lat = side * LAMP_LAT
    col = _fogged(style.lamp, d, weather)
    x0, y0 = cam.project(d, lat - 0.07, 0)
    x1, y1 = cam.project(d, lat + 0.07, 7.2)
    _poly(surf, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], col)
    a, b = cam.project(d, lat, 7.1), cam.project(d, lat - side * 1.5, 7.3)
    pygame.draw.line(surf, col, a, b, max(1, int(0.12 * FOCAL / d)))
    hx, hy = cam.project(d, lat - side * 1.5, 7.2)
    r = max(1, int(0.3 * FOCAL / d))
    pygame.draw.ellipse(surf, _fogged(np.array([214, 214, 206.0]), d, weather), (hx - r, hy - r // 3, 2 * r, max(1, r // 1.5)))


def _draw_building(surf, cam, d0, d1, side, front, depth, floors, colour, weather, style):
    """A building beside the road: its front along the pavement, its end wall facing the
    camera, rows of windows on every floor (the ground floor is a shopfront)."""
    near, far = max(d0, 1.0), d1
    height = floors * FLOOR + 1.0
    lat_f, lat_b = side * front, side * (front + depth)
    lit = 0.92 if side < 0 else 0.78          # the low sun is on the left
    col = cam.column
    cn, cf = col(near, lat_f), col(far, lat_f)
    mid = 0.5 * (near + far)
    wall = _fogged(colour * lit, mid, weather)
    _poly(surf, _quad(cn, cf, 0, height), wall)
    if near < 110:
        win = _fogged(style.window, mid, weather)
        _poly(surf, _quad(cn, cf, 0.3, 2.7), _fogged(style.window * 0.7, mid, weather), aa=False)
        for k in range(1, floors):           # a band of glass per floor...
            _poly(surf, _quad(cn, cf, k * FLOOR + 1.0, k * FLOOR + 2.2), win, aa=False)
        if floors > 1 and near < 70:         # ...cut into windows by piers of wall
            z = d0 + 2.0
            while z < far - 1.0:
                if z > near:
                    _poly(surf, _quad(col(z, lat_f), col(z + 0.9, lat_f), FLOOR, height), wall, aa=False)
                z += 3.0
    if d0 >= 1.0:   # the end wall facing us
        _poly(surf, _quad(col(d0, lat_f), col(d0, lat_b), 0, height), _fogged(colour, d0, weather))


def render(track, car, weather, t=0.0, traffic=None, style=None):
    """Draw the chase-camera view. Returns a pygame Surface of size (W, H).

    style: how the world looks; by default the trained look, or NEW_LOOK if weather.look.
    """
    if style is None:
        style = NEW_LOOK if weather.look else DEFAULT_STYLE
    cam = _Camera(track, car)
    surf = pygame.Surface((W, H))
    sky = np.clip(_sky(cam, weather, style), 0, 255).astype(np.uint8)
    pygame.surfarray.blit_array(surf.subsurface((0, 0, W, HORIZON)), sky.transpose(1, 0, 2))
    ground = pygame.Surface((GW, GH))
    pygame.surfarray.blit_array(ground, np.clip(_ground(cam, weather, style), 0, 255).astype(np.uint8).transpose(1, 0, 2))
    surf.blit(pygame.transform.smoothscale(ground, (W, H - HORIZON)), (0, HORIZON))

    # Everything standing on the ground, drawn far to near. A building is sorted by its
    # far end, so lamps, trees and cars beside it are drawn over it.
    items = []
    idx, starts, ends = visible_buildings(track, cam.s)
    for j, d0, d1 in zip(idx, starts, ends):
        items.append((min(d1, 170.0), "building", (j, d0, d1)))
    d = (track.tree_s - cam.s) % track.length
    for j in np.nonzero((d > 3.0) & (d < 160.0))[0]:
        items.append((d[j], "tree", j))
    if traffic is not None:
        g = (traffic.s - cam.s) % track.length
        for j in np.nonzero((g > 2.5) & (g < 160.0))[0]:
            items.append((g[j], "car", j))
    phase = cam.s % LAMP_STEP
    for k in range(1, int(160 / LAMP_STEP) + 1):
        items.append((LAMP_STEP * k - phase, "lamp", None))
    items.sort(key=lambda item: -item[0])
    for dist, kind, j in items:
        if kind == "car":
            _draw_car(surf, cam, dist, traffic.x[j], 0.0, style.traffic[traffic.colour[j] % len(style.traffic)], weather,
                      shape=style.traffic_shape)
        elif kind == "building":
            b, d0, d1 = j
            colour = style.buildings[track.b_colour[b] % len(style.buildings)]
            _draw_building(surf, cam, d0, d1, track.b_side[b], track.b_front[b], track.b_depth[b],
                           track.b_floors[b], colour, weather, style)
        elif kind == "lamp":
            if dist > 1.0:
                for side in (-1, 1):
                    _draw_lamp(surf, cam, dist, side, weather, style)
        else:
            _draw_tree(surf, cam, dist, track.tree_side[j], track.tree_size[j], weather, style.foliage)

    # The player's car, seen from the chase camera
    _draw_car(surf, cam, CAM_BACK, car.x, car.psi - car.cam_psi, style.player, Weather(),
              brake=car.v < SPEED - 1, shape=style.player_shape)

    if weather.rain:
        surf.fill((176, 180, 188), special_flags=pygame.BLEND_MULT)
        drop = int(t * 1400)
        for x, y, b in _RAIN:
            yy = (y + drop) % (H * 2) - H // 2
            c = int(150 + 50 * b)
            pygame.draw.aaline(surf, (c, c, c + 8), (x, yy), (x - 4, yy + 16))
    if weather.tint < 1:
        g = int(255 * weather.tint)
        surf.fill((g, g, g), special_flags=pygame.BLEND_MULT)
    elif weather.tint > 1:
        g = int(90 * (weather.tint - 1))
        surf.fill((g, g, g), special_flags=pygame.BLEND_ADD)
    return surf


def frame_array(surf):
    """Surface -> (H, W, 3) uint8 array."""
    return pygame.surfarray.array3d(surf).transpose(1, 0, 2)


def ai_view(frame):
    """Quarter-resolution copy of the view: the image the network actually sees (80 x 160)."""
    s = AI_SCALE
    surface = None
    if not isinstance(frame, np.ndarray):
        surface = frame
        frame = pygame.surfarray.pixels3d(surface).transpose(1, 0, 2)   # a view: no copy
    # Integer box average of each 4 x 4 block (the float mean, truncated), summed slice by
    # slice: the same numbers as a reshaped sum, several times faster
    acc = np.zeros((H // s, W // s, 3), np.uint16)
    for i in range(s):
        for j in range(s):
            acc += frame[i::s, j::s]
    del frame
    if surface is not None:
        del surface                      # releases the surface lock taken by pixels3d
    return (acc // (s * s)).astype(np.uint8)
