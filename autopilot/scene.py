"""Drawing the world: one renderer for you and for the network.

The road surface is drawn the way arcade racers do it ("pseudo-3D"): every screen row
below the horizon is a fixed distance ahead, so the ground is computed row by row with
numpy. Cars, buildings, houses, trees, lamps and barriers are 3D shapes projected
through the same chase camera.

The network sees exactly this picture, shrunk to 160 x 80 (ai_view), so what you watch
is what it learns from. Five settings (city, city at night, highway, suburbs,
countryside) share the road; each has its own ground, sky and scenery. Colours come
from a Palette, which domain randomization (random_palette) and the "New look" change.
"""
import math

import numpy as np
import pygame
from pygame import gfxdraw

from .world import (CAM_BACK, CAM_HEIGHT, DS, FLOOR, FOG_LEVELS, HAZE, KERB_W, LAMP_LAT, LAMP_STEP,
                    LANE_W, N_COLOURS, PAVE_W, RAIL_LAT, RAIL_STEP, ROAD_HALF, SHOULDER, SPEED, VERGE, VIEW,
                    Weather, bend, visible_plots)

W, H = 800, 400
HORIZON = 150
FOCAL = 400.0
AI_SCALE = 5                      # the network sees 160 x 80
CAM_MIN, CAM_MAX = -(ROAD_HALF - 0.4), -1.0   # the camera stays above your side of the road,
                                              # clear of the centre line's poles and barrier
CAR_NEAR = 2.9                    # cars nearer than this are partly behind the camera: not drawn
PAD = 16000                       # pygame's anti-aliased drawing wraps past about 32000 px
HIGHWAY_RAIL = ROAD_HALF + SHOULDER + 0.4   # highway guardrails stand beyond the hard shoulder

_D = np.arange(int(VIEW / DS) + 1) * DS
GW, GH = W // 2, (H - HORIZON) // 2          # the ground is computed at half resolution
_Z = (CAM_HEIGHT * FOCAL / (2 * np.arange(GH) + 1.0)).astype(np.float32)
_ZC = np.minimum(_Z, VIEW)
_PX = (2 * _Z / FOCAL)[:, None]                 # metres across one ground column (2 pixels)
_COLS = (np.arange(GW) + 0.5 - GW / 2).astype(np.float32)   # ground columns from the centre
_DETAIL = np.exp(-_Z / 18)[:, None]
_SHEEN = (0.24 * (1 - np.exp(-_Z / 90)))[:, None]
_JOINT = np.exp(-_Z / 25)[:, None]
_GROUND_FADE = {level: (1 - np.exp(-(HAZE + dens) * np.minimum(_Z, 220)))[:, None]
                for level, dens in FOG_LEVELS.items()}
_PANO_W = 5120
_TURN = 275.0                     # panorama pixels per radian of heading


def C(*rgb):
    return np.array(rgb, np.float32)


# ----- palettes ------------------------------------------------------------------------

class Palette:
    """Every colour used to draw one setting."""

    def __init__(self, **colours):
        self.__dict__.update(colours)

    def copy(self, **changes):
        out = Palette(**{k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()})
        out.__dict__.update(changes)
        return out


# Late-afternoon daylight; the low sun is behind the camera on the left
_DAY = dict(
    night=False, sky_tint=None,
    sky_top=C(72, 124, 194), sky_low=C(214, 225, 234), sun_glow=C(255, 236, 210),
    cloud_lit=C(250, 250, 252), cloud_shade=C(184, 194, 210), fog=C(206, 210, 212),
    skyline_far=C(150, 166, 188), skyline_near=C(110, 124, 144),
    mountain=C(120, 142, 172), hill=C(86, 112, 86), treeline=C(50, 76, 56),
    road=C(62, 64, 69), line=C(240, 240, 234), centre=C(226, 196, 92), shoulder=C(84, 86, 90),
    kerb=C(196, 194, 188), pavement=C(182, 178, 170), plaza=C(140, 138, 134),
    gravel=C(140, 134, 120), grass=C(90, 122, 66), dry=C(146, 142, 92), lawn=C(84, 132, 64),
    glass=C(24, 30, 40), window=C(96, 124, 156), window_lit=C(255, 214, 150), shop=C(212, 186, 132),
    lamp=C(58, 62, 68), lamp_head=C(236, 232, 214), rail=C(186, 190, 194), rail_post=C(90, 94, 98),
    barrier=C(176, 172, 164), gantry=C(150, 154, 160), sign=C(34, 102, 64),
    buildings=np.array([[196, 188, 172], [218, 206, 182], [158, 94, 74], [124, 80, 68],
                        [112, 134, 158], [150, 154, 160], [226, 218, 198]], np.float32),
    houses=np.array([[232, 224, 206], [214, 190, 160], [186, 120, 96], [236, 236, 230],
                     [176, 196, 210], [210, 200, 150], [160, 150, 140]], np.float32),
    roofs=np.array([[120, 60, 50], [70, 74, 82], [150, 90, 64], [96, 70, 60]], np.float32),
    hedge=C(58, 92, 52), fence=C(220, 216, 204), trunk=C(84, 66, 50),
    leaf=np.array([[44, 64, 42], [58, 82, 50], [66, 92, 56], [88, 116, 66]], np.float32),
    conifer=np.array([[56, 90, 58], [30, 56, 40]], np.float32), shrub=np.array([[52, 74, 46], [80, 106, 60]], np.float32),
    traffic=np.array([[226, 228, 230], [174, 178, 184], [64, 68, 76], [32, 34, 38],
                      [134, 28, 34], [34, 50, 88], [46, 74, 62], [182, 168, 142]], np.float32),
    player=C(148, 26, 34), player_roof=C(20, 22, 26), player_kind=0,
)
DAY = Palette(**_DAY)


def _darken(colour, k=0.24, blue=1.25):
    """Night: little light, a little bluer."""
    return np.minimum(colour * np.array([k, k * 1.05, k * blue], np.float32), 255)


def night_palette(day=DAY):
    """The same city after dark. Lit things (windows, lamps, lights) keep their brightness."""
    p = day.copy(night=True, sky_top=C(6, 10, 26), sky_low=C(34, 40, 66), sun_glow=C(96, 72, 64),
                 fog=C(44, 48, 60), line=C(170, 170, 164), centre=C(170, 150, 80))
    for name in ("road", "shoulder", "kerb", "pavement", "plaza", "gravel", "grass", "dry", "lawn", "lamp",
                 "rail", "rail_post", "barrier", "gantry", "sign", "buildings", "houses", "roofs", "hedge",
                 "fence", "trunk", "leaf", "conifer", "shrub", "traffic", "player", "player_roof",
                 "skyline_far", "skyline_near", "window", "glass"):
        setattr(p, name, _darken(getattr(p, name)))
    p.skyline_far = C(16, 20, 38)
    p.skyline_near = C(10, 12, 24)
    return p


NIGHT = night_palette()


def palette_for(env, weather=None):
    """The palette for a setting, or its New look."""
    base = NIGHT if env == "night" else DAY
    if weather is not None and weather.look:
        return new_look(base)
    return base


def new_look(base):
    """A hand-made look no network trained on: a dusk sky, warm sandstone and terracotta,
    golden grass and a yellow car. Used to test what happens when the world looks new."""
    warm = C(1.18, 0.95, 0.74)
    p = base.copy(sky_tint=C(1.18, 0.9, 0.72), player=C(214, 176, 48), player_roof=None, player_kind=1)
    for name in ("road", "kerb", "pavement", "plaza", "gravel", "lawn", "barrier", "rail", "fence", "hedge"):
        setattr(p, name, np.minimum(getattr(p, name) * warm, 255))
    p.grass, p.dry = C(150, 134, 72), C(176, 150, 88)
    p.buildings = np.array([[214, 186, 140], [184, 118, 84], [150, 96, 70], [226, 206, 170], [120, 84, 70],
                            [196, 160, 120], [160, 140, 120]], np.float32)
    p.houses = np.minimum(p.houses * warm, 255)
    p.leaf = np.minimum(p.leaf * C(1.3, 1.05, 0.7), 255)
    p.conifer = np.minimum(p.conifer * C(1.3, 1.05, 0.7), 255)
    p.traffic = np.array([[230, 230, 226], [30, 32, 36], [60, 110, 150], [200, 170, 60], [90, 96, 104],
                          [130, 70, 120], [40, 90, 70], [190, 80, 40]], np.float32)
    if base.night:
        for name in ("buildings", "houses", "leaf", "conifer", "traffic", "player", "road", "pavement", "grass"):
            setattr(p, name, _darken(getattr(p, name), 0.32, 1.0))
    return p


def random_palette(rng, base):
    """Domain randomization: every colour of the setting shifted at random, often a lot."""
    p = base.copy()
    for name, value in base.__dict__.items():
        if isinstance(value, np.ndarray) and name not in ("window_lit", "lamp_head", "shop"):
            amount = 0.45 if name in ("buildings", "houses", "traffic", "roofs") else 0.3
            p.__dict__[name] = np.clip(value * rng.uniform(1 - amount, 1 + amount, value.shape), 0, 255).astype(np.float32)
    if rng.random() < 0.5:
        p.buildings = rng.uniform(30, 235, base.buildings.shape).astype(np.float32)
        p.houses = rng.uniform(40, 240, base.houses.shape).astype(np.float32)
    p.traffic = rng.uniform(20, 235, (N_COLOURS, 3)).astype(np.float32) * (0.3 if base.night else 1.0)
    p.player = rng.uniform(20, 235, 3).astype(np.float32) * (0.3 if base.night else 1.0)
    p.player_roof = None if rng.random() < 0.5 else p.player_roof
    p.player_kind = int(rng.integers(0, 2))
    p.sky_tint = rng.uniform(0.7, 1.2, 3).astype(np.float32)
    return p


# ----- camera ---------------------------------------------------------------------------

class Camera:
    """A chase camera 7 m behind the car, turning a little behind it."""

    def __init__(self, track, car):
        self.s = (car.s - CAM_BACK) % track.length
        x = car.x - CAM_BACK * math.sin(car.cam_psi)
        self.x = min(max(x, CAM_MIN), CAM_MAX)
        self.psi = car.cam_psi
        self.bend = bend(track, self.s, len(_D))
        self._b = self.bend.tolist()
        self.turn = track.heading[int(self.s / DS) % track.n] + self.psi

    def _road(self, d):
        k = d / DS
        i = min(int(k), len(self._b) - 2)
        b0 = self._b[i]
        return b0 + (self._b[i + 1] - b0) * (k - i)

    def project(self, d, lat, y):
        d = max(d, 0.6)
        scale = FOCAL / d
        return W / 2 + (self._road(d) + lat - self.x - self.psi * d) * scale, HORIZON + (CAM_HEIGHT - y) * scale

    def project_near(self, d, lat, y):
        """No 0.6 m floor: thin things right beside the camera slide off the screen."""
        d = max(d, 0.05)
        scale = FOCAL / d
        return W / 2 + (self._road(d) + lat - self.x - self.psi * d) * scale, HORIZON + (CAM_HEIGHT - y) * scale

    def column(self, d, lat):
        """Screen x and scale of a vertical edge; height y sits at HORIZON + (CAM_HEIGHT - y) * scale."""
        d = max(d, 0.6)
        scale = FOCAL / d
        return W / 2 + (self._road(d) + lat - self.x - self.psi * d) * scale, scale


def _quad(c0, c1, ya, yb):
    """A wall patch between two projected vertical edges, from height ya to yb."""
    (x0, s0), (x1, s1) = c0, c1
    ha, hb = CAM_HEIGHT - ya, CAM_HEIGHT - yb
    return [(x0, HORIZON + ha * s0), (x1, HORIZON + ha * s1), (x1, HORIZON + hb * s1), (x0, HORIZON + hb * s0)]


# ----- drawing helpers -------------------------------------------------------------------

def _clip(pts):
    """Clip a polygon to [-PAD, PAD] (Sutherland-Hodgman), so huge coordinates never wrap."""
    for axis, limit, keep_less in ((0, PAD, True), (0, -PAD, False), (1, PAD, True), (1, -PAD, False)):
        out = []
        for i, cur in enumerate(pts):
            prev = pts[i - 1]
            cur_in = cur[axis] <= limit if keep_less else cur[axis] >= limit
            prev_in = prev[axis] <= limit if keep_less else prev[axis] >= limit
            if cur_in != prev_in:
                t = (limit - prev[axis]) / (cur[axis] - prev[axis])
                out.append((prev[0] + t * (cur[0] - prev[0]), prev[1] + t * (cur[1] - prev[1])))
            if cur_in:
                out.append(cur)
        pts = out
        if not pts:
            return pts
    return pts


def _poly(surf, pts, col, aa=True):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if max(xs) < 0 or min(xs) > W or max(ys) < 0 or min(ys) > H:
        return                                         # entirely off screen
    if min(xs) < -PAD or max(xs) > PAD or min(ys) < -PAD or max(ys) > PAD:
        pts = _clip(pts)
        if len(pts) < 3:
            return
    pts = [(int(x + 0.5), int(y + 0.5)) for x, y in pts]
    if len(col) == 4:
        gfxdraw.filled_polygon(surf, pts, col)
    else:
        pygame.draw.polygon(surf, col, pts)
        if aa:
            gfxdraw.aapolygon(surf, pts, col)


class _Fog:
    """Mixes colours with haze or fog by distance, for one frame's weather and palette."""

    def __init__(self, weather, pal):
        self.density = HAZE + FOG_LEVELS[weather.fog]
        self.colour = pal.sky_low if weather.fog == 0 else pal.fog

    def __call__(self, col, dist):
        f = 1 - math.exp(-self.density * dist)
        g = self.colour
        return (min(255, max(0, int(col[0] * (1 - f) + g[0] * f))),
                min(255, max(0, int(col[1] * (1 - f) + g[1] * f))),
                min(255, max(0, int(col[2] * (1 - f) + g[2] * f))))


_GLOW = {}
_GLOW_STEP = 1.05
_GLOW_LOG = math.log(_GLOW_STEP)
_GLOW_MAX = 360              # radius cap in pixels: a bigger halo is just a wash over the view
_GLOW_BUDGET = 25_000_000    # pixels kept in the cache (about 100 MB)
_glow_pixels = 0


def _glow_radius(r):
    """Round a radius to 5% steps, so halos of nearly the same size share one cached
    image (an exact size per distance meant building a new image for almost every halo)."""
    return max(2, min(_GLOW_MAX, int(_GLOW_STEP ** round(math.log(max(r, 2.0)) / _GLOW_LOG))))


def _glow(surf, x, y, rx, strength, colour, ry=None):
    """Add a soft halo of light centred at x, y (rx, ry: radii in pixels)."""
    global _glow_pixels
    ry = ry if ry is not None else rx / 1.8
    if x + rx < 0 or x - rx > W or y + ry < 0 or y - ry > H:
        return
    rx, ry = _glow_radius(rx), _glow_radius(ry)
    key = (rx, ry, int(min(strength, 1.0) * 10), colour)
    img = _GLOW.get(key)
    if img is None:
        gx, gy = np.meshgrid(np.linspace(-1, 1, 2 * rx, dtype=np.float32),
                             np.linspace(-1, 1, 2 * ry, dtype=np.float32), indexing="ij")
        fall = np.clip(1 - np.hypot(gx, gy), 0, 1) ** 2 * min(strength, 1.0)
        img = pygame.Surface((2 * rx, 2 * ry))
        pygame.surfarray.blit_array(img, (fall[..., None] * np.array(colour, np.float32)).astype(np.uint8))
        while _GLOW and _glow_pixels > _GLOW_BUDGET:   # forget the oldest halos first
            old = _GLOW.pop(next(iter(_GLOW)))
            _glow_pixels -= old.get_width() * old.get_height()
        _GLOW[key] = img
        _glow_pixels += 4 * rx * ry
    surf.blit(img, (int(x) - rx, int(y) - ry), special_flags=pygame.BLEND_RGB_ADD)


def _shadow(surf, cam, d, lat, yaw, half_len, half_w, alpha, height=1.0, night=False):
    """A soft shadow, stretched forward and right by the low sun (under the object at night)."""
    fwd, right = (0.0, 0.0) if night else (0.55 * height, 0.3 * height)
    for grow, a in ((0.4, 0.3), (0.18, 0.35), (0.0, 0.35)):
        z0, z1 = -half_len + 0.15, half_len + fwd + grow
        x0, x1 = -half_w + 0.1 - 0.3 * grow, half_w + right + grow
        pts = [cam.project(d + dz, lat + lx + dz * yaw, 0.0) for dz, lx in ((z0, x0), (z0, x1), (z1, x1), (z1, x0))]
        _poly(surf, pts, (6, 8, 12, int(alpha * a)))


# ----- noise, sky ----------------------------------------------------------------------

def _smooth_noise(rng, size, blur):
    noise = rng.standard_normal((size, size))
    r = int(np.ceil(3 * blur))
    k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * blur * blur))
    k /= k.sum()
    f = np.fft.fft(np.pad(k, (0, size - len(k))))
    noise = np.real(np.fft.ifft(np.fft.fft(noise, axis=0) * f[:, None], axis=0))
    noise = np.real(np.fft.ifft(np.fft.fft(noise, axis=1) * f[None, :], axis=1))
    return (noise / noise.std()).astype(np.float32)


def _skyline(rng, width, low, high, wide, gap=0.15):
    heights = np.zeros(width, np.float32)
    x = 0
    while x < width:
        w = int(rng.integers(*wide))
        heights[x:x + w] = 0 if rng.random() < gap else rng.uniform(low, high) * (1.6 if rng.random() < 0.1 else 1)
        x += w
    return heights


def _sky_panorama(kind, pal, rng):
    """Sky, clouds (or stars) and the distant horizon of a setting, for a full turn."""
    width, s = _PANO_W, 1.25
    rows = np.arange(HORIZON, dtype=np.float32)[:, None]
    cols = np.arange(width, dtype=np.float32)[None, :]
    t = (rows / (HORIZON - 1)) ** 0.8
    img = (pal.sky_top + (pal.sky_low - pal.sky_top) * t[..., None]) * np.ones((1, width, 1), np.float32)
    dx = (cols - width * 0.3 + width / 2) % width - width / 2
    img += (pal.sun_glow - img) * (0.5 * np.exp(-(dx / (650 * s)) ** 2) * t ** 3)[..., None]
    if pal.night:
        stars = rng.random((HORIZON, width)) < 0.0012 * (1 - t)
        img[stars] = rng.uniform(150, 230, (int(stars.sum()), 1))
    else:
        dens = np.zeros((HORIZON, width), np.float32)
        lit = np.zeros((HORIZON, width), np.float32)
        for _ in range(26):
            gx, gy = rng.uniform(0, width), rng.uniform(22, 56) * s
            base = 1 / (1 + np.exp((rows - gy - 3 * s) / (1.5 * s)))
            for _ in range(int(rng.integers(6, 12))):
                cx, cy = gx + rng.normal(0, 38 * s), gy - abs(rng.normal(0, 6 * s))
                rx, ry, a = rng.uniform(18, 42) * s, rng.uniform(7, 13) * s, rng.uniform(0.5, 1.0)
                span = np.arange(int(cx - 3 * rx), int(cx + 3 * rx)) % width
                puff = a * base * np.exp(-((span - cx + width / 2) % width - width / 2)[None, :] ** 2 / rx ** 2
                                         - ((rows - cy) / ry) ** 2)
                dens[:, span] += puff
                lit[:, span] += puff / (1 + np.exp((rows - cy + 0.3 * ry) / (0.4 * ry)))
        cover = np.clip(1 - np.exp(-1.6 * dens), 0, 0.96) * (1 - 0.6 * t ** 4)
        shade = np.clip(lit / (dens + 1e-6), 0, 1)
        img += (pal.cloud_shade + (pal.cloud_lit - pal.cloud_shade) * shade[..., None] - img) * cover[..., None]

    p = 2 * np.pi * cols / width

    def ridge(base, parts):
        return s * (base + sum(a * np.sin(k * p + ph) for a, k, ph in parts))

    if kind in ("city", "suburbs"):
        tall = (14, 40) if kind == "city" else (5, 16)
        layers = [(_skyline(rng, width, tall[0] * s, tall[1] * s, (int(18 * s), int(70 * s)))[None, :], pal.skyline_far, 0.5)]
        if kind == "city":
            layers.append((_skyline(rng, width, 6 * s, 22 * s, (int(10 * s), int(40 * s)), 0.1)[None, :], pal.skyline_near, 0.3))
        else:
            layers.append((ridge(5, [(1.4, 9, 2), (1.2, 61, 1), (0.9, 113, 4), (0.7, 197, 0)]), pal.treeline, 0.14))
    else:
        layers = [(ridge(26, [(9, 3, 1), (6, 7, 2), (2.5, 19, 0.5), (1.2, 41, 3)]), pal.mountain, 0.45),
                  (ridge(10, [(4, 5, 4), (2.5, 13, 1), (1.0, 37, 2)]), pal.hill, 0.28),
                  (ridge(4.5, [(1.4, 9, 2), (1.2, 61, 1), (0.9, 113, 4), (0.7, 197, 0)]), pal.treeline, 0.14)]
    for heights, colour, haze in layers:
        top = HORIZON - heights
        cover = np.clip(rows - top + 0.5, 0, 1)
        col = colour * (1 - haze) + pal.sky_low * haze
        if pal.night and kind == "city":
            lit_windows = (rng.random((HORIZON, width)) < 0.05) & (rows > top + 2)
            img += (col - img) * cover[..., None]
            img[lit_windows & (cover > 0.5)] = pal.window_lit * rng.uniform(0.3, 0.7)
            continue
        img += (col - img) * cover[..., None]
    return img


_rng = np.random.default_rng(7)
_TEX = _smooth_noise(_rng, 256, 1.2)
_PATCH = _smooth_noise(_rng, 256, 5.0)
_RAIN = [(int(_rng.integers(0, W)), int(_rng.integers(0, H * 2)), float(_rng.uniform(0.6, 1.0))) for _ in range(280)]
_PANOS = {}


def _sky(cam, kind, weather, pal):
    key = (kind, pal.night)
    if key not in _PANOS:
        pano = _sky_panorama(kind, NIGHT if pal.night else DAY, np.random.default_rng(11))
        _PANOS[key] = (pano, np.clip(pano, 0, 255).astype(np.uint8))
    pano, pano8 = _PANOS[key]
    start = int(cam.turn * _TURN) % _PANO_W
    cols = np.arange(start, start + W) % _PANO_W
    if pal.sky_tint is None and weather.fog == 0:
        return pano8[:, cols]
    img = pano[:, cols]
    if pal.sky_tint is not None:
        img = np.minimum(img * pal.sky_tint, 255)
    sky_fog = (0.0, 0.8, 0.97)[weather.fog]
    return img * (1 - sky_fog) + pal.fog * sky_fog if sky_fog else img


# ----- ground --------------------------------------------------------------------------

# Beyond the road edge, outwards: (width, material) for each setting; the last runs on
_ZONES = {"city": ((KERB_W, "kerb"), (PAVE_W, "pavement"), (None, "plaza")),
          "suburbs": ((KERB_W, "kerb"), (2.5, "pavement"), (None, "lawn")),
          "highway": ((SHOULDER, "shoulder"), (0.8, "gravel"), (None, "grass")),
          "countryside": ((VERGE, "gravel"), (1.4, "lawn"), (None, "grass"))}


def _coverage(inside):
    """Anti-aliasing: how much of each pixel lies inside an edge (inside = signed metres)."""
    return np.clip(inside / _PX + 0.5, 0, 1)


def _ground(cam, kind, weather, pal):
    """The ground as (GH, GW, 3) colours: every pixel is a weighted mix of a few colours."""
    centre = (np.interp(_ZC, _D, cam.bend) - cam.x - cam.psi * _ZC).astype(np.float32)
    lat = _COLS[None, :] * _PX - centre[:, None]
    alat = np.abs(lat)
    ws = (cam.s + _Z).astype(np.float32)[:, None]
    u = (lat * 7).astype(np.int32) & 255
    v = (ws * 7).astype(np.int32) & 255
    noise = _TEX[v, u] * _DETAIL
    grain = _TEX[(v * 3) & 255, (u * 3) & 255] * _DETAIL
    patch = _PATCH[(ws * 0.35).astype(np.int32) & 255, (lat * 0.35).astype(np.int32) & 255]

    (w1, m1), (w2, m2), (_, m3) = _ZONES[kind]
    tarmac = _coverage(ROAD_HALF - alat)
    in1 = _coverage(ROAD_HALF + w1 - alat)
    in2 = _coverage(ROAD_HALF + w1 + w2 - alat)
    if weather.faded:
        paint = centre_paint = np.zeros_like(alat)
    else:
        dash = (ws % 9) < 3.0
        paint = np.maximum(_coverage(0.08 - np.abs(alat - (ROAD_HALF - 0.3))),          # edge lines
                           _coverage(0.07 - np.abs(alat - LANE_W)) * dash)              # lane dividers
        centre_paint = _coverage(0.06 - np.abs(alat - 0.13))                            # double centre line
    fade = _GROUND_FADE[weather.fog]
    keep = 1 - fade
    off_paint = (1 - paint) * (1 - centre_paint)
    on_road = tarmac * off_paint * keep
    off_road = (1 - tarmac) * keep
    z1 = off_road * in1
    z2 = off_road * (1 - in1) * in2
    z3 = off_road * (1 - in1) * (1 - in2)
    wear = sum(np.exp(-(alat - c) ** 2 / 0.05) for c in (0.85, 2.35, 4.05, 5.55))
    gutter = np.exp(-(alat - (ROAD_HALF - 0.12)) ** 2 / 0.01)
    road_shade = on_road * (1 + 0.035 * noise + 0.03 * grain) * (1 - 0.07 * wear - 0.2 * gutter)
    sheen = 0.0 if pal.night else _SHEEN
    joints = _coverage(np.abs(((alat - ROAD_HALF) % 1.2) - 0.6) - 0.56) * _JOINT if kind in ("city", "suburbs") else 0
    dry = np.clip(0.22 + 0.22 * patch, 0, 0.6)
    tex3 = 1 + 0.08 * noise
    weights = np.stack([
        road_shade * (1 - sheen),                       # tarmac
        on_road * sheen,                                # far tarmac reflects the sky
        tarmac * paint * keep,                          # white lines
        tarmac * centre_paint * (1 - paint) * keep,     # the centre line
        z1 * (1 + 0.04 * noise),
        z2 * (1 + 0.04 * noise + 0.02 * grain) * (1 - 0.14 * joints),
        z3 * tex3 * (1 - dry),
        z3 * tex3 * dry,
        np.broadcast_to(fade, alat.shape),              # haze and fog
    ], axis=-1)
    zone3_b = pal.dry if m3 == "grass" else getattr(pal, m3)
    colours = np.stack([pal.road, pal.sky_low * 0.6, pal.line, pal.centre, getattr(pal, m1), getattr(pal, m2),
                        getattr(pal, m3), zone3_b, pal.sky_low if weather.fog == 0 else pal.fog]).astype(np.float32)
    return weights @ colours


# ----- cars ----------------------------------------------------------------------------
# A car part is a horizontal outline (seen from above, rounded corners) extruded upwards;
# the top outline can be smaller and shifted, so the body tapers and the glass slopes.
# Only faces turned towards the camera are drawn, each lit by how much it faces the sun.

SUN = (-0.6, -0.8)                # direction towards the sun in (x, z): left and behind


def outline(rear, front, w, r_rear, r_front, k=3):
    pts = []
    for (cz, cx, r, a0) in ((-rear + r_rear, -w + r_rear, r_rear, 180), (-rear + r_rear, w - r_rear, r_rear, 270),
                            (front - r_front, w - r_front, r_front, 0), (front - r_front, -w + r_front, r_front, 90)):
        for i in range(k):
            a = math.radians(a0 + 90 * i / (k - 1))
            pts.append((cz + r * math.sin(a), cx + r * math.cos(a)))
    return pts


def _area(q):
    return sum(q[i][0] * q[(i + 1) % len(q)][1] - q[(i + 1) % len(q)][0] * q[i][1] for i in range(len(q)))


class _Body:
    """Projects points of one car; flip turns it round (oncoming cars face the camera)."""

    def __init__(self, cam, d, lat, yaw, flip):
        self.cam, self.d, self.lat, self.yaw, self.f = cam, d, lat, yaw, -1.0 if flip else 1.0

    def p(self, z, x, y):
        z = z * self.f
        return self.cam.project(self.d + z, self.lat + x * self.f + z * self.yaw, y)

    def visible(self, quad):
        return _area(quad) < 0


def solid(surf, body, fog, bottom, top, y0, y1, side_col, top_col, light, roll=0.0):
    b = [body.p(z, x, y0) for z, x in bottom]
    t = [body.p(z, x + roll, y1) for z, x in top]
    n, drawn = len(bottom), {}
    for i in range(n):
        j = (i + 1) % n
        quad = [b[i], b[j], t[j], t[i]]
        if not body.visible(quad):
            continue
        dz, dx = (bottom[j][0] - bottom[i][0]) * body.f, (bottom[j][1] - bottom[i][1]) * body.f
        norm = math.hypot(dz, dx) or 1.0
        sun = max(0.0, dz / norm * SUN[0] - dx / norm * SUN[1])
        _poly(surf, quad, fog(np.minimum(side_col * (0.58 + 0.42 * sun * light), 255), body.d))
        drawn[i] = quad
    if top_col is not None and y1 < CAM_HEIGHT:
        _poly(surf, t, fog(np.minimum(top_col * 1.1, 255), body.d))
    return drawn


def band(surf, body, fog, shape, y0, y1, ya, yb, faces, col, roll=0.0):
    bottom, top = shape

    def at(i, y):
        f = (y - y0) / (y1 - y0)
        (zb, xb), (zt, xt) = bottom[i], top[i]
        z, x = zb + (zt - zb) * f, xb + (xt - xb) * f + roll * f
        z -= 0.01 * (1 if z < 0 else -1)
        return body.p(z, x, y)

    n = len(bottom)
    for i in faces:
        j = (i + 1) % n
        quad = [at(i, ya), at(j, ya), at(j, yb), at(i, yb)]
        if body.visible(quad):
            _poly(surf, quad, fog(col, body.d))


def wheel(surf, body, fog, z, x, radius=0.34):
    def disc(r, col, half=False):
        pts = [body.p(z + r * math.cos(a * math.pi / 8), x, radius + r * math.sin(a * math.pi / 8))
               for a in (range(0, 9) if half else range(0, 16))]
        _poly(surf, pts, fog(col, body.d))
    disc(radius + 0.08, C(22, 22, 24), half=True)
    disc(radius, C(28, 28, 30))
    disc(radius * 0.6, C(168, 172, 178))
    disc(radius * 0.22, C(96, 100, 106))


STYLES = {
    0: dict(body=(0.26, 0.6, 0.82), w=0.93, rear=2.12, front=2.15, cab=(-1.4, 0.95, -0.5, 0.18, 1.32, 0.62)),
    1: dict(body=(0.34, 0.72, 1.0), w=0.96, rear=2.1, front=2.1, cab=(-1.95, 1.05, -1.75, 0.45, 1.72, 0.8)),
}
_SHAPES = {}
_FACES = {3: dict(corners=[0, 1, 3, 4], rear=2, flanks={5: 1, 11: -1}),
          2: dict(corners=[0, 2], rear=1, flanks={3: 1, 7: -1})}
FAR = 32.0


def _shapes(kind, k):
    key = (kind, k)
    if key not in _SHAPES:
        st = STYLES[kind]
        w, rear, front = st["w"], st["rear"], st["front"]
        cz0, cz1, tz0, tz1, _, ctw = st["cab"]
        _SHAPES[key] = dict(lower=outline(rear, front, w, 0.38, 0.5, k),
                            upper=outline(rear - 0.08, front - 0.12, w - 0.07, 0.42, 0.55, k),
                            skirt=outline(rear - 0.05, front - 0.05, w - 0.06, 0.38, 0.5, k),
                            cab_bottom=outline(-cz0, cz1, w - 0.1, 0.3, 0.3, k),
                            cab_top=outline(-tz0, tz1, ctw, 0.22, 0.22, k))
    return _SHAPES[key]


def draw_car(surf, cam, fog, pal, d, lat, yaw, colour, kind=0, brake=False, roll=0.0, lights=0.0,
             roof=None, oncoming=False):
    """A car seen from behind, or (oncoming) from the front with its headlights."""
    st = STYLES[kind]
    y0, ym, y1 = st["body"]
    w, rear = st["w"], st["rear"]
    near = d < FAR
    k = 3 if near else 2
    sh, faces = _shapes(kind, k), _FACES[k]
    lower, upper = sh["lower"], sh["upper"]
    body = _Body(cam, d, lat, yaw, oncoming)
    light = 0.2 if pal.night else 1.0
    _shadow(surf, cam, d, lat, yaw, 2.2, 1.0, 120, height=y1, night=pal.night)
    if near:
        for dz in (-1.35, 1.35):
            for s in (-1, 1):
                q = [body.p(dz - 0.32, s * (w - 0.17) + a, y) for a, y in ((-0.14, 0), (0.14, 0), (0.14, y0 + 0.12),
                                                                          (-0.14, y0 + 0.12))]
                _poly(surf, q, fog(C(24, 24, 26), d))
        solid(surf, body, fog, sh["skirt"], sh["skirt"], y0 - 0.1, y0, C(30, 32, 36), None, light)
    drawn_low = solid(surf, body, fog, lower, lower, y0, ym, colour, None, light)
    solid(surf, body, fog, lower, upper, ym, y1, colour, colour, light, roll=roll)
    h = ym - y0
    if near:
        for face, s in faces["flanks"].items():
            if face in drawn_low:
                for dz in (-1.35, 1.35):
                    wheel(surf, body, fog, dz, s * (w + 0.01))
        band(surf, body, fog, (lower, lower), y0, ym, y0, y0 + 0.3 * h,
             faces["corners"] + [faces["rear"]], C(34, 36, 40))
    if oncoming:     # the front: dark grille between two headlights
        lamp = C(255, 250, 225) if pal.night else C(226, 230, 232)
        band(surf, body, fog, (lower, upper), ym, y1, ym + 0.2 * (y1 - ym), ym + 0.7 * (y1 - ym),
             [faces["rear"]], C(28, 30, 34), roll=roll)
        band(surf, body, fog, (lower, upper), ym, y1, ym + 0.3 * (y1 - ym), ym + 0.8 * (y1 - ym),
             faces["corners"], lamp, roll=roll)
    else:
        bright = C(255, 62, 52) if brake else C(182, 26, 32)
        band(surf, body, fog, (lower, upper), ym, y1, ym + 0.25 * (y1 - ym), ym + 0.75 * (y1 - ym),
             [faces["rear"]], C(96, 14, 20), roll=roll)
        band(surf, body, fog, (lower, upper), ym, y1, ym + 0.15 * (y1 - ym), ym + 0.85 * (y1 - ym),
             faces["corners"], bright, roll=roll)
    if near:
        plate = [body.p(-rear - 0.01, -0.21 * body.f, y0 + 0.38 * h), body.p(-rear - 0.01, 0.21 * body.f, y0 + 0.38 * h),
                 body.p(-rear - 0.01, 0.21 * body.f, y0 + 0.75 * h), body.p(-rear - 0.01, -0.21 * body.f, y0 + 0.75 * h)]
        _poly(surf, plate, fog(C(222, 222, 216) * (0.5 if pal.night else 1), d))
    cy1 = st["cab"][4]
    glass = pal.glass * 0.85 + colour * 0.15
    cr = roll * 1.6
    solid(surf, body, fog, sh["cab_bottom"], sh["cab_top"], y1, cy1, glass,
          colour if roof is None else roof, light, roll=cr)
    if near and not pal.night:
        band(surf, body, fog, (sh["cab_bottom"], sh["cab_top"]), y1, cy1, y1 + 0.55 * (cy1 - y1), y1 + 0.9 * (cy1 - y1),
             [faces["rear"]], glass + (pal.sky_low - glass) * 0.35, roll=cr)
    glow = lights + (1.0 if brake else 0.0)
    if glow > 0.05:
        colour_light = (255, 236, 200) if oncoming else (255, 70, 50)
        for s in (-1, 1):
            x, y = body.p(-rear, s * (w - 0.3), ym + 0.5 * (y1 - ym))
            _glow(surf, x, y, (1.4 if oncoming else 0.9) * FOCAL / d, glow, colour_light)


# ----- scenery -------------------------------------------------------------------------

def _draw_tree(surf, cam, fog, pal, d, lat, size, kind, pit=False):
    if kind == 3:      # shrub
        r = max(int(0.9 * size * FOCAL / d), 1)
        for oy, k, col in ((0.42, 1.0, pal.shrub[0]), (0.6, 0.6, pal.shrub[1])):
            cx, cy = cam.project(d, lat - 0.15 * (k < 1), oy)
            rr = max(int(r * k), 1)
            gfxdraw.filled_ellipse(surf, int(cx), int(cy), rr, max(int(rr * 0.55), 1), fog(col, d))
        return
    _shadow(surf, cam, d, lat, 0, 0.9 * size, 1.1 * size, 80, height=2.0 * size, night=pal.night)
    if pit:
        q = [cam.project(d + dz, lat + lx, 0.0) for dz, lx in ((-0.6, -0.6), (-0.6, 0.6), (0.6, 0.6), (0.6, -0.6))]
        _poly(surf, q, fog(pal.trunk * 1.1, d))
    tall = 1.4 if kind == 0 else 2.4
    bx0, by0 = cam.project(d, lat - 0.13 * size, 0)
    bx1, by1 = cam.project(d, lat + 0.13 * size, tall * size)
    _poly(surf, [(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1)], fog(pal.trunk, d))
    if kind == 0:      # conifer: four tiers, lit on the left
        for base_y, top_y, r in ((0.9, 3.4, 1.55), (1.9, 4.4, 1.25), (2.9, 5.4, 0.95), (3.9, 6.3, 0.62)):
            left, right = cam.project(d, lat - r * size, base_y * size), cam.project(d, lat + r * size, base_y * size)
            mid, apex = cam.project(d, lat + 0.15 * r * size, base_y * size), cam.project(d, lat, top_y * size)
            _poly(surf, [left, apex, mid], fog(pal.conifer[0], d))
            _poly(surf, [mid, apex, right], fog(pal.conifer[1], d))
    else:              # broadleaf: a cluster of foliage with a sunlit side
        for (ox, oy, rr), col in zip(((0.7, 3.5, 1.15), (-0.7, 3.4, 1.2), (0.0, 4.2, 1.3), (-0.45, 4.45, 0.75)), pal.leaf):
            cx, cy = cam.project(d, lat + ox * size, oy * size)
            r = max(int(rr * size * FOCAL / d), 1)
            if cx + r < 0 or cx - r > W or cy + r < 0 or cy - r > H or r > 3000:
                continue
            c = fog(col, d)
            gfxdraw.filled_circle(surf, int(cx), int(cy), r, c)
            gfxdraw.aacircle(surf, int(cx), int(cy), r, c)


def _draw_lamp(surf, cam, fog, pal, d, lat, arm, height=7.3, glow=0.0, pool=0.0):
    """A lamp post at lat with an arm reaching `arm` metres (signed) over the road."""
    p = cam.project_near
    col = fog(pal.lamp, d)
    _poly(surf, [p(d, lat - 0.12, 0), p(d, lat + 0.12, 0), p(d, lat + 0.12, 0.9), p(d, lat - 0.12, 0.9)], col)
    _poly(surf, [p(d, lat - 0.07, 0.9), p(d, lat + 0.07, 0.9), p(d, lat + 0.06, height), p(d, lat - 0.06, height)],
          fog(pal.lamp * 1.25, d))
    width = max(1, int(0.1 * FOCAL / max(d, 0.05)))
    a, b, c = p(d, lat, height - 0.1), p(d, lat + arm * 0.3, height + 0.3), p(d, lat + arm, height + 0.3)
    if max(abs(a[0]), abs(c[0]), abs(a[1])) < PAD:
        pygame.draw.line(surf, col, a, b, width)
        pygame.draw.line(surf, col, b, c, width)
    hx = lat + arm * 0.95
    head = [p(d, hx - 0.35, height + 0.15), p(d, hx + 0.35, height + 0.15), p(d, hx + 0.35, height + 0.3),
            p(d, hx - 0.35, height + 0.3)]
    _poly(surf, head, fog(pal.lamp_head, d) if not pal.night else (255, 236, 190))
    if glow > 0.05:
        x, y = p(d, hx, height + 0.1)
        _glow(surf, x, y, 1.6 * FOCAL / max(d, 0.5), glow, (255, 214, 150))
    if pool > 0.05 and d > 2.0:      # the pool of light the lamp casts on the road
        x, y = cam.project(d, hx, 0.0)
        rx = 7.0 * FOCAL / d
        _glow(surf, x, y, rx, pool, (120, 96, 60), ry=max(rx * CAM_HEIGHT / d, 2))


def _draw_building(surf, cam, fog, pal, d0, d1, side, front, depth, floors, colour, shop, seed):
    """A city building: a front with windows between piers, a shopfront and an end wall."""
    near, far = max(d0, 0.6), d1
    height = floors * FLOOR + 1.0
    lat_f, lat_b = side * front, side * (front + depth)
    col = cam.column
    cn, cf = col(near, lat_f), col(far, lat_f)
    mid = 0.5 * (near + far)
    sun = 1.0 if pal.night else (0.84 if side < 0 else 0.6)
    wall_rgb = colour * sun
    wall = fog(wall_rgb, mid)
    _poly(surf, _quad(cn, cf, 0, height), wall)
    if near < 130:
        lit_shop = pal.shop * (0.9 if pal.night else 0.75)
        _poly(surf, _quad(cn, cf, 0.3, 2.9), fog(lit_shop if shop else pal.window * 0.55, mid))
        _poly(surf, _quad(cn, cf, 2.9, 3.2), fog(wall_rgb * 0.7, mid), aa=False)
        rng = np.random.default_rng(seed)
        for k in range(1, floors):
            if pal.night:
                glass = pal.window_lit * rng.uniform(0.45, 0.85) if rng.random() < 0.55 else pal.window
                _poly(surf, _quad(cn, cf, k * FLOOR + 0.9, k * FLOOR + 2.3), fog(glass, mid), aa=False)
            elif near < 50:
                _poly(surf, _quad(cn, cf, k * FLOOR + 0.9, k * FLOOR + 1.6), fog(pal.window * 0.8, mid), aa=False)
                _poly(surf, _quad(cn, cf, k * FLOOR + 1.6, k * FLOOR + 2.3),
                      fog(np.minimum(pal.window * 1.25, 255), mid), aa=False)
            else:
                _poly(surf, _quad(cn, cf, k * FLOOR + 0.9, k * FLOOR + 2.3), fog(pal.window, mid), aa=False)
        if floors > 1 and near < 60:
            z = d0 + 2.0
            end = min(far - 1.0, 60.0)
            while z < end:
                if z > near:
                    _poly(surf, _quad(col(z, lat_f), col(z + 0.8, lat_f), FLOOR, height), wall, aa=False)
                z += 2.6
        _poly(surf, _quad(cn, cf, height - 0.5, height), fog(np.minimum(wall_rgb * 1.18, 255), mid))
    if d0 >= 0.6:
        ce, cb = col(d0, lat_f), col(d0, lat_b)
        _poly(surf, _quad(ce, cb, 0, height), fog(colour * (1.0 if pal.night else 0.94), d0))
        if d0 < 130 and floors > 1:
            ci, co = col(d0, lat_f + side * 1.2), col(d0, lat_b - side * 1.2)
            for k in range(1, floors):
                _poly(surf, _quad(ci, co, k * FLOOR + 0.9, k * FLOOR + 2.3),
                      fog(pal.window_lit * 0.6 if pal.night and (k + seed) % 3 == 0 else pal.window, d0), aa=False)


def _draw_house(surf, cam, fog, pal, d0, d1, side, front, depth, floors, colour, roof_colour, seed):
    """A suburban house: walls, windows, a door, a pitched roof and a hedge in front."""
    near, far = max(d0, 0.6), d1
    wall_h = floors * 2.8
    ridge_h = wall_h + 2.6
    lat_f, lat_b = side * front, side * (front + depth)
    col = cam.column
    cn, cf = col(near, lat_f), col(far, lat_f)
    mid = 0.5 * (near + far)
    sun = 1.0 if pal.night else (0.86 if side < 0 else 0.64)
    # Roof slope facing the road: from the front eave up to the ridge (half the depth back)
    ridge_lat = side * (front + depth / 2)
    p = cam.project
    roof = [p(near, lat_f - side * 0.4, wall_h), p(far, lat_f - side * 0.4, wall_h), p(far, ridge_lat, ridge_h),
            p(near, ridge_lat, ridge_h)]
    _poly(surf, _quad(cn, cf, 0, wall_h), fog(colour * sun, mid))
    _poly(surf, roof, fog(roof_colour * (0.9 if side < 0 else 0.75), mid))
    if near < 90:
        rng = np.random.default_rng(seed)
        span = far - near
        for f in range(floors):
            for i in range(max(2, int(span / 4))):
                z = d0 + 1.5 + i * 4.0
                if z <= near or z + 1.4 >= far:
                    continue
                c0, c1 = col(z, lat_f), col(z + 1.4, lat_f)
                lit = pal.night and rng.random() < 0.6
                _poly(surf, _quad(c0, c1, f * 2.8 + 1.0, f * 2.8 + 2.2),
                      fog(pal.window_lit * 0.8 if lit else pal.window, mid), aa=False)
        zd = d0 + span / 2
        if near < zd < far - 1:
            _poly(surf, _quad(col(zd, lat_f), col(zd + 1.0, lat_f), 0, 2.1), fog(roof_colour * 0.7, mid), aa=False)
    if d0 >= 0.6:     # gable end facing us
        ce, cb = col(d0, lat_f), col(d0, lat_b)
        _poly(surf, _quad(ce, cb, 0, wall_h), fog(colour * (1.0 if pal.night else 0.94), d0))
        gable = [p(d0, lat_f, wall_h), p(d0, lat_b, wall_h), p(d0, ridge_lat, ridge_h)]
        _poly(surf, gable, fog(colour * 0.98, d0))
    # A hedge along the front of the garden, between the house and the road
    hedge_lat = side * (ROAD_HALF + KERB_W + 2.6)
    hn, hf = col(near, hedge_lat), col(far, hedge_lat)
    _poly(surf, _quad(hn, hf, 0, 1.0), fog(pal.hedge * (1.0 if side < 0 else 0.85), mid))


def _rail(surf, cam, fog, pal, d0, d1, lat, post):
    if post:
        x0, y0 = cam.project(d0, lat - 0.06, 0)
        x1, y1 = cam.project(d0, lat + 0.06, 0.74)
        _poly(surf, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], fog(pal.rail_post, d0))
    a, b = cam.project(d0, lat, 0.5), cam.project(d1, lat, 0.5)
    c, e = cam.project(d1, lat, 0.78), cam.project(d0, lat, 0.78)
    _poly(surf, [a, b, c, e], fog(pal.rail * (1.0 if lat < 0 else 0.86), d0))


def _median(surf, cam, fog, pal, d0, d1):
    """The concrete barrier between the two directions on the highway."""
    for lat, shade in ((-0.3, 0.9), (0.3, 0.7)):
        a, b = cam.project(d0, lat, 0.0), cam.project(d1, lat, 0.0)
        c, e = cam.project(d1, lat * 0.5, 0.85), cam.project(d0, lat * 0.5, 0.85)
        _poly(surf, [a, b, c, e], fog(pal.barrier * shade, d0))
    top = [cam.project(d0, -0.15, 0.85), cam.project(d0, 0.15, 0.85), cam.project(d1, 0.15, 0.85),
           cam.project(d1, -0.15, 0.85)]
    _poly(surf, top, fog(np.minimum(pal.barrier * 1.1, 255), d0))


def _gantry(surf, cam, fog, pal, d):
    """An overhead sign gantry across your side of the highway."""
    p = cam.project_near
    for lat in (-HIGHWAY_RAIL, 0.0):          # one post beyond the shoulder, one on the centre barrier
        _poly(surf, [p(d, lat - 0.18, 0), p(d, lat + 0.18, 0), p(d, lat + 0.18, 7.0), p(d, lat - 0.18, 7.0)],
              fog(pal.gantry, d))
    _poly(surf, [p(d, -HIGHWAY_RAIL, 6.4), p(d, 0.0, 6.4), p(d, 0.0, 7.0), p(d, -HIGHWAY_RAIL, 7.0)], fog(pal.gantry, d))
    for lat in (-5.4, -2.2):
        _poly(surf, [p(d, lat - 1.3, 4.9), p(d, lat + 1.3, 4.9), p(d, lat + 1.3, 6.4), p(d, lat - 1.3, 6.4)],
              fog(pal.sign, d))
        _poly(surf, [p(d, lat - 0.9, 5.5), p(d, lat + 0.9, 5.5), p(d, lat + 0.9, 5.7), p(d, lat - 0.9, 5.7)],
              fog(C(230, 232, 226) * (0.6 if pal.night else 1), d), aa=False)


# ----- the frame -----------------------------------------------------------------------

def render(track, car, weather, t=0.0, traffic=None, palette=None):
    """Draw the chase-camera view (W x H). The network sees it shrunk by ai_view."""
    pal = palette if palette is not None else palette_for(track.env, weather)
    kind = "city" if track.env == "night" else track.env
    cam = Camera(track, car)
    fog = _Fog(weather, pal)
    surf = pygame.Surface((W, H))
    sky = _sky(cam, kind, weather, pal)
    if sky.dtype != np.uint8:
        sky = np.clip(sky, 0, 255).astype(np.uint8)
    pygame.surfarray.blit_array(surf.subsurface((0, 0, W, HORIZON)), sky.transpose(1, 0, 2))
    ground = pygame.Surface((GW, GH))
    pygame.surfarray.blit_array(ground, np.clip(_ground(cam, kind, weather, pal), 0, 255).astype(np.uint8).transpose(1, 0, 2))
    surf.blit(pygame.transform.smoothscale(ground, (W, H - HORIZON)), (0, HORIZON))

    night = pal.night
    lit = (0.0, 0.35, 0.6)[weather.fog] + (0.25 if weather.rain else 0.0) + (0.8 if night else 0.0)
    if night:   # your headlights light the road ahead
        hx, hy = cam.project(CAM_BACK + 14, car.x, 0.0)
        _glow(surf, hx, hy, 260, 0.9, (150, 140, 110), ry=90)

    items = []
    for table, name in ((track.buildings, "building"), (track.houses, "house")):
        idx, starts, ends = visible_plots(table, track.length, cam.s)
        for j, d0, d1 in zip(idx, starts, ends):
            items.append((min(d1, 170.0), name, (j, d0, d1)))
    trees = track.trees
    d = (trees["s"] - cam.s) % track.length
    for j in np.nonzero((d > 1.2) & (d < 160.0))[0]:
        items.append((d[j], "tree", j))
    if traffic is not None:
        g = (traffic.s - cam.s) % track.length
        for j in np.nonzero((g > CAR_NEAR) & (g < 160.0))[0]:
            items.append((g[j], "car", j))
    if kind in LAMP_STEP or track.env in LAMP_STEP:
        step_ = LAMP_STEP[track.env]
        phase = cam.s % step_
        for k in range(1, int(160 / step_) + 2):
            items.append((step_ * k - phase, "lamp", None))
    if kind in ("highway", "countryside"):
        phase = cam.s % RAIL_STEP
        for k in range(int(110 / RAIL_STEP)):
            d0 = RAIL_STEP * k - phase
            if d0 + RAIL_STEP > 1.0:
                items.append((max(d0, 1.0), "rail", (d0 > 1.0, d0 + RAIL_STEP)))
    if kind == "highway":
        phase = cam.s % 300.0
        for k in range(2):
            items.append((300.0 * k + 180.0 - phase if 300.0 * k + 180.0 - phase > 0.3 else 1e9, "gantry", None))
    items.sort(key=lambda item: -item[0])

    for dist, what, j in items:
        if dist > 1e8:
            continue
        if what == "car":
            on = bool(traffic.oncoming[j])
            draw_car(surf, cam, fog, pal, dist, traffic.x[j], 0.0, pal.traffic[traffic.colour[j] % len(pal.traffic)],
                     kind=int(traffic.kind[j]), lights=lit, oncoming=on)
        elif what == "building":
            b, d0, d1 = j
            tb = track.buildings
            _draw_building(surf, cam, fog, pal, d0, d1, tb["side"][b], tb["front"][b], tb["depth"][b],
                           tb["floors"][b], pal.buildings[tb["colour"][b] % len(pal.buildings)], b % 3 != 0, b)
        elif what == "house":
            b, d0, d1 = j
            th = track.houses
            _draw_house(surf, cam, fog, pal, d0, d1, th["side"][b], th["front"][b], th["depth"][b], th["floors"][b],
                        pal.houses[th["colour"][b] % len(pal.houses)], pal.roofs[th["roof"][b] % len(pal.roofs)], b)
        elif what == "tree":
            _draw_tree(surf, cam, fog, pal, dist, trees["lat"][j], trees["size"][j], int(trees["kind"][j]),
                       pit=kind == "city")
        elif what == "lamp":
            if dist > 0.25:
                glow = lit if night else (0.5 * lit)
                if kind == "highway":
                    for arm in (-2.2, 2.2):
                        _draw_lamp(surf, cam, fog, pal, dist, 0.0, arm, height=10.0, glow=glow,
                                   pool=0.9 if night else 0.0)
                else:
                    for side in (-1, 1):
                        _draw_lamp(surf, cam, fog, pal, dist, side * LAMP_LAT, -side * 1.6, glow=glow,
                                   pool=0.9 if night else 0.0)
        elif what == "rail":
            post, end = j
            rail_lat = HIGHWAY_RAIL if kind == "highway" else RAIL_LAT
            for lat in (-rail_lat, rail_lat):
                _rail(surf, cam, fog, pal, dist, end, lat, post)
            if kind == "highway":
                _median(surf, cam, fog, pal, dist, end)
        elif what == "gantry":
            _gantry(surf, cam, fog, pal, dist)

    # Your car, seen from the chase camera; it leans out of turns
    roll = -0.05 * car.steer * car.v / SPEED
    roof = pal.player_roof
    draw_car(surf, cam, _Fog(Weather(), pal), pal, CAM_BACK, car.x, car.psi - car.cam_psi, pal.player,
             kind=pal.player_kind, brake=car.v < SPEED - 1, roll=roll, lights=lit, roof=roof)

    if weather.rain:
        surf.fill((176, 180, 188), special_flags=pygame.BLEND_MULT)
        drop = int(t * 1750)
        for x, y, b in _RAIN:
            yy = (y + drop) % (H * 2) - H // 2
            c = int((150 + 50 * b) * (0.5 if night else 1))
            pygame.draw.aaline(surf, (c, c, c + 8), (x, yy), (x - 5, yy + 20))
    if weather.tint < 1:
        g = int(255 * weather.tint)
        surf.fill((g, g, g), special_flags=pygame.BLEND_MULT)
    elif weather.tint > 1:
        g = int(90 * (weather.tint - 1))
        surf.fill((g, g, g), special_flags=pygame.BLEND_ADD)
    return surf


_RAY_COLOURS = {0: (150, 160, 175), 1: (46, 91, 255), 2: (90, 190, 255), 3: (242, 104, 60), 4: (255, 180, 60)}


def draw_rays(surf, track, car, dist, kind, attention=None):
    """Draw the LiDAR rays over the view (for people; the network's camera never sees
    them). Hits are coloured by what they hit; with attention, the rays the driving
    network is relying on are drawn brighter."""
    from .sensors import ray_points
    cam = Camera(track, car)
    fwd, lat = ray_points(track, car, dist)
    overlay = pygame.Surface((W, H), pygame.SRCALPHA)
    origin = cam.project(CAM_BACK + 0.5, car.x, 1.0)
    weight = np.ones(len(dist)) if attention is None else attention / max(attention.max(), 1e-6)
    for r in range(len(dist)):
        if fwd[r] < 0.5:
            continue
        end = cam.project(CAM_BACK + fwd[r], lat[r], 0.6)
        colour = _RAY_COLOURS[int(kind[r])]
        alpha = int(40 + 180 * weight[r]) if kind[r] else int(20 + 60 * weight[r])
        pygame.draw.line(overlay, colour + (alpha,), origin, end, 2 if weight[r] > 0.6 else 1)
        if kind[r]:
            pygame.draw.circle(overlay, colour + (min(255, alpha + 40),), (int(end[0]), int(end[1])), 3)
    surf.blit(overlay, (0, 0))


def ai_view(frame):
    """The picture the network sees: the view shrunk 5x to 160 x 80 (an average of each
    5 x 5 block of pixels). Accepts a Surface or an (H, W, 3) array."""
    s = AI_SCALE
    surface = None
    if not isinstance(frame, np.ndarray):
        surface = frame
        frame = pygame.surfarray.pixels3d(surface).transpose(1, 0, 2)
    acc = np.zeros((H // s, W // s, 3), np.uint16)
    for i in range(s):
        for j in range(s):
            acc += frame[i::s, j::s]
    del frame
    if surface is not None:
        del surface
    return (acc // (s * s)).astype(np.uint8)


def frame_array(surf):
    """Surface -> (H, W, 3) uint8 array."""
    return pygame.surfarray.array3d(surf).transpose(1, 0, 2)
