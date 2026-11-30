"""Enhanced graphics for the big driving view (display only).

Draws the same world as world.py (same road, traffic, camera and weather) with more
detail: a lit sky with cumulus clouds over a hazy skyline, buildings with windows,
shopfronts and shadows, textured tarmac and paving, sunlit and shaded faces, soft
shadows, two car body styles with light bars, and glowing tail and street lights.

The network never sees this image. It keeps seeing world.render(), the look it was
trained on, so switching enhanced graphics on or off needs no retraining. The app's
"Input" thumbnail always shows what the network really sees.
"""
import math

import numpy as np
import pygame
from pygame import gfxdraw

from . import world
from .world import (CAM_BACK, CAM_HEIGHT, DS, FLOOR, FOG_LEVELS, FRONT, HAZE, KERB_W, LAMP_LAT, LAMP_STEP,
                    LANE, NEW_LOOK, ROAD_HALF, SPEED, VIEW, Weather, _smooth_noise, skyline, visible_buildings)

# The app's view size, so nothing is scaled; same framing as world.py
SCALE = 808 / world.W
CAM_LIMIT = ROAD_HALF - 0.3     # how far the camera may swing sideways (m)
W, H = 808, 404
HORIZON = round(world.HORIZON * SCALE)
FOCAL = world.FOCAL * SCALE

# Clear late afternoon; the low sun is behind the camera on the left
SKY_TOP = np.array([72, 124, 194], np.float32)
SKY_LOW = np.array([214, 225, 234], np.float32)
SUN_GLOW = np.array([255, 238, 214], np.float32)
CLOUD_LIT = np.array([250, 250, 252], np.float32)
CLOUD_SHADE = np.array([184, 194, 210], np.float32)
FOG_COL = world.FOG_COL
SKYLINE_FAR = np.array([150, 166, 188], np.float32)
SKYLINE_NEAR = np.array([110, 124, 144], np.float32)
ROAD = np.array([62, 64, 69], np.float32)
LINE = np.array([240, 240, 234], np.float32)
KERB = np.array([196, 194, 188], np.float32)
PAVEMENT = np.array([182, 178, 170], np.float32)
PLAZA = np.array([140, 138, 134], np.float32)
GLASS = np.array([24, 30, 40], np.float32)
WINDOW = np.array([96, 124, 156], np.float32)        # glass reflecting the sky
SHOP = np.array([212, 186, 132], np.float32)         # lit shop windows
LAMP = np.array([58, 62, 68], np.float32)
BUILDINGS = np.array([[196, 188, 172], [218, 206, 182], [158, 94, 74], [124, 80, 68],
                      [112, 134, 158], [150, 154, 160], [226, 218, 198]], np.float32)
CAR_COLOURS = np.array([[226, 228, 230], [174, 178, 184], [64, 68, 76], [32, 34, 38],
                        [134, 28, 34], [34, 50, 88], [46, 74, 62], [182, 168, 142]], np.float32)
PLAYER = np.array([148, 26, 34], np.float32)        # deep metallic red
PLAYER_ROOF = np.array([20, 22, 26], np.float32)    # gloss black roof
LIGHT = {"top": 1.12, "rear": 0.94, "left": 0.84, "right": 0.6}   # sun on each face
SHADOW = (0.55, 0.3)          # shadow offset (forward, right) per metre of height

# Ground rows at half resolution, as in world.py
GW, GH = W // 2, (H - HORIZON) // 2
_Z = (CAM_HEIGHT * FOCAL / (2 * np.arange(GH) + 1.0)).astype(np.float32)
_ZC = np.minimum(_Z, VIEW)
_PX = (2 * _Z / FOCAL)[:, None]
_COLS = (np.arange(GW) * 2 + 1 - W / 2).astype(np.float32)
_DETAIL = np.exp(-_Z / 18)[:, None]
_SHEEN = (0.24 * (1 - np.exp(-_Z / 90)))[:, None, None]
_JOINT = np.exp(-_Z / 25)[:, None]
_GROUND_FADE = {level: (1 - np.exp(-(HAZE + dens) * np.minimum(_Z, 220)))[:, None, None]
                for level, dens in FOG_LEVELS.items()}
_PANO_W = round(4096 * SCALE)


def _sky_panorama(rng):
    """Sky, sun glow, cumulus clouds, mountains, hills and a treeline for a full turn."""
    s, width = SCALE, _PANO_W
    rows = np.arange(HORIZON, dtype=np.float32)[:, None]
    cols = np.arange(width, dtype=np.float32)[None, :]
    t = (rows / (HORIZON - 1)) ** 0.8
    img = (SKY_TOP + (SKY_LOW - SKY_TOP) * t[..., None]) * np.ones((1, width, 1), np.float32)
    dx = (cols - width * 0.3 + width / 2) % width - width / 2
    img += (SUN_GLOW - img) * (0.5 * np.exp(-(dx / (650 * s)) ** 2) * t ** 3)[..., None]
    dens = np.zeros((HORIZON, width), np.float32)
    lit = np.zeros((HORIZON, width), np.float32)
    for _ in range(26):
        gx, gy = rng.uniform(0, width), rng.uniform(22, 56) * s
        base = 1 / (1 + np.exp((rows - gy - 3 * s) / (1.5 * s)))      # flat cloud bottoms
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
    img += (CLOUD_SHADE + (CLOUD_LIT - CLOUD_SHADE) * shade[..., None] - img) * cover[..., None]
    for heights, colour, haze in ((skyline(rng, width, 14 * s, 40 * s, (int(18 * s), int(70 * s))), SKYLINE_FAR, 0.5),
                                  (skyline(rng, width, 6 * s, 22 * s, (int(10 * s), int(40 * s)), 0.1),
                                   SKYLINE_NEAR, 0.3)):
        top = HORIZON - heights[None, :]
        cover = np.clip(rows - top + 0.5, 0, 1)
        lit = 1.0 + 0.08 * np.sin(np.floor(cols / (9 * s)) * 1.7)      # facades catch the light unevenly
        col = (colour * lit[..., None]) * (1 - haze) + SKY_LOW * haze
        img += (col - img) * cover[..., None]
    return img


_rng = np.random.default_rng(7)
_TEX = _smooth_noise(_rng, 256, 1.2)
_PATCH = _smooth_noise(_rng, 256, 5.0)
_PANO = _PANO8 = None               # built on first use (about half a second)
_RAIN = [(int(_rng.integers(0, W)), int(_rng.integers(0, H * 2)), float(_rng.uniform(0.6, 1.0))) for _ in range(280)]


class _Camera(world._Camera):
    def __init__(self, track, car):
        super().__init__(track, car)
        # The camera hangs 7 m behind the car, so when the car points sharply sideways it
        # swings out over the pavement and flies through lamps and trees. Keep it above the
        # road. (Display only: the network's own view keeps the camera it was trained with.)
        self.x = min(max(self.x, -CAM_LIMIT), CAM_LIMIT)

    def project(self, d, lat, y):
        d = max(d, 0.6)
        k = d / DS
        i = min(int(k), len(self._bend_list) - 2)
        b0 = self._bend_list[i]
        bend = b0 + (self._bend_list[i + 1] - b0) * (k - i)
        scale = FOCAL / d
        return W / 2 + (bend + lat - self.x - self.psi * d) * scale, HORIZON + (CAM_HEIGHT - y) * scale

    def project_near(self, d, lat, y):
        """Like project, but without the 0.6 m floor, for thin things passing right
        beside the camera: they slide off the edge of the screen instead of vanishing."""
        k = d / DS
        i = min(int(k), len(self._bend_list) - 2)
        b0 = self._bend_list[i]
        scale = FOCAL / d
        return W / 2 + (b0 + (self._bend_list[i + 1] - b0) * (k - i) + lat - self.x - self.psi * d) * scale,             HORIZON + (CAM_HEIGHT - y) * scale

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


class _Palette:
    """Colours for this frame: the enhanced palette, or the New look's colours."""

    def __init__(self, look):
        if look:
            st = NEW_LOOK
            self.road, self.line, self.kerb, self.pavement, self.plaza = st.road, st.line, st.kerb, st.pavement, st.plaza
            self.buildings, self.window, self.lamp = st.buildings, st.window * 1.6, st.lamp
            self.sky, self.foliage = st.sky, st.foliage
            self.player, self.roof, self.traffic = st.player, None, st.traffic
        else:
            self.road, self.line, self.kerb, self.pavement, self.plaza = ROAD, LINE, KERB, PAVEMENT, PLAZA
            self.buildings, self.window, self.lamp = BUILDINGS, WINDOW, LAMP
            self.sky = self.foliage = None
            self.player, self.roof, self.traffic = PLAYER, PLAYER_ROOF, CAR_COLOURS


def _fogged(col, dist, weather):
    f = 1 - math.exp(-(HAZE + FOG_LEVELS[weather.fog]) * dist)
    fog = SKY_LOW if weather.fog == 0 else FOG_COL
    return tuple(min(255, max(0, int(c * (1 - f) + g * f))) for c, g in zip(col, fog))


def _coverage(inside):
    """Anti-aliasing: how much of each pixel lies inside an edge (inside = signed metres)."""
    return np.clip(inside / _PX + 0.5, 0, 1)


def _ground(cam, weather, pal):
    """The ground as (GH, GW, 3) colours.

    Every pixel is a weighted mix of a few fixed colours (tarmac, sky sheen, paint, kerb,
    paving, plaza, fog), so the weights are computed as 2D arrays and mixed with one
    matrix multiply instead of many full-colour passes.
    """
    centre = (np.interp(_ZC, world._D, cam.bend) - cam.x - cam.psi * _ZC).astype(np.float32)
    lat = _COLS[None, :] * _PX - centre[:, None]
    alat = np.abs(lat)
    ws = (cam.s + _Z).astype(np.float32)[:, None]
    u = (lat * 7).astype(np.int32) & 255
    v = (ws * 7).astype(np.int32) & 255
    noise = _TEX[v, u] * _DETAIL
    grain = _TEX[(v * 3) & 255, (u * 3) & 255] * _DETAIL

    tarmac = _coverage(ROAD_HALF - alat)
    kerb = _coverage(ROAD_HALF + KERB_W - alat)
    paving = _coverage(FRONT - alat)
    joints = _coverage(np.abs(((alat - ROAD_HALF) % 1.2) - 0.6) - 0.56) * _JOINT
    if weather.faded:
        paint = np.zeros_like(alat)
    else:
        dash = (ws % 12) < 4.0
        paint = np.maximum(_coverage(0.07 - np.abs(alat - (ROAD_HALF - 0.35))), _coverage(0.06 - alat) * dash)
    fade = _GROUND_FADE[weather.fog][:, :, 0]
    keep = 1 - fade
    on_paint = paint * keep
    on_road = tarmac * (1 - paint) * keep
    off_road = (1 - tarmac) * keep
    on_kerb = off_road * kerb
    on_paving = off_road * (1 - kerb) * paving
    on_plaza = off_road * (1 - kerb) * (1 - paving)
    wear = np.exp(-(alat - (LANE - 0.75)) ** 2 / 0.05) + np.exp(-(alat - (LANE + 0.75)) ** 2 / 0.05)
    gutter = np.exp(-(alat - (ROAD_HALF - 0.12)) ** 2 / 0.01)
    sheen = _SHEEN[:, :, 0]
    road_shade = on_road * (1 + 0.035 * noise + 0.03 * grain) * (1 - 0.08 * wear - 0.2 * gutter)
    weights = np.stack([
        road_shade * (1 - sheen),                                          # tarmac
        on_road * sheen,                                                   # far tarmac reflects the sky
        on_paint,                                                          # lines
        on_kerb * (1 + 0.03 * noise),                                      # kerb stones
        on_paving * (1 + 0.04 * noise + 0.02 * grain) * (1 - 0.14 * joints),
        on_plaza * (1 + 0.06 * noise),
        np.broadcast_to(fade, alat.shape),                                 # haze and fog
    ], axis=-1)
    colours = np.stack([pal.road, SKY_LOW * 0.6, pal.line, pal.kerb, pal.pavement, pal.plaza,
                        SKY_LOW if weather.fog == 0 else FOG_COL]).astype(np.float32)
    return weights @ colours


def _sky(cam, weather, pal):
    global _PANO, _PANO8
    if _PANO is None:
        _PANO = _sky_panorama(np.random.default_rng(11))
        _PANO8 = np.clip(_PANO, 0, 255).astype(np.uint8)
    start = int(cam.turn * 220 * SCALE) % _PANO_W
    cols = np.arange(start, start + W) % _PANO_W
    if pal.sky is None and weather.fog == 0:
        return _PANO8[:, cols]
    img = _PANO[:, cols]
    if pal.sky is not None:
        img = np.minimum(img * pal.sky, 255)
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


def _hull(surf, cam, d, lat, yaw, z0, z1, w, y0, y1, faces, weather, tw=None, z0t=None, z1t=None, roll=0.0):
    """A tapered box: rear/front edges z0/z1 (top edges z0t/z1t, so faces can slope),
    half-widths w (bottom) and tw (top), heights y0..y1. Each face is lit by the sun."""
    tw = w if tw is None else tw
    z0t = z0 if z0t is None else z0t
    z1t = z1 if z1t is None else z1t

    def p(z, x, y):
        return cam.project(d + z, lat + x + z * yaw, y)

    rl, rr = p(z0, -w, y0), p(z0, w, y0)
    tl0, tr0 = p(z0t, roll - tw, y1), p(z0t, roll + tw, y1)
    side = faces.get("side")
    if side is not None:
        if rl[0] > W / 2:
            _poly(surf, [rl, p(z1, -w, y0), p(z1t, roll - tw, y1), tl0], _fogged(side * LIGHT["left"], d, weather))
        if rr[0] < W / 2:
            _poly(surf, [rr, p(z1, w, y0), p(z1t, roll + tw, y1), tr0], _fogged(side * LIGHT["right"], d, weather))
    top = faces.get("top")
    if top is not None and y1 < CAM_HEIGHT:
        _poly(surf, [tl0, tr0, p(z1t, roll + tw, y1), p(z1t, roll - tw, y1)],
              _fogged(np.minimum(top * LIGHT["top"], 255), d, weather))
    rear = faces.get("rear")
    if rear is not None:
        _poly(surf, [rl, rr, tr0, tl0], _fogged(rear * LIGHT["rear"], d, weather))


def _shadow(surf, cam, d, lat, yaw, half_len, half_w, alpha, height=1.0):
    """A soft shadow, stretched forward and right by the low sun, in three layers."""
    fwd, right = SHADOW[0] * height, SHADOW[1] * height
    for grow, a in ((0.4, 0.3), (0.18, 0.35), (0.0, 0.35)):
        z0, z1 = -half_len + 0.15, half_len + fwd + grow
        x0, x1 = -half_w + 0.1 - 0.3 * grow, half_w + right + grow
        pts = [cam.project(d + dz, lat + lx + dz * yaw, 0.0) for dz, lx in ((z0, x0), (z0, x1), (z1, x1), (z1, x0))]
        _poly(surf, pts, (14, 20, 26, int(alpha * a)))


_GLOW = {}


def _glow(surf, x, y, radius, strength, colour=(255, 70, 50)):
    """Add a soft halo of light (tail lights, street lights) centred at x, y."""
    r = max(int(radius), 2)
    key = (r, int(strength * 8), colour)
    img = _GLOW.get(key)
    if img is None:
        g = np.linspace(-1, 1, 2 * r)
        fall = np.clip(1 - np.hypot(*np.meshgrid(g, g * 1.8)), 0, 1) ** 2 * min(strength, 1.0)
        img = pygame.Surface((2 * r, 2 * r))
        pygame.surfarray.blit_array(img, (fall[..., None] * colour).astype(np.uint8).transpose(1, 0, 2))
        if len(_GLOW) > 400:
            _GLOW.clear()
        _GLOW[key] = img
    surf.blit(img, (int(x) - r, int(y) - r), special_flags=pygame.BLEND_RGB_ADD)


# ----- cars: rounded outlines extruded upwards, instead of boxes ---------------------
# A car part is a horizontal outline (seen from above, rounded corners) extruded from one
# height to another; the top outline can be smaller and shifted, so the body tapers and
# the glass slopes. Only faces turned towards the camera are drawn, each lit by how
# directly it faces the low sun.

SUN = (-0.6, -0.8)          # direction towards the sun in (x, z): left and behind


def outline(rear, front, w, r_rear, r_front, k=3):
    """Points (z, x) of a rounded rectangle, counter-clockwise seen from above, starting
    at the rear-left corner. Each corner is an arc of k points."""
    pts = []
    for (cz, cx, r, a0) in ((-rear + r_rear, -w + r_rear, r_rear, 180), (-rear + r_rear, w - r_rear, r_rear, 270),
                            (front - r_front, w - r_front, r_front, 0), (front - r_front, -w + r_front, r_front, 90)):
        for i in range(k):
            a = math.radians(a0 + 90 * i / (k - 1))
            pts.append((cz + r * math.sin(a), cx + r * math.cos(a)))
    return pts


def _area(q):
    return sum(q[i][0] * q[(i + 1) % len(q)][1] - q[(i + 1) % len(q)][0] * q[i][1] for i in range(len(q)))


def solid(surf, cam, d, lat, yaw, bottom, top, y0, y1, side_col, top_col, weather, roll=0.0, rear_col=None):
    """Extrude outline `bottom` at height y0 to outline `top` at y1. Returns the screen
    quads of the faces that were drawn, keyed by face index."""
    def p(z, x, y):
        return cam.project(d + z, lat + x + z * yaw, y)

    b = [p(z, x, y0) for z, x in bottom]
    t = [p(z, x + roll, y1) for z, x in top]
    n, drawn = len(bottom), {}
    for i in range(n):
        j = (i + 1) % n
        quad = [b[i], b[j], t[j], t[i]]
        if _area(quad) >= 0:          # facing away from the camera
            continue
        dz, dx = bottom[j][0] - bottom[i][0], bottom[j][1] - bottom[i][1]
        norm = math.hypot(dz, dx) or 1.0
        nx, nz = dz / norm, -dx / norm                     # outward normal in (x, z)
        sun = max(0.0, nx * SUN[0] + nz * SUN[1])
        base = rear_col if (rear_col is not None and nz < -0.9) else side_col
        _poly(surf, quad, _fogged(np.minimum(base * (0.58 + 0.42 * sun), 255), d, weather))
        drawn[i] = quad
    if top_col is not None and y1 < CAM_HEIGHT:
        _poly(surf, t, _fogged(np.minimum(top_col * 1.1, 255), d, weather))
    return drawn


def band(surf, cam, d, lat, yaw, shape, y0, y1, ya, yb, faces, col, weather, roll=0.0, inset=0.0):
    """Paint a horizontal band (lights, trim) between heights ya and yb on faces of a solid."""
    bottom, top = shape

    def at(i, y):
        f = (y - y0) / (y1 - y0)
        (zb, xb), (zt, xt) = bottom[i], top[i]
        z, x = zb + (zt - zb) * f, xb + (xt - xb) * f + roll * f
        z -= 0.01 * (1 if z < 0 else -1)
        return cam.project(d + z, lat + x + z * yaw, y)

    n = len(bottom)
    for i in faces:
        j = (i + 1) % n
        quad = [at(i, ya), at(j, ya), at(j, yb), at(i, yb)]
        if _area(quad) < 0:
            _poly(surf, quad, _fogged(col, d, weather))


def wheel(surf, cam, d, lat, yaw, z, x, weather, radius=0.34):
    """A wheel seen from the side: tyre, arch shadow and a silver rim, as 3D discs."""
    def disc(r, y_c, col, half=False):
        a_range = range(0, 9) if half else range(0, 16)
        step = math.pi / 8 if half else math.pi / 8
        pts = [cam.project(d + z + r * math.cos(a * step), lat + x + (z + r * math.cos(a * step)) * yaw,
                           y_c + r * math.sin(a * step)) for a in a_range]
        if len(pts) >= 3:
            _poly(surf, pts, _fogged(col, d, weather))
    disc(radius + 0.08, radius, np.array([22, 22, 24.0]), half=True)      # wheel arch
    disc(radius, radius, np.array([28, 28, 30.0]))                       # tyre
    disc(radius * 0.6, radius, np.array([168, 172, 178.0]))              # rim
    disc(radius * 0.22, radius, np.array([96, 100, 106.0]))              # hub


# Proportions of the two body styles
STYLES = {
    0: dict(body=(0.26, 0.6, 0.82), w=0.93, rear=2.12, front=2.15, cab=(-1.4, 0.95, -0.5, 0.18, 1.32, 0.62)),   # saloon
    1: dict(body=(0.34, 0.72, 1.0), w=0.96, rear=2.1, front=2.1, cab=(-1.95, 1.05, -1.75, 0.45, 1.72, 0.8)),     # SUV
}


_SHAPES = {}
# Face numbers of an outline with k points per corner: the rear corners, the rear, the flanks
_FACES = {3: dict(corners=[0, 1, 3, 4], rear=2, flanks={5: 1, 11: -1}),
          2: dict(corners=[0, 2], rear=1, flanks={3: 1, 7: -1})}
FAR = 32.0          # beyond this, cars are small: fewer corner points, no small details


def _shapes(kind, k):
    """The outlines of a body style, made once (k points per rounded corner)."""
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


def _draw_car(surf, cam, d, lat, yaw, colour, weather, brake=False, kind=0, roll=0.0, lights=0.0, roof=None):
    st = STYLES[kind]
    y0, ym, y1 = st["body"]
    w, rear = st["w"], st["rear"]
    near = d < FAR
    k = 3 if near else 2
    sh, faces = _shapes(kind, k), _FACES[k]
    lower, upper = sh["lower"], sh["upper"]
    _shadow(surf, cam, d, lat, yaw, 2.2, 1.0, 120, height=y1)

    if near:
        # Tyres showing below the body, seen from behind
        for dz in (-1.35, 1.35):
            for s in (-1, 1):
                _hull(surf, cam, d + dz, lat + s * (w - 0.17) + dz * yaw, yaw, -0.32, 0.32, 0.14, 0.0, y0 + 0.12,
                      {"rear": np.array([24, 24, 26.0])}, weather)
        solid(surf, cam, d, lat, yaw, sh["skirt"], sh["skirt"], y0 - 0.1, y0, np.array([30, 32, 36.0]), None, weather)
    drawn_low = solid(surf, cam, d, lat, yaw, lower, lower, y0, ym, colour, None, weather, roll=0.0)
    solid(surf, cam, d, lat, yaw, lower, upper, ym, y1, colour, colour, weather, roll=roll)

    h = ym - y0
    if near:
        # Wheels on the side we can see (cars beside us)
        for face, s in faces["flanks"].items():
            if face in drawn_low:
                for dz in (-1.35, 1.35):
                    wheel(surf, cam, d, lat, yaw, dz, s * (w + 0.01), weather)
        # Black bumper strip across the rear corners and the rear
        band(surf, cam, d, lat, yaw, (lower, lower), y0, ym, y0, y0 + 0.3 * h,
             faces["corners"] + [faces["rear"]], np.array([34, 36, 40.0]), weather)
    bright = np.array([255, 62, 52.0]) if brake else np.array([182, 26, 32.0])
    band(surf, cam, d, lat, yaw, (lower, upper), ym, y1, ym + 0.25 * (y1 - ym), ym + 0.75 * (y1 - ym),
         [faces["rear"]], np.array([96, 14, 20.0]), weather, roll=roll)          # light bar across the back
    band(surf, cam, d, lat, yaw, (lower, upper), ym, y1, ym + 0.15 * (y1 - ym), ym + 0.85 * (y1 - ym),
         faces["corners"], bright, weather, roll=roll)                          # lamps round the corners

    def p(z, x, y):
        return cam.project(d + z, lat + x + z * yaw, y)

    if near:
        plate = [p(-rear - 0.01, -0.21, y0 + 0.38 * h), p(-rear - 0.01, 0.21, y0 + 0.38 * h),
                 p(-rear - 0.01, 0.21, y0 + 0.75 * h), p(-rear - 0.01, -0.21, y0 + 0.75 * h)]
        _poly(surf, plate, _fogged(np.array([222, 222, 216.0]), d, weather))

    # Cabin: glass on every side, sloping front and rear, roof in body colour (or black)
    cy1 = st["cab"][4]
    glass = GLASS * 0.85 + colour * 0.15
    cr = roll * 1.6
    solid(surf, cam, d, lat, yaw, sh["cab_bottom"], sh["cab_top"], y1, cy1, glass,
          colour if roof is None else roof, weather, roll=cr)
    if near:
        band(surf, cam, d, lat, yaw, (sh["cab_bottom"], sh["cab_top"]), y1, cy1, y1 + 0.55 * (cy1 - y1),
             y1 + 0.9 * (cy1 - y1), [faces["rear"]], glass + (SKY_LOW - glass) * 0.35, weather, roll=cr)

    glow = (1.0 if brake else 0.0) + lights
    if glow > 0.05:
        for s in (-1, 1):
            x, y = p(-rear, s * (w - 0.3), ym + 0.5 * (y1 - ym))
            _glow(surf, x, y, 0.9 * FOCAL / d, glow)


def _leaf(colour, foliage):
    return colour if foliage is None else np.minimum(colour * foliage, 255)


def _draw_tree(surf, cam, d, lat, size, weather, foliage):
    """A street tree in its pit: trunk and a cluster of foliage with a sunlit side."""
    _shadow(surf, cam, d, lat, 0, 0.9 * size, 1.1 * size, 80, height=2.0 * size)
    pit = [cam.project(d + dz, lat + lx, 0.0) for dz, lx in ((-0.6, -0.6), (-0.6, 0.6), (0.6, 0.6), (0.6, -0.6))]
    _poly(surf, pit, _fogged(np.array([92, 80, 66.0]), d, weather))
    bx0, by0 = cam.project(d, lat - 0.13 * size, 0)
    bx1, by1 = cam.project(d, lat + 0.13 * size, 2.4 * size)
    _poly(surf, [(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1)], _fogged(np.array([84, 66, 50.0]), d, weather))
    for ox, oy, rr, col in ((0.7, 3.5, 1.15, (44, 64, 42)), (-0.7, 3.4, 1.2, (58, 82, 50)),
                            (0.0, 4.2, 1.3, (66, 92, 56)), (-0.45, 4.45, 0.75, (88, 116, 66))):
        cx, cy = cam.project(d, lat + ox * size, oy * size)
        r = max(int(rr * size * FOCAL / d), 1)
        c = _fogged(_leaf(np.array(col, np.float32), foliage), d, weather)
        gfxdraw.filled_circle(surf, int(cx), int(cy), r, c)
        gfxdraw.aacircle(surf, int(cx), int(cy), r, c)


def _draw_lamp(surf, cam, d, side, weather, pal, glow):
    """A street lamp: a pole with a base, an arm over the road and a lamp head."""
    lat = side * LAMP_LAT
    col = _fogged(pal.lamp, d, weather)
    p = cam.project_near
    _poly(surf, [p(d, lat - 0.12, 0), p(d, lat + 0.12, 0), p(d, lat + 0.12, 0.9), p(d, lat - 0.12, 0.9)], col)
    _poly(surf, [p(d, lat - 0.07, 0.9), p(d, lat + 0.07, 0.9), p(d, lat + 0.06, 7.3), p(d, lat - 0.06, 7.3)],
          _fogged(pal.lamp * 1.25, d, weather))
    width = max(1, int(0.1 * FOCAL / d))
    a, b, c = p(d, lat, 7.2), p(d, lat - side * 0.5, 7.6), p(d, lat - side * 1.6, 7.6)
    pygame.draw.line(surf, col, a, b, width)
    pygame.draw.line(surf, col, b, c, width)
    head = [p(d, lat - side * 1.2, 7.45), p(d, lat - side * 1.9, 7.45), p(d, lat - side * 1.9, 7.6),
            p(d, lat - side * 1.2, 7.6)]
    _poly(surf, head, _fogged(np.array([236, 232, 214.0]), d, weather))
    if glow > 0.05:
        hx, hy = p(d, lat - side * 1.55, 7.4)
        _glow(surf, hx, hy, 1.4 * FOCAL / d, glow, (255, 214, 150))


PIERS = 60.0        # window piers are drawn up to this distance


def _draw_building(surf, cam, d0, d1, side, front, depth, floors, colour, weather, pal, shop):
    """A building beside the road: a front with a cornice, glass windows between piers,
    a shopfront on the ground floor and an end wall facing us."""
    near, far = max(d0, 1.0), d1
    height = floors * FLOOR + 1.0
    lat_f, lat_b = side * front, side * (front + depth)
    p, col = cam.project, cam.column
    cn, cf = col(near, lat_f), col(far, lat_f)
    mid = 0.5 * (near + far)
    wall_rgb = colour * (LIGHT["left"] if side < 0 else LIGHT["right"])
    wall = _fogged(wall_rgb, mid, weather)
    _poly(surf, _quad(cn, cf, 0, height), wall)
    if near < 130:
        glass_lo = _fogged(pal.window * 0.8, mid, weather)
        glass_hi = _fogged(np.minimum(pal.window * 1.25, 255), mid, weather)
        _poly(surf, _quad(cn, cf, 0.3, 2.9), _fogged(SHOP * 0.75 if shop else pal.window * 0.55, mid, weather))
        _poly(surf, _quad(cn, cf, 2.9, 3.2), _fogged(wall_rgb * 0.7, mid, weather), aa=False)   # shop fascia
        if near < 50:        # sky reflected in the upper half of each window
            for k in range(1, floors):
                _poly(surf, _quad(cn, cf, k * FLOOR + 0.9, k * FLOOR + 1.6), glass_lo, aa=False)
                _poly(surf, _quad(cn, cf, k * FLOOR + 1.6, k * FLOOR + 2.3), glass_hi, aa=False)
        else:                # far away the two tones blur into one
            glass = _fogged(pal.window, mid, weather)
            for k in range(1, floors):
                _poly(surf, _quad(cn, cf, k * FLOOR + 0.9, k * FLOOR + 2.3), glass, aa=False)
        if floors > 1 and near < PIERS:
            z = d0 + 2.0
            end = min(far - 1.0, PIERS)  # piers beyond this are under a pixel or two apart
            while z < end:
                if z > near:
                    _poly(surf, _quad(col(z, lat_f), col(z + 0.8, lat_f), FLOOR, height), wall, aa=False)
                z += 2.6
        _poly(surf, _quad(cn, cf, height - 0.5, height), _fogged(np.minimum(wall_rgb * 1.18, 255), mid, weather))
    if d0 >= 1.0:     # the end wall facing us, in sunlight
        ce, cb = col(d0, lat_f), col(d0, lat_b)
        _poly(surf, _quad(ce, cb, 0, height), _fogged(colour * LIGHT["rear"], d0, weather))
        if d0 < 130 and floors > 1:
            win = _fogged(pal.window, d0, weather)
            ci, co = col(d0, lat_f + side * 1.2), col(d0, lat_b - side * 1.2)
            for k in range(1, floors):
                _poly(surf, _quad(ci, co, k * FLOOR + 0.9, k * FLOOR + 2.3), win, aa=False)


def render(track, car, weather, t=0.0, traffic=None):
    """The enhanced chase-camera view, 808 x 404."""
    pal = _Palette(weather.look)
    cam = _Camera(track, car)
    surf = pygame.Surface((W, H))
    sky = _sky(cam, weather, pal)
    if sky.dtype != np.uint8:
        sky = np.clip(sky, 0, 255).astype(np.uint8)
    pygame.surfarray.blit_array(surf.subsurface((0, 0, W, HORIZON)), sky.transpose(1, 0, 2))
    ground = pygame.Surface((GW, GH))
    pygame.surfarray.blit_array(ground, np.clip(_ground(cam, weather, pal), 0, 255).astype(np.uint8).transpose(1, 0, 2))
    surf.blit(pygame.transform.smoothscale(ground, (W, H - HORIZON)), (0, HORIZON))

    items = []
    idx, starts, ends = visible_buildings(track, cam.s)
    for j, d0, d1 in zip(idx, starts, ends):
        items.append((min(d1, 170.0), "building", (j, d0, d1)))
    d = (track.tree_s - cam.s) % track.length
    for j in np.nonzero((d > 1.2) & (d < 160.0))[0]:     # nearer than 1.2 m they are off screen
        items.append((d[j], "tree", j))
    if traffic is not None:
        g = (traffic.s - cam.s) % track.length
        for j in np.nonzero((g > 2.5) & (g < 160.0))[0]:
            items.append((g[j], "car", j))
    phase = cam.s % LAMP_STEP
    for k in range(1, int(160 / LAMP_STEP) + 1):
        items.append((LAMP_STEP * k - phase, "lamp", None))
    items.sort(key=lambda item: -item[0])
    tail_lights = (0.0, 0.35, 0.6)[weather.fog] + (0.25 if weather.rain else 0.0)
    street_lights = (0.0, 0.5, 0.8)[weather.fog] + (0.3 if weather.rain else 0.0)
    for dist, kind, j in items:
        if kind == "car":
            colour = pal.traffic[traffic.colour[j] % len(pal.traffic)]
            _draw_car(surf, cam, dist, traffic.x[j], 0.0, colour, weather, kind=int(j * 7 % 10 < 3), lights=tail_lights)
        elif kind == "building":
            b, d0, d1 = j
            colour = pal.buildings[track.b_colour[b] % len(pal.buildings)]
            _draw_building(surf, cam, d0, d1, track.b_side[b], track.b_front[b], track.b_depth[b],
                           track.b_floors[b], colour, weather, pal, shop=b % 3 != 0)
        elif kind == "lamp":
            if dist > 0.25:
                for side in (-1, 1):
                    _draw_lamp(surf, cam, dist, side, weather, pal, street_lights)
        else:
            _draw_tree(surf, cam, dist, track.tree_side[j], track.tree_size[j], weather, pal.foliage)

    roll = -0.05 * car.steer * car.v / SPEED                               # leans out of turns
    _draw_car(surf, cam, CAM_BACK, car.x, car.psi - car.cam_psi, pal.player, Weather(), roof=pal.roof,
              brake=car.v < SPEED - 1, roll=roll, lights=tail_lights)

    if weather.rain:
        surf.fill((176, 180, 188), special_flags=pygame.BLEND_MULT)
        drop = int(t * 1400 * SCALE)
        for x, y, b in _RAIN:
            yy = (y + drop) % (H * 2) - H // 2
            c = int(150 + 50 * b)
            pygame.draw.aaline(surf, (c, c, c + 8), (x, yy), (x - 5, yy + 20))
    if weather.tint < 1:
        g = int(255 * weather.tint)
        surf.fill((g, g, g), special_flags=pygame.BLEND_MULT)
    elif weather.tint > 1:
        g = int(90 * (weather.tint - 1))
        surf.fill((g, g, g), special_flags=pygame.BLEND_ADD)
    return surf
