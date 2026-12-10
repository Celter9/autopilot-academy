"""The "Cobalt & Ember" theme, fonts and the small set of controls the app uses.

Four colours, used the same way everywhere:
    Paper   #F5F6F8   backgrounds
    Ink     #14181F   text and structure
    Cobalt  #2E5BFF   the network: its steering, positive values, activations, learning
    Ember   #F2683C   the expert (or you), negative values, crashes and bad weather
Every other shade is a mix of these four.
"""
import os

import numpy as np
import pygame

PAPER = (245, 246, 248)
INK = (20, 24, 31)
COBALT = (46, 91, 255)
EMBER = (242, 104, 60)
WHITE = (255, 255, 255)


def mix(a, b, t):
    return tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))


BG = PAPER
CARD = WHITE
BORDER = mix(WHITE, INK, 0.12)
GRID = mix(WHITE, INK, 0.05)
TRACK = mix(WHITE, INK, 0.09)
TEXT = INK
MUTED = mix(WHITE, INK, 0.56)
FAINT = mix(WHITE, INK, 0.3)
ACCENT = COBALT                       # the network
ACCENT_SOFT = mix(WHITE, COBALT, 0.45)
EXPERT = EMBER                        # the expert, or you
GOOD = COBALT                         # learning and good results
WARN = mix(EMBER, INK, 0.2)
BAD = EMBER


def _lut(stops):
    stops = np.array(stops, np.float32)
    x = np.linspace(0, len(stops) - 1, 256)
    return np.stack([np.interp(x, np.arange(len(stops)), stops[:, c]) for c in range(3)], 1).astype(np.uint8)


# Activations: white (quiet) to cobalt to ink (strong). Attention: white to ember.
LUT = _lut([WHITE, mix(WHITE, COBALT, 0.3), COBALT, mix(COBALT, INK, 0.55)])
WARM_LUT = _lut([WHITE, mix(WHITE, EMBER, 0.45), EMBER, mix(EMBER, INK, 0.35)])

_FONT_FILES = {False: "segoeui.ttf", True: "seguisb.ttf"}
_fonts = {}
_cache = {}


def font(size, bold=False):
    key = (size, bold)
    if key not in _fonts:
        path = os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts", _FONT_FILES[bold])
        _fonts[key] = pygame.font.Font(path, size) if os.path.exists(path) else pygame.font.SysFont("arial", size, bold)
    return _fonts[key]


def text(surface, msg, pos, size=13, color=TEXT, bold=False, anchor="topleft"):
    key = (msg, size, color, bold)
    img = _cache.get(key)
    if img is None:
        if len(_cache) > 3000:
            _cache.clear()
        img = _cache[key] = font(size, bold).render(msg, True, color)
    rect = img.get_rect(**{anchor: pos})
    surface.blit(img, rect)
    return rect


def card(surface, rect, title=None, note=None):
    pygame.draw.rect(surface, CARD, rect, border_radius=10)
    pygame.draw.rect(surface, BORDER, rect, width=1, border_radius=10)
    if title:
        r = text(surface, title, (rect[0] + 16, rect[1] + 12), 13, TEXT, bold=True)
        if note:
            text(surface, note, (r.right + 10, rect[1] + 13), 12, MUTED)


def image_surface(rgb):
    rgb = np.ascontiguousarray(rgb, np.uint8)
    return pygame.image.frombuffer(rgb.tobytes(), (rgb.shape[1], rgb.shape[0]), "RGB")


def heat_surface(values, size, lut=LUT):
    """0..1 values -> colour-mapped surface scaled to `size`."""
    rgb = lut[np.clip(values * 255, 0, 255).astype(np.uint8)]
    return pygame.transform.smoothscale(image_surface(rgb), size)


def glow_surface(values, size):
    """0..1 values -> warm overlay, see-through where values are low."""
    v = np.clip(values, 0, 1)
    rgba = np.ascontiguousarray(np.concatenate([WARM_LUT[(v * 255).astype(np.uint8)],
                                                (v ** 0.8 * 200).astype(np.uint8)[..., None]], axis=-1))
    surf = pygame.image.frombuffer(rgba.tobytes(), (rgba.shape[1], rgba.shape[0]), "RGBA")
    return pygame.transform.smoothscale(surf.convert_alpha(), size)


def framed(surface, img, pos):
    surface.blit(img, pos)
    pygame.draw.rect(surface, BORDER, (*pos, *img.get_size()), width=1)


def meter(surface, rect, value, color, centre=False):
    """Thin horizontal meter. centre=True draws -1..1 from the middle."""
    x, y, w, h = rect
    pygame.draw.rect(surface, TRACK, rect, border_radius=h // 2)
    if centre:
        mid = x + w // 2
        end = mid + int(np.clip(value, -1, 1) * (w // 2))
        pygame.draw.rect(surface, color, (min(mid, end), y, max(abs(end - mid), 2), h), border_radius=h // 2)
    else:
        pygame.draw.rect(surface, color, (x, y, max(int(np.clip(value, 0, 1) * w), 2), h), border_radius=h // 2)


def label_box(surface, msg, pos, anchor="topleft", fg=WHITE, bg=INK + (178,)):
    """A small dark translucent label for drawing over the driving view."""
    img = font(12, True).render(msg, True, fg)
    rect = img.get_rect().inflate(16, 8)
    setattr(rect, anchor, pos)
    box = pygame.Surface(rect.size, pygame.SRCALPHA)
    pygame.draw.rect(box, bg, box.get_rect(), border_radius=5)
    surface.blit(box, rect)
    surface.blit(img, img.get_rect(center=rect.center))
    return rect


class Segmented:
    """A row of mutually exclusive options, like a tab bar."""

    def __init__(self, rect, options, labels=None, size=13):
        self.rect = pygame.Rect(rect)
        self.options = list(options)
        self.labels = labels or {o: str(o) for o in options}
        self.size = size
        self.selected = None
        self.enabled = set(options)
        w = self.rect.width / len(self.options)
        self.cells = {o: pygame.Rect(round(self.rect.x + i * w), self.rect.y, round(w), self.rect.height)
                      for i, o in enumerate(self.options)}

    def draw(self, surface):
        pygame.draw.rect(surface, PAPER, self.rect, border_radius=8)
        pygame.draw.rect(surface, BORDER, self.rect, width=1, border_radius=8)
        for o, cell in self.cells.items():
            if o == self.selected:
                inner = cell.inflate(-6, -6)
                pygame.draw.rect(surface, CARD, inner, border_radius=6)
                pygame.draw.rect(surface, mix(WHITE, INK, 0.2), inner, width=1, border_radius=6)
                pygame.draw.line(surface, COBALT, (inner.x + 10, inner.bottom - 2), (inner.right - 10, inner.bottom - 2), 2)
            color = TEXT if o == self.selected else (MUTED if o in self.enabled else FAINT)
            text(surface, self.labels[o], cell.center, self.size, color, bold=o == self.selected, anchor="center")

    def hit(self, pos):
        for o, cell in self.cells.items():
            if cell.collidepoint(pos) and o in self.enabled:
                return o
        return None


class Switch:
    def __init__(self, pos, label):
        self.pos = pos
        self.label = label
        self.on = False
        self.enabled = True
        self.rect = pygame.Rect(pos[0], pos[1], 34, 20)

    def draw(self, surface):
        x, y = self.pos
        track = (COBALT if self.on else mix(WHITE, INK, 0.2)) if self.enabled else TRACK
        pygame.draw.rect(surface, track, self.rect, border_radius=10)
        knob_x = x + (24 if self.on else 10)
        pygame.draw.circle(surface, CARD, (knob_x, y + 10), 7)
        label = text(surface, self.label, (x + 44, y + 10), 13, TEXT if self.enabled else FAINT, anchor="midleft")
        self.hit_rect = self.rect.union(label)

    def hit(self, pos):
        return self.enabled and hasattr(self, "hit_rect") and self.hit_rect.collidepoint(pos)


class IconButton:
    def __init__(self, rect, symbol):
        self.rect = pygame.Rect(rect)
        self.symbol = symbol
        self.enabled = True

    def draw(self, surface):
        pygame.draw.rect(surface, CARD, self.rect, border_radius=6)
        pygame.draw.rect(surface, BORDER, self.rect, width=1, border_radius=6)
        text(surface, self.symbol, self.rect.center, 15, TEXT if self.enabled else FAINT, anchor="center")

    def hit(self, pos):
        return self.enabled and self.rect.collidepoint(pos)


class TextButton:
    def __init__(self, rect, label):
        self.rect = pygame.Rect(rect)
        self.label = label

    def draw(self, surface):
        pygame.draw.rect(surface, CARD, self.rect, border_radius=6)
        pygame.draw.rect(surface, BORDER, self.rect, width=1, border_radius=6)
        text(surface, self.label, self.rect.center, 12, TEXT, anchor="center")

    def hit(self, pos):
        return self.rect.collidepoint(pos)


def line_chart(surface, rect, series, lo, hi, zero=None):
    """series: list of (values, colour). Values that are NaN leave gaps."""
    x, y, w, h = rect
    for frac in (0.25, 0.5, 0.75):
        yy = y + int(frac * h)
        pygame.draw.line(surface, GRID, (x, yy), (x + w, yy))
    if zero is not None:
        yy = y + h - int((zero - lo) / (hi - lo) * h)
        pygame.draw.line(surface, mix(WHITE, INK, 0.2), (x, yy), (x + w, yy))
    pygame.draw.line(surface, BORDER, (x, y + h), (x + w, y + h))
    for values, color, capacity in series:
        v = np.fromiter(values, np.float64, len(values))
        if len(v) < 2:
            continue
        # All points at once (a Python loop per point got slow once 15 s of history filled up)
        xs = (x + np.arange(len(v)) * w // max(capacity - 1, 1)).astype(int)
        valid = ~np.isnan(v)
        ys = (y + h - ((np.clip(np.where(valid, v, lo), lo, hi) - lo) / (hi - lo) * (h - 2)).astype(int) - 1)
        # Split into runs of valid points: NaN values leave gaps
        edges = np.flatnonzero(np.diff(np.concatenate([[0], valid.astype(np.int8), [0]])))
        starts, ends = edges[::2], edges[1::2]
        for k, (a, b) in enumerate(zip(starts, ends)):
            if b - a < 2:
                continue
            run = np.column_stack([xs[a:b], ys[a:b]]).tolist()
            pygame.draw.aalines(surface, color, False, run)
            if k == len(starts) - 1 and b == len(v):
                pygame.draw.lines(surface, color, False, run, 2)


def legend(surface, items, pos):
    x, y = pos
    for label, color in items:
        pygame.draw.line(surface, color, (x, y + 8), (x + 14, y + 8), 2)
        x = text(surface, label, (x + 20, y), 12, MUTED).right + 16
