"""Live neuron-and-connection view of the driving network, drawn from its real weights.

    fused sensor features (64) -> GRU memory (64) -> dense + ReLU (32) -> steering (1)

Each layer shows its most active neurons. A connection's colour is the sign of the
signal it carries right now (weight x source activation): blue positive, orange
negative; stronger signals are darker and thicker. Hovering shows the exact numbers.
"""
import numpy as np
import pygame

from . import ui

SHOW = 14
TOP_INPUTS = 4
LAYERS = [
    ("fused", "Fused sensors", 64, "Fusion unit {i}: mixes the LiDAR rays (after attention) with the camera's lane measurements."),
    ("memory", "GRU memory", 64, "Memory unit {i}: updated every decision from the fused sensors and its own past."),
    ("dense", "Dense + ReLU", 32, "Hidden unit {i} of the steering head (ReLU keeps only positive values)."),
    ("steer", "Steering", 1, "steering = tanh(Σ w·dense + b): −1 is full left, +1 full right."),
]
SHORT = {"fused": "Fusion", "memory": "GRU", "dense": "Dense", "steer": "Steering"}
NEUTRAL = np.array(ui.mix(ui.WHITE, ui.INK, 0.07), np.float32)
POS = np.array(ui.COBALT, np.float32)
NEG = np.array(ui.EMBER, np.float32)
RING = ui.mix(ui.WHITE, ui.INK, 0.35)


def _mix(strength, sign):
    t = min(1.0, max(0.0, float(strength)))
    return ui.mix(ui.mix(ui.WHITE, ui.INK, 0.07), ui.COBALT if sign >= 0 else ui.EMBER, t)


class NeuronGraph:
    def __init__(self, rect):
        self.rect = pygame.Rect(rect)
        inner = self.rect.inflate(-32, 0)
        self.xs = [inner.x + 60, inner.x + 240, inner.x + 420, inner.right - 70]
        self.top, self.bottom = self.rect.y + 70, self.rect.bottom - 16
        self.score = {}
        self.chosen = {}
        self.ticks = 0
        self.ready = False

    def update(self, model, last):
        """Called on every network decision with the model and its latest activations."""
        self.acts = {"fused": last["fused"], "memory": last["memory"], "dense": last["dense"],
                     "steer": np.array([last["steer"]], np.float32)}
        w_ih = model.gru.weight_ih_l0.detach()
        n = w_ih.shape[0] // 3
        # Weights into each layer: rows are the receiving neurons, columns the sending ones.
        # For the GRU this is the input weight of its candidate ("new memory") gate.
        self.weights = {"memory": w_ih[2 * n:].cpu().numpy(),
                        "dense": model.steer[0].weight.detach().cpu().numpy(),
                        "steer": model.steer[3].weight.detach().cpu().numpy()}
        for key, a in self.acts.items():
            prev = self.score.get(key)
            self.score[key] = np.abs(a) if prev is None else 0.92 * prev + 0.08 * np.abs(a)
        if self.ticks % 30 == 0:   # re-pick the most active neurons every 2 seconds
            for key, _, size, _ in LAYERS:
                self.chosen[key] = np.sort(np.argsort(self.score[key])[-SHOW:]) if size > SHOW else np.arange(size)
            self._place()
        self.ticks += 1
        self._signals()
        self.ready = True

    def _signals(self):
        """The signal on every shown connection right now: weight x sending activation."""
        self.signals = np.array([self.weights[dst][j, i] * self.acts[src][i] for src, i, dst, j in self.edges])
        mag = np.abs(self.signals)
        # Show each neuron's strongest incoming signals; the rest appear when you hover it
        self.base_visible = np.zeros(len(self.edges), bool)
        for ks in self.incoming.values():
            self.base_visible[ks[np.argsort(-mag[ks])[:TOP_INPUTS]]] = True
        scale = np.ones(len(self.edges))
        for ks in self.by_layer.values():
            scale[ks] = max(mag[ks].max(), 1e-6)
        self.strength = mag / scale
        self.order = np.argsort(self.strength)

    def _place(self):
        self.pos = {}
        for x, (key, _, _, _) in zip(self.xs, LAYERS):
            idx = self.chosen[key]
            ys = np.linspace(self.top, self.bottom, len(idx)) if len(idx) > 1 else [(self.top + self.bottom) / 2]
            self.pos[key] = {int(i): (x, int(y)) for i, y in zip(idx, ys)}
        self.edges = []
        for (src, _, _, _), (dst, _, _, _) in zip(LAYERS, LAYERS[1:]):
            for j in self.chosen[dst]:
                for i in self.chosen[src]:
                    self.edges.append((src, int(i), dst, int(j)))
        starts = np.array([self.pos[s][i] for s, i, _, _ in self.edges], np.float32)
        ends = np.array([self.pos[d][j] for _, _, d, j in self.edges], np.float32)
        self.seg_a, self.seg_d = starts, ends - starts
        self.incoming, self.by_layer, self.touching = {}, {}, {}
        for k, (src, i, dst, j) in enumerate(self.edges):
            self.incoming.setdefault((dst, j), []).append(k)
            self.by_layer.setdefault(dst, []).append(k)
            self.touching.setdefault((src, i), []).append(k)
            self.touching.setdefault((dst, j), []).append(k)
        for table in (self.incoming, self.by_layer, self.touching):
            for key in table:
                table[key] = np.array(table[key])

    def _value(self, key, i):
        a = self.acts[key]
        if key in ("fused", "dense"):
            return float(a[i] / max(a.max(), 1e-6))
        return float(np.clip(a[i], -1, 1))

    def _hover(self, mouse, visible):
        if not self.rect.collidepoint(mouse):
            return None
        best, best_d = None, 9.0
        for key, places in self.pos.items():
            for i, (x, y) in places.items():
                d = np.hypot(mouse[0] - x, mouse[1] - y)
                if d < best_d:
                    best, best_d = ("neuron", key, i), d
        if best:
            return best
        p = np.array(mouse, np.float32)
        t = np.clip(((p - self.seg_a) * self.seg_d).sum(1) / np.maximum((self.seg_d ** 2).sum(1), 1e-6), 0, 1)
        dist = np.linalg.norm(self.seg_a + self.seg_d * t[:, None] - p, axis=1)
        dist[~visible] = np.inf
        k = int(np.argmin(dist))
        return ("edge", k) if dist[k] < 4 else None

    def draw(self, surface, mouse):
        ui.card(surface, self.rect, "Live network",
                "14 most active neurons per layer · each one's 4 strongest inputs · hover for weights")
        if not self.ready:
            return
        for x, (key, name, size, _) in zip(self.xs, LAYERS):
            ui.text(surface, name, (x, self.rect.y + 38), 12, ui.TEXT, bold=True, anchor="midtop")
            shown = f"{len(self.chosen[key])} of {size}" if size > SHOW else f"{size}"
            ui.text(surface, shown, (x, self.rect.y + 53), 11, ui.MUTED, anchor="midtop")
        signals = self.signals
        visible = self.base_visible.copy()
        hover = self._hover(mouse, visible)
        focus = hover[1:] if hover and hover[0] == "neuron" else None
        touched = np.zeros(len(self.edges), bool)
        if focus:
            touched[self.touching[focus]] = True
            visible |= touched

        for k in self.order:
            if not visible[k]:
                continue
            src, i, dst, j = self.edges[k]
            strength = 0.25 + 0.75 * self.strength[k]
            touches = touched[k]
            if focus and not touches:
                strength *= 0.3
            elif touches:
                strength = max(strength, 0.55)
            a, b = self.pos[src][i], self.pos[dst][j]
            color = _mix(strength, signals[k])
            if strength > 0.55 or touches:
                pygame.draw.line(surface, color, a, b, 2)
            else:
                pygame.draw.aaline(surface, color, a, b)
        if hover and hover[0] == "edge":
            src, i, dst, j = self.edges[hover[1]]
            pygame.draw.line(surface, ui.INK, self.pos[src][i], self.pos[dst][j], 2)

        for key, places in self.pos.items():
            r = 10 if key == "steer" else 6
            for i, (x, y) in places.items():
                v = self._value(key, i)
                pygame.draw.circle(surface, _mix(abs(v), v), (x, y), r)
                ring = ui.ACCENT if focus == (key, i) else RING
                pygame.draw.circle(surface, ring, (x, y), r + (1 if focus == (key, i) else 0), 1 + (focus == (key, i)))
        sx, sy = self.pos["steer"][0]
        ui.text(surface, f"{self.acts['steer'][0]:+.2f}", (sx + 16, sy), 13, ui.TEXT, bold=True, anchor="midleft")
        if hover:
            self._tooltip(surface, mouse, hover, signals)

    def _tooltip(self, surface, mouse, hover, signals):
        if hover[0] == "neuron":
            key, i = hover[1], hover[2]
            name, desc = next((n, d) for k, n, _, d in LAYERS if k == key)
            lines = [(f"{name} · unit {i}" if key != "steer" else name, True),
                     (f"activation  {self.acts[key][i]:+.3f}", False)]
            if key in self.weights:
                row = self.weights[key][i]
                src = LAYERS[[k for k, *_ in LAYERS].index(key) - 1][0]
                lines.append(("strongest incoming weights", False))
                for j in np.argsort(-np.abs(row))[:3]:
                    lines.append((f"  {SHORT[src]} {j}:  w {row[j]:+.3f}", False))
            lines.append((desc.format(i=i), False))
        else:
            src, i, dst, j = self.edges[hover[1]]
            w = self.weights[dst][j, i]
            lines = [(f"{SHORT[src]} {i}  →  {SHORT[dst]} {j}", True),
                     (f"weight  {w:+.4f}", False),
                     (f"signal now (w × activation)  {signals[hover[1]]:+.4f}", False)]
        imgs = [ui.font(12, bold).render(t, True, ui.TEXT if bold else ui.MUTED) for t, bold in lines]
        w = max(img.get_width() for img in imgs) + 20
        h = sum(img.get_height() for img in imgs) + 14
        x = min(mouse[0] + 14, surface.get_width() - w - 6)
        y = min(mouse[1] + 14, surface.get_height() - h - 6)
        pygame.draw.rect(surface, ui.BORDER, (x + 1, y + 2, w, h), border_radius=8)
        pygame.draw.rect(surface, ui.CARD, (x, y, w, h), border_radius=8)
        pygame.draw.rect(surface, ui.BORDER, (x, y, w, h), width=1, border_radius=8)
        yy = y + 7
        for img in imgs:
            surface.blit(img, (x + 10, yy))
            yy += img.get_height()
