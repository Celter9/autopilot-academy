"""Autopilot Academy: a driving simulation on the left, the network working live on the right."""
import argparse
import json
import os
import random
import time
from collections import deque

import numpy as np

from . import ui, world_hd
from .driver import LIVE_VERSIONS, VERSIONS, AIDriver, available_versions, load_version, save_version
from .evaluate import QUICK_CONDITIONS, QuickEvaluation
from .learner import GRADIENT_PARTS, LEARNING_RATES, LiveLearner
from .model import count_params
from .neurons import NeuronGraph
from .paths import MODELS
from .world import DT, Car, Track, Traffic, Weather, ai_view, expert_steer, frame_array, render, step

WIDTH, HEIGHT = 1520, 780
FPS = 30
TEACH_STEER = 0.45             # how far a steering key turns the wheel (Shift: full lock)
UNSEEN_TRACK = 100
LX, LW = 16, 840                       # left column: the simulation
RX, RW = 872, 632                      # right column: the network
SIM_CARD = (LX, 64, LW, 520)
VIEW = (LX + 16, 98, 808, 404)         # the driving view, scaled up from the 640 x 320 render
CONTROLS_Y = 514
STEER_CARD = (LX, 596, LW, 168)
ARCH_CARD = (RX, 64, RW, 168)
NET_CARD = (RX, 244, RW, 336)
LEARN_CARD = (RX, 592, RW, 172)
HISTORY = 225                  # 15 s of decisions at 15 per second
CY = 128                       # vertical centre of the architecture strip

MODES = {
    "teach": ("Teach", "You drive; the network learns to copy you (saved as V3)."),
    "watch": ("Watch", "The network drives a track it has never seen."),
    "break": ("Break", "Add fog, rain, faded lines or a new look and see what the network gets wrong."),
    "fixit": ("Fix It", "The network drives, the expert corrects it, and it retrains live (saved as V5)."),
}

# name, label, tensor shape, inspector description, index into features, gradient part
DIAGRAM = [
    ("input", "Input", "3×80×160", "The camera image the network receives: 160 × 80 pixels.", None, None),
    ("conv1", "Conv 1", "24×40×80", "5×5 convolution, stride 2: 24 filters respond to edges and colour.", 0, "stem"),
    ("conv2", "Conv 2", "48×20×40", "Separable residual block: 48 filters combine edges into lines and shapes.", 1, "stage1"),
    ("conv3", "Conv 3", "96×10×20", "Separable residual block: 96 filters respond to road parts and cars.", 2, "stage2"),
    ("conv4", "Conv 4", "128×10×20", "Separable residual block: 128 filters describe the whole scene.", 3, "stage3"),
    ("attn", "Attention", "1×10×20", "Softmax over 200 positions: where the network looks before pooling.", None, "attn"),
    ("gru", "GRU", "128", "Recurrent memory updated every frame: 128 values carrying recent context.", None, "gru"),
    ("out", "Steering", "tanh", "Steering in [-1, 1] and a learned uncertainty, shown as confidence.", None, "steer"),
]
CONV_SHAPES = {"conv1": (24, 40, 80), "conv2": (48, 20, 40), "conv3": (96, 10, 20), "conv4": (128, 10, 20)}
# What to do, shown at the bottom of the driving view
MODE_HINTS = {
    "teach": "Steer with ← → (or A D), hold Shift for sharp turns · stay in a lane, overtake slow cars · "
             "the network copies you",
    "fixit": "The network drives · the expert's correct steering retrains it live (DAgger) · "
             "watch the error fall",
}
CONDITIONS = ["clear", "light fog", "heavy fog", "rain", "faded lines", "new look"]


class App:
    def __init__(self, headless=False):
        import pygame
        self.pg = pygame
        pygame.init()
        pygame.display.set_caption("Autopilot Academy")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.headless = headless

        self.versions = available_versions()
        self.learner = LiveLearner() if (MODELS / "replay.npz").exists() else None
        report = MODELS / "report.json"
        self.report = json.loads(report.read_text()) if report.exists() else None
        self.mode = "watch"
        self.weather = Weather()
        self.paused = False
        self.status = None
        self.selected = "input"
        self.tab = "train"
        self.updates = 0
        self.flash_until = 0.0
        self.crash_until = 0.0
        self.crash_kind = ""
        self.episode = 0
        self.eval_job = None
        self.eval_button = ui.TextButton((RX + RW - 144, LEARN_CARD[1] + 145, 128, 22), "Evaluate")
        self.autoplay = False
        self.enhanced = True    # enhanced graphics in the big view (the network's input never changes)
        self.view = None
        self.ahead = False      # the next tick was already simulated (see update)
        self.frame_tick = -1    # which tick self.frame shows

        self.mode_tabs = ui.Segmented((WIDTH // 2 - 200, 10, 400, 32), MODES, {k: v[0] for k, v in MODES.items()})
        self.version_tabs = ui.Segmented((RX + RW - 308, 10, 308, 32), VERSIONS)
        self.fog_tabs = ui.Segmented((VIEW[0] + 36, CONTROLS_Y, 186, 28), [0, 1, 2], {0: "Off", 1: "Light", 2: "Heavy"}, 12)
        self.rain_switch = ui.Switch((VIEW[0] + 246, CONTROLS_Y + 4), "Rain")
        self.faded_switch = ui.Switch((VIEW[0] + 338, CONTROLS_Y + 4), "Faded lines")
        self.look_switch = ui.Switch((VIEW[0] + 470, CONTROLS_Y + 4), "New look")
        self.graphics_switch = ui.Switch((SIM_CARD[0] + SIM_CARD[2] - 170, SIM_CARD[1] + 10), "Enhanced graphics")
        self.new_track_button = ui.TextButton((VIEW[0] + VIEW[2] - 92, CONTROLS_Y, 92, 28), "New track")
        self.learn_tabs = ui.Segmented((RX + RW - 300, LEARN_CARD[1] + 6, 284, 26), ["train", "eval", "inspect"],
                                       {"train": "Training", "eval": "Evaluation", "inspect": "Inspector"}, 12)
        self.lr_down = ui.IconButton((RX + 416, LEARN_CARD[1] + 58, 28, 24), "−")
        self.lr_up = ui.IconButton((RX + 518, LEARN_CARD[1] + 58, 28, 24), "+")
        self.freeze_switch = ui.Switch((RX + 416, LEARN_CARD[1] + 94), "Freeze conv 1–3")
        self.replay_switch = ui.Switch((RX + 416, LEARN_CARD[1] + 124), "Replay old data")
        self.graph = NeuronGraph(NET_CARD)
        self.layout_diagram()

        self.steer_hist = deque(maxlen=HISTORY)
        self.ref_hist = deque(maxlen=HISTORY)
        self.mistake_hist = deque(maxlen=HISTORY)
        self.train_hist = deque(maxlen=HISTORY)
        self.new_track(UNSEEN_TRACK)
        self.version = None
        self.driver = None
        if self.versions:
            self.select_version("V2" if "V2" in self.versions else self.versions[-1], quiet=True)

    # ----- state changes -------------------------------------------------------------
    def say(self, msg, color=ui.MUTED, seconds=3.0):
        self.status = (msg, time.time() + seconds, color)

    def reset_stats(self):
        self.distance, self.crashes, self.mistake = 0.0, 0, 0.0

    def new_track(self, seed):
        self.seed = seed
        self.track = Track(seed)
        self.traffic = Traffic(self.track, seed=seed)
        self.car = Car()
        self.car.respawn(self.traffic)
        self.car.v = 16.0
        self.episode += 1   # never reused, so live learning never joins frames from two drives
        self.frame_no = 0
        self.ahead = False
        self.frame_tick = -1
        self.player = 0.0
        self.command = 0.0
        self.reference = 0.0
        self.reset_stats()
        if self.__dict__.get("driver"):
            self.driver.reset()

    def select_version(self, name, quiet=False):
        model, info = load_version(name)
        self.driver = AIDriver(model)
        self.params = count_params(model)
        self.version, self.version_info = name, info
        self.channels = None
        self.activity_max = {}
        self.reset_stats()
        if getattr(self, "frame", None) is not None:
            self.think()   # so the panels show the new network straight away
        if not quiet:
            self.say(f"Loaded {name} · {VERSIONS[name]} ({info['source']})", ui.ACCENT)

    def set_mode(self, new):
        if new == self.mode:
            return
        if new in ("teach", "fixit") and not (self.learner and self.version):
            self.say("Live learning needs the trained files: run train/train_base.py", ui.BAD)
            return
        if self.mode in ("teach", "fixit"):
            self.finish_learning()
        self.mode = new
        if new in ("watch", "teach"):
            self.weather = Weather()
        if new in ("teach", "fixit"):
            state = {k: v.detach().clone() for k, v in self.driver.model.state_dict().items()}
            self.learner.start(state, adapt_bn=(new == "fixit"))
            self.updates = 0
            self.say("Live learning started", ui.GOOD)
        self.episode += 1
        self.driver.reset()

    def finish_learning(self):
        state, updates = self.learner.stop()
        if updates < 3:
            self.say("Too little learning to save a new version", ui.MUTED)
            return
        name = LIVE_VERSIONS[self.mode]
        conditions = "clear weather" if self.weather.clear else "bad weather"
        save_version(name, state, "trained just now", f"from {self.version}, {updates} live updates in {conditions}")
        self.forget_results(name)
        self.versions = available_versions()
        self.select_version(name, quiet=True)
        self.say(f"Saved {name} · {VERSIONS[name]} after {updates} updates", ui.GOOD, 4)

    def forget_results(self, name):
        """A version was retrained, so its old evaluation no longer applies."""
        if self.report:
            self.report["drives"] = {k: v for k, v in self.report["drives"].items() if k.split()[0] != name}
            (MODELS / "report.json").write_text(json.dumps(self.report, indent=2))

    def start_evaluation(self):
        if self.eval_job or not self.driver:
            return
        state = {k: v.detach().cpu().clone() for k, v in self.driver.model.state_dict().items()}
        self.eval_job = QuickEvaluation(self.version, state)
        self.eval_job.start()
        self.say(f"Evaluating {self.version} on an unseen track", ui.ACCENT)

    def collect_evaluation(self):
        job = self.eval_job
        if not (job and job.finished):
            return
        self.report = self.report or {"drives": {}}
        for cond, result in job.results.items():
            self.report["drives"][f"{job.name} {cond}"] = dict(result, quick=True)
        (MODELS / "report.json").write_text(json.dumps(self.report, indent=2))
        self.eval_job = None
        self.say(f"Evaluation of {job.name} finished", ui.ACCENT)

    def handle_crash(self, kind):
        self.crashes += 1
        self.crash_until = time.time() + 0.9
        self.crash_kind = "hit a car" if kind == "car" else "left the road"
        self.car.respawn(self.traffic)
        self.driver.reset()
        self.episode += 1

    # ----- simulation --------------------------------------------------------------
    def update(self):
        """One frame. The network decides on even frames from an image of the current moment.

        With enhanced graphics two pictures are drawn per decision (the network's view and
        the big view), which made every other frame twice as long and the motion uneven.
        So on odd frames, after drawing, the next tick is simulated straight away and the
        network's view of it is drawn; the even frame then only has to think. This is not a
        delay: the next tick's steering was already fixed, so the network sees exactly the
        image it would have seen, just drawn half a frame earlier.
        """
        if self.ahead:
            self.ahead = False                 # this tick was simulated at the end of the last frame
        else:
            self.advance()
        t = self.frame_no * DT
        think = self.frame_no % 2 == 0 and self.driver
        if not self.enhanced or (think and self.frame_tick != self.frame_no) or getattr(self, "frame", None) is None:
            self.frame = render(self.track, self.car, self.weather, t=t, traffic=self.traffic)
            self.frame_tick = self.frame_no
        self.view = world_hd.render(self.track, self.car, self.weather, t=t, traffic=self.traffic) \
            if self.enhanced else self.frame
        if think:
            self.think()
        elif self.enhanced and self.driver and not self.paused:
            self.advance()
            self.ahead = True
            self.frame = render(self.track, self.car, self.weather, t=t + DT, traffic=self.traffic)
            self.frame_tick = self.frame_no + 1
        self.frame_no += 1

    def advance(self):
        """Simulate one tick: steering from you or the network, then the physics."""
        pg = self.pg
        if self.mode == "teach":
            if self.autoplay:   # test hook: a scripted "human" steers like the expert
                target = expert_steer(self.track, self.car, self.traffic)
                rate = 3.0
            else:
                # Keys turn the wheel gently (a bend needs about a third of full lock); hold
                # Shift for full lock. Let go and the wheel recentres quickly, as in a car.
                keys = pg.key.get_pressed()
                direction = (keys[pg.K_RIGHT] or keys[pg.K_d]) - (keys[pg.K_LEFT] or keys[pg.K_a])
                hard = keys[pg.K_LSHIFT] or keys[pg.K_RSHIFT]
                target = direction * (1.0 if hard else TEACH_STEER)
                rate = 2.0 if direction else 4.0
            self.player += float(np.clip(target - self.player, -rate * DT, rate * DT))
            command = self.player
        else:
            command = self.command
        crash = step(self.track, self.car, command, self.traffic)
        self.distance += self.car.v * DT
        if crash:
            self.handle_crash(crash)

    def think(self):
        """The network's decision (15 per second) and everything the right side shows."""
        view = ai_view(self.frame)
        ai = self.driver.act(view)
        expert = expert_steer(self.track, self.car, self.traffic)
        self.reference = self.player if self.mode == "teach" else expert
        self.command = ai
        self.mistake += 0.08 * (abs(ai - self.reference) - self.mistake)
        self.steer_hist.append(ai)
        self.ref_hist.append(self.reference)
        self.mistake_hist.append(self.mistake)
        if self.mode in ("teach", "fixit"):
            self.learner.add(view, self.reference, self.episode)
            errors = self.learner.errors[-20:]
            self.train_hist.append(float(np.mean(errors)) if errors else np.nan)
            state = self.learner.take_update()
            if state is not None:
                self.driver.load_state(state)
                self.updates = self.learner.updates
                self.flash_until = time.time() + 0.5
        else:
            self.train_hist.append(np.nan)
        self.prepare_panel(view)

    def prepare_panel(self, view):
        last = self.driver.last
        feats = last["features"]
        if self.channels is None:
            self.channels = [np.argsort(f.mean(axis=(1, 2)))[-8:][::-1] for f in feats]
        self.input_small = self.pg.transform.smoothscale(ui.image_surface(view), (100, 50))
        # Attention relative to "looking everywhere equally": an unfocused network shows nothing
        raw, even = last["attention"], 1 / last["attention"].size
        att = np.clip((raw - even) / max(raw.max() - even, 4 * even), 0, 1)
        self.att_small = ui.heat_surface(att, (60, 30), ui.WARM_LUT)
        activity = {}
        for i, f in enumerate(feats):
            activity[f"conv{i + 1}"] = float(f.mean())
        activity["attn"] = float(att.mean())
        activity["gru"] = float(np.abs(last["memory"]).mean())
        activity["out"] = abs(last["steer"])
        for key, value in activity.items():
            self.activity_max[key] = max(self.activity_max.get(key, 1e-6) * 0.995, value)
        self.activity = {k: v / self.activity_max[k] for k, v in activity.items()}

        self.graph.update(self.driver.model, last)
        sel = self.selected
        if sel == "input" or sel == "attn":
            big = (216, 108)
            self.inspect = [self.pg.transform.smoothscale(ui.image_surface(view), big),
                            ui.glow_surface(att, big), ui.heat_surface(att, big, ui.WARM_LUT)]
        elif sel in CONV_SHAPES:
            f = feats[int(sel[-1]) - 1]
            self.inspect = [ui.heat_surface(f[c] / max(f[c].max(), 1e-6), (112, 52))
                            for c in self.channels[int(sel[-1]) - 1]]

    # ----- drawing -----------------------------------------------------------------
    def draw(self):
        s = self.screen
        s.fill(ui.BG)
        self.draw_header()
        self.draw_simulation()
        self.draw_steering()
        if self.driver and self.driver.last and hasattr(self, "activity"):
            self.draw_network()
            self.graph.draw(s, self.pg.mouse.get_pos())
            self.draw_learning()
        else:
            ui.card(s, (RX, 64, RW, HEIGHT - 80), "No trained network yet")
            ui.text(s, "Run train/collect_data.py, then train/train_base.py.", (RX + 16, 100), 13, ui.MUTED)

    def draw_header(self):
        pg, s = self.pg, self.screen
        pg.draw.rect(s, ui.CARD, (0, 0, WIDTH, 52))
        pg.draw.line(s, ui.BORDER, (0, 52), (WIDTH, 52))
        r = ui.text(s, "Autopilot Academy", (20, 15), 16, bold=True)
        ui.text(s, "Deep learning driving lab", (r.right + 12, 18), 12, ui.MUTED)
        self.mode_tabs.selected = self.mode
        self.mode_tabs.draw(s)
        self.version_tabs.selected = self.version
        self.version_tabs.enabled = set(self.versions) if self.mode not in ("teach", "fixit") else {self.version}
        self.version_tabs.draw(s)
        ui.text(s, "Model", (self.version_tabs.rect.x - 10, 26), 12, ui.MUTED, anchor="midright")

    def draw_simulation(self):
        pg, s = self.pg, self.screen
        cx, cy, cw, ch = SIM_CARD
        ui.card(s, SIM_CARD, "Simulation", MODES[self.mode][0])
        now = time.time()
        if self.status and self.status[1] > now:
            ui.text(s, self.status[0], (self.graphics_switch.rect.x - 20, cy + 13), 12, self.status[2], anchor="topright")
        self.graphics_switch.on = self.enhanced
        self.graphics_switch.draw(s)
        x, y, w, h = VIEW
        view = self.view if self.view is not None else self.frame
        s.blit(view if view.get_size() == (w, h) else pg.transform.smoothscale(view, (w, h)), (x, y))
        if self.mode == "teach":
            ui.label_box(s, "You are driving", (x + 12, y + 12))
        elif self.version:
            ui.label_box(s, f"Network driving · {self.version} {VERSIONS[self.version]}", (x + 12, y + 12))
        if self.mode in ("teach", "fixit"):
            ui.label_box(s, f"Learning live · update {self.updates}", (x + 12, y + 40), bg=ui.COBALT + (225,))
        hint = MODE_HINTS.get(self.mode)
        if hint:
            ui.label_box(s, hint, (x + w // 2, y + h - 12), anchor="midbottom")
        right = x + w - 12
        for tag, on in ((f"{['', 'Light', 'Heavy'][self.weather.fog]} fog", self.weather.fog),
                        ("Rain", self.weather.rain), ("Faded lines", self.weather.faded),
                        ("New look", self.weather.look)):
            if on:
                right = ui.label_box(s, tag, (right, y + 12), anchor="topright", bg=ui.EMBER + (225,)).left - 6
        if now < self.crash_until:
            ui.label_box(s, f"Crash: {self.crash_kind}", (x + w // 2, y + h // 2), anchor="center", bg=ui.EMBER + (240,))
        if self.paused:
            ui.label_box(s, "Paused · Space to resume", (x + w // 2, y + h // 2 + 30), anchor="center")
        pg.draw.rect(s, ui.BORDER, VIEW, width=1)

        attacks = self.mode in ("break", "fixit")
        ui.text(s, "Fog", (x, CONTROLS_Y + 14), 12, ui.MUTED if attacks else ui.FAINT, anchor="midleft")
        self.fog_tabs.selected = self.weather.fog
        self.fog_tabs.enabled = {0, 1, 2} if attacks else set()
        self.fog_tabs.draw(s)
        self.rain_switch.on, self.rain_switch.enabled = self.weather.rain, attacks
        self.faded_switch.on, self.faded_switch.enabled = self.weather.faded, attacks
        self.look_switch.on, self.look_switch.enabled = self.weather.look, attacks
        self.rain_switch.draw(s)
        self.faded_switch.draw(s)
        self.look_switch.draw(s)
        self.new_track_button.draw(s)
        seen = "never seen in training" if self.seed >= 100 else "training track"
        ui.text(s, f"Track #{self.seed} · {seen} · {MODES[self.mode][1]}", (x, CONTROLS_Y + 42), 12, ui.MUTED)

    def draw_steering(self):
        s = self.screen
        cx, cy, cw, ch = STEER_CARD
        who = "you" if self.mode == "teach" else "expert"
        ui.card(s, STEER_CARD, "Steering", f"network vs {who}, last 15 s")
        chart = (cx + 16, cy + 36, 560, ch - 76)
        ui.line_chart(s, chart, [(self.ref_hist, ui.EXPERT, HISTORY), (self.steer_hist, ui.ACCENT, HISTORY)],
                      -1, 1, zero=0)
        ui.text(s, "R", (chart[0] + chart[2] + 4, chart[1]), 10, ui.FAINT)
        ui.text(s, "L", (chart[0] + chart[2] + 4, chart[1] + chart[3] - 12), 10, ui.FAINT)
        bottom = cy + ch - 26
        ui.legend(s, [("Network", ui.ACCENT), ("You" if self.mode == "teach" else "Expert", ui.EXPERT)],
                  (cx + 16, bottom))
        if self.driver and self.driver.last:
            confidence = float(np.clip(1 - self.driver.last["sigma"] / 0.3, 0, 1))
            color = ui.COBALT if confidence > 0.6 else ui.WARN if confidence > 0.3 else ui.EMBER
            ui.text(s, "Confidence", (cx + 230, bottom), 12, ui.MUTED)
            ui.meter(s, (cx + 306, bottom + 6, 200, 6), confidence, color)
            ui.text(s, f"{confidence * 100:.0f}%", (cx + 514, bottom), 12, ui.TEXT, bold=True)
        stats = [("Speed", f"{self.car.v * 3.6:.0f} km/h"), ("Distance", f"{self.distance / 1000:.2f} km"),
                 ("Crashes", str(self.crashes)), ("Avg. steering error", f"{self.mistake:.3f}")]
        for i, (label, value) in enumerate(stats):
            sx, sy = cx + 616 + (i % 2) * 112, cy + 40 + (i // 2) * 58
            ui.text(s, label, (sx, sy), 12, ui.MUTED)
            ui.text(s, value, (sx, sy + 17), 17, bold=True)

    def layout_diagram(self):
        """Positions of the architecture strip's elements, left to right."""
        widths = {"input": 100, "attn": 60, "gru": 64, "out": 56}
        for key in CONV_SHAPES:
            widths[key] = 66
        gap = (RW - 32 - sum(widths.values())) / (len(DIAGRAM) - 1)
        x = float(RX + 16)
        self.boxes = {}
        for name, *_ in DIAGRAM:
            self.boxes[name] = self.pg.Rect(int(x), CY - 36, widths[name], 72)
            x += widths[name] + gap

    def draw_prism(self, rect, shape, level, selected):
        pg, s = self.pg, self.screen
        c, rows, cols = shape
        w, h, k = int(6 + c / 5), 12 + int(rows * 0.8), cols // 5
        x = rect.centerx - (w + k) // 2
        y = CY - h // 2 + k // 2
        base = np.array(ui.mix(ui.PAPER, ui.COBALT, 0.12 + 0.88 * float(np.clip(level, 0, 1))))
        front = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        top = [(x, y), (x + k, y - k), (x + w + k, y - k), (x + w, y)]
        side = [(x + w, y), (x + w + k, y - k), (x + w + k, y + h - k), (x + w, y + h)]
        edge = ui.INK if selected else ui.mix(ui.WHITE, ui.INK, 0.35)
        for poly, shade in ((side, 0.82), (top, 1.08), (front, 1.0)):
            pg.draw.polygon(s, tuple(int(min(255, v * shade)) for v in base), poly)
            pg.draw.polygon(s, edge, poly, 1)

    def draw_network(self):
        pg, s = self.pg, self.screen
        learning = self.mode in ("teach", "fixit")
        note = f"{self.params:,} parameters · click a layer to inspect it"
        ui.card(s, ARCH_CARD, f"DriveNet · {self.version}", note)
        if time.time() < self.flash_until:
            ui.text(s, "weights updated", (RX + RW - 16, 77), 12, ui.GOOD, anchor="topright")
        names = [d[0] for d in DIAGRAM]
        for a, b in zip(names, names[1:]):
            ra, rb = self.boxes[a], self.boxes[b]
            pg.draw.line(s, ui.mix(ui.WHITE, ui.INK, 0.22), (ra.right + 3, CY), (rb.left - 3, CY))
        grads = self.learner.grad_norms if (learning and self.learner) else {}
        top_grad = max(grads.values()) if grads else 0
        for name, label, shape, _, _, part in DIAGRAM:
            box = self.boxes[name]
            sel = name == self.selected and self.tab == "inspect"
            cx = box.centerx
            if name == "input":
                ui.framed(s, self.input_small, (box.x, CY - 25))
            elif name in CONV_SHAPES:
                self.draw_prism(box, CONV_SHAPES[name], self.activity[name], sel)
            elif name == "attn":
                ui.framed(s, self.att_small, (box.x, CY - 15))
            elif name == "gru":
                for i, value in enumerate(self.driver.last["memory"]):
                    r, c = divmod(i, 16)
                    pg.draw.rect(s, self.memory_colour(value), (box.x + c * 4, CY - 16 + r * 4, 3, 3))
            else:
                steer = self.driver.last["steer"]
                pg.draw.arc(s, ui.TRACK, (cx - 24, CY - 22, 48, 48), 0, np.pi, 4)
                angle = np.pi / 2 - steer * np.pi / 2
                pg.draw.line(s, ui.ACCENT, (cx, CY + 2), (cx + 20 * np.cos(angle), CY + 2 - 20 * np.sin(angle)), 3)
                pg.draw.circle(s, ui.ACCENT, (cx, CY + 2), 3)
            if sel:
                pg.draw.rect(s, ui.ACCENT, box.inflate(10, 6), width=1, border_radius=6)
            ui.text(s, label, (cx, CY + 38), 12, ui.ACCENT if sel else ui.TEXT, bold=True, anchor="midtop")
            ui.text(s, shape, (cx, CY + 53), 11, ui.MUTED, anchor="midtop")
            if name != "input":
                ui.meter(s, (cx - 20, CY + 74, 40, 4), self.activity[name], ui.ACCENT_SOFT)
                if learning:
                    g = grads.get(part, 0.0)
                    ui.meter(s, (cx - 20, CY + 88, 40, 4), g / top_grad if top_grad else 0, ui.INK if g > 0 else ui.TRACK)
        ui.text(s, "activation", (self.boxes["input"].right, CY + 76), 11, ui.MUTED, anchor="midright")
        ui.text(s, "gradient" if learning else "gradient (off)", (self.boxes["input"].right, CY + 90), 11,
                ui.MUTED if learning else ui.FAINT, anchor="midright")

    @staticmethod
    def memory_colour(value):
        v = min(1.0, max(-1.0, float(value)))
        return ui.mix(ui.PAPER, ui.COBALT if v > 0 else ui.EMBER, abs(v))

    def draw_inspector(self):
        pg, s = self.pg, self.screen
        entry = next(d for d in DIAGRAM if d[0] == self.selected)
        x0, top = RX + 16, LEARN_CARD[1]
        r = ui.text(s, entry[1], (x0, top + 38), 12, ui.TEXT, bold=True)
        ui.text(s, entry[3], (r.right + 8, top + 38), 12, ui.MUTED)
        y0 = top + 60
        last = self.driver.last
        if self.selected in ("input", "attn"):
            ui.framed(s, self.inspect[0], (x0, y0))
            ui.framed(s, self.inspect[0], (x0 + 232, y0))
            s.blit(self.inspect[1], (x0 + 232, y0))
            ui.text(s, "Camera input", (x0 + 464, y0 + 4), 12, ui.MUTED)
            ui.text(s, "Attention over the input:", (x0 + 464, y0 + 24), 12, ui.MUTED)
            ui.text(s, "red = where the network", (x0 + 464, y0 + 42), 12, ui.MUTED)
            ui.text(s, "is looking right now", (x0 + 464, y0 + 60), 12, ui.MUTED)
        elif self.selected in CONV_SHAPES:
            for j, m in enumerate(self.inspect):
                ui.framed(s, m, (x0 + (j % 4) * 120, y0 + (j // 4) * 56))
            c = CONV_SHAPES[self.selected][0]
            ui.text(s, "8 most active", (x0 + 486, y0 + 4), 12, ui.MUTED)
            ui.text(s, f"of {c} feature maps;", (x0 + 486, y0 + 22), 12, ui.MUTED)
            ui.text(s, "darker blue =", (x0 + 486, y0 + 40), 12, ui.MUTED)
            ui.text(s, "stronger response", (x0 + 486, y0 + 58), 12, ui.MUTED)
        elif self.selected == "gru":
            for i, value in enumerate(last["memory"]):
                r, c = divmod(i, 16)
                pg.draw.rect(s, self.memory_colour(value), (x0 + c * 30, y0 + r * 13, 27, 10), border_radius=2)
            ui.text(s, "blue +, orange −", (x0 + 486, y0 + 4), 12, ui.MUTED)
        else:
            sigma = last["sigma"]
            rows = [("Steering output", f"{last['steer']:+.3f}", (last["steer"], True)),
                    ("Expert steering" if self.mode != "teach" else "Your steering", f"{self.reference:+.3f}",
                     (self.reference, True)),
                    ("Predicted uncertainty σ", f"{sigma:.3f}", (min(sigma / 0.3, 1), False))]
            for i, (label, value, (v, centre)) in enumerate(rows):
                yy = y0 + 4 + i * 30
                ui.text(s, label, (x0, yy), 12, ui.MUTED)
                ui.text(s, value, (x0 + 180, yy), 13, bold=True)
                ui.meter(s, (x0 + 250, yy + 6, 320, 6), v, ui.ACCENT if i != 1 else ui.EXPERT, centre)

    def draw_learning(self):
        s = self.screen
        top = LEARN_CARD[1]
        x0 = RX + 16
        ui.card(s, LEARN_CARD, "Learning")
        self.learn_tabs.selected = self.tab
        self.learn_tabs.draw(s)
        if self.tab == "eval":
            self.draw_evaluation()
            return
        if self.tab == "inspect":
            self.draw_inspector()
            return
        learning = self.mode in ("teach", "fixit")
        values = [v for v in list(self.mistake_hist) + list(self.train_hist) if v == v]
        ceiling = max(0.2, max(values) * 1.15) if values else 0.2
        ui.line_chart(s, (x0, top + 40, 350, 78), [(self.train_hist, ui.INK, HISTORY), (self.mistake_hist, ui.ACCENT, HISTORY)],
                      0, ceiling)
        ui.text(s, f"{ceiling:.2f}", (x0 + 354, top + 38), 10, ui.FAINT)
        ui.text(s, "0", (x0 + 354, top + 110), 10, ui.FAINT)
        ui.legend(s, [("Driving error", ui.ACCENT), ("Training error", ui.INK)], (x0, top + 126))
        if learning:
            msg = f"Update {self.updates} · {self.learner.frames_seen:,} new frames · each batch mixes new and saved frames"
            ui.text(s, msg, (x0, top + 148), 12, ui.GOOD)
        else:
            ui.text(s, "Learning is off. Choose Teach or Fix It to train the network live.", (x0, top + 148), 12, ui.MUTED)
        if self.learner:
            lr = self.learner.lr
            ui.text(s, "Learning rate", (x0 + 400, top + 38), 12, ui.MUTED)
            self.lr_down.enabled = lr > LEARNING_RATES[0]
            self.lr_up.enabled = lr < LEARNING_RATES[-1]
            self.lr_down.draw(s)
            self.lr_up.draw(s)
            ui.text(s, f"{lr:g}", (x0 + 465, top + 70), 13, bold=True, anchor="center")
            self.freeze_switch.on = self.learner.freeze
            self.replay_switch.on = self.learner.replay
            self.freeze_switch.draw(s)
            self.replay_switch.draw(s)

    def draw_evaluation(self):
        s = self.screen
        top = LEARN_CARD[1]
        x0 = RX + 16
        drives = self.report["drives"] if self.report else {}
        cols = [x0 + dx for dx in (0, 128, 208, 288, 368, 448, 528)]
        heads = ["Model"] + [c.capitalize() for c in CONDITIONS]
        for x, head in zip(cols, heads):
            ui.text(s, head, (x, top + 34), 12, ui.MUTED, bold=True)
        self.pg.draw.line(s, ui.BORDER, (x0, top + 51), (RX + RW - 16, top + 51))
        quick = False
        for i, name in enumerate(self.versions):
            y = top + 55 + i * 12
            current = name == self.version
            tested = any(k.split()[0] == name for k in drives)
            ui.text(s, f"{name} · {VERSIONS[name]}", (cols[0], y), 12, ui.ACCENT if current else ui.TEXT, bold=current)
            if not tested:
                ui.text(s, "not evaluated yet", (cols[1], y), 12, ui.FAINT)
                continue
            for x, cond in zip(cols[1:], CONDITIONS):
                r = drives.get(f"{name} {cond}")
                if r is None:
                    ui.text(s, "–", (x, y), 12, ui.FAINT)
                    continue
                rate = r["crashes"] / max(r["km"], 1e-6)
                color = ui.COBALT if rate < 0.5 else ui.WARN if rate < 3 else ui.EMBER
                star = "*" if r.get("quick") else ""
                quick = quick or bool(star)
                ui.text(s, f"{rate:.1f}{star}", (x, y), 12, color, bold=True)
        note = "Crashes per km on unseen tracks (lower is better)"
        if quick:
            note += " · * quick test: 1 track, 1 min each"
        ui.text(s, note, (x0, top + 154), 11, ui.MUTED)
        if self.eval_job:
            done = len(self.eval_job.results)
            ui.text(s, f"Testing {self.eval_job.name}… {done}/{len(QUICK_CONDITIONS)}", (RX + RW - 16, top + 160), 12, ui.ACCENT, anchor="midright")
        elif self.version and not any(k.split()[0] == self.version for k in drives) and self.mode not in ("teach", "fixit"):
            self.eval_button.label = f"Evaluate {self.version}"
            self.eval_button.draw(s)

    # ----- input -------------------------------------------------------------------
    def cycle_version(self, direction):
        if self.mode in ("teach", "fixit") or not self.versions:
            return
        i = self.versions.index(self.version) if self.version in self.versions else 0
        self.select_version(self.versions[(i + direction) % len(self.versions)])

    def attack(self, kind, value=None):
        if self.mode not in ("break", "fixit"):
            self.say("Switch to Break to change the conditions", ui.WARN)
            return
        if kind == "fog":
            self.weather.fog = (self.weather.fog + 1) % 3 if value is None else value
        elif kind == "rain":
            self.weather.rain = not self.weather.rain
        elif kind == "look":
            self.weather.look = not self.weather.look
        else:
            self.weather.faded = not self.weather.faded
        self.episode += 1

    def change_lr(self, direction):
        if not self.learner:
            return
        i = LEARNING_RATES.index(self.learner.lr) + direction
        if 0 <= i < len(LEARNING_RATES):
            self.learner.set_lr(LEARNING_RATES[i])

    def toggle_freeze(self):
        if self.learner:
            self.learner.set_freeze(not self.learner.freeze)
            self.say("Conv 1–3 frozen: only later layers learn" if self.learner.freeze else "All layers learning", ui.GOOD)

    def toggle_graphics(self):
        self.enhanced = not self.enhanced
        self.view = world_hd.render(self.track, self.car, self.weather, t=self.frame_no * DT, traffic=self.traffic)             if self.enhanced else self.frame
        self.say("Enhanced graphics on · the network's input is unchanged" if self.enhanced
                 else "Original graphics: exactly what the network sees", ui.GOOD)

    def toggle_replay(self):
        if self.learner:
            self.learner.replay = not self.learner.replay
            self.say("Replaying saved frames to avoid forgetting" if self.learner.replay
                     else "New frames only: watch for forgetting", ui.GOOD)

    def handle(self, event):
        pg = self.pg
        if event.type == pg.QUIT:
            return False
        if event.type == pg.KEYDOWN:
            modes = {pg.K_1: "teach", pg.K_2: "watch", pg.K_3: "break", pg.K_4: "fixit"}
            actions = {pg.K_f: lambda: self.attack("fog"), pg.K_r: lambda: self.attack("rain"),
                       pg.K_l: lambda: self.attack("faded"), pg.K_g: lambda: self.attack("look"), pg.K_v: self.toggle_graphics, pg.K_q: lambda: self.cycle_version(-1),
                       pg.K_e: lambda: self.cycle_version(1), pg.K_LEFTBRACKET: lambda: self.change_lr(-1),
                       pg.K_RIGHTBRACKET: lambda: self.change_lr(1), pg.K_z: self.toggle_freeze,
                       pg.K_x: self.toggle_replay, pg.K_n: lambda: self.new_track(random.randint(1000, 9999))}
            if event.key in modes:
                self.set_mode(modes[event.key])
            elif event.key in actions:
                actions[event.key]()
            elif event.key == pg.K_SPACE:
                self.paused = not self.paused
            elif event.key == pg.K_ESCAPE:
                return False
        elif event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
            pos = event.pos
            mode = self.mode_tabs.hit(pos)
            if mode:
                self.set_mode(mode)
            version = self.version_tabs.hit(pos)
            if version and version != self.version:
                self.select_version(version)
            fog = self.fog_tabs.hit(pos)
            if fog is not None:
                self.attack("fog", fog)
            if self.rain_switch.hit(pos):
                self.attack("rain")
            if self.faded_switch.hit(pos):
                self.attack("faded")
            if self.look_switch.hit(pos):
                self.attack("look")
            if self.graphics_switch.hit(pos):
                self.toggle_graphics()
            if self.new_track_button.hit(pos):
                self.new_track(random.randint(1000, 9999))
            tab = self.learn_tabs.hit(pos)
            if tab:
                self.tab = tab
            if self.tab == "train":
                if self.lr_down.hit(pos):
                    self.change_lr(-1)
                if self.lr_up.hit(pos):
                    self.change_lr(1)
                if self.freeze_switch.hit(pos):
                    self.toggle_freeze()
                if self.replay_switch.hit(pos):
                    self.toggle_replay()
            if self.tab == "eval" and self.eval_button.hit(pos):
                self.start_evaluation()
            for name, box in self.boxes.items():
                if box.inflate(16, 40).collidepoint(pos):
                    self.selected = name
                    self.tab = "inspect"
        return True

    def run(self, frames=None, screenshot=None, realtime=True):
        running, count, busy = True, 0, 0.0
        next_show = time.perf_counter()
        while running:
            start = time.perf_counter()
            for event in self.pg.event.get():
                running = self.handle(event) and running
            if not self.paused or count == 0:
                self.update()
            self.collect_evaluation()
            self.draw()
            busy += time.perf_counter() - start
            if realtime:
                # Show each frame at its exact slot, 1/30 s apart, however long it took to
                # draw; motion only looks smooth when frames arrive evenly. (Python 3.11's
                # sleep is precise on Windows, unlike pygame's clock, and lets the live
                # learner thread run while waiting.)
                next_show += 1 / FPS
                wait = next_show - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                elif wait < -1 / FPS:
                    next_show = time.perf_counter()     # fell behind: start a fresh schedule
            self.pg.display.flip()
            count += 1
            if frames and count >= frames:
                break
        if screenshot:
            self.pg.image.save(self.screen, screenshot)
        if frames:
            print(f"{count} frames, {busy / count * 1000:.1f} ms of work per frame "
                  f"(budget {1000 / FPS:.0f} ms), {self.crashes} crashes, {self.distance / 1000:.2f} km")
        if self.mode in ("teach", "fixit"):
            self.finish_learning()   # keep what was learned when the app closes
            if frames:
                print(self.status[0] if self.status else "")
        self.pg.quit()


def main():
    parser = argparse.ArgumentParser(description="Autopilot Academy")
    parser.add_argument("--frames", type=int, help="run this many frames, then quit (for testing)")
    parser.add_argument("--screenshot", help="save the last frame here")
    parser.add_argument("--mode", choices=list(MODES), default="watch")
    parser.add_argument("--fog", type=int, default=0)
    parser.add_argument("--rain", action="store_true")
    parser.add_argument("--faded", action="store_true")
    parser.add_argument("--look", action="store_true", help="start in the new look")
    parser.add_argument("--classic", action="store_true", help="original graphics in the big view")
    parser.add_argument("--version")
    parser.add_argument("--select", default="input", help="diagram element to inspect")
    parser.add_argument("--tab", default="train", choices=["train", "eval", "inspect"])
    parser.add_argument("--mouse", help="x,y: pretend the mouse is here (for testing hover)")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--fast", action="store_true", help="do not wait between frames (for testing)")
    parser.add_argument("--autoplay", action="store_true", help="in Teach, a scripted driver steers (for testing)")
    args = parser.parse_args()
    if args.headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    app = App(headless=args.headless)
    if args.version:
        app.select_version(args.version, quiet=True)
    app.set_mode(args.mode)
    app.weather = Weather(fog=args.fog, rain=args.rain, faded=args.faded, look=args.look)
    app.selected = args.select
    app.tab = args.tab
    app.autoplay = args.autoplay
    app.enhanced = not args.classic
    if args.mouse:
        mouse = tuple(int(v) for v in args.mouse.split(","))
        app.pg.mouse.get_pos = lambda: mouse
    app.run(args.frames, args.screenshot, realtime=not args.fast)


if __name__ == "__main__":
    main()
