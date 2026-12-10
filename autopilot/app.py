"""Autopilot Academy: a driving simulation on the left, the network working live on the right."""
import argparse
import json
import os
import random
import time
from collections import deque
from pathlib import Path

import numpy as np

from . import ui
from .driver import FUSION, LIVE_VERSIONS, VERSIONS, AIDriver, available_versions, load_version, save_version
from .evaluate import CONDITIONS, QuickEvaluation
from .learner import LEARNING_RATES, LiveLearner
from .model import count_params
from .neurons import NeuronGraph
from .paths import install_pretrained
from .scene import ai_view, draw_rays, render
from .sensors import LANE_NAMES, LANE_SCALE, LIDAR_RANGE, NOTHING, SensorFaults, lane_truth, lidar
from .world import CRASHES, DT, ENV_NAMES, ENVS, SPEED, Car, Track, Traffic, Weather, expert_steer, step

WIDTH, HEIGHT = 1520, 780
FPS = 30
ICON = Path(__file__).resolve().parent / "assets" / "icon.png"
TEACH_STEER = 0.45             # how far a steering key turns the wheel (Shift: full lock)
UNSEEN_TRACK = 100
LX, LW = 16, 840                       # left column: the simulation
RX, RW = 872, 632                      # right column: the network
SIM_CARD = (LX, 64, LW, 520)
VIEW = (LX + 20, 98, 800, 400)         # the driving view: exactly what the camera sees, before shrinking
CONTROLS_Y = 512
STEER_CARD = (LX, 596, LW, 168)
ARCH_CARD = (RX, 64, RW, 260)
NET_CARD = (RX, 336, RW, 244)
LEARN_CARD = (RX, 592, RW, 172)
HISTORY = 225                  # 15 s of decisions at 15 per second
ROWS = {"a": 120, "b": 230, "m": 175}  # vertical centres: camera branch, LiDAR branch, fused part
RAY_COLOURS = {0: ui.mix(ui.WHITE, ui.INK, 0.25), 1: ui.COBALT, 2: (90, 170, 235), 3: ui.EMBER, 4: (230, 160, 40)}
RAY_KINDS = [(1, "road edge"), (2, "barrier"), (3, "car ahead"), (4, "oncoming car")]

MODES = {
    "teach": ("Teach", "You drive; the network learns to copy you (saved as V3)."),
    "watch": ("Watch", "The network drives a track it has never seen."),
    "break": ("Break", "Change the weather or break a sensor and see what the network gets wrong."),
    "fixit": ("Fix It", "The network drives, the expert corrects it, and it retrains live (saved as V5)."),
}

# name, label, shape, inspector description, index into camera features, gradient part, row
DIAGRAM = [
    ("camera", "Camera", "3×80×160", "The camera image: 160 × 80 pixels.", None, None, "a"),
    ("conv1", "Conv 1", "24", "Camera CNN, 5×5 convolution: 24 filters respond to edges and colour.", 0, None, "a"),
    ("conv2", "Conv 2", "48", "Separable residual block: 48 filters combine edges into lines.", 1, None, "a"),
    ("conv3", "Conv 3", "96", "Separable residual block: 96 filters respond to lane lines and kerbs.", 2, None, "a"),
    ("conv4", "Conv 4", "128", "Separable residual block: 128 filters describe the road ahead.", 3, None, "a"),
    ("attn", "Attention", "10×20", "Softmax over 200 positions: where the camera network looks.", None, None, "a"),
    ("lanes", "Lanes", "5 + σ", "Camera network output: where the lane is, how it bends, how sure it is.", None, None, "a"),
    ("lidar", "LiDAR", "32 rays", "32 laser distances, −80° to +80°, up to 60 m. Sees cars and kerbs, not paint.", None, None, "b"),
    ("rayconv", "Ray conv", "24×32", "1-D convolutions across the fan of rays: 24 filters find gaps, kerbs, cars.", None, "ray_conv", "b"),
    ("rayattn", "Ray attention", "32", "Softmax over the 32 rays: which directions matter right now.", None, "ray_attn", "b"),
    ("fuse", "Fusion", "64", "Joins LiDAR features, lane measurements, sensor health and speed.", None, "fuse", "m"),
    ("gru", "GRU", "64", "Recurrent memory updated every decision: 64 values of recent context.", None, "gru", "m"),
    ("out", "Steering", "tanh", "Steering in [-1, 1] and a learned uncertainty, shown as confidence.", None, "steer", "m"),
]
WIDTHS = {"camera": 80, "conv1": 36, "conv2": 36, "conv3": 36, "conv4": 36, "attn": 50, "lanes": 48,
          "lidar": 100, "rayconv": 96, "rayattn": 96, "fuse": 64, "gru": 64, "out": 56}
CONV_SHAPES = {"conv1": (24, 40, 80), "conv2": (48, 20, 40), "conv3": (96, 10, 20), "conv4": (128, 10, 20)}
# What to do, shown at the bottom of the driving view
MODE_HINTS = {
    "teach": "Steer with ← → (or A D), hold Shift for sharp turns · stay in a lane, overtake slow cars · "
             "the network copies you",
    "watch": "The network drives on its own, from LiDAR and camera · press V (or Show rays) to see its LiDAR",
    "break": "Add fog or rain, fade the lines, or switch a sensor off · see what the network gets wrong",
    "fixit": "The network drives · the expert's correct steering retrains it live (DAgger) · "
             "watch the error fall",
}
SHORT_CONDITIONS = {"clear": "Clear", "light fog": "L. fog", "heavy fog": "H. fog", "rain": "Rain",
                    "faded lines": "Faded", "new look": "New look", "LiDAR off": "No LiDAR",
                    "camera off": "No cam"}


class App:
    def __init__(self, headless=False):
        import pygame
        self.pg = pygame
        pygame.init()
        pygame.display.set_caption("Autopilot Academy")
        if ICON.exists():
            pygame.display.set_icon(pygame.image.load(str(ICON)))
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.headless = headless

        install_pretrained()   # first run: copy the shipped models where the app can save new ones
        self.versions = available_versions()
        self.camera = load_version("camera")[0] if (FUSION / "camera.pt").exists() else None
        if self.camera is None:
            self.versions = []
        self.learner = LiveLearner() if (FUSION / "replay.npz").exists() else None
        report = FUSION / "report.json"
        self.report = json.loads(report.read_text()) if report.exists() else None
        self.mode = "watch"
        self.weather = Weather()
        self.faults = SensorFaults()
        self.show_rays = False
        self.rng = np.random.default_rng()
        self.rays = None
        self.paused = False
        self.status = None
        self.selected = "camera"
        self.tab = "train"
        self.updates = 0
        self.flash_until = 0.0
        self.crash_until = 0.0
        self.crash_kind = ""
        self.episode = 0
        self.eval_job = None
        self.eval_button = ui.TextButton((RX + RW - 144, LEARN_CARD[1] + 145, 128, 22), "Evaluate")
        self.autoplay = False
        self.env = "city"

        self.mode_tabs = ui.Segmented((WIDTH // 2 - 200, 10, 400, 32), MODES, {k: v[0] for k, v in MODES.items()})
        self.version_tabs = ui.Segmented((RX + RW - 308, 10, 308, 32), VERSIONS)
        self.fog_tabs = ui.Segmented((VIEW[0] + 60, CONTROLS_Y, 186, 28), [0, 1, 2], {0: "Off", 1: "Light", 2: "Heavy"}, 12)
        self.rain_switch = ui.Switch((VIEW[0] + 270, CONTROLS_Y + 4), "Rain")
        self.faded_switch = ui.Switch((VIEW[0] + 362, CONTROLS_Y + 4), "Faded lines")
        self.look_switch = ui.Switch((VIEW[0] + 494, CONTROLS_Y + 4), "New look")
        row2 = CONTROLS_Y + 40
        self.lidar_switch = ui.Switch((VIEW[0] + 60, row2), "LiDAR off")
        self.noise_switch = ui.Switch((VIEW[0] + 180, row2), "Noisy LiDAR")
        self.camera_switch = ui.Switch((VIEW[0] + 316, row2), "Camera off")
        self.rays_switch = ui.Switch((VIEW[0] + 444, row2), "Show rays")
        self.env_tabs = ui.Segmented((SIM_CARD[0] + SIM_CARD[2] - 16 - 430, SIM_CARD[1] + 6, 430, 26), list(ENVS),
                                     ENV_NAMES, 12)
        self.new_track_button = ui.TextButton((VIEW[0] + VIEW[2] - 92, CONTROLS_Y, 92, 28), "New track")
        self.learn_tabs = ui.Segmented((RX + RW - 300, LEARN_CARD[1] + 6, 284, 26), ["train", "eval", "inspect"],
                                       {"train": "Training", "eval": "Evaluation", "inspect": "Inspector"}, 12)
        self.lr_down = ui.IconButton((RX + 416, LEARN_CARD[1] + 58, 28, 24), "−")
        self.lr_up = ui.IconButton((RX + 518, LEARN_CARD[1] + 58, 28, 24), "+")
        self.freeze_switch = ui.Switch((RX + 416, LEARN_CARD[1] + 94), "Freeze LiDAR encoder")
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
        self.track = Track(seed, self.env)
        self.traffic = Traffic(self.track, seed=seed)
        self.car = Car()
        self.car.respawn(self.traffic)
        self.car.v = 16.0
        self.episode += 1   # never reused, so live learning never joins frames from two drives
        self.frame_no = 0
        self.player = 0.0
        self.command = 0.0
        self.reference = 0.0
        self.reset_stats()
        if self.__dict__.get("driver"):
            self.driver.reset()

    def select_version(self, name, quiet=False):
        model, info = load_version(name)
        self.driver = AIDriver(model, self.camera)
        self.params = count_params(model)
        self.camera_params = count_params(self.camera)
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
            self.say("Live learning needs the trained files: run train/train_driver.py", ui.BAD)
            return
        if self.mode in ("teach", "fixit"):
            self.finish_learning()
        self.mode = new
        if new in ("watch", "teach"):
            self.weather = Weather()
            self.faults = SensorFaults()
        if new in ("teach", "fixit"):
            state = {k: v.detach().clone() for k, v in self.driver.policy.state_dict().items()}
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
        if self.faults.lidar_off or self.faults.lidar_noise or self.faults.camera_off:
            conditions += " and a broken sensor"
        save_version(name, state, "trained just now", f"from {self.version}, {updates} live updates in {conditions}")
        self.forget_results(name)
        self.versions = available_versions()
        self.select_version(name, quiet=True)
        self.say(f"Saved {name} · {VERSIONS[name]} after {updates} updates", ui.GOOD, 4)

    def forget_results(self, name):
        """A version was retrained, so its old evaluation no longer applies."""
        if self.report:
            self.report["drives"] = {k: v for k, v in self.report["drives"].items() if k.split()[0] != name}
            (FUSION / "report.json").write_text(json.dumps(self.report, indent=2))

    def start_evaluation(self):
        if self.eval_job or not self.driver:
            return
        state = {k: v.detach().clone() for k, v in self.driver.policy.state_dict().items()}
        self.eval_job = QuickEvaluation(self.version, state)
        self.eval_job.start()
        self.say(f"Evaluating {self.version} on unseen tracks", ui.ACCENT)

    def collect_evaluation(self):
        job = self.eval_job
        if not (job and job.finished):
            return
        self.report = self.report or {"drives": {}}
        for cond, result in job.results.items():
            self.report["drives"][f"{job.name} {cond}"] = dict(result, quick=True)
        (FUSION / "report.json").write_text(json.dumps(self.report, indent=2))
        self.eval_job = None
        self.say(f"Evaluation of {job.name} finished", ui.ACCENT)

    def handle_crash(self, kind):
        self.crashes += 1
        self.crash_until = time.time() + 0.9
        self.crash_kind = CRASHES[kind]
        self.car.respawn(self.traffic)
        self.driver.reset()
        self.episode += 1

    # ----- simulation --------------------------------------------------------------
    def update(self):
        """One frame: simulate a tick, draw the view, and (15 times a second) let the
        network decide from that same picture, shrunk to 160 x 80."""
        self.advance()
        self.frame = render(self.track, self.car, self.weather, t=self.frame_no * DT, traffic=self.traffic)
        if self.frame_no % 2 == 0 and self.driver:
            self.think()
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
        """The network's decision (15 per second) and everything the right side shows:
        fire the LiDAR, shrink the camera picture to 160 x 80, and let the driver fuse them."""
        dist, kind = lidar(self.track, self.car, self.traffic, self.weather, self.faults, self.rng)
        self.rays = (dist, kind)
        self.lane_true = lane_truth(self.track, self.car)
        view = None if self.faults.camera_off else ai_view(self.frame)
        ai = self.driver.act(view, dist, self.car.v / SPEED, self.faults)
        expert = expert_steer(self.track, self.car, self.traffic)
        self.reference = self.player if self.mode == "teach" else expert
        self.command = ai
        self.mistake += 0.08 * (abs(ai - self.reference) - self.mistake)
        self.steer_hist.append(ai)
        self.ref_hist.append(self.reference)
        self.mistake_hist.append(self.mistake)
        if self.mode in ("teach", "fixit"):
            self.learner.add(self.driver.last["sample"], self.reference, self.episode)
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
        if feats is None:   # camera off: nothing flows through the camera network
            feats = [np.zeros(shape, np.float32) for shape in CONV_SHAPES.values()]
            view = np.full((80, 160, 3), 40, np.uint8)
        elif self.channels is None:
            self.channels = [np.argsort(f.mean(axis=(1, 2)))[-8:][::-1] for f in feats]
        self.view = view
        self.feats = feats
        self.input_small = self.pg.transform.smoothscale(ui.image_surface(view), (80, 40))
        # Attention relative to "looking everywhere equally": an unfocused network shows nothing
        raw = last["attention"] if last["attention"] is not None else np.zeros((10, 20), np.float32)
        even = 1 / raw.size
        att = np.clip((raw - even) / max(raw.max() - even, 4 * even), 0, 1)
        self.att = att
        self.att_small = ui.heat_surface(att, (50, 25), ui.WARM_LUT)
        ray_raw = last["ray_attention"]
        lo, hi = float(ray_raw.min()), float(ray_raw.max())
        self.ray_att = (ray_raw - lo) / max(hi - lo, 0.25 * hi, 1e-6)   # contrast, without inventing it
        rf = last["ray_features"]
        self.ray_heat = rf / max(rf.max(), 1e-6)
        self.ray_heat_small = ui.heat_surface(self.ray_heat, (96, 36))
        activity = {f"conv{i + 1}": float(f.mean()) for i, f in enumerate(feats)}
        activity["attn"] = float(att.mean())
        activity["lanes"] = float(np.abs(last["lane"]).mean())
        activity["rayconv"] = float(rf.mean())
        activity["rayattn"] = float(self.ray_att.mean())
        activity["fuse"] = float(last["fused"].mean())
        activity["gru"] = float(np.abs(last["memory"]).mean())
        activity["out"] = abs(last["steer"])
        for key, value in activity.items():
            self.activity_max[key] = max(self.activity_max.get(key, 1e-6) * 0.995, value)
        self.activity = {k: v / self.activity_max[k] for k, v in activity.items()}

        self.graph.update(self.driver.policy, last)
        sel = self.selected
        if sel in ("camera", "attn"):
            big = (216, 108)
            self.inspect = [self.pg.transform.smoothscale(ui.image_surface(view), big),
                            ui.glow_surface(att, big), ui.heat_surface(att, big, ui.WARM_LUT)]
        elif sel in CONV_SHAPES:
            f = feats[int(sel[-1]) - 1]
            channels = self.channels[int(sel[-1]) - 1] if self.channels else range(8)
            self.inspect = [ui.heat_surface(f[c] / max(f[c].max(), 1e-6), (112, 52)) for c in channels]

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
            ui.text(s, "Run train/collect_sensors.py (and --camera), train/train_camera.py, then "
                    "train/train_driver.py.", (RX + 16, 100), 13, ui.MUTED)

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
            ui.text(s, self.status[0], (self.env_tabs.rect.x - 14, cy + 13), 12, self.status[2], anchor="topright")
        self.env_tabs.selected = self.env
        self.env_tabs.draw(s)
        x, y, w, h = VIEW
        view = self.frame
        s.blit(view if view.get_size() == (w, h) else pg.transform.smoothscale(view, (w, h)), (x, y))
        if self.show_rays and self.rays is not None and not self.faults.lidar_off:
            attention = self.driver.last["ray_attention"] if self.driver and self.driver.last else None
            draw_rays(s.subsurface(VIEW), self.track, self.car, *self.rays, attention)
        if self.faults.camera_off:
            ui.label_box(s, "Camera off: the network gets no picture", (x + w // 2, y + 70), anchor="midtop",
                         bg=ui.EMBER + (225,))
        if self.mode == "teach":
            ui.label_box(s, "You are driving", (x + 12, y + 12))
        elif self.version:
            ui.label_box(s, f"Network driving · {self.version} {VERSIONS[self.version]}", (x + 12, y + 12))
        if self.mode in ("teach", "fixit"):
            ui.label_box(s, f"Learning live · update {self.updates}", (x + 12, y + 40), bg=ui.COBALT + (225,))
        hint = MODE_HINTS.get(self.mode)
        if self.mode == "watch" and self.show_rays:
            hint = "The network drives on its own, from LiDAR and camera · the lines are its LiDAR rays"
        if hint:
            ui.label_box(s, hint, (x + w // 2, y + h - 12), anchor="midbottom")
        right = x + w - 12
        for tag, on in ((f"{['', 'Light', 'Heavy'][self.weather.fog]} fog", self.weather.fog),
                        ("Rain", self.weather.rain), ("Faded lines", self.weather.faded),
                        ("New look", self.weather.look), ("LiDAR off", self.faults.lidar_off),
                        ("Noisy LiDAR", self.faults.lidar_noise), ("Camera off", self.faults.camera_off)):
            if on:
                right = ui.label_box(s, tag, (right, y + 12), anchor="topright", bg=ui.EMBER + (225,)).left - 6
        if now < self.crash_until:
            ui.label_box(s, f"Crash: {self.crash_kind}", (x + w // 2, y + h // 2), anchor="center", bg=ui.EMBER + (240,))
        if self.paused:
            ui.label_box(s, "Paused · Space to resume", (x + w // 2, y + h // 2 + 30), anchor="center")
        pg.draw.rect(s, ui.BORDER, VIEW, width=1)

        attacks = self.mode in ("break", "fixit")
        ui.text(s, "Weather", (x, CONTROLS_Y + 14), 12, ui.MUTED if attacks else ui.FAINT, anchor="midleft")
        ui.text(s, "Sensors", (x, CONTROLS_Y + 50), 12, ui.MUTED if attacks else ui.FAINT, anchor="midleft")
        self.fog_tabs.selected = self.weather.fog
        self.fog_tabs.enabled = {0, 1, 2} if attacks else set()
        self.fog_tabs.draw(s)
        self.rain_switch.on, self.rain_switch.enabled = self.weather.rain, attacks
        self.faded_switch.on, self.faded_switch.enabled = self.weather.faded, attacks
        self.look_switch.on, self.look_switch.enabled = self.weather.look, attacks
        self.rain_switch.draw(s)
        self.faded_switch.draw(s)
        self.look_switch.draw(s)
        for switch, on in ((self.lidar_switch, self.faults.lidar_off), (self.noise_switch, self.faults.lidar_noise),
                           (self.camera_switch, self.faults.camera_off)):
            switch.on, switch.enabled = on, attacks
            switch.draw(s)
        self.rays_switch.on = self.show_rays
        self.rays_switch.draw(s)
        self.new_track_button.draw(s)
        seen = "never seen in training" if self.seed >= 100 else "training track"
        ui.text(s, f"{ENV_NAMES[self.env]} track #{self.seed} · {seen}", (x + w, CONTROLS_Y + 50), 12,
                ui.MUTED, anchor="midright")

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
        """Positions of the architecture strip's elements: the camera branch on top, the
        LiDAR branch below, both joining the fused part on the right."""
        left, right = RX + 16, RX + 16 + 360
        self.boxes = {}
        for row in ("a", "b"):
            names = [d[0] for d in DIAGRAM if d[6] == row]
            gap = (right - left - sum(WIDTHS[n] for n in names)) / (len(names) - 1)
            x = float(left)
            for n in names:
                self.boxes[n] = self.pg.Rect(int(x), ROWS[row] - 26, WIDTHS[n], 52)
                x += WIDTHS[n] + gap
        names = [d[0] for d in DIAGRAM if d[6] == "m"]
        end = RX + RW - 16
        gap = (end - right - 24 - sum(WIDTHS[n] for n in names)) / (len(names) - 1)
        x = float(right + 24)
        for n in names:
            self.boxes[n] = self.pg.Rect(int(x), ROWS["m"] - 26, WIDTHS[n], 52)
            x += WIDTHS[n] + gap

    def draw_prism(self, rect, shape, level, selected):
        pg, s = self.pg, self.screen
        c, rows, cols = shape
        cy = rect.centery
        w, h, k = int(6 + c / 5), 12 + int(rows * 0.8), cols // 5
        x = rect.centerx - (w + k) // 2
        y = cy - h // 2 + k // 2
        base = np.array(ui.mix(ui.PAPER, ui.COBALT, 0.12 + 0.88 * float(np.clip(level, 0, 1))))
        front = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        top = [(x, y), (x + k, y - k), (x + w + k, y - k), (x + w, y)]
        side = [(x + w, y), (x + w + k, y - k), (x + w + k, y + h - k), (x + w, y + h)]
        edge = ui.INK if selected else ui.mix(ui.WHITE, ui.INK, 0.35)
        for poly, shade in ((side, 0.82), (top, 1.08), (front, 1.0)):
            pg.draw.polygon(s, tuple(int(min(255, v * shade)) for v in base), poly)
            pg.draw.polygon(s, edge, poly, 1)

    def draw_lidar_plot(self, rect, axis=False):
        """The LiDAR scan as a range profile: one bar per ray, left to right, as tall as
        the distance it measured and coloured by what it hit."""
        pg, s = self.pg, self.screen
        rect = pg.Rect(rect)
        pg.draw.rect(s, ui.mix(ui.WHITE, ui.INK, 0.03), rect)
        pg.draw.line(s, ui.BORDER, rect.bottomleft, rect.bottomright)
        if self.faults.lidar_off or self.rays is None:
            ui.text(s, "LiDAR off", rect.center, 11, ui.EMBER, bold=True, anchor="center")
            return
        dist, kind = self.rays
        bw = rect.w / len(dist)
        for i, (d, k) in enumerate(zip(dist, kind)):
            h = max(1, int(d / LIDAR_RANGE * (rect.h - 2)))
            colour = RAY_COLOURS[int(k)] if k != NOTHING else ui.mix(ui.WHITE, ui.INK, 0.14)
            pg.draw.rect(s, colour, (int(rect.x + i * bw), rect.bottom - h, max(1, int(bw) - 1), h))
        if axis:
            ui.text(s, "−80° left", (rect.x, rect.bottom + 4), 11, ui.MUTED)
            ui.text(s, "ahead", (rect.centerx, rect.bottom + 4), 11, ui.MUTED, anchor="midtop")
            ui.text(s, "right +80°", (rect.right, rect.bottom + 4), 11, ui.MUTED, anchor="topright")
            ui.text(s, f"{LIDAR_RANGE:.0f} m", (rect.x + 4, rect.y + 2), 10, ui.FAINT)

    def draw_lanes_mini(self, box):
        pg, s = self.pg, self.screen
        last = self.driver.last
        mid = box.centerx
        for i, v in enumerate(last["lane"]):
            y = box.y + 8 + i * 9
            pg.draw.line(s, ui.TRACK, (box.x, y), (box.right, y), 4)
            if last["camera_ok"]:
                pg.draw.line(s, ui.ACCENT, (mid, y), (mid + float(np.clip(v, -1, 1)) * box.w / 2, y), 4)
            pg.draw.line(s, ui.MUTED, (mid, y - 3), (mid, y + 3), 1)

    def draw_ray_attention(self, rect, values, label_axis=False):
        pg, s = self.pg, self.screen
        rect = pg.Rect(rect)
        bw = rect.w / len(values)
        for i, v in enumerate(values):
            h = max(1, int(v * (rect.h - 2)))
            colour = ui.mix(ui.ACCENT_SOFT, ui.EMBER, float(v))
            pg.draw.rect(s, colour, (int(rect.x + i * bw), rect.bottom - h, max(1, int(bw) - 1), h))
        pg.draw.line(s, ui.BORDER, (rect.x, rect.bottom), (rect.right, rect.bottom))
        if label_axis:
            ui.text(s, "−80° left", (rect.x, rect.bottom + 4), 11, ui.MUTED)
            ui.text(s, "ahead", (rect.centerx, rect.bottom + 4), 11, ui.MUTED, anchor="midtop")
            ui.text(s, "right +80°", (rect.right, rect.bottom + 4), 11, ui.MUTED, anchor="topright")

    def draw_grid(self, x, y, values, cell=4, scale=None):
        """Values as a grid of small squares, 16 per row: blue positive, orange negative."""
        scale = scale or max(float(np.abs(values).max()), 1e-6)
        for i, value in enumerate(values):
            r, c = divmod(i, 16)
            self.pg.draw.rect(self.screen, self.memory_colour(value / scale),
                              (x + c * cell, y + r * cell, cell - 1, cell - 1), border_radius=1 if cell > 6 else 0)

    def draw_network(self):
        pg, s = self.pg, self.screen
        learning = self.mode in ("teach", "fixit")
        last = self.driver.last
        note = f"camera CNN {self.camera_params:,} + driving network {self.params:,} weights · click a part"
        ui.card(s, ARCH_CARD, f"Sensor fusion · {self.version}", note)
        if time.time() < self.flash_until:
            ui.text(s, "weights updated", (RX + RW - 16, 77), 12, ui.GOOD, anchor="topright")
        line = ui.mix(ui.WHITE, ui.INK, 0.22)
        for row in ("a", "b", "m"):
            names = [d[0] for d in DIAGRAM if d[6] == row]
            for a, b in zip(names, names[1:]):
                ra, rb = self.boxes[a], self.boxes[b]
                pg.draw.line(s, line, (ra.right + 3, ROWS[row]), (rb.left - 3, ROWS[row]))
        fuse = self.boxes["fuse"]
        elbow = fuse.left - 12
        for src in ("lanes", "rayattn"):
            r = self.boxes[src]
            pg.draw.lines(s, line, False, [(r.right + 3, r.centery), (elbow, r.centery), (elbow, fuse.centery),
                                           (fuse.left - 3, fuse.centery)])
        grads = self.learner.grad_norms if (learning and self.learner) else {}
        top_grad = max(grads.values()) if grads else 0
        for name, label, shape, _, _, part, row in DIAGRAM:
            box = self.boxes[name]
            cy = ROWS[row]
            sel = name == self.selected and self.tab == "inspect"
            cx = box.centerx
            if name == "camera":
                ui.framed(s, self.input_small, (box.x, cy - 20))
            elif name in CONV_SHAPES:
                self.draw_prism(box, CONV_SHAPES[name], self.activity[name], sel)
            elif name == "attn":
                ui.framed(s, self.att_small, (box.x, cy - 12))
            elif name == "lanes":
                self.draw_lanes_mini(box)
            elif name == "lidar":
                self.draw_lidar_plot((box.x, cy - 25, box.w, 50))
            elif name == "rayconv":
                ui.framed(s, self.ray_heat_small, (box.x, cy - 18))
            elif name == "rayattn":
                self.draw_ray_attention((box.x, cy - 18, box.w, 36), self.ray_att)
            elif name == "fuse":
                self.draw_grid(box.x, cy - 8, last["fused"])
            elif name == "gru":
                self.draw_grid(box.x, cy - 8, last["memory"], scale=1.0)
            else:
                steer = last["steer"]
                pg.draw.arc(s, ui.TRACK, (cx - 24, cy - 22, 48, 48), 0, np.pi, 4)
                angle = np.pi / 2 - steer * np.pi / 2
                pg.draw.line(s, ui.ACCENT, (cx, cy + 2), (cx + 20 * np.cos(angle), cy + 2 - 20 * np.sin(angle)), 3)
                pg.draw.circle(s, ui.ACCENT, (cx, cy + 2), 3)
            if sel:
                pg.draw.rect(s, ui.ACCENT, box.inflate(8, 6), width=1, border_radius=6)
            ui.text(s, label, (cx, cy + 30), 11, ui.ACCENT if sel else ui.TEXT, bold=True, anchor="midtop")
            ui.text(s, shape, (cx, cy + 44), 10, ui.MUTED, anchor="midtop")
            if name not in ("camera", "lidar"):
                ui.meter(s, (cx - 16, cy + 60, 32, 3), self.activity[name], ui.ACCENT_SOFT)
                if learning and part:
                    g = grads.get(part, 0.0)
                    ui.meter(s, (cx - 16, cy + 67, 32, 3), g / top_grad if top_grad else 0,
                             ui.INK if g > 0 else ui.TRACK)
        lx, ly = self.boxes["fuse"].x, ROWS["b"] + 40
        ui.meter(s, (lx, ly + 5, 32, 3), 0.7, ui.ACCENT_SOFT)
        ui.text(s, "activation of each part", (lx + 40, ly), 10, ui.MUTED)
        ui.meter(s, (lx, ly + 21, 32, 3), 0.7 if learning else 0, ui.INK if learning else ui.TRACK)
        ui.text(s, "gradient (only while learning)", (lx + 40, ly + 16), 10, ui.MUTED if learning else ui.FAINT)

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
        notes = []
        if self.selected in ("camera", "attn"):
            ui.framed(s, self.inspect[0], (x0, y0))
            ui.framed(s, self.inspect[0], (x0 + 232, y0))
            s.blit(self.inspect[1], (x0 + 232, y0))
            notes = ["Camera input", "Attention over the input:", "red = where the camera", "network is looking"]
        elif self.selected in CONV_SHAPES:
            for j, m in enumerate(self.inspect):
                ui.framed(s, m, (x0 + (j % 4) * 120, y0 + (j // 4) * 56))
            c, rows, cols = CONV_SHAPES[self.selected]
            notes = [f"{c} maps of {rows}×{cols}:", "the 8 most active;", "darker blue =", "stronger response"]
        elif self.selected == "lanes":
            ui.text(s, "camera", (x0 + 200, y0 - 4), 11, ui.MUTED, anchor="topright")
            ui.text(s, "true", (x0 + 260, y0 - 4), 11, ui.MUTED, anchor="topright")
            ui.text(s, "unsure ±", (x0 + 330, y0 - 4), 11, ui.MUTED, anchor="topright")
            sigma = last["lane_sigma"]
            for i, name in enumerate(LANE_NAMES):
                yy = y0 + 14 + i * 17
                unit, k = ("°", np.degrees(LANE_SCALE[i])) if i == 1 else (" m", LANE_SCALE[i])
                ui.text(s, name, (x0, yy), 12, ui.MUTED)
                cam = f"{last['lane'][i] * k:+.1f}{unit}" if last["camera_ok"] else "–"
                ui.text(s, cam, (x0 + 200, yy), 12, ui.ACCENT, bold=True, anchor="topright")
                ui.text(s, f"{self.lane_true[i] * k:+.1f}{unit}", (x0 + 260, yy), 12, ui.EXPERT, anchor="topright")
                if sigma is not None:
                    ui.text(s, f"{sigma[i] * k:.1f}{unit}", (x0 + 330, yy), 12, ui.MUTED, anchor="topright")
            notes = ["What the camera network", "measures vs the truth.", "It only sees paint, so",
                     "faded lines make it unsure."]
        elif self.selected == "lidar":
            self.draw_lidar_plot((x0, y0, 448, 82), axis=True)
            for i, (k, name) in enumerate(RAY_KINDS + [(0, "nothing in range")]):
                yy = y0 - 2 + i * 18
                pg.draw.rect(s, RAY_COLOURS[k] if k else ui.mix(ui.WHITE, ui.INK, 0.14), (x0 + 464, yy + 4, 12, 10))
                ui.text(s, name, (x0 + 482, yy), 12, ui.MUTED)
            if self.weather.fog:
                ui.text(s, f"fog: range cut to {[60, 40, 22][self.weather.fog]} m", (x0 + 440, y0 + 2), 11, ui.EMBER,
                        anchor="topright")
        elif self.selected == "rayconv":
            ui.framed(s, ui.heat_surface(self.ray_heat, (448, 96)), (x0, y0))
            notes = ["24 filters (rows)", "× 32 rays (columns),", "left to right.", "darker = stronger"]
        elif self.selected == "rayattn":
            self.draw_ray_attention((x0, y0, 448, 80), self.ray_att, label_axis=True)
            notes = ["How much each ray", "counts right now,", "least to most.", "Watch it follow cars."]
        elif self.selected in ("fuse", "gru"):
            values = last["fused"] if self.selected == "fuse" else last["memory"]
            self.draw_grid(x0, y0, values, cell=26, scale=None if self.selected == "fuse" else 1.0)
            notes = (["64 values from: LiDAR", "features, 5 lane values,", "sensor health, speed.", "darker = larger"]
                     if self.selected == "fuse" else ["blue +, orange −", "carried from one", "decision to the next"])
        else:
            sigma = last["sigma"]
            rows = [("Steering output", f"{last['steer']:+.3f}", (last["steer"], True)),
                    ("Expert steering" if self.mode != "teach" else "Your steering", f"{self.reference:+.3f}",
                     (self.reference, True)),
                    ("Predicted uncertainty σ", f"{sigma:.3f}", (min(sigma / 0.3, 1), False))]
            for i, (label, value, (v, centre)) in enumerate(rows):
                yy = y0 + 4 + i * 26
                ui.text(s, label, (x0, yy), 12, ui.MUTED)
                ui.text(s, value, (x0 + 180, yy), 13, bold=True)
                ui.meter(s, (x0 + 250, yy + 6, 320, 6), v, ui.ACCENT if i != 1 else ui.EXPERT, centre)
            health = (f"LiDAR {'working' if last['lidar_ok'] else 'off'} · camera "
                      f"{'working' if last['camera_ok'] else 'off'}")
            ui.text(s, f"Sensors: {health}", (x0, y0 + 82), 12, ui.MUTED)
        for i, note in enumerate(notes):
            ui.text(s, note, (x0 + 464, y0 - 2 + i * 18), 12, ui.MUTED)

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
        cols = [x0 + 128 + i * 59 for i in range(len(CONDITIONS))]
        ui.text(s, "Model", (x0, top + 36), 11, ui.MUTED, bold=True)
        for x, cond in zip(cols, CONDITIONS):
            ui.text(s, SHORT_CONDITIONS[cond], (x, top + 36), 11, ui.MUTED, bold=True)
        self.pg.draw.line(s, ui.BORDER, (x0, top + 51), (RX + RW - 16, top + 51))
        quick = False
        for i, name in enumerate(self.versions):
            y = top + 55 + i * 12
            current = name == self.version
            tested = any(k.split()[0] == name for k in drives)
            ui.text(s, f"{name} · {VERSIONS[name]}", (x0, y), 12, ui.ACCENT if current else ui.TEXT, bold=current)
            if not tested:
                ui.text(s, "not evaluated yet", (cols[0], y), 12, ui.FAINT)
                continue
            for x, cond in zip(cols, CONDITIONS):
                r = drives.get(f"{name} {cond}")
                if r is None:
                    ui.text(s, "–", (x, y), 12, ui.FAINT)
                    continue
                rate = r["crashes"] / max(r["km"], 1e-6)
                color = ui.COBALT if rate < 0.5 else ui.WARN if rate < 3 else ui.EMBER
                star = "*" if r.get("quick") else ""
                quick = quick or bool(star)
                ui.text(s, f"{rate:.1f}{star}", (x, y), 12, color, bold=True)
        note = "Crashes per km, one unseen track in each of the 5 settings (lower is better)"
        if quick:
            note += " · * quick test, 20 s each"
        ui.text(s, note, (x0, top + 154), 11, ui.MUTED)
        if self.eval_job:
            done = len(self.eval_job.results)
            ui.text(s, f"Testing {self.eval_job.name}… {done}/{len(CONDITIONS)}", (RX + RW - 16, top + 160), 12,
                    ui.ACCENT, anchor="midright")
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
        elif kind == "lidar":
            self.faults.lidar_off = not self.faults.lidar_off
        elif kind == "noise":
            self.faults.lidar_noise = not self.faults.lidar_noise
        elif kind == "camera":
            self.faults.camera_off = not self.faults.camera_off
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
            self.say("LiDAR encoder frozen: only fusion, memory and steering learn" if self.learner.freeze
                     else "The whole driving network is learning", ui.GOOD)

    def set_env(self, env):
        """Drive the same unseen track number in another setting."""
        if env == self.env:
            return
        self.env = env
        self.new_track(self.seed)
        self.frame = render(self.track, self.car, self.weather, t=0.0, traffic=self.traffic)
        if self.driver:
            self.think()
        self.say(f"{ENV_NAMES[env]}: the same network, a different world", ui.GOOD)

    def cycle_env(self):
        self.set_env(ENVS[(ENVS.index(self.env) + 1) % len(ENVS)])

    def toggle_rays(self):
        self.show_rays = not self.show_rays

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
                       pg.K_l: lambda: self.attack("faded"), pg.K_g: lambda: self.attack("look"), pg.K_t: self.cycle_env, pg.K_q: lambda: self.cycle_version(-1),
                       pg.K_e: lambda: self.cycle_version(1), pg.K_LEFTBRACKET: lambda: self.change_lr(-1),
                       pg.K_RIGHTBRACKET: lambda: self.change_lr(1), pg.K_z: self.toggle_freeze,
                       pg.K_x: self.toggle_replay, pg.K_n: lambda: self.new_track(random.randint(1000, 9999)),
                       pg.K_k: lambda: self.attack("lidar"), pg.K_m: lambda: self.attack("noise"),
                       pg.K_c: lambda: self.attack("camera"), pg.K_v: self.toggle_rays}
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
            for switch, kind in ((self.lidar_switch, "lidar"), (self.noise_switch, "noise"),
                                 (self.camera_switch, "camera")):
                if switch.hit(pos):
                    self.attack(kind)
            if self.rays_switch.hit(pos):
                self.toggle_rays()
            env = self.env_tabs.hit(pos)
            if env:
                self.set_env(env)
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
                if box.inflate(6, 24).collidepoint(pos):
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
                    if self.learner:
                        self.learner.idle.set()     # live learning trains while the app waits
                    time.sleep(wait)
                    if self.learner:
                        self.learner.idle.clear()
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
    parser.add_argument("--lidar-off", action="store_true")
    parser.add_argument("--lidar-noise", action="store_true")
    parser.add_argument("--camera-off", action="store_true")
    parser.add_argument("--rays", action="store_true", help="start with the LiDAR rays drawn on the view")
    parser.add_argument("--env", choices=list(ENVS), default="city", help="the setting to drive in")
    parser.add_argument("--version")
    parser.add_argument("--select", default="camera", help="diagram element to inspect")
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
    app.faults = SensorFaults(lidar_off=args.lidar_off, lidar_noise=args.lidar_noise, camera_off=args.camera_off)
    app.selected = args.select
    app.tab = args.tab
    app.autoplay = args.autoplay
    app.show_rays = args.rays
    app.set_env(args.env)
    if args.mouse:
        mouse = tuple(int(v) for v in args.mouse.split(","))
        app.pg.mouse.get_pos = lambda: mouse
    app.run(args.frames, args.screenshot, realtime=not args.fast)


if __name__ == "__main__":
    main()
