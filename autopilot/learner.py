"""Live learning: trains a copy of the driving network in a background thread while the
app runs.

The driving network reads sensor measurements (32 LiDAR distances, 5 lane measurements
from the camera network, sensor health and speed), so live learning stores those, not
images, and each training step is tiny. Every few steps the new weights are published,
and the app swaps them into the car, so you can watch the driving change as it learns.

Training steps run while the app is idle, waiting for its next frame (the app sets
`idle`). Running at any moment made the two threads take turns at Python's interpreter
lock, and the driving view slowed down by about 4 ms a frame. If the app never waits
(a slow computer), a step still runs every IDLE_WAIT seconds, so learning never stops.
"""
import threading
import time

import numpy as np
import torch

from .driver import DEVICE
from .model import DrivePolicy
from .paths import MODELS
from .training import SEQ, WARM, steering_loss, window_starts

CAPACITY = 20000
NEW_PER_BATCH = 16
OLD_PER_BATCH = 16
PUBLISH_EVERY = 10
IDLE_WAIT = 0.1          # seconds to wait for an idle moment before training anyway
LEARNING_RATES = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
GRADIENT_PARTS = ("ray_conv", "ray_attn", "fuse", "gru", "steer")
FROZEN_PARTS = ("ray_conv", "ray_attn")       # transfer learning: keep how it reads the LiDAR


class LiveLearner:
    def __init__(self, device=DEVICE):
        self.device = device
        replay = np.load(MODELS / "fusion" / "replay.npz")
        to = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=device)   # noqa: E731
        self.old = {k: to(replay[k]) for k in ("rays", "lanes", "speed", "steer")}   # (clips, SEQ, ...)
        self.lock = threading.Lock()          # guards the sample buffer and published weights
        self.idle = threading.Event()         # set by the app while it waits for its next frame
        self.train_lock = threading.Lock()    # guards the model while a training step runs
        self.thread = None
        self.running = False
        # Settings you can change live from the app
        self.lr = 1e-3
        self.freeze = True     # transfer learning: keep the LiDAR encoder fixed
        self.replay = True     # mix saved clips of the expert's driving into every batch

    def start(self, state, adapt_bn=False):
        self.model = DrivePolicy().to(self.device)
        self.model.load_state_dict(state)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        self.set_freeze(self.freeze)
        self.rays = np.zeros((CAPACITY, 32), np.float32)
        self.lanes = np.zeros((CAPACITY, 5), np.float32)
        self.extra = np.zeros((CAPACITY, 3), np.float32)
        self.labels = np.zeros(CAPACITY, np.float32)
        self.episodes = np.zeros(CAPACITY, np.int64)
        self.count = 0
        self.frames_seen = 0
        self.updates = 0
        self.errors = []
        self.grad_norms = {}
        self.published = None
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def set_lr(self, lr):
        self.lr = lr
        if self.running:
            for group in self.opt.param_groups:
                group["lr"] = lr

    def set_freeze(self, freeze):
        """Frozen layers get no gradient, so the optimiser leaves them unchanged."""
        self.freeze = freeze
        if not hasattr(self, "model"):
            return
        with self.train_lock:
            for name, module in self.model.named_children():
                for p in module.parameters():
                    p.requires_grad_(not (freeze and name in FROZEN_PARTS))

    def add(self, sample, label, episode):
        """sample: (rays closeness (32), lane measurements (5), extra (3)) the driver just used."""
        rays, lane, extra = sample
        with self.lock:
            if self.count == CAPACITY:   # keep the newest half
                half = CAPACITY // 2
                for arr in (self.rays, self.lanes, self.extra, self.labels, self.episodes):
                    arr[:half] = arr[half:]
                self.count = half
            i = self.count
            self.rays[i], self.lanes[i], self.extra[i] = rays, lane, extra
            self.labels[i], self.episodes[i] = label, episode
            self.count += 1
            self.frames_seen += 1

    def _record_gradients(self):
        """Size of the gradient reaching each part of the network (0 for frozen parts)."""
        for name in GRADIENT_PARTS:
            grads = [p.grad for p in getattr(self.model, name).parameters() if p.grad is not None]
            norm = float(torch.sqrt(sum((g * g).sum() for g in grads))) if grads else 0.0
            self.grad_norms[name] = 0.8 * self.grad_norms.get(name, norm) + 0.2 * norm

    def take_update(self):
        """Newest published weights, or None if nothing new since the last call."""
        with self.lock:
            state, self.published = self.published, None
            return state

    def stop(self):
        """Stop learning. Returns the final weights and how many updates were published."""
        self.running = False
        if self.thread:
            self.thread.join(timeout=5)
        self.thread = None
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}, self.updates

    def _new_batch(self, count):
        starts = window_starts(self.episodes[:count])
        if not len(starts):
            return None
        idx = starts[np.random.randint(0, len(starts), NEW_PER_BATCH)][:, None] + np.arange(SEQ)
        to = lambda a: torch.as_tensor(a[idx], device=self.device)   # noqa: E731
        return to(self.rays), to(self.lanes), to(self.extra), to(self.labels)

    def _old_batch(self):
        pick = torch.randint(0, len(self.old["steer"]), (OLD_PER_BATCH,), device=self.device)
        o = self.old
        extra = torch.stack([torch.ones_like(o["speed"][pick]), torch.ones_like(o["speed"][pick]),
                             o["speed"][pick]], dim=-1)
        return o["rays"][pick], o["lanes"][pick], extra, o["steer"][pick]

    def _run(self):
        steps = 0
        while self.running:
            self.idle.wait(IDLE_WAIT)
            with self.lock:
                count = self.count
                new = self._new_batch(count) if count >= SEQ * 4 else None
            if new is None:
                time.sleep(0.05)
                continue
            parts = [new, self._old_batch()] if self.replay else [new]
            rays, lanes, extra, y = (torch.cat(p) for p in zip(*parts))
            with self.train_lock:
                self.model.train()
                out = self.model(rays, lanes, extra)
                loss, _ = steering_loss(out, y)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                self._record_gradients()
                self.opt.step()
            steps += 1
            error = (out["steer"][:NEW_PER_BATCH, WARM:] - y[:NEW_PER_BATCH, WARM:]).abs().mean().item()
            self.errors.append(error)
            if len(self.errors) > 1000:
                del self.errors[:500]
            if steps % PUBLISH_EVERY == 0:
                state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
                with self.lock:
                    self.published = state
                    self.updates += 1
            time.sleep(0.005)
