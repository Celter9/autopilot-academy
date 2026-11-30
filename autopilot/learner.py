"""Live learning: trains a copy of the network in a background thread while the game runs.

Every few training steps the new weights are published, and the app swaps them into
the car, so you can watch the driving change as it learns.
"""
import threading
import time

import numpy as np
import torch

from .driver import DEVICE
from .model import DriveNet
from .paths import MODELS
from .training import SEQ, WARM, batch, freeze_early_layers, steering_loss, window_starts

CAPACITY = 6000
NEW_PER_BATCH = 8
OLD_PER_BATCH = 8
PUBLISH_EVERY = 10
LEARNING_RATES = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
GRADIENT_PARTS = ("stem", "stage1", "stage2", "stage3", "attn", "gru", "steer")


class LiveLearner:
    def __init__(self, device=DEVICE):
        self.device = device
        replay = np.load(MODELS / "replay.npz")
        n = len(replay["views"])
        self.old_views = replay["views"].reshape(n * SEQ, *replay["views"].shape[2:])
        self.old_steer = replay["steer"].reshape(-1)
        self.old_starts = np.arange(n) * SEQ
        self.lock = threading.Lock()          # guards the frame buffer and published weights
        self.train_lock = threading.Lock()    # guards the model while a training step runs
        self.thread = None
        self.running = False
        # Settings you can change live from the app
        self.lr = 1e-3
        self.freeze = True     # transfer learning: keep the early vision layers fixed
        self.replay = True     # mix saved clear-weather frames into every batch

    def start(self, state, adapt_bn):
        """Begin learning from `state`. adapt_bn also re-tunes the frozen layers' normalisation
        statistics to the new conditions (a quick form of domain adaptation)."""
        self.model = DriveNet().to(self.device)
        self.model.load_state_dict(state)
        self.adapt_bn = adapt_bn
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        self.set_freeze(self.freeze)
        self.views = np.zeros((CAPACITY, 80, 160, 3), np.uint8)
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
            self._apply_freeze(freeze)

    def _apply_freeze(self, freeze):
        self.model.train()
        for p in self.model.parameters():
            p.requires_grad_(True)
        if freeze:
            freeze_early_layers(self.model)
            if not self.adapt_bn:
                for part in (self.model.stem, self.model.stage1, self.model.stage2):
                    part.eval()

    def add(self, view, label, episode):
        with self.lock:
            if self.count == CAPACITY:   # keep the newest half
                half = CAPACITY // 2
                for arr in (self.views, self.labels, self.episodes):
                    arr[:half] = arr[half:]
                self.count = half
            self.views[self.count] = view
            self.labels[self.count] = label
            self.episodes[self.count] = episode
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

    def _run(self):
        steps = 0
        while self.running:
            with self.lock:
                count = self.count
                starts = window_starts(self.episodes[:count]) if count >= SEQ * 4 else []
                if len(starts):
                    new_x, new_y = batch(self.views[:count], self.labels[:count], starts,
                                         NEW_PER_BATCH, self.device)
            if not len(starts):
                time.sleep(0.05)
                continue
            if self.replay:
                old_x, old_y = batch(self.old_views, self.old_steer, self.old_starts, OLD_PER_BATCH, self.device)
                new_x, new_y = torch.cat([new_x, old_x]), torch.cat([new_y, old_y])
            with self.train_lock:
                out = self.model(new_x)
                loss, _ = steering_loss(out, new_y)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                self._record_gradients()
                self.opt.step()
            steps += 1
            new_error = (out["steer"][:NEW_PER_BATCH, WARM:] - new_y[:NEW_PER_BATCH, WARM:]).abs().mean().item()
            self.errors.append(new_error)
            if len(self.errors) > 1000:
                del self.errors[:500]
            if steps % PUBLISH_EVERY == 0:
                state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
                with self.lock:
                    self.published = state
                    self.updates += 1
            time.sleep(0.02)   # leave time for the game to run smoothly
