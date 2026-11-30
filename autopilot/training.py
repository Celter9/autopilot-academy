"""Pieces shared by offline training and live learning in the app."""
import numpy as np
import torch
import torch.nn.functional as F

from .model import to_input

SEQ = 10      # frames per training sequence (about 0.7 s at 15 fps)
WARM = 3      # first frames of each sequence only warm up the GRU memory, no loss


def window_starts(episodes):
    """Indices where SEQ consecutive frames all come from the same drive."""
    episodes = np.asarray(episodes)
    return np.nonzero(episodes[:len(episodes) - SEQ + 1] == episodes[SEQ - 1:])[0]


def batch(views, steer, starts, n, device, augment=True):
    """Pick n random sequences. views: uint8 (N, 80, 160, 3), steer: (N,), numpy or torch."""
    idx = starts[np.random.randint(0, len(starts), n)][:, None] + np.arange(SEQ)
    if torch.is_tensor(views):
        idx = torch.as_tensor(idx, device=views.device)
    x = to_input(views[idx], device)
    y = torch.as_tensor(steer[idx], device=device, dtype=torch.float32)
    if augment:
        # Mirror half the sequences: a left bend becomes a right bend, so steering flips sign
        flip = torch.rand(n, device=device) < 0.5
        x[flip] = x[flip].flip(-1)
        y[flip] = -y[flip]
        # Random brightness, so the network does not rely on exact colours
        x = (x + 0.5) * torch.empty(n, 1, 1, 1, 1, device=device).uniform_(0.8, 1.2) - 0.5
    return x, y


def steering_loss(out, y):
    """Huber loss on steering, weighted towards turns, plus a small uncertainty term.

    Turns are weighted up because most driving is nearly straight, and a network that
    only learns "go straight" would look good on average but crash on every bend.
    """
    mu, log_sigma, y = out["steer"][:, WARM:], out["log_sigma"][:, WARM:], y[:, WARM:]
    weight = 1 + 3 * y.abs()
    huber = (F.smooth_l1_loss(mu, y, reduction="none", beta=0.1) * weight).mean()
    nll = (0.5 * ((y - mu.detach()) / log_sigma.exp()) ** 2 + log_sigma).mean()
    return huber + 0.05 * nll, (mu - y).abs().mean()


def freeze_early_layers(model):
    """Transfer learning: keep the early vision layers fixed and train only the rest."""
    for part in (model.stem, model.stage1, model.stage2):
        for p in part.parameters():
            p.requires_grad_(False)
    return [p for p in model.parameters() if p.requires_grad]
