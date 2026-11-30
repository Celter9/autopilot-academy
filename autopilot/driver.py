"""Saved network versions and the AI driver that uses one to steer."""
import torch

from .model import DriveNet, to_input
from .paths import MODELS

VERSIONS = {
    "V0": "Untrained",
    "V1": "Early training",
    "V2": "Base model",
    "V3": "Your driving",
    "V4": "Fog-trained",
    "V5": "Fixed live",
    "V6": "Randomized",
}
LIVE_VERSIONS = {"teach": "V3", "fixit": "V5"}   # where live learning saves its result

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def version_path(name):
    return MODELS / f"{name}.pt"


def save_version(name, model, source, note=""):
    """Save a version from a model or a state dict. source: "pre-trained" or "trained just now"."""
    MODELS.mkdir(parents=True, exist_ok=True)
    state = model if isinstance(model, dict) else model.state_dict()
    state = {k: v.detach().cpu().clone() for k, v in state.items()}
    torch.save({"name": name, "label": VERSIONS[name], "source": source, "note": note, "state": state},
               version_path(name))


def load_version(name, device=DEVICE):
    data = torch.load(version_path(name), map_location="cpu", weights_only=False)
    model = DriveNet()
    model.load_state_dict(data["state"])
    return model.to(device).eval(), data


def available_versions():
    return [name for name in VERSIONS if version_path(name).exists()]


class AIDriver:
    """Feeds camera views to the network one at a time, keeping its GRU memory between calls."""

    def __init__(self, model, device=DEVICE):
        self.model = model.to(device).eval()
        self.device = device
        self.hidden = None
        self.last = None

    def reset(self):
        self.hidden = None

    def load_state(self, state):
        self.model.load_state_dict(state)

    @torch.no_grad()
    def act(self, view, details=True):
        out = self.model(to_input(view[None, None], self.device), self.hidden)
        self.hidden = out["hidden"]
        if not details:
            return float(out["steer"][0, 0])
        self.last = {
            "steer": float(out["steer"][0, 0]),
            "sigma": float(out["log_sigma"][0, 0].exp()),
            "attention": out["attention"][0, 0].cpu().numpy(),
            "features": [f[0].cpu().numpy() for f in out["features"]],
            "memory": self.hidden[0, 0].cpu().numpy(),
            "pooled": out["pooled"][0, 0].cpu().numpy(),
            "dense": out["dense"][0, 0].cpu().numpy(),
        }
        return self.last["steer"]
