"""Saved networks and the AI driver that uses them to steer.

    camera image --CameraNet--> 5 lane measurements --+
    LiDAR rays   ---------------> 32 distances -------+--> DrivePolicy --> steering
                                  sensor health ------+

Saved models live in <AUTOPILOT_HOME>/models/fusion: camera.pt (the camera network,
trained once) and V0.pt, V1.pt, ... (versions of the driving network).
"""
import os

import numpy as np
import torch

from .model import CameraNet, DrivePolicy, to_input
from .paths import MODELS
from .sensors import LIDAR_RANGE, SensorFaults

VERSIONS = {
    "V0": "Untrained",
    "V1": "Early training",
    "V2": "Base model",
    "V3": "Your driving",
    "V4": "Robust",
    "V5": "Fixed live",
}
LIVE_VERSIONS = {"teach": "V3", "fixit": "V5"}   # where live learning saves its result
FUSION = MODELS / "fusion"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cpu" and "OMP_NUM_THREADS" not in os.environ:
    # The networks are tiny: on a CPU, many threads cost more in coordination than they
    # save (16 threads: 28 ms per frame, 2 threads: 24 ms)
    torch.set_num_threads(2)


def version_path(name):
    return FUSION / f"{name}.pt"


def save_version(name, model, source="", note="", **meta):
    """Save a driving-network version (or "camera") from a model or a state dict."""
    FUSION.mkdir(parents=True, exist_ok=True)
    state = model if isinstance(model, dict) else model.state_dict()
    state = {k: v.detach().cpu().clone() for k, v in state.items()}
    torch.save({"name": name, "label": VERSIONS.get(name, name), "source": source, "note": note,
                "state": state, **meta}, version_path(name))


def load_version(name, device=DEVICE):
    """Load a driving-network version, or the camera network when name is "camera"."""
    data = torch.load(version_path(name), map_location="cpu", weights_only=False)
    model = CameraNet() if name == "camera" else DrivePolicy()
    model.load_state_dict(data["state"])
    return model.to(device).eval(), data


def available_versions():
    return [name for name in VERSIONS if version_path(name).exists()]


def closeness(dist):
    """LiDAR distance -> 0 (nothing within range) .. 1 (touching): what the network reads."""
    return (1 - np.asarray(dist) / LIDAR_RANGE).astype(np.float32)


class AIDriver:
    """Runs the camera network and the driving network every decision, keeping the
    driving network's GRU memory between calls."""

    def __init__(self, policy, camera, device=DEVICE):
        self.policy, self.camera, self.device = policy.to(device).eval(), camera.to(device).eval(), device
        self.hidden = None
        self.last = None

    def reset(self):
        self.hidden = None

    def load_state(self, state):
        self.policy.load_state_dict(state)

    @torch.no_grad()
    def act(self, view, dist, speed, faults=None, details=True):
        """view: the 80 x 160 camera image (None if there is none); dist: the 32 LiDAR
        distances in metres; speed: the car's speed / SPEED. Returns steering -1 .. 1."""
        faults = faults or SensorFaults()
        camera_ok = view is not None and not faults.camera_off
        lidar_ok = not faults.lidar_off
        cam = self.camera(to_input(view[None], self.device)) if camera_ok else None
        lane = cam["lane"] if camera_ok else torch.zeros(1, 5, device=self.device)
        rays = torch.as_tensor(closeness(dist) if lidar_ok else np.zeros(32, np.float32),
                               device=self.device).view(1, 1, 32)
        extra = torch.tensor([[[float(lidar_ok), float(camera_ok), speed]]], device=self.device)
        out = self.policy(rays, lane.view(1, 1, 5), extra, self.hidden)
        self.hidden = out["hidden"]
        steer = float(out["steer"][0, 0])
        if details:
            self.last = {
                "steer": steer,
                "sigma": float(out["log_sigma"][0, 0].exp()),
                "sample": (rays[0, 0].cpu().numpy(), lane[0].cpu().numpy(), extra[0, 0].cpu().numpy()),
                "lane": lane[0].cpu().numpy(),
                "lane_sigma": cam["log_sigma"][0].exp().cpu().numpy() if camera_ok else None,
                "attention": cam["attention"][0].cpu().numpy() if camera_ok else None,
                "features": [f[0].cpu().numpy() for f in cam["features"]] if camera_ok else None,
                "ray_attention": out["ray_attention"][0, 0].cpu().numpy(),
                "ray_features": out["ray_features"][0, 0].cpu().numpy(),
                "fused": out["fused"][0, 0].cpu().numpy(),
                "memory": out["memory"][0, 0].cpu().numpy(),
                "dense": out["dense"][0, 0].cpu().numpy(),
                "lidar_ok": lidar_ok,
                "camera_ok": camera_ok,
            }
        return steer
