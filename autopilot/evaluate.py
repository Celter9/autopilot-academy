"""Closed-loop tests: let the AI driver drive on its own and count crashes.

A test drives one unseen track in every setting (city, night, highway, suburbs,
countryside) and adds up the crashes and kilometres, so a version is judged on all of
them, not just the one it happens to do best in. Each condition changes the weather or
breaks a sensor.
"""
import threading

import numpy as np
import torch

from .driver import DEVICE, AIDriver, load_version
from .model import DrivePolicy, to_input
from .scene import ai_view, render
from .sensors import SensorFaults, lidar
from .world import DT, ENVS, SPEED, Car, Track, Traffic, Weather, expert_steer, step

TEST_SEED = 100                   # never used for training
CONDITIONS = {"clear": (Weather(), SensorFaults()),
              "light fog": (Weather(fog=1), SensorFaults()),
              "heavy fog": (Weather(fog=2), SensorFaults()),
              "rain": (Weather(rain=True), SensorFaults()),
              "faded lines": (Weather(faded=True), SensorFaults()),
              "new look": (Weather(look=True), SensorFaults()),
              "LiDAR off": (Weather(), SensorFaults(lidar_off=True)),
              "camera off": (Weather(), SensorFaults(camera_off=True))}


def drive(policy, camera, seed, seconds=45, weather=None, faults=None, env="city", device=DEVICE):
    weather, faults = weather or Weather(), faults or SensorFaults()
    track, car = Track(seed, env), Car()
    traffic = Traffic(track, seed=seed)
    car.respawn(traffic)
    driver = AIDriver(policy, camera, device)
    rng = np.random.default_rng(seed)
    command, mistakes, metres = 0.0, [], 0.0
    crashes = {"road": 0, "centre": 0, "car": 0}
    for tick in range(int(seconds / DT)):
        if tick % 2 == 0:   # the AI decides 15 times a second
            view = None if faults.camera_off else ai_view(render(track, car, weather, t=tick * DT, traffic=traffic))
            dist, _ = lidar(track, car, traffic, weather, faults, rng)
            command = driver.act(view, dist, car.v / SPEED, faults, details=False)
            mistakes.append(abs(command - expert_steer(track, car, traffic)))
        crash = step(track, car, command, traffic)
        metres += car.v * DT
        if crash:
            crashes[crash] += 1
            car.respawn(traffic)
            driver.reset()
    return {"crashes": sum(crashes.values()), **{f"n_{k}": v for k, v in crashes.items()},
            "km": metres / 1000, "mistake": float(np.mean(mistakes))}


def test(policy, camera, condition, seconds=45, seed=TEST_SEED, envs=ENVS, device=DEVICE):
    """Drive one unseen track in each setting; returns totals and the per-setting crashes."""
    weather, faults = CONDITIONS[condition]
    runs = {env: drive(policy, camera, seed, seconds, weather, faults, env, device) for env in envs}
    return {"crashes": sum(r["crashes"] for r in runs.values()),
            "km": round(sum(r["km"] for r in runs.values()), 2),
            "mistake": round(float(np.mean([r["mistake"] for r in runs.values()])), 4),
            "by_env": {env: r["crashes"] for env, r in runs.items()},
            "kinds": {k: sum(r[f"n_{k}"] for r in runs.values()) for k in ("road", "centre", "car")}}


def lane_error(camera, images, lanes, device=DEVICE, batch=256):
    """Average absolute error of the camera network's lane measurements, per measurement."""
    errors = []
    with torch.no_grad():
        for i in range(0, len(images), batch):
            out = camera(to_input(images[i:i + batch], device))["lane"].cpu().numpy()
            errors.append(np.abs(out - lanes[i:i + batch]))
    return np.concatenate(errors).mean(axis=0)


class QuickEvaluation(threading.Thread):
    """Tests a version trained live in the app, in the background: 20 s in every setting
    per condition. Results go into the evaluation table."""

    def __init__(self, name, state, seconds=20):
        super().__init__(daemon=True)
        self.name, self.state, self.seconds = name, state, seconds
        self.results = {}
        self.finished = False

    def run(self):
        policy = DrivePolicy().to(DEVICE)
        policy.load_state_dict(self.state)
        camera, _ = load_version("camera")
        for cond in CONDITIONS:
            self.results[cond] = test(policy, camera, cond, self.seconds)
        self.finished = True
