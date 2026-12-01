"""Closed-loop tests: let a network drive on its own and count crashes.

A test drives one unseen track in every setting (city, night, highway, suburbs,
countryside) and adds up the crashes and kilometres, so a version is judged on all of
them, not just the one it happens to do best in.
"""
import threading

import numpy as np

from .driver import AIDriver, DEVICE
from .model import DriveNet
from .scene import ai_view, render
from .world import DT, ENVS, Car, Track, Traffic, Weather, expert_steer, step

TEST_SEED = 100                   # never used for training
QUICK_CONDITIONS = {"clear": Weather(), "light fog": Weather(fog=1), "heavy fog": Weather(fog=2),
                    "new look": Weather(look=True)}


def drive(model, seed, seconds=60, weather=None, env="city", device=DEVICE):
    weather = weather or Weather()
    track, car = Track(seed, env), Car()
    traffic = Traffic(track, seed=seed)
    car.respawn(traffic)
    driver = AIDriver(model, device)
    command, mistakes, metres = 0.0, [], 0.0
    crashes = {"road": 0, "centre": 0, "car": 0}
    for tick in range(int(seconds / DT)):
        if tick % 2 == 0:   # the AI decides 15 times a second
            view = ai_view(render(track, car, weather, t=tick * DT, traffic=traffic))
            command = driver.act(view, details=False)
            mistakes.append(abs(command - expert_steer(track, car, traffic)))
        crash = step(track, car, command, traffic)
        metres += car.v * DT
        if crash:
            crashes[crash] += 1
            car.respawn(traffic)
            driver.reset()
    return {"crashes": sum(crashes.values()), "off_road": crashes["road"], "centre": crashes["centre"],
            "hit_car": crashes["car"], "km": metres / 1000, "mistake": float(np.mean(mistakes))}


def test(model, weather, seconds=60, seed=TEST_SEED, envs=ENVS):
    """Drive one unseen track in each setting; returns totals and the per-setting crashes."""
    runs = {env: drive(model, seed, seconds, weather, env) for env in envs}
    return {"crashes": sum(r["crashes"] for r in runs.values()),
            "km": round(sum(r["km"] for r in runs.values()), 2),
            "mistake": round(float(np.mean([r["mistake"] for r in runs.values()])), 4),
            "by_env": {env: r["crashes"] for env, r in runs.items()}}


class QuickEvaluation(threading.Thread):
    """Tests a version trained live in the app, in the background: 20 s in every setting
    per condition. Results go into the evaluation table."""

    def __init__(self, name, state, seconds=20):
        super().__init__(daemon=True)
        self.name, self.state, self.seconds = name, state, seconds
        self.results = {}
        self.finished = False

    def run(self):
        model = DriveNet()
        model.load_state_dict(self.state)
        for cond, weather in QUICK_CONDITIONS.items():
            self.results[cond] = test(model, weather, self.seconds)
        self.finished = True
