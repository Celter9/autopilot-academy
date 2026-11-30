"""Closed-loop test: let a network drive a track on its own and count crashes."""
import threading

import numpy as np

from .driver import AIDriver, DEVICE
from .model import DriveNet
from .world import DT, Car, Track, Traffic, Weather, ai_view, expert_steer, render, step

QUICK_CONDITIONS = {"clear": Weather(), "light fog": Weather(fog=1), "heavy fog": Weather(fog=2),
                    "new look": Weather(look=True)}


def drive(model, seed, seconds=120, weather=None, device=DEVICE):
    weather = weather or Weather()
    track, car = Track(seed), Car()
    traffic = Traffic(track, seed=seed)
    driver = AIDriver(model, device)
    command, mistakes, metres = 0.0, [], 0.0
    crashes = {"road": 0, "car": 0}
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
    return {"crashes": crashes["road"] + crashes["car"], "off_road": crashes["road"],
            "hit_car": crashes["car"], "km": round(metres / 1000, 2),
            "mistake": round(float(np.mean(mistakes)), 4)}


class QuickEvaluation(threading.Thread):
    """Tests a version trained live in the app: one unseen track, one minute per condition.

    Runs in the background so the app stays usable; results go into the evaluation table.
    """

    def __init__(self, name, state, seed=100, seconds=60):
        super().__init__(daemon=True)
        self.name, self.state, self.seed, self.seconds = name, state, seed, seconds
        self.results = {}
        self.finished = False

    def run(self):
        model = DriveNet()
        model.load_state_dict(self.state)
        for cond, weather in QUICK_CONDITIONS.items():
            self.results[cond] = drive(model, self.seed, self.seconds, weather)
        self.finished = True
