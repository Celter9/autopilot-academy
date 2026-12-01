"""Offline DAgger: let the trained network drive, and record the expert's corrections.

Imitation learning only ever shows the network the expert's own, tidy driving. When the
network drifts a little, it ends up in places the expert never visited (half over a
lane line, angled at the kerb) and has no examples of how to get back, so small errors
grow into crashes. DAgger (Dataset Aggregation) fixes this: the network drives, the
expert labels every frame with the steering it would have used, and the network is
retrained on its old data plus these new frames. Fix It in the app does the same live.

Saves <AUTOPILOT_HOME>/data/dagger_data.npz.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autopilot.driver import AIDriver, load_version                 # noqa: E402
from autopilot.paths import DATA                                     # noqa: E402
from autopilot.scene import ai_view, render                          # noqa: E402
from autopilot.world import DT, ENVS, ENV_TRAFFIC, Car, Track, Traffic, Weather, expert_steer, step   # noqa: E402

SEEDS = range(41, 51)            # 2 tracks per setting, not used by any other data or test
FRAMES = 1800
WEATHER_EVERY = 450


def record(job):
    seed, version = job
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    model, _ = load_version(version, device=torch.device("cpu"))
    driver = AIDriver(model, torch.device("cpu"))
    env = ENVS[seed % len(ENVS)]
    track = Track(seed, env)
    traffic = Traffic(track, density=ENV_TRAFFIC[env] * float(rng.uniform(0.75, 1.3)), seed=seed)
    car = Car(s=float(rng.uniform(0, track.length)))
    car.respawn(traffic)
    views, labels, episodes, clear = [], [], [], []
    episode, tick, command, weather = 0, 0, 0.0, Weather()
    while len(views) < FRAMES:
        if len(views) % WEATHER_EVERY == 0 and tick % 2 == 0:
            bad = rng.random() < 0.45
            weather = Weather(fog=int(rng.choice([1, 2])) if bad and rng.random() < 0.7 else 0,
                              rain=bool(bad and rng.random() < 0.4), faded=bool(bad and rng.random() < 0.3),
                              tint=float(rng.uniform(0.85, 1.15)))
            episode += 1
            driver.reset()
        if tick % 2 == 0:                     # 15 decisions a second, as in the app
            view = ai_view(render(track, car, weather, t=tick * DT, traffic=traffic))
            command = driver.act(view, details=False)
            views.append(view)
            labels.append(expert_steer(track, car, traffic))   # what the expert would do here
            episodes.append(seed * 1000 + episode)
            clear.append(weather.clear)
        tick += 1
        if step(track, car, command, traffic):                # the network's steering is used
            car.respawn(traffic)
            driver.reset()
            episode += 1
    return np.stack(views), np.array(labels, np.float32), np.array(episodes, np.int64), np.array(clear)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="V4", help="the network that drives")
    args = parser.parse_args()
    with Pool() as pool:
        parts = pool.map(record, [(s, args.version) for s in SEEDS])
    views, steer, episode, clear = (np.concatenate(p) for p in zip(*parts))
    np.savez(DATA / "dagger_data.npz", views=views, steer=steer, episode=episode, clear=clear)
    print(f"saved {len(views)} frames driven by {args.version} and labelled by the expert "
          f"({clear.mean():.0%} in clear weather) to {DATA / 'dagger_data.npz'}")


if __name__ == "__main__":
    main()
