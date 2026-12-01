"""Record the expert driving many tracks, in every setting, to teach the network.

The expert's steering is the label for each camera view. Every few seconds a random
wobble is added to the car's steering so it drifts off line; the label stays the
expert's correct steering, so the data also shows how to recover from mistakes.

Tracks are spread evenly over the five settings (city, night, highway, suburbs,
countryside). Saves views at 15 frames per second to <AUTOPILOT_HOME>/data/drive_data.npz.

With --randomized it records drive_data_random.npz instead: the same kind of driving,
but every colour of the world changes every few seconds, and the weather is sometimes
bad. This trains V6 (domain randomization).
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autopilot.paths import DATA                                    # noqa: E402
from autopilot.scene import ai_view, palette_for, random_palette, render   # noqa: E402
from autopilot.world import DT, ENVS, ENV_TRAFFIC, Car, Track, Traffic, Weather, expert_steer, step   # noqa: E402

TRAIN_SEEDS = range(1, 16)        # clear weather: 3 tracks per setting, for the base model
ADVERSE_SEEDS = range(21, 31)     # fog, rain and faded lines: 2 per setting, for the fog-trained version
VAL_SEEDS = range(101, 106)       # never trained on; used to check generalisation
RANDOM_SEEDS = range(31, 41)      # randomized looks, for V6
FRAMES = 2500
STYLE_EVERY = 250                 # frames between changes of look


def env_of(seed):
    """Spread tracks evenly over the settings."""
    return ENVS[seed % len(ENVS)]


def record(job):
    seed, frames, adverse, randomized = job
    env = env_of(seed)
    rng = np.random.default_rng(seed)
    track = Track(seed, env)
    traffic = Traffic(track, density=ENV_TRAFFIC[env] * float(rng.uniform(0.75, 1.3)), seed=seed)
    car = Car(s=float(rng.uniform(0, track.length)))
    car.respawn(traffic)
    views, labels, episodes = [], [], []
    episode, wobble, wobble_left, tick = 0, 0.0, 0, 0
    weather = Weather(tint=float(rng.uniform(0.85, 1.15)))
    palette = None
    while len(views) < frames:
        if adverse and len(views) % 500 == 0 and tick % 2 == 0:
            weather = Weather(fog=int(rng.choice([0, 1, 2, 2])), rain=bool(rng.random() < 0.35),
                              faded=bool(rng.random() < 0.4), tint=float(rng.uniform(0.85, 1.15)))
            episode += 1
        if randomized and len(views) % STYLE_EVERY == 0 and tick % 2 == 0:
            palette = random_palette(rng, palette_for(env))
            bad = rng.random() < 0.35
            weather = Weather(fog=int(rng.choice([1, 2])) if bad else 0, rain=bool(bad and rng.random() < 0.4),
                              faded=bool(rng.random() < 0.2), tint=float(rng.uniform(0.8, 1.2)))
            episode += 1
        target = expert_steer(track, car, traffic)
        if wobble_left > 0:
            wobble_left -= 1
        elif rng.random() < 0.012:
            wobble, wobble_left = float(rng.uniform(-0.6, 0.6)), int(rng.integers(8, 30))
        if tick % 2 == 0:
            views.append(ai_view(render(track, car, weather, t=tick * DT, traffic=traffic, palette=palette)))
            labels.append(target)
            episodes.append(seed * 1000 + episode)
        tick += 1
        if step(track, car, target + (wobble if wobble_left > 0 else 0.0), traffic):
            car.respawn(traffic)
            episode += 1
    return np.stack(views), np.array(labels, np.float32), np.array(episodes, np.int64)


def gather(pool, seeds, frames, adverse=False, randomized=False):
    parts = pool.map(record, [(s, frames, adverse, randomized) for s in seeds])
    return [np.concatenate(p) for p in zip(*parts)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--randomized", action="store_true", help="record randomized looks for V6")
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    if args.randomized:
        with Pool() as pool:
            views, steer, episodes = gather(pool, RANDOM_SEEDS, 2000, randomized=True)
        np.savez(DATA / "drive_data_random.npz", views=views, steer=steer, episode=episodes)
        print(f"saved {len(views)} randomized frames to {DATA / 'drive_data_random.npz'}")
        return
    with Pool() as pool:
        train = gather(pool, TRAIN_SEEDS, FRAMES)
        adverse = gather(pool, ADVERSE_SEEDS, 1500, adverse=True)
        val = gather(pool, VAL_SEEDS, 800)
    np.savez(DATA / "drive_data.npz",
             views=train[0], steer=train[1], episode=train[2],
             adv_views=adverse[0], adv_steer=adverse[1], adv_episode=adverse[2],
             val_views=val[0], val_steer=val[1], val_episode=val[2])
    print(f"saved {len(train[0])} training, {len(adverse[0])} adverse-weather "
          f"and {len(val[0])} validation frames to {DATA / 'drive_data.npz'}")


if __name__ == "__main__":
    main()
