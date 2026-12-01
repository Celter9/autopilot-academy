"""Record data for the sensor-fusion driver.

    python train/collect_sensors.py           # sensors.npz: LiDAR + lane truth + expert steering
    python train/collect_sensors.py --camera  # camera.npz: camera images + the true lane measurements
    python train/collect_sensors.py --dagger  # dagger.npz: the trained driver drives with its real camera

Driving data needs no pictures (the driving network reads LiDAR distances and lane
measurements), so it is cheap and plentiful: 60 tracks over the five settings, with
fog and rain (which affect the LiDAR) and random wobbles so it also shows how to recover.

Camera data is rendered: the image the camera network sees, labelled with the true lane
measurements. Half of it uses random colours (domain randomization) and it includes fog,
rain and faded lines, so the camera network learns to find lanes whatever the look.

DAgger data is recorded while the trained driver (V2 and the camera network) drives on
its own, so it reaches the places its own mistakes lead to. Every frame is labelled with
the true lane measurements (for the camera network) and the expert's steering (for the
driving network): DAgger for perception as well as for driving.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autopilot.paths import DATA                                         # noqa: E402
from autopilot.scene import ai_view, palette_for, random_palette, render  # noqa: E402
from autopilot.sensors import LIDAR_RANGE, lane_truth, lidar             # noqa: E402
from autopilot.world import (DT, ENVS, ENV_TRAFFIC, SPEED, Car, Track, Traffic,   # noqa: E402
                             Weather, expert_steer, step)

DRIVE_SEEDS = range(1, 61)        # 12 tracks per setting
VAL_SEEDS = range(101, 106)
CAMERA_SEEDS = range(201, 231)    # 6 per setting
CAMERA_VAL_SEEDS = range(301, 306)
DAGGER_SEEDS = range(401, 431)    # 6 per setting


def closeness(dist):
    """LiDAR distances -> 0 (nothing within range) .. 1 (touching): near things stand out."""
    return (1 - dist / LIDAR_RANGE).astype(np.float16)


def _setup(seed):
    env = ENVS[seed % len(ENVS)]
    rng = np.random.default_rng(seed)
    track = Track(seed, env)
    traffic = Traffic(track, density=ENV_TRAFFIC[env] * float(rng.uniform(0.75, 1.3)), seed=seed)
    car = Car(s=float(rng.uniform(0, track.length)))
    car.respawn(traffic)
    return env, rng, track, traffic, car


def record_drive(job):
    seed, frames = job
    env, rng, track, traffic, car = _setup(seed)
    rays, lanes, extra, labels, episodes = [], [], [], [], []
    episode, wobble, wobble_left, tick = 0, 0.0, 0, 0
    weather = Weather()
    while len(labels) < frames:
        if len(labels) % 400 == 0 and tick % 2 == 0:
            bad = rng.random() < 0.35
            weather = Weather(fog=int(rng.choice([1, 2])) if bad and rng.random() < 0.7 else 0,
                              rain=bool(bad and rng.random() < 0.5))
            episode += 1
        target = expert_steer(track, car, traffic)
        if wobble_left > 0:
            wobble_left -= 1
        elif rng.random() < 0.015:
            wobble, wobble_left = float(rng.uniform(-0.7, 0.7)), int(rng.integers(8, 30))
        if tick % 2 == 0:
            dist, _ = lidar(track, car, traffic, weather, rng=rng)
            rays.append(closeness(dist))
            lanes.append(lane_truth(track, car))
            extra.append(car.v / SPEED)
            labels.append(target)
            episodes.append(seed * 1000 + episode)
        tick += 1
        if step(track, car, target + (wobble if wobble_left > 0 else 0.0), traffic):
            car.respawn(traffic)
            episode += 1
    return (np.stack(rays), np.stack(lanes), np.array(extra, np.float32), np.array(labels, np.float32),
            np.array(episodes, np.int64))


def record_camera(job):
    seed, frames, randomize = job
    env, rng, track, traffic, car = _setup(seed)
    images, lanes = [], []
    tick, palette, weather = 0, None, Weather()
    while len(images) < frames:
        if len(images) % 100 == 0 and tick % 4 == 0:
            palette = random_palette(rng, palette_for(env)) if randomize and rng.random() < 0.5 else None
            bad = rng.random() < 0.4
            weather = Weather(fog=int(rng.choice([1, 2])) if bad and rng.random() < 0.6 else 0,
                              rain=bool(bad and rng.random() < 0.4), faded=bool(rng.random() < 0.15),
                              tint=float(rng.uniform(0.8, 1.2)))
        # Wander about the lanes so the camera sees every position and angle
        command = expert_steer(track, car, traffic) + 0.6 * np.sin(tick / 23 + seed) + rng.normal(0, 0.1)
        if tick % 4 == 0:
            images.append(ai_view(render(track, car, weather, t=tick * DT, traffic=traffic, palette=palette)))
            lanes.append(lane_truth(track, car))
        tick += 1
        if step(track, car, command, traffic):
            car.respawn(traffic)
    return np.stack(images), np.stack(lanes)


_DRIVER = None


def record_dagger(job):
    """The trained driver drives (on the CPU, one per worker); the expert and the
    simulator label every decision."""
    global _DRIVER
    import torch
    from autopilot.driver import AIDriver, load_version
    torch.set_num_threads(1)
    if _DRIVER is None:
        cpu = torch.device("cpu")
        _DRIVER = AIDriver(load_version("V2", cpu)[0], load_version("camera", cpu)[0], cpu)
    driver = _DRIVER
    driver.reset()
    seed, frames = job
    env, rng, track, traffic, car = _setup(seed)
    images, rays, lanes, speed, labels, episodes = [], [], [], [], [], []
    tick, episode, palette, weather, command = 0, 0, None, Weather(), 0.0
    while len(labels) < frames:
        if len(labels) % 150 == 0 and tick % 2 == 0:
            palette = random_palette(rng, palette_for(env)) if rng.random() < 0.3 else None
            bad = rng.random() < 0.4
            weather = Weather(fog=int(rng.choice([1, 2])) if bad and rng.random() < 0.6 else 0,
                              rain=bool(bad and rng.random() < 0.4), faded=bool(rng.random() < 0.15),
                              tint=float(rng.uniform(0.8, 1.2)))
            episode += 1
            driver.reset()
        if tick % 2 == 0:
            view = ai_view(render(track, car, weather, t=tick * DT, traffic=traffic, palette=palette))
            dist, _ = lidar(track, car, traffic, weather, rng=rng)
            command = driver.act(view, dist, car.v / SPEED, details=False)
            images.append(view)
            rays.append(closeness(dist))
            lanes.append(lane_truth(track, car))
            speed.append(car.v / SPEED)
            labels.append(expert_steer(track, car, traffic))
            episodes.append(seed * 1000 + episode)
        tick += 1
        if step(track, car, command, traffic):
            car.respawn(traffic)
            episode += 1
            driver.reset()
    return (np.stack(images), np.stack(rays), np.stack(lanes), np.array(speed, np.float32),
            np.array(labels, np.float32), np.array(episodes, np.int64))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", action="store_true", help="record camera images instead")
    parser.add_argument("--dagger", action="store_true", help="record the trained driver's own driving")
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    with Pool() as pool:
        if args.dagger:
            parts = [np.concatenate(p) for p in zip(*pool.map(record_dagger, [(s, 1000) for s in DAGGER_SEEDS]))]
            names = ("images", "rays", "lanes", "speed", "steer", "episode")
            np.savez(DATA / "dagger.npz", **dict(zip(names, parts)))
            print(f"saved {len(parts[0])} frames of the trained driver's own driving to {DATA / 'dagger.npz'}")
        elif args.camera:
            train = [np.concatenate(p) for p in zip(*pool.map(record_camera, [(s, 1500, True) for s in CAMERA_SEEDS]))]
            val = [np.concatenate(p) for p in zip(*pool.map(record_camera, [(s, 600, False) for s in CAMERA_VAL_SEEDS]))]
            np.savez(DATA / "camera.npz", images=train[0], lanes=train[1], val_images=val[0], val_lanes=val[1])
            print(f"saved {len(train[0])} camera images (+{len(val[0])} for validation) to {DATA / 'camera.npz'}")
        else:
            train = [np.concatenate(p) for p in zip(*pool.map(record_drive, [(s, 3000) for s in DRIVE_SEEDS]))]
            val = [np.concatenate(p) for p in zip(*pool.map(record_drive, [(s, 1500) for s in VAL_SEEDS]))]
            names = ("rays", "lanes", "speed", "steer", "episode")
            np.savez(DATA / "sensors.npz", **dict(zip(names, train)), **{f"val_{n}": v for n, v in zip(names, val)})
            print(f"saved {len(train[0])} driving frames (+{len(val[0])} for validation) to {DATA / 'sensors.npz'}")


if __name__ == "__main__":
    main()
