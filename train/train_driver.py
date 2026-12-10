"""Train the sensor-fusion driving network (DrivePolicy), then test the whole driver.

    V0  untrained                 V1  after 300 steps
    V2  base: imitation learning on LiDAR + lane measurements, then one DAgger round
    V4  robust: V2 also trained with sensor failures (LiDAR off, camera off, noisy LiDAR)

During training the "camera" input is the true lane measurement plus noise as large as
the camera network's real error. If dagger.npz exists (collect_sensors.py --dagger), half
of every batch is the trained driver's own driving with the camera network's real lane
estimates, so the driving network learns when the camera is wrong and the LiDAR should
win. Then every version drives unseen tracks with the real camera network in the loop.
Results go to <AUTOPILOT_HOME>/models/fusion/report.json.

    python train/train_driver.py               # train V0, V1, V2, V4, then test them
    python train/train_driver.py --test-only   # only test the saved versions (e.g. after
                                               # the camera network was fine-tuned)
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autopilot.driver import DEVICE, FUSION, load_version, save_version   # noqa: E402
from autopilot.evaluate import CONDITIONS, test                    # noqa: E402
from autopilot.model import DrivePolicy, count_params, to_input    # noqa: E402
from autopilot.paths import DATA                                   # noqa: E402
from autopilot.sensors import LIDAR_RANGE, lane_truth, lidar       # noqa: E402
from autopilot.training import SEQ, WARM, steering_loss, window_starts   # noqa: E402
from autopilot.world import ENVS, ENV_TRAFFIC, SPEED, Car, Track, Traffic, Weather, expert_steer, step   # noqa: E402

BATCH = 64
BASE_STEPS, EARLY_STEP, ROBUST_STEPS, DAGGER_STEPS = 4000, 300, 2500, 2000
DAGGER_SEEDS = range(41, 51)


class Source:
    def __init__(self, rays, lanes, speed, steer, episodes, noise=1.0):
        to = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=DEVICE)   # noqa: E731
        self.rays, self.lanes, self.speed, self.steer = to(rays), to(lanes), to(speed), to(steer)
        self.starts = window_starts(episodes)
        self.noise = noise      # 0: the lane values are already real camera estimates


def make_batch(src, n, noise, robust):
    idx = torch.as_tensor(src.starts[np.random.randint(0, len(src.starts), n)][:, None] + np.arange(SEQ), device=DEVICE)
    rays, lanes = src.rays[idx].clone(), src.lanes[idx] + torch.randn(n, SEQ, 5, device=DEVICE) * noise * src.noise
    lidar_ok = torch.ones(n, SEQ, device=DEVICE)
    camera_ok = torch.ones(n, SEQ, device=DEVICE)
    if robust:   # sensor failures, one kind per clip
        r = torch.rand(n, device=DEVICE)
        off = r < 0.15
        rays[off], lidar_ok[off] = 0, 0
        cam_off = (r >= 0.15) & (r < 0.3)
        lanes[cam_off], camera_ok[cam_off] = 0, 0
        jitter = (r >= 0.3) & (r < 0.45)
        rays[jitter] = (rays[jitter] + torch.randn_like(rays[jitter]) * 0.03).clamp(0, 1)
        rays[jitter] *= (torch.rand_like(rays[jitter]) > 0.25).float()
    extra = torch.stack([lidar_ok, camera_ok, src.speed[idx]], dim=-1)
    return rays, lanes, extra, src.steer[idx]


@torch.no_grad()
def validate(model, val, noise):
    model.eval()
    np.random.seed(1)
    rays, lanes, extra, y = make_batch(val, 512, noise, robust=False)
    out = model(rays, lanes, extra)
    model.train()
    return float((out["steer"][:, WARM:] - y[:, WARM:]).abs().mean())


def train(model, sources, steps, lr, val, noise, robust, on_step=None):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    best, best_state = 1e9, None
    model.train()
    for i in range(1, steps + 1):
        parts = [make_batch(s, BATCH // len(sources), noise, robust) for s in sources]
        rays, lanes, extra, y = (torch.cat(p) for p in zip(*parts))
        loss, _ = steering_loss(model(rays, lanes, extra), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if on_step:
            on_step(i)
        if i % 500 == 0 or i == steps:
            err = validate(model, val, noise)
            print(f"  step {i:5d}  loss {loss.item():.4f}  unseen-track steering error {err:.4f}", flush=True)
            if err < best:
                best, best_state = err, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best


@torch.no_grad()
def dagger_rollouts(model, noise, frames=3000):
    """DAgger: the network drives (LiDAR + noisy lane measurements); the expert labels every
    moment with what it should have done, including the network's own mistakes."""
    model.eval()
    rays, lanes, speed, steer, episodes = [], [], [], [], []
    for seed in DAGGER_SEEDS:
        env = ENVS[seed % len(ENVS)]
        rng = np.random.default_rng(seed)
        track = Track(seed, env)
        traffic = Traffic(track, density=ENV_TRAFFIC[env] * float(rng.uniform(0.75, 1.3)), seed=seed)
        car = Car(s=float(rng.uniform(0, track.length)))
        car.respawn(traffic)
        hidden, episode, tick, command, weather = None, 0, 0, 0.0, Weather()
        n = 0
        while n < frames:
            if n % 400 == 0 and tick % 2 == 0:
                bad = rng.random() < 0.35
                weather = Weather(fog=int(rng.choice([1, 2])) if bad else 0, rain=bool(bad and rng.random() < 0.5))
                episode += 1
                hidden = None
            if tick % 2 == 0:
                dist, _ = lidar(track, car, traffic, weather, rng=rng)
                close = (1 - dist / LIDAR_RANGE).astype(np.float32)
                lane = lane_truth(track, car)
                noisy = lane + rng.normal(0, 1, 5).astype(np.float32) * noise.cpu().numpy()
                out = model(torch.as_tensor(close, device=DEVICE).view(1, 1, 32),
                            torch.as_tensor(noisy, device=DEVICE).view(1, 1, 5),
                            torch.tensor([[[1.0, 1.0, car.v / SPEED]]], device=DEVICE), hidden)
                hidden, command = out["hidden"], float(out["steer"][0, 0])
                rays.append(close)
                lanes.append(lane)
                speed.append(car.v / SPEED)
                steer.append(expert_steer(track, car, traffic))
                episodes.append(seed * 1000 + episode)
                n += 1
            tick += 1
            if step(track, car, command, traffic):
                car.respawn(traffic)
                episode += 1
                hidden = None
    model.train()
    return Source(rays, lanes, speed, steer, episodes)


@torch.no_grad()
def camera_estimates(camera, images, batch=256):
    return np.concatenate([camera(to_input(images[i:i + batch], DEVICE))["lane"].cpu().numpy()
                           for i in range(0, len(images), batch)])


def test_job(job):
    """One closed-loop test, on the CPU, so several run at once."""
    name, cond = job
    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    return test(load_version(name, cpu)[0], load_version("camera", cpu)[0], cond, device=cpu)


def run_tests(report):
    """Closed-loop tests of V0, V1 (clear) and V2, V4 (every condition), several at once."""
    print("closed-loop test with the real camera network: one unseen track per setting, 45 s each")
    jobs = [("V0", "clear"), ("V1", "clear")] + [(v, c) for v in ("V2", "V4") for c in CONDITIONS]
    with Pool() as pool:
        for (name, cond), result in zip(jobs, pool.imap(test_job, jobs)):
            report["drives"][f"{name} {cond}"] = result
            print(f"  {name:3s} {cond:12s} crashes {result['crashes']:3d} in {result['km']} km "
                  f"({result['kinds']}; by setting {result['by_env']})", flush=True)
    (FUSION / "report.json").write_text(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-only", action="store_true", help="only test the saved versions")
    args = parser.parse_args()
    if args.test_only:
        path = FUSION / "report.json"
        report = json.loads(path.read_text()) if path.exists() else {"drives": {}}
        report["drives"] = {k: v for k, v in report["drives"].items() if k.split()[0] not in ("V0", "V1", "V2", "V4")}
        run_tests(report)
        return
    torch.manual_seed(0)
    np.random.seed(0)
    d = np.load(DATA / "sensors.npz")
    base = Source(d["rays"], d["lanes"], d["speed"], d["steer"], d["episode"])
    val = Source(d["val_rays"], d["val_lanes"], d["val_speed"], d["val_steer"], d["val_episode"])
    camera, info = load_version("camera")
    noise = torch.as_tensor(np.asarray(info["error"], np.float32) * 1.25, device=DEVICE)   # error is mean |x|; std ~ 1.25x
    print(f"device {DEVICE}, {len(base.steer)} frames; camera noise per measurement {np.round(noise.cpu().numpy(), 3)}")

    sources = [base]
    if (DATA / "dagger.npz").exists():
        dag_data = np.load(DATA / "dagger.npz")
        own = Source(dag_data["rays"], camera_estimates(camera, dag_data["images"]), dag_data["speed"],
                     dag_data["steer"], dag_data["episode"], noise=0.0)
        sources.append(own)
        print(f"{len(own.steer)} frames of the driver's own driving, with real camera estimates")
    model = DrivePolicy().to(DEVICE)
    print(f"DrivePolicy: {count_params(model):,} weights")
    save_version("V0", model, "pre-trained", "random weights")
    t0 = time.time()
    print("V1, V2: imitation learning on LiDAR + lane measurements")
    err_v2 = train(model, sources, BASE_STEPS, 3e-3, val, noise, robust=False,
                   on_step=lambda i: i == EARLY_STEP and save_version("V1", model, "pre-trained", f"after {EARLY_STEP} steps"))
    robust = DrivePolicy().to(DEVICE)
    robust.load_state_dict(model.state_dict())
    print("V4: also trained with sensor failures")
    err_v4 = train(robust, sources, ROBUST_STEPS, 1e-3, val, noise, robust=True)

    print("DAgger: V4 drives, the expert labels its mistakes")
    dag = dagger_rollouts(robust, noise)
    print(f"  {len(dag.steer)} DAgger frames")
    err_v2 = train(model, sources + [dag], DAGGER_STEPS, 1e-3, val, noise, robust=False)
    save_version("V2", model, "pre-trained", "imitation learning + one DAgger round")
    err_v4 = train(robust, sources + [dag], DAGGER_STEPS, 1e-3, val, noise, robust=True)
    save_version("V4", robust, "pre-trained", "V2 trained with sensor failures, + DAgger")
    print(f"training took {time.time() - t0:.0f} s")

    # Saved clips that live learning in the app mixes in, so the network keeps old skills
    pick = np.random.default_rng(1).choice(base.starts, 160, replace=False)
    idx = pick[:, None] + np.arange(SEQ)
    np.savez_compressed(FUSION / "replay.npz", rays=d["rays"][idx], lanes=d["lanes"][idx],
                        speed=d["speed"][idx], steer=d["steer"][idx])

    report = {"weights": count_params(model), "val_error": {"V2": err_v2, "V4": err_v4}, "drives": {}}
    run_tests(report)


if __name__ == "__main__":
    main()
