"""Train the saved network versions shipped with the app.

    V0  untrained: random weights
    V1  early training: after a few hundred steps
    V2  base model: fully trained on clear weather
    V4  fog-trained: V2 fine-tuned on fog, rain and faded lines (the app can retrain it live)

Then every version drives two tracks it has never seen, and the results go to
<AUTOPILOT_HOME>/models/report.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autopilot.driver import DEVICE, save_version, load_version    # noqa: E402
from autopilot.evaluate import test                                # noqa: E402
from autopilot.model import DriveNet, count_params, to_input       # noqa: E402
from autopilot.paths import DATA, MODELS                           # noqa: E402
from autopilot.training import SEQ, WARM, batch, steering_loss, window_starts  # noqa: E402
from autopilot.world import Weather                                # noqa: E402

BATCH = 32
BASE_STEPS = 6000
EARLY_STEP = 250
FOG_STEPS = 2000
CONDITIONS = {"clear": Weather(), "light fog": Weather(fog=1), "heavy fog": Weather(fog=2),
              "rain": Weather(rain=True), "faded lines": Weather(faded=True), "new look": Weather(look=True)}


def evaluate(report, jobs):
    """Closed-loop test of (version, condition) pairs: one unseen track in each of the five
    settings, one minute each. Results go into report["drives"]."""
    print("closed-loop test: one unseen track per setting, 1 min each")
    for name, cond in jobs:
        net, _ = load_version(name)
        result = test(net, CONDITIONS[cond])
        report["drives"][f"{name} {cond}"] = result
        per_env = ", ".join(f"{env} {n}" for env, n in result["by_env"].items())
        print(f"  {name:3s} {cond:12s} crashes {result['crashes']:3d} in {result['km']} km ({per_env})", flush=True)


class Source:
    def __init__(self, views, steer, episodes):
        self.views = torch.from_numpy(views).to(DEVICE)
        self.steer = torch.from_numpy(steer).to(DEVICE)
        self.starts = window_starts(episodes)


@torch.no_grad()
def validate(model, val):
    model.eval()
    rng = np.random.default_rng(0)
    pick = rng.choice(val.starts, 256, replace=False)
    errors = []
    for chunk in np.array_split(pick, 8):
        idx = torch.as_tensor(chunk[:, None] + np.arange(SEQ), device=DEVICE)
        out = model(to_input(val.views[idx], DEVICE))
        errors.append((out["steer"][:, WARM:] - val.steer[idx][:, WARM:]).abs().mean().item())
    model.train()
    return float(np.mean(errors))


def train(model, sources, steps, lr, val, on_step=None):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    best, best_state = 1e9, None
    model.train()
    per_source = BATCH // len(sources)
    for i in range(1, steps + 1):
        parts = [batch(s.views, s.steer, s.starts, per_source, DEVICE) for s in sources]
        x = torch.cat([p[0] for p in parts])
        y = torch.cat([p[1] for p in parts])
        loss, _ = steering_loss(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if on_step:
            on_step(i)
        if i % 250 == 0 or i == steps:
            err = validate(model, val)
            print(f"  step {i:5d}  loss {loss.item():.4f}  unseen-track steering error {err:.4f}")
            if err < best:
                best, best_state = err, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-v2v4-test", action="store_true",
                        help="only test V0 and V1 (train_dagger.py retrains and tests V2 and V4 next)")
    args = parser.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    data = np.load(DATA / "drive_data.npz")
    clear = Source(data["views"], data["steer"], data["episode"])
    adverse = Source(data["adv_views"], data["adv_steer"], data["adv_episode"])
    val = Source(data["val_views"], data["val_steer"], data["val_episode"])
    print(f"device {DEVICE}, {len(clear.views)} clear frames, {len(adverse.views)} adverse frames")

    model = DriveNet().to(DEVICE)
    print(f"DriveNet: {count_params(model):,} weights")
    save_version("V0", model, "pre-trained", "random weights")

    t0 = time.time()
    print("training base model (V1, V2)")

    def save_early(i):
        if i == EARLY_STEP:
            save_version("V1", model, "pre-trained", f"after {EARLY_STEP} training steps")

    base_err = train(model, [clear], BASE_STEPS, 2e-3, val, save_early)
    save_version("V2", model, "pre-trained", f"{BASE_STEPS} steps on clear weather")

    print("fine-tuning for bad weather (V4)")
    fog_err = train(model, [clear, adverse], FOG_STEPS, 5e-4, val)
    save_version("V4", model, "pre-trained", "V2 fine-tuned on fog, rain and faded lines")
    print(f"training took {time.time() - t0:.0f} s")

    # A small slice of clear-weather data the app mixes into live learning, so the
    # network keeps its old skills while it learns new ones
    pick = np.random.default_rng(1).choice(clear.starts, 160, replace=False)
    idx = pick[:, None] + np.arange(SEQ)
    np.savez_compressed(MODELS / "replay.npz", views=data["views"][idx], steer=data["steer"][idx])

    report = {"weights": count_params(model), "val_error": {"V2": base_err, "V4": fog_err}, "drives": {}}
    jobs = [("V0", "clear"), ("V1", "clear")]
    if not args.skip_v2v4_test:
        jobs += [(v, c) for v in ("V2", "V4") for c in CONDITIONS]
    evaluate(report, jobs)
    (MODELS / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
