"""Train V6 with domain randomization, then test it against V2 and V4 in a new look.

V6 starts from V4 (fog-trained) and is fine-tuned on a mix of normal frames and frames
where the world's colours, sky and car shapes are random (train/collect_data.py
--randomized). Since the look keeps changing, the network can't rely on it; it has to
use what actually decides the steering: the road edges, the lane lines and the traffic.

The test drives use NEW_LOOK, a hand-made look none of the networks trained on.
Results are added to <AUTOPILOT_HOME>/models/report.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autopilot.driver import DEVICE, load_version, save_version    # noqa: E402
from autopilot.evaluate import drive                               # noqa: E402
from autopilot.paths import DATA, MODELS                           # noqa: E402
from autopilot.world import Weather                                # noqa: E402
from train_base import TEST_TRACKS, Source, train                  # noqa: E402

STEPS = 3000
CONDITIONS = {"clear": Weather(), "light fog": Weather(fog=1), "heavy fog": Weather(fog=2),
              "rain": Weather(rain=True), "faded lines": Weather(faded=True), "new look": Weather(look=True)}


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    data = np.load(DATA / "drive_data.npz")
    rand = np.load(DATA / "drive_data_random.npz")
    clear = Source(data["views"], data["steer"], data["episode"])
    adverse = Source(data["adv_views"], data["adv_steer"], data["adv_episode"])
    random_looks = Source(rand["views"], rand["steer"], rand["episode"])
    val = Source(data["val_views"], data["val_steer"], data["val_episode"])
    print(f"device {DEVICE}, {len(random_looks.views)} randomized frames")

    model, _ = load_version("V4")
    t0 = time.time()
    print("fine-tuning V4 with randomized looks (V6)")
    err = train(model, [clear, adverse, random_looks, random_looks], STEPS, 5e-4, val)
    save_version("V6", model, "pre-trained", "V4 fine-tuned with random colours, skies and car shapes")
    print(f"training took {time.time() - t0:.0f} s")

    report_path = MODELS / "report.json"
    report = json.loads(report_path.read_text())
    report["val_error"]["V6"] = err
    print("closed-loop test on unseen tracks (2 min each)")
    jobs = [(name, "new look") for name in ("V2", "V4")] + [("V6", cond) for cond in CONDITIONS]
    for name, cond in jobs:
        net, _ = load_version(name)
        runs = [drive(net, seed, weather=CONDITIONS[cond]) for seed in TEST_TRACKS]
        result = {"crashes": sum(r["crashes"] for r in runs), "km": round(sum(r["km"] for r in runs), 2),
                  "mistake": round(float(np.mean([r["mistake"] for r in runs])), 4)}
        report["drives"][f"{name} {cond}"] = result
        print(f"  {name:3s} {cond:12s} crashes {result['crashes']:3d} in {result['km']} km   "
              f"avg steering mistake {result['mistake']:.3f}", flush=True)
    report_path.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
