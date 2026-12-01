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
from autopilot.paths import DATA, MODELS                           # noqa: E402
from train_base import CONDITIONS, Source, evaluate, train         # noqa: E402

STEPS = 3000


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
    report["drives"] = {k: v for k, v in report["drives"].items() if not k.startswith("V6 ")}
    evaluate(report, [("V6", cond) for cond in CONDITIONS])
    report_path.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
