"""Retrain V2 and V4 on their old data plus the DAgger frames (train/collect_dagger.py).

    V2  fine-tuned on clear-weather data + the DAgger frames recorded in clear weather
    V4  fine-tuned on clear + adverse data + all DAgger frames

Both are then tested on the unseen tracks again and report.json is updated. Versions
built from them (V3, V5, V6) should be rebuilt afterwards.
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

STEPS = 2500


def main():
    torch.manual_seed(1)
    np.random.seed(1)
    data = np.load(DATA / "drive_data.npz")
    dag = np.load(DATA / "dagger_data.npz")
    clear = Source(data["views"], data["steer"], data["episode"])
    adverse = Source(data["adv_views"], data["adv_steer"], data["adv_episode"])
    val = Source(data["val_views"], data["val_steer"], data["val_episode"])
    keep = dag["clear"]
    dag_clear = Source(dag["views"][keep], dag["steer"][keep], dag["episode"][keep])
    dag_all = Source(dag["views"], dag["steer"], dag["episode"])
    print(f"device {DEVICE}, {len(dag_all.views)} DAgger frames ({len(dag_clear.views)} in clear weather)")

    t0 = time.time()
    report_path = MODELS / "report.json"
    report = json.loads(report_path.read_text())
    for name, sources, note in (("V2", [clear, dag_clear], "clear weather, plus one DAgger round"),
                                ("V4", [clear, adverse, dag_all], "V2 fine-tuned on fog, rain and faded lines, plus DAgger")):
        model, _ = load_version(name)
        print(f"retraining {name} with the DAgger frames")
        report["val_error"][name] = train(model, sources, STEPS, 5e-4, val)
        save_version(name, model, "pre-trained", note)
    print(f"training took {time.time() - t0:.0f} s")

    # Versions built from V2 and V4 are now out of date until rebuilt
    report["drives"] = {k: v for k, v in report["drives"].items() if k.split()[0] not in ("V2", "V3", "V4", "V5", "V6")}
    evaluate(report, [(v, c) for v in ("V2", "V4") for c in CONDITIONS])
    report_path.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
