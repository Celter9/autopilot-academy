"""Train the camera network (CameraNet) to measure the lanes from the image.

Supervised regression: each camera image is labelled with the true lane measurements
(position across the road, heading, and how the road bends at 12, 25 and 45 m). The
loss is a Huber loss on the measurements plus a small Gaussian likelihood term that
teaches the network how unsure it is. Half the images have random colours, so it
learns lanes rather than looks.

If dagger.npz exists (collect_sensors.py --dagger), 40% of every batch comes from the
trained driver's own driving, so the camera network also learns the views its own
mistakes lead to. Saves <AUTOPILOT_HOME>/models/fusion/camera.pt.

    python train/train_camera.py              # train from scratch (8000 steps)
    python train/train_camera.py --finetune   # continue from the saved camera network
                                              # (2500 steps), e.g. after the road's look changed
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autopilot.driver import DEVICE, load_version, save_version    # noqa: E402
from autopilot.evaluate import lane_error                          # noqa: E402
from autopilot.model import CameraNet, count_params, to_input      # noqa: E402
from autopilot.paths import DATA                                   # noqa: E402
from autopilot.sensors import LANE_NAMES                           # noqa: E402

STEPS, BATCH, LR = 8000, 64, 2e-3
FINETUNE_STEPS, FINETUNE_LR = 2500, 7e-4
DAGGER_SHARE = 0.4
DAGGER_VAL = 3000          # the last frames of dagger.npz are held out for validation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--finetune", action="store_true", help="start from the saved camera network")
    args = parser.parse_args()
    steps, lr = (FINETUNE_STEPS, FINETUNE_LR) if args.finetune else (STEPS, LR)
    torch.manual_seed(0)
    np.random.seed(0)
    data = np.load(DATA / "camera.npz")
    sources = [(data["images"], data["lanes"])]       # kept in memory; each batch is copied to the GPU
    val_sets = {"camera data": (data["val_images"], data["val_lanes"])}
    if (DATA / "dagger.npz").exists():
        dag = np.load(DATA / "dagger.npz")
        images, lanes = dag["images"], dag["lanes"]
        sources.append((images[:-DAGGER_VAL], lanes[:-DAGGER_VAL]))
        val_sets["driver's own driving"] = (images[-DAGGER_VAL:], lanes[-DAGGER_VAL:])
    counts = [BATCH] if len(sources) == 1 else [BATCH - int(BATCH * DAGGER_SHARE), int(BATCH * DAGGER_SHARE)]
    model = load_version("camera")[0].train() if args.finetune else CameraNet().to(DEVICE)
    print(f"{'fine-tuning the saved' if args.finetune else 'training a new'} camera network")
    print(f"device {DEVICE}, {' + '.join(str(len(s[0])) for s in sources)} images, "
          f"CameraNet {count_params(model):,} weights")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    best, best_state, best_err, t0 = 1e9, None, None, time.time()
    for i in range(1, steps + 1):
        model.train()
        picks = [np.sort(np.random.randint(0, len(img), n)) for (img, _), n in zip(sources, counts)]
        x = torch.cat([to_input(img[p], DEVICE) for (img, _), p in zip(sources, picks)])
        y = torch.cat([torch.as_tensor(lab[p], device=DEVICE) for (_, lab), p in zip(sources, picks)])
        x = (x + 0.5) * torch.empty(len(x), 1, 1, 1, device=DEVICE).uniform_(0.8, 1.2) - 0.5
        out = model(x)
        mu, log_sigma = out["lane"], out["log_sigma"]
        nll = 0.5 * ((y - mu.detach()) / log_sigma.exp()) ** 2 + log_sigma
        loss = F.smooth_l1_loss(mu, y, beta=0.1) + 0.05 * nll.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if i % 500 == 0 or i == steps:
            model.eval()
            errs = {name: lane_error(model, *v) for name, v in val_sets.items()}
            for name, err in errs.items():
                print(f"  step {i:5d}  loss {loss.item():.4f}  error on {name}: " +
                      ", ".join(f"{n} {e:.3f}" for n, e in zip(LANE_NAMES, err)), flush=True)
            score = float(np.mean([e.mean() for e in errs.values()]))
            if score < best:
                best, best_state = score, {k: v.clone() for k, v in model.state_dict().items()}
                best_err = np.mean(list(errs.values()), axis=0)
    model.load_state_dict(best_state)
    save_version("camera", model, "pre-trained", "reads lanes from the image", error=best_err.tolist())
    print(f"training took {time.time() - t0:.0f} s; saved the camera network (mean error {best:.3f})")


if __name__ == "__main__":
    main()
