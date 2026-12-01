# Autopilot Academy: Project Spec

Course: Deep Learning (23DS5PCDLG), B.M.S. College of Engineering
Team: Rakshita Raju, Jyeshta Shetty, Suchit SM
Target: finish by Wednesday 2 December 2026 (course deadline around 15 December)

Revised 24 November 2026: the MetaDrive simulator, YOLO, road segmentation and the
autoencoder were dropped to keep the project focused. The world is now a custom 2.5D
four-lane road with traffic in five settings.

Revised 1 December 2026: the single end-to-end pixel network (DriveNet) was replaced by
**sensor fusion**, the way real self-driving stacks are built: a LiDAR, a camera network
that measures the lane, and a small driving network that fuses both. The end-to-end
network had to be retrained after every change to how the world looked; the fused
driver never sees pixels, so it does not.

## The idea

A Windows app where neural networks learn to drive from a camera and a LiDAR, overtaking
traffic on a four-lane road (two lanes each way, oncoming traffic, traffic keeps left)
in five settings: city, city at night, highway, suburbs and countryside.

- Left side: the test bench (driving view, modes, attacks, versions, stats).
- Right side: the network working live. This is the main part of the project.

## Modes

1. **Teach:** you drive; the network learns your driving live (saved as V3).
2. **Watch:** the network drives a track it has never seen.
3. **Break:** add fog (light/heavy), rain or faded lane lines, switch the world to a
   new look no network trained on (distribution shift), or break a sensor: LiDAR off,
   noisy LiDAR, camera off.
4. **Fix It:** the network drives while the expert corrects it (DAgger); it retrains
   live (saved as V5, so the shipped V4 is never overwritten).

## Live deep learning panel (right side, light theme)

- **Architecture strip:** two branches (camera: CNN, attention, lane measurements;
  LiDAR: range profile, ray encoder, ray attention) joining fusion, GRU and steering. Each
  part shows its live activation and (while learning) the gradient size reaching it.
  Click a part to inspect it.
- **Live network:** neurons and connections of the last stages (fused sensors → GRU →
  dense → steering), drawn from the real weights and coloured by the live signal;
  hover for exact weights and activations.
- **Inspector:** camera image and attention, feature maps, lane measurements against
  the truth with uncertainty, the LiDAR scan, ray features, ray attention, fused values,
  GRU memory, outputs and sensor health.
- **Learning:** driving and training error over time; live controls for learning rate,
  freezing the LiDAR encoder (transfer learning) and replaying old data (catastrophic
  forgetting).
- **Evaluation:** crashes per km per version on unseen tracks, in 8 conditions: clear,
  light fog, heavy fog, rain, faded lines, new look, LiDAR off, camera off.
- **Driving view:** the LiDAR rays can be drawn on the road (Show rays, V), coloured by
  what they hit.
- **Steering (left):** network vs expert (or you) over the last 15 s, plus confidence.
- **Versions** (of the driving network; the camera network is shared): V0 untrained,
  V1 early training, V2 base, V3 your driving, V4 robust (trained with sensor failures),
  V5 fixed live; switch between them to compare. Live-trained versions can be evaluated
  from the app (one unseen track per setting, 20 s per condition).
- **Colour scheme "Cobalt & Ember":** Paper #F5F6F8, Ink #14181F, Cobalt #2E5BFF (the
  network, positive values), Ember #F2683C (the expert, negative values, crashes, bad
  weather).

## World

Chase-camera view of a four-lane road, two lanes each way with oncoming traffic (revised
1 December 2026; before that a two-lane city avenue, and first a country road). Five
settings: city, city at night, highway, suburbs and countryside, each with its own ground,
sky and scenery. One renderer (scene.py) draws the view: the ground row by row with numpy,
cars, buildings, houses, lamps and trees as projected 3D shapes. The network sees exactly
this image, shrunk to 160 x 80. Crossing the centre line counts as a crash.

The LiDAR (sensors.py) marches 32 rays from −80° to +80° up to 60 m against the road
edges, the highway barrier and the cars, all at once with numpy (about 0.3 ms). Fog
shortens its range, rain adds noise and dropped returns.

## Networks

**Camera network (CameraNet, 80,475 weights):** perception.

| Step | Part | Design |
|---|---|---|
| 1 | Input | 160 x 80 colour image, 15 decisions per second |
| 2 | CNN | 5 x 5 stem, then 3 residual blocks of depthwise-separable convolutions (24, 48, 96, 128 channels) with batch norm |
| 3 | Spatial attention | 1 x 1 conv scores a 20 x 10 grid; softmax-weighted pooling |
| 4 | Outputs | 5 lane measurements (position, heading, bend at 12, 25, 45 m) and their log uncertainty |

**Driving network (DrivePolicy, 33,011 weights):** fusion and control.

| Step | Part | Design |
|---|---|---|
| 1 | Inputs | 32 LiDAR closeness values (+ each ray's angle), 5 lane measurements, LiDAR and camera health flags, speed |
| 2 | Ray encoder | two 1-D convolutions across the fan of rays (16, 24 channels) |
| 3 | Ray attention | softmax over the 32 rays; attention-pooled and max-pooled features |
| 4 | Fusion | linear layer + ReLU joining everything into 64 values |
| 5 | Memory | GRU, 64 units |
| 6 | Outputs | steering (tanh) and log uncertainty |

## Training

- **Camera network:** supervised regression on 45,000 rendered images labelled with the
  true lane measurements (half with random colours: domain randomization; with fog,
  rain and faded lines), plus 27,000 images from the trained driver's own driving
  (DAgger for perception). Huber loss plus a Gaussian likelihood term for the
  uncertainty.
- **Driving network:** imitation learning from an expert (pure pursuit on the true road,
  lane choice from true traffic) on 180,000 sensor readings from 60 tracks, with random
  wobbles for recovery examples. Lane inputs get noise as large as the camera network's
  real error, and part of every batch uses the camera network's real estimates. Then one
  DAgger round (the network drives, the expert labels).
- **V4 Robust:** sensor dropout in training: LiDAR off, camera off or noisy LiDAR in
  15% of clips each, with the health flags set to match.
- Sequences of 10 decisions; Huber loss weighted towards turns plus an uncertainty term;
  AdamW with a one-cycle learning rate.
- Speed is handled by a simple cruise control; the network learns steering, including
  when to change lanes.

## Results to report

Closed-loop drives on unseen tracks for every version and condition (crashes by kind,
km driven, average steering mistake), written to `models/fusion/report.json` by
`train/train_driver.py`.

## Tech stack

- Python 3.11, NumPy renderer, PyTorch, pygame
- Packaging: PyInstaller, then Inno Setup for one `setup.exe` (to do)

## Still to do

- Ghost race between versions and black box crash replay (optional)
- Package the `.exe`
- Report, slides with real results, backup demo video, rehearsal
