# Autopilot Academy: Project Spec

Course: Deep Learning (23DS5PCDLG), B.M.S. College of Engineering
Team: Rakshita Raju, Jyeshta Shetty, Suchit SM
Target: finish by Wednesday 2 December 2026 (course deadline around 15 December)

Revised 24 November 2026: the MetaDrive simulator, YOLO, road segmentation and the
autoencoder were dropped to keep the project focused. The world is now a custom 2.5D
four-lane road with traffic in five settings, and the deep learning is concentrated in one network shown live.

## The idea

A Windows app where a neural network learns to drive from camera images, overtaking
traffic on a four-lane road (two lanes each way, oncoming traffic, traffic keeps left)
in five settings: city, city at night, highway, suburbs and countryside.

- Left side: the test bench (driving view, modes, attacks, versions, stats).
- Right side: the network working live. This is the main part of the project.

## Modes

1. **Teach:** you drive; the network learns your driving live (saved as V3).
2. **Watch:** the network drives a track it has never seen.
3. **Break:** add fog (light/heavy), rain or faded lane lines, or switch the world to a
   new look no network trained on (distribution shift).
4. **Fix It:** the network drives while the expert corrects it (DAgger); it retrains
   live (saved as V5, so the shipped fog-trained V4 is never overwritten).

## Live deep learning panel (right side, light theme)

- **Architecture strip:** each layer with its tensor shape, live activation, and (while
  learning) the gradient size reaching it. Click a layer to inspect it.
- **Live network:** neurons and connections of the last stages (pooled features → GRU →
  dense → steering), drawn from the real weights and coloured by the live signal;
  hover for exact weights and activations.
- **Inspector:** feature maps, attention over the input, GRU memory, outputs.
- **Learning:** driving and training error over time; live controls for learning rate,
  freezing conv 1–3 (transfer learning) and replaying old data (catastrophic forgetting).
- **Evaluation:** crashes per km per version and condition on unseen tracks.
- **Steering (left):** network vs expert (or you) over the last 15 s, plus confidence.
- **Versions:** V0 untrained, V1 early training, V2 base, V3 your driving, V4
  fog-trained, V5 fixed live, V6 randomized (domain randomization: trained while the
  colours, sky and car shapes keep changing); switch between them to compare. Live-trained versions
  can be evaluated from the app (one unseen track, one minute per condition).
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

## DriveNet (179,091 weights)

| Step | Part | Design |
|---|---|---|
| 1 | Input | 160 x 80 colour image, 15 decisions per second |
| 2 | CNN | 5 x 5 stem, then 3 residual blocks of depthwise-separable convolutions (24, 48, 96, 128 channels) with batch norm |
| 3 | Spatial attention | 1 x 1 conv scores a 20 x 10 grid; softmax-weighted pooling |
| 4 | Memory | GRU, 128 units |
| 5 | Outputs | steering (tanh) and log uncertainty |

## Training

- Imitation learning from an expert (pure pursuit on the true road and lane choice
  from true traffic positions); random wobbles add recovery examples.
- 30,000 clear-weather frames from 12 tracks; 12,000 bad-weather frames from 6 tracks;
  3,000 validation frames from 2 unseen tracks.
- Sequences of 10 frames; Huber loss weighted towards turns plus an uncertainty term;
  AdamW with one-cycle learning rate; mirror and brightness augmentation.
- V4 is V2 fine-tuned on bad weather mixed with clear weather.
- Speed is handled by a simple cruise control; the network learns steering, including
  when to change lanes.

## Results to report

Closed-loop drives on unseen tracks for every version and weather condition (crashes,
km driven, average steering mistake), written to `models/report.json` by
`train/train_base.py`.

## Tech stack

- Python 3.11, NumPy renderer, PyTorch, pygame
- Packaging: PyInstaller, then Inno Setup for one `setup.exe` (to do)

## Still to do

- Ghost race between versions and black box crash replay
- Package the `.exe`
- Report, slides with real results, backup demo video, rehearsal
