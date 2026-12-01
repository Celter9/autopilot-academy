# Autopilot Academy

**Watch a neural network learn to drive.**

A deep learning project where a convolutional + recurrent network learns to drive a car
from camera images, on a four-lane road (two lanes each way, traffic keeps left) with cars to
overtake and oncoming traffic, in five settings: city, city at night, highway, suburbs and
countryside. The left side of the app is the simulation; the right side is the network
working live:

- **Architecture diagram:** DriveNet's layers with their real tensor shapes, each showing
  its live activation and, while learning, the size of the gradient reaching it.
- **Inspector:** click any layer to see its feature maps, the attention map over the
  camera image, the GRU memory, or the outputs.
- **Learning:** driving and training error over time, with live controls for the
  learning rate, freezing early layers and replaying old data.
- **Evaluation:** crashes per km for every saved version on unseen tracks in all five
  settings, in clear weather, fog, rain, with faded lines, and in a new look no network
  trained on.

Deep Learning course project, Department of Artificial Intelligence & Data Science,
B.M.S. College of Engineering.

## What you can do

| Mode | What happens |
|---|---|
| **1 Teach** | You drive. The network learns your driving live and is saved as V3. |
| **2 Watch** | The network drives a track it has never seen. Pick the setting (City, Night, Highway, Suburbs, Country) at the top of the driving view. |
| **3 Break** | Add fog, rain or faded lane lines, or switch the world to a new look, and watch it struggle. |
| **4 Fix It** | The network keeps driving while an expert corrects it (DAgger); it retrains live and is saved as V5. |

While it learns, you can change the learning rate, freeze or unfreeze the early layers
(transfer learning; the frozen layers' gradient bars drop to zero) and turn replay of
old data on or off (to see catastrophic forgetting). Switch between saved versions to
compare how driving changes with training:

| Version | What it is |
|---|---|
| V0 Untrained | random weights |
| V1 Early training | 250 training steps |
| V2 Base model | fully trained on clear weather in all five settings, plus one round of offline DAgger |
| V3 Your driving | V2 fine-tuned live on your driving (Teach) |
| V4 Fog-trained | V2 fine-tuned offline on fog, rain and faded lines |
| V5 Fixed live | fine-tuned live in bad weather with the expert correcting it (Fix It) |
| V6 Randomized | V4 fine-tuned with random colours, skies and car shapes (domain randomization) |

Versions trained live can be tested from the Evaluation tab: in the background, the app
drives an unseen track in each setting (20 s each) in clear weather, light fog, heavy fog
and the new look, and adds the result to the table.

## Design

The interface uses one colour scheme, **Cobalt & Ember**:

| Colour | Hex | Meaning |
|---|---|---|
| Paper | `#F5F6F8` | backgrounds |
| Ink | `#14181F` | text and structure |
| Cobalt | `#2E5BFF` | the network: its steering, activations, positive weights, learning |
| Ember | `#F2683C` | the expert (or you), negative weights, crashes and bad weather |

Every other shade is a mix of these four.

## The road and the settings

The road has four lanes: your two on the left of a double centre line, oncoming traffic
on the right (traffic keeps left, as in India). You overtake in the inner lane. Leaving
the road, hitting a car or crossing the centre line counts as a crash.

| Setting | What is there |
|---|---|
| City | buildings with windows and shopfronts, pavements, street lamps, trees |
| Night | the same city after dark: lit windows, street lights, headlights and tail lights |
| Highway | a concrete centre barrier with light masts, hard shoulders, guardrails, sign gantries |
| Suburbs | houses with pitched roofs, front gardens and hedges, street lamps |
| Countryside | fields, guardrails, conifers and broadleaf trees, hills |

The network sees exactly the picture you see, shrunk to 160 x 80 (the **Input** image in
the architecture strip). Every version is trained and tested in all five settings.

## Why V6 exists: appearance vs what matters

The network learns from raw pixels. Nobody tells it to look at the road and ignore the
colour of the sky or the shape of the cars, so it may rely on both. Change how the world
looks (the **New look** switch: a dusk sky, warm sandstone colours, golden grass, a yellow car) and V2 and V4 see
images unlike anything they trained on: a *distribution shift*.

V6 is trained with **domain randomization**: while recording its training data, the
colours of the buildings, windows, pavements, road, sky, trees and cars, and the shapes
of the cars, change
every few seconds. Appearance stops being useful, so it learns what actually decides
the steering: road edges, lane lines and traffic. The New look is never used in
training; it is the test.

## The network

DriveNet, 179,091 weights:

- 4 CNN layers built from separable convolutions with skip connections
- spatial attention over a 20 x 10 grid
- a GRU memory of 128 values
- outputs: steering, plus an uncertainty estimate shown as confidence

See [learn/02-how-drivenet-works.md](learn/02-how-drivenet-works.md) for a plain-language
explanation.

## Setup

Uses Python 3.11. The virtual environment, data and saved versions live in
`C:\Users\Suchit\autopilot`, outside OneDrive. Set `AUTOPILOT_HOME` to use another folder.

```bash
py -3.11 -m venv C:\Users\Suchit\autopilot\venv
C:\Users\Suchit\autopilot\venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
C:\Users\Suchit\autopilot\venv\Scripts\python.exe -m pip install numpy pygame pillow
```

## Trained models

The `pretrained` folder holds the trained versions V0 to V6, the replay data used by live
learning, and the test results. To run the app without training, copy them to the models
folder:

```powershell
New-Item -ItemType Directory -Force $HOME\autopilot\models; Copy-Item pretrained\* $HOME\autopilot\models
```

## Run

To start the app, double-click **`Autopilot Academy.bat`** (or make a Desktop shortcut to
it).


To train everything yourself (skip to the last command if you copied the pretrained
models):

```bash
C:\Users\Suchit\autopilot\venv\Scripts\python.exe train\collect_data.py
```

```bash
C:\Users\Suchit\autopilot\venv\Scripts\python.exe train\train_base.py
```

Then one round of DAgger, which improves V2 and V4 (see below):

```bash
C:\Users\Suchit\autopilot\venv\Scripts\python.exe train\collect_dagger.py
```

```bash
C:\Users\Suchit\autopilot\venv\Scripts\python.exe train\train_dagger.py
```

For V6 (domain randomization):

```bash
C:\Users\Suchit\autopilot\venv\Scripts\python.exe train\collect_data.py --randomized
```

```bash
C:\Users\Suchit\autopilot\venv\Scripts\python.exe train\train_randomized.py
```

```bash
C:\Users\Suchit\autopilot\venv\Scripts\python.exe run.py
```

`collect_data.py` records an expert driving 30 tracks spread over the five settings (a few
minutes). `train_base.py`
trains versions V0, V1, V2 and V4 and tests them on unseen tracks, writing
`models\report.json`. `collect_dagger.py` lets V4 drive while the expert labels every frame,
including its mistakes, and `train_dagger.py` retrains V2 and V4 on the old data plus
these frames (DAgger), so they learn to recover from their own drift. Rebuild V3 and V5
in the app (Teach, Fix It) and V6 afterwards.

## Controls

| Key | Action |
|---|---|
| 1 – 4 | Teach, Watch, Break, Fix It |
| ← → or A D | Steer (Teach) |
| F / R / L / G | Fog level, rain, faded lines, new look (Break, Fix It) |
| T | Next setting (City, Night, Highway, Suburbs, Country) |
| Q / E | Previous / next saved version |
| [ / ] | Lower / raise the learning rate |
| Z / X | Freeze early layers / replay old data |
| H | Show or hide attention |
| N | New unseen track |
| Space | Pause |

## Folders

- `autopilot/`: the app, world, network and live learner
- `train/`: data recording and offline training
- `learn/`: plain-language lessons for each concept
- `PROJECT_SPEC.md`: the design
