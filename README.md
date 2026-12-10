# Autopilot Academy

**Watch a neural network learn to drive.**

A deep learning project where a car learns to drive the way real self-driving cars are
built: a **LiDAR** measures distances, a **camera network** (CNN) finds the lane, and a
small **driving network** fuses both and steers. It drives a four-lane road (two lanes each
way, traffic keeps left) with cars to overtake and oncoming traffic, in five settings:
city, city at night, highway, suburbs and countryside. The left side of the app is the
simulation; the right side is the networks working live:

- **Architecture diagram:** the camera branch and the LiDAR branch joining into fusion,
  memory and steering, each part showing its live activation and, while learning, the
  size of the gradient reaching it.
- **Inspector:** click any part to see the camera's attention, feature maps, the lane
  measurements against the truth, the LiDAR scan, which rays the network is paying
  attention to, the GRU memory, or the outputs.
- **Learning:** driving and training error over time, with live controls for the
  learning rate, freezing the LiDAR encoder and replaying old data.
- **Evaluation:** crashes per km for every saved version on unseen tracks in all five
  settings: clear, fog, rain, faded lines, a new look no network trained on, and with
  the LiDAR or the camera switched off.

Deep Learning course project, Department of Artificial Intelligence & Data Science,
B.M.S. College of Engineering.

## What you can do

| Mode | What happens |
|---|---|
| **1 Teach** | You drive. The driving network learns your driving live and is saved as V3. |
| **2 Watch** | The network drives a track it has never seen. Pick the setting (City, Night, Highway, Suburbs, Country) at the top of the driving view. |
| **3 Break** | Add fog, rain or faded lane lines, switch the world to a new look, or break a sensor (LiDAR off, noisy LiDAR, camera off), and watch what goes wrong. |
| **4 Fix It** | The network keeps driving while an expert corrects it (DAgger); it retrains live and is saved as V5. |

Turn on **Show rays** (or press V) to see the 32 LiDAR rays on the road, coloured by
what they hit.

While it learns, you can change the learning rate, freeze or unfreeze the LiDAR encoder
(transfer learning; the frozen parts' gradient bars drop to zero) and turn replay of old
data on or off (to see catastrophic forgetting). Switch between saved versions of the
driving network to compare how driving changes with training:

| Version | What it is |
|---|---|
| V0 Untrained | random weights |
| V1 Early training | 300 training steps |
| V2 Base model | fully trained by imitation learning, plus one round of DAgger |
| V3 Your driving | fine-tuned live on your driving (Teach) |
| V4 Robust | V2's training plus sensor failures: learns to drive on whichever sensor is left |
| V5 Fixed live | fine-tuned live with the expert correcting it (Fix It) |

All versions share the same camera network. Versions trained live can be tested from
the Evaluation tab: in the background, the app drives an unseen track in each setting
(20 s each) in all 8 conditions and adds the result to the table.

## Why sensor fusion

The first version of this project was **end-to-end**: one CNN went straight from pixels
to steering. It drove well, but it learned whatever in the picture happened to help, sky
colours and car shapes included, so every change to how the world looked meant
recording new data and retraining. Real self-driving cars avoid this by splitting the
job:

```
camera image (160 x 80) --> camera network --> 5 lane measurements --+
LiDAR (32 rays)         --------------------> 32 distances ----------+--> driving network --> steering
sensor health, speed    ---------------------------------------------+
```

- The **LiDAR** measures geometry (road edges, the highway barrier, cars), so colours
  and lighting do not matter to it. It cannot see paint.
- The **camera network** has one job, finding the lane: where the car is across the road, its
  angle, and how the road bends at 12, 25 and 45 m, each with an uncertainty. It is
  trained once, with random colours, so it learns lanes rather than looks.
- The **driving network never sees pixels**. It reads distances and lane measurements,
  which mean the same thing in every setting.

## Results

Crashes per km when each version drives an unseen track in each of the five settings
(45 s each, about 3 km per cell), with the real camera network in the loop. Lower is
better.

| Version | Clear | Light fog | Heavy fog | Rain | Faded lines | New look | LiDAR off | Camera off |
|---|---|---|---|---|---|---|---|---|
| V0 Untrained | 60.4 | – | – | – | – | – | – | – |
| V1 Early training | 3.0 | – | – | – | – | – | – | – |
| V2 Base model | 1.0 | 0.6 | 0.0 | 0.0 | 1.0 | 1.3 | 0.0 | 31.6 |
| V4 Robust | 0.6 | 0.7 | 0.0 | 0.3 | 0.3 | 0.7 | 1.5 | 6.9 |

- **Fog, rain and faded lines barely matter:** the LiDAR still sees the kerbs when the
  camera struggles, and the camera still sees the lane when fog shortens the LiDAR.
- **The new look** (colours no network trained on) and faded lines are the hardest weather
  conditions, but far from a failure, thanks to the camera network's domain randomization.
- **Losing the camera breaks V2** (31.6 crashes per km); **V4, trained with sensor
  failures, drives on its LiDAR** (6.9). Losing the LiDAR costs little for both, because
  the camera alone can keep the lane.
- **DAgger mattered for perception too:** before the camera network was retrained on the
  driver's own driving, V2 crashed 7.9 times per km on a clear day. When the car drifted,
  the camera saw views it never trained on and its heading error doubled. Testing with
  perfect lane measurements showed the driving network itself was fine.
- **Changing the road's look only needs the camera network fine-tuned:** when the road
  was redrawn at its true width (v1.1), only the camera network was retrained (2,500
  steps on new images, then DAgger again). The driving networks read lane measurements,
  not pixels, so they were reused unchanged.

## Design

The interface uses one colour scheme, **Cobalt & Ember**:

| Colour | Hex | Meaning |
|---|---|---|
| Paper | `#F5F6F8` | backgrounds |
| Ink | `#14181F` | text and structure |
| Cobalt | `#2E5BFF` | the network: its steering, activations, positive weights, learning |
| Ember | `#F2683C` | the expert (or you), negative weights, crashes, bad weather, broken sensors |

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

## The networks

- **Camera network** (80,475 weights): 4 CNN layers built from separable convolutions
  with skip connections, spatial attention over a 20 x 10 grid, and 5 lane measurements
  with their uncertainty.
- **Driving network** (33,011 weights): 1-D convolutions across the fan of LiDAR rays,
  attention over the rays, fusion with the lane measurements and sensor health, a GRU
  memory of 64 values, and steering plus an uncertainty shown as confidence.

See [learn/02-how-the-driver-works.md](learn/02-how-the-driver-works.md) for a
plain-language explanation.

## Install (Windows app)

Download **`Autopilot-Academy-Setup.exe`** from the
[latest release](https://github.com/Celter9/autopilot-academy/releases/latest) and run it
(or build it yourself: see [Build the Windows app](#build-the-windows-app)). Windows may
say "Windows protected your PC" because the installer is not code-signed: click **More
info**, then **Run anyway**. It installs for your user account only (no administrator rights needed), adds a Start-menu
shortcut (and a Desktop shortcut if you tick it) and an uninstaller. No Python needed.

The app runs its networks on the CPU, so it works on any 64-bit Windows 10 or 11 laptop.
Its models, and the versions you train in Teach and Fix It, are kept in
`%LOCALAPPDATA%\Autopilot Academy`.

## Setup (from source)

Uses Python 3.11. The virtual environment, data and saved versions live in
`C:\Users\Suchit\autopilot`, outside OneDrive. Set `AUTOPILOT_HOME` to use another folder.

```bash
py -3.11 -m venv C:\Users\Suchit\autopilot\venv
C:\Users\Suchit\autopilot\venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
C:\Users\Suchit\autopilot\venv\Scripts\python.exe -m pip install numpy pygame pillow
```

## Trained models

The `pretrained` folder holds the trained camera network, versions V0, V1, V2 and V4 of
the driving network, the replay data used by live learning, and the test results. On its
first run the app copies them to the models folder (`models\fusion`), so it works without
any training. It never overwrites models that are already there.

## Run

To start the app, double-click **`Autopilot Academy.bat`** (or make a Desktop shortcut to
it), or run:

```bash
C:\Users\Suchit\autopilot\venv\Scripts\python.exe run.py
```

To train everything yourself (about 30 minutes on an RTX 4050), record the data:

```bash
C:\Users\Suchit\autopilot\venv\Scripts\python.exe train\collect_sensors.py
```

```bash
C:\Users\Suchit\autopilot\venv\Scripts\python.exe train\collect_sensors.py --camera
```

then train the camera network and the driving network:

```bash
C:\Users\Suchit\autopilot\venv\Scripts\python.exe train\train_camera.py
```

```bash
C:\Users\Suchit\autopilot\venv\Scripts\python.exe train\train_driver.py
```

then one round of DAgger for both networks: let the trained driver drive, record what
it sees, and train both again:

```bash
C:\Users\Suchit\autopilot\venv\Scripts\python.exe train\collect_sensors.py --dagger
```

```bash
C:\Users\Suchit\autopilot\venv\Scripts\python.exe train\train_camera.py
```

```bash
C:\Users\Suchit\autopilot\venv\Scripts\python.exe train\train_driver.py
```

`collect_sensors.py` records an expert driving 60 tracks over the five settings as sensor
readings (seconds), and `--camera` renders 45,000 labelled camera images (a few
minutes). `train_camera.py` trains the camera network. `train_driver.py` trains versions
V0, V1, V2 and V4 of the driving network, then tests every version on unseen tracks with
the real camera network in the loop, writing `models\fusion\report.json`.
`--dagger` lets V2 drive with its own camera and records the images and sensor readings
it meets, labelled with the true lane and the expert's steering. Rebuild V3 and V5 in
the app (Teach, Fix It).

## Build the Windows app

The app is packaged with PyInstaller from a separate, CPU-only Python environment (the
CUDA build of PyTorch would make it about ten times bigger and need an NVIDIA GPU):

```bash
py -3.11 -m venv C:\Users\Suchit\autopilot\buildenv
C:\Users\Suchit\autopilot\buildenv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
C:\Users\Suchit\autopilot\buildenv\Scripts\python.exe -m pip install numpy==2.4.6 pygame==2.6.1 pyinstaller pillow
```

Build the app (`autopilot\build\dist\Autopilot Academy`, about 400 MB):

```bash
C:\Users\Suchit\autopilot\buildenv\Scripts\python.exe packaging\build_exe.py
```

then the installer with [Inno Setup 6](https://jrsoftware.org/isinfo.php)
(`autopilot\build\installer\Autopilot-Academy-Setup.exe`):

```powershell
& "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe" packaging\installer.iss
```

`packaging\make_icon.py` redraws the app icon.

## Controls

| Key | Action |
|---|---|
| 1 – 4 | Teach, Watch, Break, Fix It |
| ← → or A D | Steer (Teach; hold Shift for sharp turns) |
| F / R / L / G | Fog level, rain, faded lines, new look (Break, Fix It) |
| K / M / C | LiDAR off, noisy LiDAR, camera off (Break, Fix It) |
| V | Show or hide the LiDAR rays |
| T | Next setting (City, Night, Highway, Suburbs, Country) |
| Q / E | Previous / next saved version |
| [ / ] | Lower / raise the learning rate |
| Z / X | Freeze the LiDAR encoder / replay old data |
| N | New unseen track |
| Space | Pause |

## Folders

- `autopilot/`: the app, world, sensors, networks and live learner
- `train/`: data recording and offline training
- `learn/`: plain-language lessons for each concept
- `packaging/`: building the Windows app and its installer
- `PROJECT_SPEC.md`: the design
