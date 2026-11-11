# Autopilot Academy: Locked Project Spec

Locked: 2026-10-31
Course: Deep Learning (23DS5PCDLG), B.M.S. College of Engineering
Team: Rakshita Raju, Jyeshta Shetty, Suchit SM
Deadline: around 15 December 2026 (5-week build, 11 Nov to 15 Dec)

## The idea

A Windows driving game where you train an AI car, watch how its neural network
decides and learns, break it, then fix it.

- Left side: the 3D driving game.
- Right side: a live view of the network, driven by its real values.

## Game stages

1. **Teach:** the player drives while the AI fine-tunes on their driving.
2. **Watch:** the AI drives while the right panel runs live.
3. **Break:** the player adds fog, rain, faded lane lines or sign stickers.
4. **Fix It:** the AI retrains on those conditions, or uses the fog cleaner.

## Right panel

- Network map
- Layer explorer
- Neuron viewer
- Attention heatmap
- Decision panel with confidence
- Memory timeline
- Training graphs: mistake score, and player vs AI steering
- Black box replay after a crash
- Version timeline

## Driving network (about 500,000 values)

| Step | Part | Design |
|---|---|---|
| 1 | Camera input | One 160x90 colour image at about 15 frames per second |
| 2 | Vision network | Compact CNN, 4-5 stages, skip connections and separable layers |
| 3 | Spatial attention | Produces the heatmap |
| 4 | Memory | GRU with about one second of context |
| 5 | Outputs | Steering, speed or braking, and confidence |

Object detection and road colouring are separate models.

## Training

- Base model: weight turns more heavily, include recovery driving, and vary
  brightness, weather and camera position.
- Setup: Huber loss for steering, AdamW, a falling learning rate, light dropout,
  weight decay and early stopping.
- Testing: use tracks the model never saw.
- Live learning: freeze early vision layers and train the last vision stage, GRU
  and outputs. Mix about half new data with half saved base data.
- Fog adaptation: refresh BatchNorm values on fog images, then fine-tune.
- Train on a background copy and swap it in every few seconds.

## Saved versions

| Version | Purpose |
|---|---|
| V0 | Untrained |
| V1 | Early training |
| V2 | Base model |
| V3 | Fine-tuned on the player's driving (created live) |
| V4 | Fog-trained (shipped as a backup, also created live) |

- Save weights and BatchNorm values together.
- Clear the GRU's memory when switching versions.
- Label each version "pre-trained" or "trained just now".
- Compare versions with ghost races and scorecards on the same road and weather.

## Also included

- Object detection model
- Road colouring model
- Fog-cleaning autoencoder

## Tech stack

- Game: Python, Panda3D, MetaDrive as the starting simulator
- AI: PyTorch
- Right panel: Dear PyGui
- Packaging: PyInstaller, then Inno Setup for one `setup.exe`
- Heavy training: Nebius, shut down when idle
- Final app: runs offline on the laptop

## Targets

- Driving decision time: under 15 ms per frame on the laptop
- Live update: visible improvement within about 60 seconds
- Unseen track: one full lap without a crash
- Fog: a measurable drop in crashes after Fix It

## Results to report

Compare the network with a simple CNN and a larger version on the same unseen
tracks. Also compare every saved version.

## First milestone

Build a rough app where the car drives on the left, a small network trains in the
background, and the mistake graph updates on the right. Package it as an `.exe` and
run it on the presentation laptop.

## Presentation day

- Keep a recorded backup video.
- Keep a ready-made fog model.
- Be ready to explain how the network learns and why it is designed this way.
