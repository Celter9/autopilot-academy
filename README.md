# Autopilot Academy

**Watch a neural network learn to drive.**

Autopilot Academy is a Windows driving simulator where you train an AI car, break it
with tough conditions like fog, and fix it, while a live panel shows how its neural
network sees, decides and adapts.

Deep Learning course project, Department of Artificial Intelligence & Data Science,
B.M.S. College of Engineering.

## Status

Week 1 of 5: environment setup and first prototype. See [PROJECT_SPEC.md](PROJECT_SPEC.md)
for the full design.

## Setup

Uses Python 3.10. The virtual environment and training data live outside this folder,
in `C:\Users\Suchit\autopilot`, so OneDrive does not sync them.

```bash
py -3.10 -m venv C:\Users\Suchit\autopilot\venv
C:\Users\Suchit\autopilot\venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
C:\Users\Suchit\autopilot\venv\Scripts\python.exe -m pip install metadrive-simulator dearpygui
```

## Folders

- `learn/`: plain-language lessons on each deep learning concept used in the project
- `PROJECT_SPEC.md`: the locked design
- `Autopilot Academy - Synopsis.pptx` / `.pdf`: synopsis presentation
