"""Where data and saved network versions live.

Kept outside the OneDrive project folder so large files are not synced. Running from
source, that is %USERPROFILE%\\autopilot; the packaged app (the .exe) uses
%LOCALAPPDATA%\\Autopilot Academy, because it cannot write next to itself once installed
in Program Files. Set AUTOPILOT_HOME to use a different folder.
"""
import os
import shutil
import sys
from pathlib import Path

FROZEN = getattr(sys, "frozen", False)       # True when running as the packaged .exe
if "AUTOPILOT_HOME" in os.environ:
    HOME = Path(os.environ["AUTOPILOT_HOME"])
elif FROZEN:
    HOME = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Autopilot Academy"
else:
    HOME = Path.home() / "autopilot"
DATA = HOME / "data"
MODELS = HOME / "models"
# The trained models shipped with the app (the repo's pretrained folder)
PRETRAINED = (Path(sys._MEIPASS) if FROZEN else Path(__file__).resolve().parents[1]) / "pretrained"


def install_pretrained():
    """On first run, copy the shipped models to MODELS/fusion, where the app can also save
    the versions it trains live. Never overwrites a file that is already there."""
    dest = MODELS / "fusion"
    if (dest / "camera.pt").exists() or not PRETRAINED.is_dir():
        return False
    dest.mkdir(parents=True, exist_ok=True)
    for src in PRETRAINED.iterdir():
        if src.is_file() and not (dest / src.name).exists():
            shutil.copy2(src, dest / src.name)
    return True
