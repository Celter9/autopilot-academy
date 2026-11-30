"""Where data and saved network versions live.

Kept outside the OneDrive project folder so large files are not synced.
Set AUTOPILOT_HOME to use a different folder.
"""
import os
from pathlib import Path

HOME = Path(os.environ.get("AUTOPILOT_HOME", Path.home() / "autopilot"))
DATA = HOME / "data"
MODELS = HOME / "models"
