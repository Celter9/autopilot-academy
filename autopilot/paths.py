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


STAMP = "models_version.txt"     # in pretrained/: bump it whenever the shipped models change


def install_pretrained():
    """Copy the shipped models to MODELS/fusion, where the app can also save the versions
    it trains live.

    On first run everything is copied. The packaged app also upgrades: when the shipped
    models are newer than the installed ones (their stamp differs), the shipped files
    replace the installed ones and their test results are merged into report.json. The
    versions the user trained live (V3, V5) are never shipped, so they are kept. Running
    from source, MODELS/fusion is where training writes, so it is never overwritten."""
    dest = MODELS / "fusion"
    if not PRETRAINED.is_dir():
        return False
    shipped = (PRETRAINED / STAMP).read_text().strip() if (PRETRAINED / STAMP).exists() else ""
    installed = (dest / STAMP).read_text().strip() if (dest / STAMP).exists() else ""
    first_run = not (dest / "camera.pt").exists()
    if not first_run and (not FROZEN or shipped == installed):
        return False
    dest.mkdir(parents=True, exist_ok=True)
    for src in PRETRAINED.iterdir():
        if src.is_file() and src.name != "report.json":
            shutil.copy2(src, dest / src.name)
    _merge_report(PRETRAINED / "report.json", dest / "report.json")
    return True


def _merge_report(src, dest):
    """Use the shipped results for the shipped versions; keep the results of the others."""
    import json
    if not src.exists():
        return
    new = json.loads(src.read_text())
    if dest.exists():
        old = json.loads(dest.read_text())
        shipped = {k.split()[0] for k in new.get("drives", {})} | set(new.get("val_error", {}))
        for k, v in old.get("drives", {}).items():
            if k.split()[0] not in shipped:
                new["drives"][k] = v
    dest.write_text(json.dumps(new, indent=2))
