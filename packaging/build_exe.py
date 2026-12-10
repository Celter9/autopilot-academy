"""Build the Windows app: %USERPROFILE%\\autopilot\\build\\dist\\Autopilot Academy\\Autopilot Academy.exe
(outside the OneDrive project folder, so hundreds of MB of build files are not synced).

Run it with the CPU-only build environment (see README, "Build the .exe"):

    C:\\Users\\Suchit\\autopilot\\buildenv\\Scripts\\python.exe packaging\\build_exe.py

The app uses CPU-only PyTorch: its networks are small enough to run on any laptop's
CPU, and the CUDA build would make the app about ten times bigger and need an NVIDIA GPU.
The trained models in pretrained/ are bundled; on first run the app copies them to
%LOCALAPPDATA%\\Autopilot Academy, where it can also save the versions it trains live.
When the shipped models change, bump pretrained/models_version.txt so that an existing
install replaces its copies (the user's own live-trained versions are kept).
"""
import sys
from pathlib import Path

import PyInstaller.__main__

ROOT = Path(__file__).resolve().parents[1]
OUT = Path.home() / "autopilot" / "build"
SEP = ";" if sys.platform == "win32" else ":"


def main():
    if "+cpu" not in __import__("torch").__version__:
        print("warning: this is not the CPU-only PyTorch build; the app will be much bigger")
    PyInstaller.__main__.run([
        str(ROOT / "run.py"),
        "--name", "Autopilot Academy",
        "--windowed",                     # no console window
        "--noconfirm", "--clean",
        "--icon", str(ROOT / "packaging" / "icon.ico"),
        "--add-data", f"{ROOT / 'pretrained'}{SEP}pretrained",
        "--add-data", f"{ROOT / 'autopilot' / 'assets'}{SEP}autopilot/assets",
        "--distpath", str(OUT / "dist"),
        "--workpath", str(OUT / "work"),
        "--specpath", str(OUT / "work"),
        # Parts of the libraries the app never uses
        "--exclude-module", "tkinter",
        "--exclude-module", "matplotlib",
        "--exclude-module", "IPython",
        "--exclude-module", "torchvision",
        "--exclude-module", "PIL",
    ])
    print(f"built {OUT / 'dist' / 'Autopilot Academy' / 'Autopilot Academy.exe'}")


if __name__ == "__main__":
    main()
