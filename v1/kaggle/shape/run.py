"""Kaggle entry for G-Figure net C: clone the repo, make sure Numba is there, train on Ludki generated alongside."""

import subprocess
import sys

REPO = "https://github.com/JerzySukiennik/g-figure.git"
BOOT = "/tmp/gfigure"

subprocess.run(["git", "clone", "--depth", "1", REPO, BOOT], check=True)
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
try:
    import numba
    print("numba", numba.__version__, flush=True)
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "numba"], check=True)
subprocess.run([sys.executable, f"{BOOT}/train/shape.py", "--out", "/kaggle/working", "--tmp", "/tmp/gfig-ludki",
                "--n", "80000", "--steps", "40000", "--batch", "64", "--max-hours", "3.5"], check=True)
