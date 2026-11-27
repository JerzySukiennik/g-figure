"""Kaggle entry for G-Figure net A: clone the repo, make sure pycocotools is there, train on COCO 2017 people."""

import os
import subprocess
import sys

REPO = "https://github.com/JerzySukiennik/g-figure.git"
BOOT = "/tmp/gfigure"

subprocess.run(["git", "clone", "--depth", "1", REPO, BOOT], check=True)
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
print("cpus", os.cpu_count(), flush=True)
try:
    import pycocotools
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pycocotools"], check=True)
subprocess.run([sys.executable, f"{BOOT}/train/cut.py", "--coco", "/kaggle/input", "--out", "/kaggle/working",
                "--steps", "60000", "--batch", "32", "--max-hours", "4"], check=True)
