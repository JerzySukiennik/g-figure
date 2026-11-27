"""Kaggle entry for G-Figure net D: clone the repo, train the back-view net on DeepFashion with net A doing the crops."""

import os
import subprocess
import sys

REPO = "https://github.com/JerzySukiennik/g-figure.git"
BOOT = "/tmp/gfigure"

subprocess.run(["git", "clone", "--depth", "1", REPO, BOOT], check=True)
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
print("cpus", os.cpu_count(), flush=True)
subprocess.run([sys.executable, f"{BOOT}/train/back.py", "--fashion", "/kaggle/input", "--weights", "/kaggle/input",
                "--out", "/kaggle/working", "--steps", "15000", "--batch", "16", "--max-hours", "2.5", "--ludki", "8000"], check=True)
