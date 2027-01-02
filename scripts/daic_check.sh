#!/bin/bash
# Before the first job of daic_train.sbatch: which code and versions do the two venvs use? Run it from the repo root on the login node.
# It must show for "bluesky": code e4d3bf154a232849 and stable-baselines3 2.8.0; for "port": code 7d55133e587ebc89 (src of 6ce9265).
# Another code value means other .py files than on the laptop: do not start a pair.
export BLUESKY_PYTHON="${BLUESKY_PYTHON:-$HOME/linuxhome/venvs/bluesky-transformer/bin/python}"
export PORT_PYTHON="${PORT_PYTHON:-$HOME/linuxhome/venvs/hijax-bluesky/bin/python}"
for pair in "bluesky $BLUESKY_PYTHON" "port $PORT_PYTHON"; do
    read -r simulator python <<< "$pair"
    PYTHONPATH=scripts JAX_PLATFORMS=cpu "$python" -W ignore - "$simulator" <<'PY' 2>&1 | grep -v "^Reading\|^Loading" | tail -4
import importlib, sys
from pathlib import Path
import env_server as e
name = sys.argv[1]
folders = [Path(importlib.import_module(n).__file__).parent for n in e.CODE[name]]
print(f"{name}: {folders[0]}, commit {e.git_commit(folders[0])}, code {e.code_checksum(folders)}")
print("  ", e.versions(("stable-baselines3", "torch", "numpy", "gymnasium", "bluesky-simulator", "jax", "shapely")))
PY
done
