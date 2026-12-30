#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"

# Do not overwrite any checkpoint already restored for the final demonstration.
if find results -type f \( -name '*.pt' -o -name '*.pth' \) -print -quit | grep -q .; then
    echo "Training stopped: this working copy already contains trained checkpoints."
    echo "Use a separate clean project copy for new training runs."
    exit 1
fi

mkdir -p results/logs
echo "Starting the three original training scripts. CUDA and the dataset are required."
python3 scripts/train_yolo11n_gun.py 2>&1 | tee results/logs/yolo11n.log
python3 scripts/train_faster_rcnn_gun.py 2>&1 | tee results/logs/faster_rcnn.log
python3 scripts/train_ssdlite_gun.py 2>&1 | tee results/logs/ssdlite.log
echo "All three training commands completed."
