"""Small helpers shared by the notebooks"""
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

from .dataset import IMAGENET_MEAN, IMAGENET_STD


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def denormalize(image):
    """[3, H, W] normalized tensor -> [H, W, 3] array in [0, 1] for plt.imshow."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (image.detach().cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def save_run(project_root, name, history, metrics, state_dict=None):
    """Write results/<name>/history.csv, results/<name>/metrics.json and checkpoints/<name>_best.pth."""
    project_root = Path(project_root)
    results_dir = project_root / "results" / name
    results_dir.mkdir(parents=True, exist_ok=True)

    columns = list(history.keys())
    with (results_dir / "history.csv").open("w", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(["epoch", *columns])
        for epoch_index in range(len(history[columns[0]])):
            writer.writerow([epoch_index + 1, *(history[column][epoch_index] for column in columns)])

    with (results_dir / "metrics.json").open("w") as output_file:
        json.dump(metrics, output_file, indent=2, default=float)

    if state_dict is not None:
        checkpoint_dir = project_root / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        torch.save(state_dict, checkpoint_dir / f"{name}_best.pth")

    print(f"Saved run '{name}' to {results_dir}")
    return results_dir


def load_run(project_root, name):
    """Return (history, metrics) saved by save_run, or None if the run does not exist."""
    results_dir = Path(project_root) / "results" / name
    if not (results_dir / "metrics.json").is_file():
        return None

    with (results_dir / "history.csv").open() as input_file:
        rows = list(csv.DictReader(input_file))
    history = {key: [float(row[key]) for row in rows] for key in rows[0] if key != "epoch"}

    with (results_dir / "metrics.json").open() as input_file:
        metrics = json.load(input_file)
    return history, metrics
