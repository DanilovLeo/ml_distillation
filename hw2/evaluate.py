"""Сравнение моделей в одинаковых условиях. Результат в results.csv.

python evaluate.py baseline=teacher prune50=checkpoints/prune50.pt --coco /content/coco
"""
import argparse
import csv
import os

import torch
from torch.utils.data import DataLoader

from common import Coco, collate, evaluate_map, latency, load_coco, load_teacher, model_stats

ap = argparse.ArgumentParser()
ap.add_argument("models", nargs="+")
ap.add_argument("--coco", default="data/coco")
ap.add_argument("--cpu-threads", type=int, default=2)
args = ap.parse_args()

torch.set_num_threads(args.cpu_threads)
device = "cuda" if torch.cuda.is_available() else "cpu"
coco, _, test_ids = load_coco(args.coco)
loader = DataLoader(Coco(args.coco, coco, test_ids), 1, collate_fn=collate, num_workers=min(4, os.cpu_count()))

rows = []
for spec in args.models:
    name, path = spec.split("=")
    model = load_teacher() if path == "teacher" else torch.load(path, weights_only=False)
    row = {"model": name, **evaluate_map(model, loader, coco, device), **model_stats(model)}
    row.update({f"cpu_{k}": v for k, v in latency(model, "cpu", 3, 20).items()})
    if device == "cuda":
        row.update({f"gpu_{k}": v for k, v in latency(model, "cuda", 10, 50).items()})
    rows.append({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})
    print(rows[-1])

with open("results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
