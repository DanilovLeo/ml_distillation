"""Чувствительность к прунингу без дообучения: AP на 300 картинках теста.

python sweep.py /content/coco          # доли и стадии
python sweep.py /content/coco combos   # сочетания стадий
"""
import copy
import sys

import torch
from torch.utils.data import DataLoader

from common import Coco, collate, evaluate_map, load_coco, load_teacher
from prune import prune_backbone

root = sys.argv[1] if len(sys.argv) > 1 else "coco"
dev = "cuda" if torch.cuda.is_available() else "cpu"
coco, _, test = load_coco(root)
loader = DataLoader(Coco(root, coco, test[:300]), 1, collate_fn=collate, num_workers=2)
t = load_teacher()


def ap(model):
    return round(evaluate_map(model, loader, coco, dev)["AP"], 4)


if "combos" in sys.argv:
    for cfg in ({"layer1": 0.3, "layer2": 0.3}, {"layer1": 0.5, "layer2": 0.5},
                {"layer1": 0.3, "layer2": 0.3, "layer4": 0.3}, {"layer1": 0.5, "layer2": 0.3, "layer4": 0.3}):
        print("combo", cfg, ap(prune_backbone(copy.deepcopy(t), cfg)))
    sys.exit()

print("base", ap(t))
for r in (0.05, 0.1, 0.2, 0.3, 0.5):
    for comp in (False, True):
        print("all", r, "comp" if comp else "no_comp", ap(prune_backbone(copy.deepcopy(t), r, compensate=comp)))
for stage in ("layer1", "layer2", "layer3", "layer4"):
    p = prune_backbone(copy.deepcopy(t), 0.3)
    for other in ("layer1", "layer2", "layer3", "layer4"):
        if other != stage:  # остальные стадии без прунинга
            setattr(p.model.backbone.model, other, copy.deepcopy(getattr(t.model.backbone.model, other)))
    print("only", stage, 0.3, "comp", ap(p))
