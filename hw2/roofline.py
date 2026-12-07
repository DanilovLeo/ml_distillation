"""Оценка задержки на GTX 780 по roofline для каждой операции.

Для каждой операции forward считаем FLOPs и байты (входы + выход, FP32).
Время операции = max(FLOPs / 3977 GFLOPS, байты / 288 ГБ/с).
Это нижняя граница: каждая операция считается идеально эффективной.
Веса не нужны, важны только формы.

python roofline.py
"""
import copy
from collections import defaultdict

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import flop_registry
from transformers import DetrConfig, DetrForObjectDetection

from prune import prune_backbone

PEAK, BW = 3977e9, 288.4e9  # GTX 780: FP32 FLOP/с, байт/с
PARTS = ("layer1", "layer2", "layer3", "layer4", "encoder", "decoder")


class Roofline(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.part = "stem"
        self.time = defaultdict(float)
        self.bound = defaultdict(float)  # время операций, упёртых в память

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        ins = [a for a in torch.utils._pytree.tree_leaves((args, kwargs)) if isinstance(a, torch.Tensor)]
        outs = [o for o in torch.utils._pytree.tree_leaves(out) if isinstance(o, torch.Tensor)]
        ptrs = {t.untyped_storage().data_ptr() for t in ins}
        if outs and all(o.untyped_storage().data_ptr() in ptrs for o in outs):
            return out  # view, данные не двигаются
        f = func._overloadpacket
        flops = flop_registry[f](*args, **kwargs, out_val=out) if f in flop_registry else 0
        nbytes = sum(t.numel() * t.element_size() for t in ins + outs)
        t_c, t_m = flops / PEAK, nbytes / BW
        self.time[self.part] += max(t_c, t_m)
        if t_m > t_c:
            self.bound[self.part] += t_m
        return out


def estimate(model):
    rf = Roofline()
    hooks = []
    named = {"layer1": model.model.backbone.model.layer1, "layer2": model.model.backbone.model.layer2,
             "layer3": model.model.backbone.model.layer3, "layer4": model.model.backbone.model.layer4,
             "encoder": model.model.encoder, "decoder": model.model.decoder}
    for name, mod in named.items():
        hooks.append(mod.register_forward_pre_hook(lambda m, i, n=name: setattr(rf, "part", n)))
        hooks.append(mod.register_forward_hook(lambda m, i, o: setattr(rf, "part", "other")))
    with rf, torch.no_grad():
        model(pixel_values=torch.randn(1, 3, 800, 1333))
    for h in hooks:
        h.remove()
    return rf


if __name__ == "__main__":
    torch.manual_seed(0)
    base = DetrForObjectDetection(DetrConfig(use_pretrained_backbone=False, num_labels=91)).eval()
    models = {"baseline": base,
              "prune30": prune_backbone(copy.deepcopy(base), 0.3),
              "prune50": prune_backbone(copy.deepcopy(base), 0.5),
              "stage": prune_backbone(copy.deepcopy(base), {"layer1": 0.3, "layer2": 0.3})}
    ref = None
    for name, m in models.items():
        rf = estimate(m)
        total = sum(rf.time.values()) * 1000
        mem = sum(rf.bound.values()) * 1000
        ref = ref or total
        parts = ", ".join(f"{p} {rf.time[p] * 1000:.1f}" for p in ("stem",) + PARTS + ("other",))
        print(f"{name}: {total:.1f} мс ({total / ref * 100:.0f}%), упёрто в память {mem:.1f} мс | {parts}")
