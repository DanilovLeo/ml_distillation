"""Структурный прунинг бэкбона ResNet-50 в DETR.

В каждом блоке Bottleneck режем внутреннюю ширину (выходы conv1 и conv2).
Выход блока (conv3) не трогаем, поэтому residual и энкодер не меняются.

v2 (по умолчанию):
  важность канала = |gamma| BatchNorm * L1 весов следующей свёртки по этому каналу;
  компенсация: средний выход удалённого канала E[relu(N(beta, gamma^2))]
  переносим в running_mean следующего BatchNorm.
v1 (--v1, первая серия): важность = L1 своего фильтра * |gamma| / sqrt(var), без компенсации.
В sweep.py есть и промежуточный вариант: критерий v2 без компенсации.

python prune.py 0.3 checkpoints/prune30.pt --v1
python prune.py layer1=0.3,layer2=0.3 checkpoints/stage.pt
"""
import math
import os
import sys

import torch
import torch.nn as nn

from common import load_teacher, model_stats


def mean_relu(bn):
    # среднее relu(z), z ~ N(beta, gamma^2)
    mu, s = bn.bias, bn.weight.abs().clamp_min(1e-8)
    z = mu / s
    return mu * torch.special.ndtr(z) + s * torch.exp(-z * z / 2) / math.sqrt(2 * math.pi)


def slice_conv(conv, out_idx=slice(None), in_idx=slice(None)):
    w = conv.weight[out_idx][:, in_idx]
    new = nn.Conv2d(w.shape[1], w.shape[0], conv.kernel_size, conv.stride, conv.padding,
                    bias=False, device=w.device)
    new.weight.data.copy_(w)
    return new


def slice_bn(bn, idx):
    for name in ("weight", "bias", "running_mean", "running_var"):
        setattr(bn, name, getattr(bn, name)[idx].clone())


def prune_pair(conv, bn, conv_next, bn_next, ratio, v1, compensate):
    """Выбирает каналы выхода conv/bn, которые остаются. Возвращает их индексы."""
    if v1:
        score = conv.weight.abs().sum((1, 2, 3)) * bn.weight.abs() / torch.sqrt(bn.running_var + 1e-5)
    else:
        score = bn.weight.abs() * conv_next.weight.abs().sum((0, 2, 3))
    k = round(len(score) * (1 - ratio))
    keep = torch.topk(score, k).indices.sort().values
    drop = torch.ones(len(score), dtype=torch.bool, device=score.device)
    drop[keep] = False
    if compensate and drop.any():
        # компенсация: вклад удалённых каналов в каждый выход conv_next
        delta = (conv_next.weight[:, drop].sum((2, 3)) * mean_relu(bn)[drop]).sum(1)
        bn_next.running_mean -= delta
    return keep


@torch.no_grad()
def prune_backbone(model, ratio, v1=False, compensate=None):
    """ratio: одно число для всех стадий или словарь {"layer1": 0.3, ...}."""
    compensate = not v1 if compensate is None else compensate
    resnet = model.model.backbone.model
    for name in ("layer1", "layer2", "layer3", "layer4"):
        r = ratio.get(name, 0.0) if isinstance(ratio, dict) else ratio
        if r == 0:
            continue
        for b in getattr(resnet, name):
            # 1. выходы conv1: режем conv1, bn1 и входы conv2
            idx = prune_pair(b.conv1, b.bn1, b.conv2, b.bn2, r, v1, compensate)
            b.conv1 = slice_conv(b.conv1, out_idx=idx)
            slice_bn(b.bn1, idx)
            b.conv2 = slice_conv(b.conv2, in_idx=idx)
            # 2. выходы conv2: режем conv2, bn2 и входы conv3
            idx = prune_pair(b.conv2, b.bn2, b.conv3, b.bn3, r, v1, compensate)
            b.conv2 = slice_conv(b.conv2, out_idx=idx)
            slice_bn(b.bn2, idx)
            b.conv3 = slice_conv(b.conv3, in_idx=idx)
    return model


if __name__ == "__main__":
    arg, out = sys.argv[1], sys.argv[2]
    ratio = {k: float(v) for k, v in (x.split("=") for x in arg.split(","))} if "=" in arg else float(arg)
    model = prune_backbone(load_teacher(), ratio, v1="--v1" in sys.argv)
    print(model_stats(model))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    torch.save(model, out)  # формы изменились, сохраняем модель целиком
