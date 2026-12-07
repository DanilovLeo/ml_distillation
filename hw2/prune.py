"""Структурный прунинг бэкбона ResNet-50 в DETR.

В каждом блоке Bottleneck режем внутреннюю ширину (выходы conv1 и conv2).
Выход блока (conv3) не трогаем, поэтому residual и энкодер не меняются.
Важность канала: L1 фильтра * |gamma| / sqrt(var + eps) замороженного BatchNorm.

python prune.py 0.5 checkpoints/prune50.pt
"""
import os
import sys

import torch
import torch.nn as nn

from common import load_teacher, model_stats


def importance(conv, bn):
    return conv.weight.abs().sum((1, 2, 3)) * bn.weight.abs() / torch.sqrt(bn.running_var + 1e-5)


def keep_top(scores, ratio):
    k = round(len(scores) * (1 - ratio))
    return torch.topk(scores, k).indices.sort().values


def slice_conv(conv, out_idx=slice(None), in_idx=slice(None)):
    w = conv.weight[out_idx][:, in_idx]
    new = nn.Conv2d(w.shape[1], w.shape[0], conv.kernel_size, conv.stride, conv.padding, bias=False)
    new.weight.data.copy_(w)
    return new


def slice_bn(bn, idx):
    for name in ("weight", "bias", "running_mean", "running_var"):
        setattr(bn, name, getattr(bn, name)[idx].clone())


@torch.no_grad()
def prune_backbone(model, ratio):
    resnet = model.model.backbone.model
    for layer in (resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4):
        for b in layer:
            # 1. выходы conv1: оставляем важные каналы в conv1, bn1 и входах conv2
            idx = keep_top(importance(b.conv1, b.bn1), ratio)
            b.conv1 = slice_conv(b.conv1, out_idx=idx)
            slice_bn(b.bn1, idx)
            b.conv2 = slice_conv(b.conv2, in_idx=idx)
            # 2. выходы conv2: то же для conv2, bn2 и входов conv3
            idx = keep_top(importance(b.conv2, b.bn2), ratio)
            b.conv2 = slice_conv(b.conv2, out_idx=idx)
            slice_bn(b.bn2, idx)
            b.conv3 = slice_conv(b.conv3, in_idx=idx)
    return model


if __name__ == "__main__":
    ratio, out = float(sys.argv[1]), sys.argv[2]
    model = prune_backbone(load_teacher(), ratio)
    print(model_stats(model))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(model, out)  # формы изменились, сохраняем модель целиком
