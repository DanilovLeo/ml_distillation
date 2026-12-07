"""Дообучение модели после прунинга, с дистилляцией (--kd) или без.

Учитель: исходная DETR, заморожена. Ученик: модель после прунинга.
Обучаем только слои 1-4 бэкбона ученика, трансформер заморожен.
loss = loss_det + L_feat + L_cls
  loss_det: обычная потеря DETR по разметке
  L_feat:   MSE между признаками бэкбона ученика и учителя
  L_cls:    KL между вероятностями классов ученика и учителя, температура T

python train.py checkpoints/prune50.pt checkpoints/prune50_kd.pt --kd
"""
import argparse
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import Coco, collate, load_coco, load_teacher

EPOCHS, BATCH, LR, WD, CLIP, T = 6, 4, 1e-4, 1e-4, 0.1, 2.0


def hook_features(model, store):
    # признаки бэкбона (2048 каналов) на входе input_projection
    return model.model.input_projection.register_forward_hook(lambda m, i, o: store.update(f=i[0]))


ap = argparse.ArgumentParser()
ap.add_argument("student")
ap.add_argument("out")
ap.add_argument("--kd", action="store_true")
ap.add_argument("--coco", default="data/coco")
ap.add_argument("--epochs", type=int, default=EPOCHS)
ap.add_argument("--batch", type=int, default=BATCH)
args = ap.parse_args()

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
coco, train_ids, _ = load_coco(args.coco)
train_ids = [i for i in train_ids if coco.getAnnIds(imgIds=i)]  # без пустых картинок
loader = DataLoader(Coco(args.coco, coco, train_ids), args.batch, shuffle=True,
                    collate_fn=collate, num_workers=min(4, os.cpu_count()))

student = torch.load(args.student, weights_only=False).to(device).train()
student.requires_grad_(False)
resnet = student.model.backbone.model
params = [p for l in (resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4) for p in l.parameters()]
for p in params:
    p.requires_grad = True
opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * len(loader))

if args.kd:
    teacher = load_teacher().to(device).requires_grad_(False)
    fs, ft = {}, {}
    handle = hook_features(student, fs)
    hook_features(teacher, ft)

skipped = 0
for epoch in range(args.epochs):
    for step, b in enumerate(loader):
        pv, pm = b["pixel_values"].to(device), b["pixel_mask"].to(device)
        labels = [{k: v.to(device) for k, v in t.items()} for t in b["labels"]]
        out = student(pixel_values=pv, pixel_mask=pm, labels=labels)
        loss = out.loss
        if args.kd:
            with torch.no_grad():
                out_t = teacher(pixel_values=pv, pixel_mask=pm)
            l_feat = F.mse_loss(fs["f"], ft["f"])
            # KL по 100 запросам, * T^2 по Hinton et al.
            l_cls = F.kl_div(F.log_softmax(out.logits / T, -1), F.softmax(out_t.logits / T, -1),
                             reduction="batchmean") * T * T / out.logits.shape[1]
            loss = loss + l_feat + l_cls
        opt.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, CLIP)
        if torch.isfinite(norm):
            opt.step()
        else:  # шаг с NaN или inf пропускаем, чтобы не испортить веса
            skipped += 1
        sched.step()
        if step % 50 == 0:
            print(epoch, step, round(loss.item(), 3))

print('пропущено шагов:', skipped)
if args.kd:
    handle.remove()
torch.save(student.eval().cpu(), args.out)
