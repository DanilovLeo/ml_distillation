import random
import time

import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.flop_counter import FlopCounterMode
from transformers import DetrForObjectDetection, DetrImageProcessor

processor = DetrImageProcessor()


def load_teacher():
    return DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50").eval()


def load_coco(root, n_test=1000):
    coco = COCO(f"{root}/annotations/instances_val2017.json")
    ids = sorted(coco.getImgIds())
    random.Random(0).shuffle(ids)
    return coco, ids[n_test:], ids[:n_test]  # train, test


class Coco(torch.utils.data.Dataset):
    def __init__(self, root, coco, ids):
        self.root, self.coco, self.ids = root, coco, ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        info = self.coco.loadImgs(self.ids[i])[0]
        img = Image.open(f"{self.root}/val2017/{info['file_name']}").convert("RGB")
        anns = self.coco.loadAnns(self.coco.getAnnIds(imgIds=info["id"]))
        return img, {"image_id": info["id"], "annotations": anns}


def collate(batch):
    imgs, targets = zip(*batch)
    enc = processor(images=list(imgs), annotations=list(targets), return_tensors="pt")
    enc["sizes"] = torch.tensor([[im.height, im.width] for im in imgs])
    enc["ids"] = [t["image_id"] for t in targets]
    return enc


@torch.no_grad()
def evaluate_map(model, loader, coco, device):
    model.eval().to(device)
    dets = []
    for b in loader:
        out = model(pixel_values=b["pixel_values"].to(device), pixel_mask=b["pixel_mask"].to(device))
        res = processor.post_process_object_detection(out, threshold=0.0, target_sizes=b["sizes"].to(device))
        for img_id, r in zip(b["ids"], res):
            for s, l, (x0, y0, x1, y1) in zip(r["scores"].tolist(), r["labels"].tolist(), r["boxes"].tolist()):
                dets.append({"image_id": img_id, "category_id": l, "score": s, "bbox": [x0, y0, x1 - x0, y1 - y0]})
    ev = COCOeval(coco, coco.loadRes(dets), "bbox")
    ev.params.imgIds = loader.dataset.ids
    ev.evaluate(); ev.accumulate(); ev.summarize()
    return {"AP": ev.stats[0], "AP50": ev.stats[1], "AP_small": ev.stats[3]}


def model_stats(model):
    model.eval().cpu()
    params = sum(p.numel() for p in model.parameters())
    fc = FlopCounterMode(display=False)
    with fc, torch.no_grad():
        model(pixel_values=torch.randn(1, 3, 800, 1333))
    gflops = fc.get_total_flops() / 1e9
    # оценка для GTX 780: пик 3977 GFLOPS, загрузка 40%
    return {"params_M": params / 1e6, "size_MB": params * 4 / 1e6, "GFLOPs": gflops,
            "kepler_ms": gflops / 3977 / 0.4 * 1000}


@torch.no_grad()
def latency(model, device, warmup, runs):
    model.eval().to(device)
    x = torch.randn(1, 3, 800, 1333, device=device)
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    for _ in range(warmup):
        model(pixel_values=x)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(runs):
        sync(); t = time.perf_counter()
        model(pixel_values=x)
        sync(); times.append((time.perf_counter() - t) * 1000)
    times.sort()
    res = {"median_ms": times[len(times) // 2], "p95_ms": times[int(0.95 * (len(times) - 1))]}
    if device == "cuda":
        res["peak_mem_MB"] = torch.cuda.max_memory_allocated() / 1e6
    return res
