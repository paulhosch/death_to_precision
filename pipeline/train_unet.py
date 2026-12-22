"""U-Net set up as the best-performing U-Net of the Kuro Siwo benchmark (Bountos et al. 2024, NeurIPS
Datasets and Benchmarks), re-implemented on the chips from prepare_chips.py.

The recipe follows github.com/Orion-AI-Lab/KuroSiwo (MIT licence, commit 4347ed1; see NOTICE):
  model      smp.Unet(resnet50, ImageNet encoder), 3 classes (no water, permanent water, flood)
  inputs     post-event, pre-event 1, pre-event 2, each VV+VH (6 channels, their order), no DEM
  scaling    linear backscatter clamped to [0, 0.15], NaN -> 0.15, then normalised with mean
             [0.0953, 0.0264] and std [0.0427, 0.0215] per VV/VH
  training   chips with any water from the official training events; batch 128, 20 epochs,
             shuffled, no augmentation, Adam lr 1e-3, CosineAnnealingLR(T_max = batches per epoch)
             stepped once per epoch, cross-entropy ignoring class 3 (no data), mixed precision
  selection  checkpoint with the best validation mean IoU over the 3 classes
Deviation: bf16 autocast instead of fp16 with a gradient scaler (their torch version does not run
on our GPU).
After training, the best checkpoint predicts the test chips and stores the 3-class argmax
(pred_test_argmax.npy, chip order in pred_test_chips.csv).
Usage: python pipeline/train_unet.py --seed 0 --chips data/chips --out runs/unet_s0
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader, Dataset

DATA = Path("data/chips")
MEAN = [0.0953, 0.0264]
STD = [0.0427, 0.0215]
CLAMP = 0.15


def load_split(split: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    d = DATA / split
    names = sorted(p.name[:-6] for p in d.glob("*_x.npy"))
    xs = [np.load(d / f"{n}_x.npy", mmap_mode="r") for n in names]
    ys = [np.load(d / f"{n}_y.npy") for n in names]
    meta = pd.concat([pd.read_csv(d / f"{n}.csv", dtype={"event": str}) for n in names],
                     ignore_index=True)
    return np.concatenate(xs), np.concatenate(ys), meta


def scale(x: torch.Tensor) -> torch.Tensor:
    """x (B,6,H,W) linear backscatter -> the authors' scaled input."""
    x = torch.clamp(x, 0.0, CLAMP)
    x = torch.nan_to_num(x, CLAMP)
    mean = torch.tensor(MEAN * 3, device=x.device).view(1, 6, 1, 1)
    std = torch.tensor(STD * 3, device=x.device).view(1, 6, 1, 1)
    return (x - mean) / std


class Chips(Dataset):
    def __init__(self, x, y):
        self.x, self.y = x, y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return torch.from_numpy(np.asarray(self.x[i], np.float32)), torch.from_numpy(
            self.y[i].astype(np.int64))


@torch.no_grad()
def run_model(model, x, bs, device):
    """Return the 3-class argmax (N,H,W uint8)."""
    model.eval()
    am = np.zeros((len(x),) + x.shape[2:], np.uint8)
    for i in range(0, len(x), bs):
        xb = scale(torch.from_numpy(np.asarray(x[i:i + bs], np.float32)).to(device))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xb).float()
        am[i:i + bs] = torch.softmax(logits, 1).argmax(1).cpu().numpy()
    return am


def confusion3(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    ok = y != 3
    return np.bincount(3 * y[ok].astype(np.int64) + pred[ok], minlength=9).reshape(3, 3)


def per_class(cm: np.ndarray) -> dict:
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    iou = tp / (tp + fp + fn)
    f1 = 2 * tp / (2 * tp + fp + fn)
    return dict(iou=iou.tolist(), f1=f1.tolist(), miou=float(iou.mean()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--encoder", default="resnet50")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chips", default="data/chips")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    global DATA
    DATA = Path(a.chips)
    out = Path(a.out) if a.out else Path("runs") / f"unet_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(out / "train.log"), logging.StreamHandler()])
    log = logging.info
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    cfg = dict(vars(a), out=str(out), arch="smp.Unet", in_channels=6, classes=3,
               inputs=["post", "pre1", "pre2"], mean=MEAN, std=STD, clamp=CLAMP,
               source="Orion-AI-Lab/KuroSiwo@4347ed1 configs (unet, resnet50, 3 images)")
    (out / "config.json").write_text(json.dumps(cfg, indent=1))

    xtr, ytr, mtr = load_split("train")
    xva, yva, mva = load_split("val")
    log(f"train {len(xtr)} chips / {mtr.event.nunique()} events, val {len(xva)} / "
        f"{mva.event.nunique()}")
    xtr = np.ascontiguousarray(xtr)  # into RAM
    dl = DataLoader(Chips(xtr, ytr), batch_size=a.batch, shuffle=True, num_workers=a.workers,
                    pin_memory=True, drop_last=False, persistent_workers=True,
                    generator=torch.Generator().manual_seed(a.seed))
    dev = torch.device("cuda")
    model = smp.Unet(a.encoder, encoder_weights="imagenet", in_channels=6, classes=3).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(dl))
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=3)
    best, t0, hist = -1.0, time.time(), []
    for ep in range(a.epochs):
        model.train()
        tl, n = 0.0, 0
        for xb, yb in dl:
            xb, yb = scale(xb.to(dev, non_blocking=True)), yb.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = loss_fn(model(xb).float(), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tl += loss.item() * len(xb)
            n += len(xb)
        sched.step()
        am = run_model(model, xva, 256, dev)
        m = per_class(confusion3(am, yva))
        hist.append(dict(epoch=ep, loss=tl / n, lr=sched.get_last_lr()[0], val_miou=m["miou"],
                         val_f1_flood=m["f1"][2], val_iou_flood=m["iou"][2]))
        log(f"epoch {ep} loss {tl / n:.4f} lr {sched.get_last_lr()[0]:.2e} val mIoU {m['miou']:.4f} "
            f"F1 {['%.3f' % v for v in m['f1']]} ({time.time() - t0:.0f} s)")
        if m["miou"] > best:
            best = m["miou"]
            torch.save({"model": model.state_dict(), "epoch": ep, "val": m, "config": cfg},
                       out / "best.pt")
            log(f"new best val mIoU {best:.4f} at epoch {ep}")
    torch.save({"model": model.state_dict(), "epoch": a.epochs - 1, "config": cfg}, out / "last.pt")
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)

    ck = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    del xtr, dl
    res = {}
    for split, (x, y, meta) in {"val": (xva, yva, mva), "test": load_split("test")}.items():
        am = run_model(model, x, 256, dev)
        np.save(out / f"pred_{split}_argmax.npy", am)
        meta.to_csv(out / f"pred_{split}_chips.csv", index=False)
        res[split] = per_class(confusion3(am, y))
        log(f"{split} (best epoch {ck['epoch']}): {res[split]}")
    (out / "scores_3class.json").write_text(json.dumps(dict(best_epoch=ck["epoch"], **res), indent=1))
    log(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
