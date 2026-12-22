"""Chip arrays for training and testing the U-Net, from the Kuro Siwo GRD webdataset shards.

Keeps, by the official event split: training events, chips with any water (as the authors'
training list); validation and test events, every chip. Chips without both pre-event images are
skipped. Writes per shard and split <out>/<split>/<shard>_{x,y}.npy and <shard>.csv:
  x (N,6,224,224) float16 linear backscatter: post VV, post VH, pre1 VV, pre1 VH, pre2 VV, pre2 VH
  y (N,224,224) uint8 Kuro Siwo mask as released: 0 no water, 1 permanent water, 2 flood, 3 no data
  csv: event, chip, pwater, pflood
Usage: python pipeline/prepare_chips.py --shards KURO_SIWO/GRD --out data/chips [--workers 12]
"""
from __future__ import annotations

import argparse
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import kurosiwo as ks

ORDER = ["flood_vv", "flood_vh", "sec1_vv", "sec1_vh", "sec2_vv", "sec2_vh"]
FIELDS = {"info.json", "mask.npy"} | {f"{k}.npy" for k in ORDER}


def do_shard(shard: Path, out: Path) -> dict:
    keep = {s: dict(x=[], y=[], rows=[]) for s in ks.SPLIT}
    stats = dict(shard=shard.name, kept=0, skipped_no_pre=0, skipped_dry_train=0)
    for files in ks.samples(shard, {"info.json", "mask.npy"}):
        inf = ks.info(files)
        split = ks.EVENT_SPLIT.get(int(inf["actid"]))
        if split is None:
            continue
        if not FIELDS <= files.keys():
            stats["skipped_no_pre"] += 1
            continue
        if split == "train" and float(inf.get("pwater") or 0) + float(inf.get("pflood") or 0) <= 0:
            stats["skipped_dry_train"] += 1
            continue
        k = keep[split]
        k["x"].append(np.stack([ks.array(files, n) for n in ORDER]).astype(np.float16))
        k["y"].append(ks.array(files, "mask").astype(np.uint8))
        k["rows"].append(dict(event=str(inf["actid"]), chip=ks.chip_id(inf),
                              pwater=inf.get("pwater"), pflood=inf.get("pflood")))
        stats["kept"] += 1
    for s, k in keep.items():
        if k["rows"]:
            d = out / s
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / f"{shard.stem}_x.npy", np.stack(k["x"]))
            np.save(d / f"{shard.stem}_y.npy", np.stack(k["y"]))
            pd.DataFrame(k["rows"]).to_csv(d / f"{shard.stem}.csv", index=False)
            stats[s] = len(k["rows"])
    print(stats, flush=True)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", required=True, help="folder with the Kuro Siwo GRD shard-*.tar")
    ap.add_argument("--out", default="data/chips")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    out = Path(a.out)
    shards = sorted(Path(a.shards).glob("shard-*.tar"))
    with Pool(min(a.workers, len(shards))) as pool:
        st = pool.map(partial(do_shard, out=out), shards, chunksize=1)
    print(pd.DataFrame(st).fillna(0).sum(numeric_only=True))


if __name__ == "__main__":
    main()
