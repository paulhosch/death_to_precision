"""Per-tile confusion counts of the U-Net and the Otsu threshold on the Kuro Siwo test set.

Every 224 x 224 px Kuro Siwo test tile gets
  n_dry, n_flood, n_pw, n_nodata    pixels per reference class
  <map>_on_dry, _on_flood, _on_pw   pixels the map calls water within each class
for the maps unet_s0, unet_s1, unet_s2 (U-Net seeds, from train_unet.py) and otsu.

Reference classes, from the Kuro Siwo label only: flood (mask 2), permanent water (mask 1),
dry (mask 0); a pixel is no data where valid_mask != 1 or either post-event polarisation has no
backscatter (<= 0). U-Net: water = argmax class is permanent water or flood. Otsu: water =
post-event VV (dB, stored as float16 as in our chip store) below the event's Otsu threshold.

Two tilings are written (column `tiling`): `full`, the tiles as released, and `crop`, the same
tiles after cropping each area of interest to its flood bounding box padded by 10 % of its
extent per side (pixels outside count as no data); the crop rule needs pixel positions, so it is
counted here. Tiles are placed on each area's tile grid from their footprints.

Usage: python pipeline/tile_counts.py --shards KURO_SIWO/test_GRD --runs runs --out data
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import kurosiwo as ks

SEEDS = ["unet_s0", "unet_s1", "unet_s2"]
FIELDS = {"info.json", "flood_vv.npy", "flood_vh.npy", "mask.npy", "valid_mask.npy"}

# Otsu on the VV histogram: 0.1 dB bins from -50 to 20 dB, values clipped to -30..0 dB
EDGES = -50.0 + 0.1 * np.arange(701)


def reference_and_vv(files):
    vv, vh = ks.array(files, "flood_vv"), ks.array(files, "flood_vh")
    mask, vmask = ks.array(files, "mask"), ks.array(files, "valid_mask")
    nodata = (vv <= 0) | (vh <= 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        vv_db = np.where(nodata, np.nan, 10 * np.log10(vv))
        vh_db = np.where(nodata, np.nan, 10 * np.log10(vh))
    ok = np.isfinite(vv_db) & np.isfinite(vh_db)
    valid = (vmask == 1) & ~nodata & ok
    cls = np.full(vv.shape, 3, np.uint8)       # 0 dry, 1 flood, 2 permanent water, 3 no data
    cls[valid] = 0
    cls[(mask == 2) & valid] = 1
    cls[(mask == 1) & valid] = 2
    vv16 = np.where(ok, vv_db, np.nan).astype(np.float16)
    return cls, vv16


def otsu_threshold(hist: np.ndarray) -> float:
    """Otsu threshold (dB) from a histogram over EDGES (index 0 below -50, 701 at/above 20 dB)."""
    lo = int(np.searchsorted(EDGES, -30.0 - 1e-6, side="right")) + 1
    hi = int(np.searchsorted(EDGES, 0.0 - 1e-6, side="right")) + 1
    h = hist[lo:hi].astype(float).copy()
    h[0] += hist[:lo].sum()
    h[-1] += hist[hi:].sum()
    centers = EDGES[lo - 1:hi - 1] + 0.05
    w0 = np.cumsum(h); w1 = h.sum() - w0
    m0 = np.cumsum(h * centers)
    mu0 = np.divide(m0, w0, out=np.zeros_like(m0), where=w0 > 0)
    mu1 = np.divide(m0[-1] - m0, w1, out=np.zeros_like(m0), where=w1 > 0)
    k = int(np.argmax((w0 * w1 * (mu0 - mu1) ** 2)[:-1]))
    return float(np.round(EDGES[lo + k], 1))   # upper edge of the last dark bin


def tile_sums(a: np.ndarray) -> np.ndarray:
    H, W = a.shape
    return a.reshape(H // ks.TILE, ks.TILE, W // ks.TILE, ks.TILE).sum((1, 3), dtype=np.int64).ravel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", required=True, help="folder with the Kuro Siwo GRD shard-*.tar")
    ap.add_argument("--runs", default="runs", help="folder with unet_s0..2 from train_unet.py")
    ap.add_argument("--otsu", default=None, help="optional CSV event,otsu_vv_threshold to use instead")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    # U-Net argmax maps of the test chips, per seed
    chips = pd.read_csv(Path(a.runs) / SEEDS[0] / "pred_test_chips.csv", dtype={"event": str})
    am = [np.load(Path(a.runs) / s / "pred_test_argmax.npy", mmap_mode="r") for s in SEEDS]
    index = {(e, c): i for i, (e, c) in enumerate(zip(chips.event, chips.chip))}

    # read every test chip
    chip = {}
    hist = defaultdict(lambda: np.zeros(702, np.int64))
    for shard in sorted(Path(a.shards).glob("shard-*.tar")):
        for files in ks.samples(shard, FIELDS):
            inf = ks.info(files)
            if ks.EVENT_SPLIT.get(int(inf["actid"])) != "test":
                continue
            ev, cid = str(inf["actid"]), ks.chip_id(inf)
            if (ev, cid) not in index:     # no U-Net prediction: chip lacks a pre-event image
                print("skipped, no prediction:", ev, cid)
                continue
            cls, vv16 = reference_and_vv(files)
            chip[(ev, cid)] = dict(cls=cls, vv=vv16, xy=ks.chip_origin(inf))
            if (cls <= 1).any() or (cls == 2).any():           # chips with a labelled pixel
                v = vv16[np.isfinite(vv16)].astype(np.float32)
                hist[ev] += np.bincount(np.searchsorted(EDGES, v, side="right"), minlength=702)
        print(shard.name, len(chip), flush=True)
    otsu = {ev: otsu_threshold(h) for ev, h in hist.items()}
    if a.otsu:
        frozen = pd.read_csv(a.otsu, dtype={"event": str}).set_index("event").otsu_vv_threshold.to_dict()
        diff = {e: (otsu.get(e), t) for e, t in frozen.items() if otsu.get(e) != t}
        print("Otsu thresholds that differ from the frozen ones:", diff or "none")
        otsu = frozen
    pd.Series(otsu, name="otsu_vv_threshold").rename_axis("event").to_csv(out / "otsu_thresholds.csv")

    # mosaic per (event, area of interest) and count per tile
    rows = []
    by_aoi = defaultdict(list)
    for (ev, cid) in chip:
        by_aoi[(ev, cid.split("_")[0])].append(cid)
    for (ev, aoi), cids in sorted(by_aoi.items()):
        xy = np.array([chip[(ev, c)]["xy"] for c in cids])
        x0, y0 = xy[:, 0].min(), xy[:, 1].max()
        cx = np.rint((xy[:, 0] - x0) / (10 * ks.TILE)).astype(int)
        cy = np.rint((y0 - xy[:, 1]) / (10 * ks.TILE)).astype(int)
        H, W = (cy.max() + 1) * ks.TILE, (cx.max() + 1) * ks.TILE
        cls = np.full((H, W), 3, np.uint8)
        vv = np.full((H, W), np.nan, np.float16)
        un = np.full((3, H, W), 255, np.uint8)
        for c, r, q in zip(cids, cy, cx):
            s = np.s_[r * ks.TILE:(r + 1) * ks.TILE, q * ks.TILE:(q + 1) * ks.TILE]
            cls[s], vv[s] = chip[(ev, c)]["cls"], chip[(ev, c)]["vv"]
            for k in range(3):
                un[k][s] = am[k][index[(ev, c)]]
        maps = {s: (un[k] == 1) | (un[k] == 2) for k, s in enumerate(SEEDS)}
        maps["otsu"] = vv.astype(np.float32) < np.float32(otsu[ev])

        rr, cc = np.flatnonzero((cls == 1).any(1)), np.flatnonzero((cls == 1).any(0))
        tilings = {"full": cls}
        if len(rr):
            r0, r1, c0, c1 = rr[0], rr[-1] + 1, cc[0], cc[-1] + 1
            dr, dc = int(round(0.1 * (r1 - r0))), int(round(0.1 * (c1 - c0)))
            crop = np.full_like(cls, 3)
            s = np.s_[max(0, r0 - dr):min(H, r1 + dr), max(0, c0 - dc):min(W, c1 + dc)]
            crop[s] = cls[s]
            tilings["crop"] = crop
        for name, c in tilings.items():
            d = dict(tiling=name, event=ev, aoi=aoi,
                     row=np.repeat(np.arange(H // ks.TILE), W // ks.TILE),
                     col=np.tile(np.arange(W // ks.TILE), H // ks.TILE))
            for k, lab in enumerate(["dry", "flood", "pw", "nodata"]):
                d[f"n_{lab}"] = tile_sums(c == k)
            for m, w in maps.items():
                for k, lab in enumerate(["dry", "flood", "pw"]):
                    d[f"{m}_on_{lab}"] = tile_sums(w & (c == k))
            t = pd.DataFrame(d)
            rows.append(t[(t.n_dry + t.n_flood + t.n_pw) > 0])
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(out / "tile_counts.csv", index=False)
    print(df.groupby("tiling").size())


if __name__ == "__main__":
    main()
