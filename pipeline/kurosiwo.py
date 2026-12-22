"""Shared helpers for reading the Kuro Siwo GRD webdataset (huggingface.co/datasets/orion-ai-lab/Kuro-Siwo-Webdataset).

Each shard is a tar of samples; a sample is a group of files with the same key:
info.json, flood_vv.npy, flood_vh.npy (post-event), sec1_*/sec2_* (two pre-event acquisitions),
mask.npy (0 no water, 1 permanent water, 2 flood, 3 no data) and valid_mask.npy.
"""
from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path
from typing import Iterator

import numpy as np

# Official event split, github.com/Orion-AI-Lab/KuroSiwo configs/train/data_config.json
SPLIT = {
    "train": [130, 470, 555, 118, 174, 324, 421, 554, 427, 518, 502, 498, 497, 496, 492, 147,
              267, 273, 275, 417, 567, 1111011, 1111004, 1111009, 1111010, 1111006, 1111005],
    "val": [514, 559, 279, 520, 437, 1111003, 1111008],
    "test": [321, 561, 445, 562, 411, 1111002, 277, 1111007, 205, 1111013],
}
EVENT_SPLIT = {e: s for s, events in SPLIT.items() for e in events}
TILE = 224


def samples(shard: str | Path, fields: set[str]) -> Iterator[dict]:
    """Yield {field: bytes} (all of the sample's files) for every sample that has all `fields`."""
    cur, files = None, {}
    with tarfile.open(shard) as tf:
        for m in tf:
            key, field = m.name.split(".", 1)
            if key != cur:
                if cur is not None and fields <= files.keys():
                    yield files
                cur, files = key, {}
            files[field] = tf.extractfile(m).read()
        if cur is not None and fields <= files.keys():
            yield files


def array(files: dict, name: str) -> np.ndarray:
    return np.load(io.BytesIO(files[f"{name}.npy"]))[0]


def info(files: dict) -> dict:
    return json.loads(files["info.json"])


def chip_id(inf: dict) -> str:
    date = str(inf.get("flood_date", ""))[:10].replace("-", "")
    return f"{inf['aoiid']}_{inf['grid_id']}_{date}"


def chip_origin(inf: dict) -> tuple[float, float]:
    """Top-left corner (x, y) of a chip in EPSG:3857 from its footprint polygon."""
    pts = inf["geom"].split("((", 1)[1].rstrip(")").split(",")
    xy = np.array([[float(v) for v in p.split()] for p in pts])
    return xy[:, 0].min(), xy[:, 1].max()
