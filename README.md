# Death to Precision: code and data

Code, tile-level data and study review behind the IGARSS 2027 paper
"Death to Precision, Long Live Recall and Specificity in Flood Mapping".

The paper applies five curation rules used by public flood benchmarks to the Kuro Siwo test set,
keeps the flood maps of a U-Net and of an Otsu threshold fixed, and shows that precision rises with
the test set's flood prevalence while specificity falls.

## Reproduce the paper's numbers (seconds, no GPU, no raw data)

```bash
pip install numpy pandas matplotlib
python analysis.py      # results/*.csv and results/numbers.md
python figures.py       # figures/fig2_*.pdf, figures/fig3_*.pdf
```

`analysis.py` reads only `data/tile_counts.csv`: one row per 224 x 224 px tile of the Kuro Siwo
test set (10 events, 15,896 tiles) with its pixel count per reference class and, for each map,
the pixels it calls water within each class.

| file | what it holds |
|---|---|
| `results/scores_pooled.csv` | prevalence, recall, specificity, precision, F1, IoU, OA, kappa, MCC, BA, J per map and rule (Table II, Fig. 3) |
| `results/score_split.csv` | change of every score from the uncurated test set, split into a prevalence part and a difficulty part (Table II, Fig. 3) |
| `results/scores_event_mean.csv` | the same scores averaged over the 10 events |
| `results/bootstrap_unet_vs_otsu.csv` | U-Net lead over Otsu and the share of 2,000 event-and-seed resamples that keep its sign |
| `results/random_drop.csv` | specificity under each rule against 200 random drops of as many tiles |
| `results/numbers.md` | the numbers quoted in the text |

### `data/tile_counts.csv`

| column | meaning |
|---|---|
| `tiling` | `full`: tiles as released; `crop`: after cropping each area to its flood bounding box (+10 % per side), used by rule C2 |
| `event`, `aoi`, `row`, `col` | Kuro Siwo event id, area of interest, tile position on the area's grid |
| `n_dry`, `n_flood`, `n_pw`, `n_nodata` | pixels per reference class (Kuro Siwo label: dry, flood, permanent water, no data) |
| `<map>_on_dry`, `_on_flood`, `_on_pw` | pixels the map calls water within each class |

Maps: `unet_s0`, `unet_s1`, `unet_s2` (three U-Net seeds; the paper sums their counts) and `otsu`.
`data/otsu_thresholds.csv` holds the per-event Otsu thresholds (dB).

## Rebuild the tile counts from the raw data (optional, GPU)

`pipeline/` makes the maps. It needs the Kuro Siwo GRD webdataset
(huggingface.co/datasets/orion-ai-lab/Kuro-Siwo-Webdataset) and a GPU.

```bash
pip install -r requirements.txt
python pipeline/prepare_chips.py --shards KURO_SIWO/GRD --out data/chips
for s in 0 1 2; do python pipeline/train_unet.py --seed $s --chips data/chips --out runs/unet_s$s; done
python pipeline/tile_counts.py --shards KURO_SIWO/GRD --runs runs --otsu data/otsu_thresholds.csv --out data
```

The U-Net follows the best U-Net of the Kuro Siwo benchmark (see `NOTICE`). GPU training is not
deterministic, so retrained maps differ slightly from the released counts.

## Fig. 1

`fig1/` builds Fig. 1 from the label files of each dataset (see `fig1/README.md`).

## Study review

`review/studies.csv` lists the 109 reviewed studies and how each evaluates its flood maps (see `review/README.md`).

## Licence

Code: MIT (`LICENSE`). `pipeline/train_unet.py` re-implements MIT-licensed code of the Kuro Siwo
authors (`NOTICE`). The Kuro Siwo data are not redistributed here. The label files in `fig1/data/`
keep their own licences (`fig1/README.md`); the WorldFloods v2 files are for non-commercial use only.
