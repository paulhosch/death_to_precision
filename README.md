# Death to Precision: code and data

Code, tile-level data and study review behind the IGARSS 2027 paper
"Death to Precision, Long Live Recall and Specificity in Flood Mapping".

The paper re-curates the Kuro Siwo test set with five rules that public flood benchmarks use,
keeps the flood maps of a U-Net and of the Otsu threshold fixed, and shows that precision (and every
score built on it) rises with the test set's flood prevalence while specificity falls.

## Reproduce the paper's numbers (seconds, no GPU, no raw data)

```bash
pip install numpy pandas matplotlib
python analysis.py      # results/*.csv and results/numbers.md
python figures.py       # figures/fig2_*.pdf, figures/fig3_*.pdf
```

The paper set the figure text with LaTeX in Times. `figures.py` and `fig1/scripts/plot_fig1.py`
use a Times-metric font instead (Times New Roman, Nimbus Roman or Liberation Serif, whichever is
installed), so they need no LaTeX; the plotted content is the same. Prevalence is given in percent,
scores as decimals.

`analysis.py` reads only `data/tile_counts.csv`: one row per 224 x 224 px tile of the Kuro Siwo
test set (10 events, 15,896 tiles) with its pixel count per reference class and, for each map,
the pixels it calls water within each class. Every curation rule is a choice of tiles and of the
positive class, so the counts are all that Sections III and IV need.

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

`pipeline/` documents how the maps were made. It needs the Kuro Siwo GRD webdataset
(huggingface.co/datasets/orion-ai-lab/Kuro-Siwo-Webdataset, all 43 events) and a GPU.

```bash
pip install -r requirements.txt
python pipeline/prepare_chips.py --shards KURO_SIWO/GRD --out data/chips
for s in 0 1 2; do python pipeline/train_unet.py --seed $s --chips data/chips --out runs/unet_s$s; done
python pipeline/tile_counts.py --shards KURO_SIWO/GRD --runs runs --otsu data/otsu_thresholds.csv --out data
```

The U-Net follows the best U-Net of the Kuro Siwo benchmark (ResNet-50 encoder, post- and
two pre-event VV+VH images, three classes); see `pipeline/train_unet.py` and `NOTICE`. Training
takes about 30 min per seed on one GPU. GPU training is not bit-for-bit deterministic, so retrained
maps will differ slightly from the released counts. Given our three trained models, `tile_counts.py`
reproduces `data/tile_counts.csv` exactly, and recomputes the Otsu thresholds in
`data/otsu_thresholds.csv` exactly.

## Fig. 1

`fig1/` rebuilds Fig. 1 (one flood in five datasets) from the label files of each dataset; see
`fig1/README.md` for the steps and the licence of each input.

## Study review

`review/studies.csv` codes 75 studies that report results on nine public flood benchmarks: which
scores they report, which one they rank by, and whether they state their test prevalence.
`review/README.md` describes how the studies were found and what each column holds.

## Licence

Code: MIT (`LICENSE`). `pipeline/train_unet.py` re-implements MIT-licensed code of the Kuro Siwo
authors (`NOTICE`). The Kuro Siwo data are not redistributed here. The label files in `fig1/data/`
keep their own licences (`fig1/README.md`); the WorldFloods v2 files are for non-commercial use only.
