# Fig. 1: one flood, five datasets (Vega Baja, EMSR388, September 2019)

```bash
pip install numpy rasterio shapely pyshp pillow matplotlib
bash scripts/fetch_sen1floods11.sh     # the 30 Sen1Floods11 chips (not redistributed here)
python scripts/build_osm_basemap.py    # -> cache/basemap_osm.npz
python scripts/build_grids.py          # -> cache/grids.npz, prints pi per dataset
python scripts/plot_fig1.py            # -> figures/fig1_vegabaja.{pdf,png}
```
Run from this folder. `scripts/fetch_osm_base.sh` refreshes the OpenStreetMap layers from the
Overpass API (optional; the files used for the paper are in `data/`).

Window: 36 x 36 km in UTM 30N (EPSG:32630), x 676-712 km, y 4210-4246 km, on a 50 m grid.
pi = positive pixels / labelled pixels inside the window, over each dataset's own labelled area.

| panel | input in `data/` | label date | positive class |
|---|---|---|---|
| MMFlood | `mmflood_EMSR388/` (EMSR388-1 masks) | 14 Sep 2019 | flood only |
| CEMS | `cems_EMSR388_AOI02_DEL_MONIT01/` (Copernicus EMS rapid mapping vectors) | 16 Sep 2019 | flood only |
| WorldFloods | `worldfloods_v2_gt/` (EMSR388 AOI06 + AOI07) | 18 Sep 2019 | all water |
| Sen1Floods11 | `sen1floods11_LabelHand_Spain/` (fetched, 30 hand-labelled chips) | 18 Sep 2019 | all water |
| FloodPlanet | `floodplanet_Spain_labels/` (20 chips) | 18 Sep 2019 | all water |

## Sources and licences of `data/`

- MMFlood: Montello et al. 2022, zenodo.org/records/6534637, CC BY 4.0.
- CEMS: © European Union, Copernicus Emergency Management Service, EMSR388 AOI02 DEL_MONIT01;
  free reuse and redistribution with attribution under the CEMS terms and conditions.
- WorldFloods v2: Portalés-Julià et al., huggingface.co/datasets/isp-uv-es/WorldFloodsv2, CC BY-NC 4.0
  (non-commercial use only).
- FloodPlanet: dc.cyverse.org/dataset/floodplanet, Open Data Commons PDDL.
- Sen1Floods11: Bonafilia et al. 2020, github.com/cloudtostreet/Sen1Floods11; no licence stated, so
  not redistributed, fetched by `scripts/fetch_sen1floods11.sh`.
- Basemap and separate permanent water, inland and sea (display only, not used in pi): © OpenStreetMap
  contributors, ODbL (`data/osm_base.json`, `data/osm_water.json`, Overpass API, 21 Dec 2026).
