"""Rasterise each dataset's labels for Fig. 1 onto one 50 m grid: a 36 x 36 km window over the Vega Baja flood
(EMSR388, September 2019) in UTM 30N (EPSG:32630), x 676-712 km, y 4210-4246 km, 720 x 720 cells.
Per dataset: vg = labelled (valid) fraction of each cell, fg = positive (flood or water) fraction; tiles of one
dataset are merged by per-cell maximum. One label date per dataset:
  MMFlood      EMSR388-1 masks (CEMS AOI02 DEL_PRODUCT, COSMO-SkyMed, 14 Sep 2019), flood only
  CEMS         EMSR388 AOI02 DEL_MONIT01 vectors (Sentinel-1B, 16 Sep 2019): flood extent inside the AOI, flood only
  WorldFloods  v2 ground truth EMSR388 AOI06 + AOI07 GRA (Pleiades, 18 Sep 2019), all water
  Sen1Floods11 hand labels of the 30 Spain chips (Sentinel-2, 18 Sep 2019), all water
  FloodPlanet  Spain labels (PlanetScope, 18 Sep 2019), all water
Also pw_osm = OSM inland water (data/osm_water.json) and sea (cache/basemap_osm.npz), drawn for display only in the flood-only panels.
Output cache/grids.npz."""
import glob, json
import numpy as np, rasterio, shapefile
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from rasterio.warp import reproject, Resampling, transform_geom
X0, X1, Y0, Y1 = 676000.0, 712000.0, 4210000.0, 4246000.0
W = H = 720; F = 5; CRS = "EPSG:32630"; T = from_bounds(X0, Y0, X1, Y1, W, H)
def blank(): return np.zeros((H, W), np.float32)
def add(acc, arr, src):
    d = blank()
    reproject(arr.astype(np.float32), d, src_transform=src.transform, src_crs=src.crs, dst_transform=T, dst_crs=CRS,
              resampling=Resampling.average)
    np.maximum(acc, d, out=acc)
def raster_panel(paths, parse):
    vg, fg = blank(), blank()
    for p in sorted(paths):
        with rasterio.open(p) as src:
            valid, pos = parse(src); add(vg, valid, src); add(fg, pos, src)
    return vg, fg
def burn(geoms):  # 10 m burn averaged to 50 m
    a = rasterize([(g, 1) for g in geoms], out_shape=(H * F, W * F), transform=from_bounds(X0, Y0, X1, Y1, W * F, H * F),
                  fill=0, dtype="uint8")
    return a.reshape(H, F, W, F).mean(axis=(1, 3)).astype(np.float32)
def shp(path): return [transform_geom("EPSG:4326", CRS, s.__geo_interface__) for s in shapefile.Reader(path).shapes()]
g = {}
g["vg_mmflood"], g["fg_mmflood"] = raster_panel(glob.glob("data/mmflood_EMSR388/*.tif"),
    lambda s: (lambda a: (a != 255, a == 1))(s.read(1)))
c = "data/cems_EMSR388_AOI02_DEL_MONIT01/"
g["vg_cems"] = burn(shp(c + "aoi.shp")); g["fg_cems"] = np.minimum(burn(shp(c + "event.shp")), g["vg_cems"])
g["vg_worldfloods"], g["fg_worldfloods"] = raster_panel(glob.glob("data/worldfloods_v2_gt/*.tif"),  # band 2: 0 invalid, 1 land, 2 water
    lambda s: (lambda a: (a > 0, a == 2))(s.read(2)))
g["vg_sen1floods11"], g["fg_sen1floods11"] = raster_panel(glob.glob("data/sen1floods11_LabelHand_Spain/*.tif"),  # -1 no data, 0 dry, 1 water
    lambda s: (lambda a: (a != -1, a == 1))(s.read(1)))
g["vg_floodplanet"], g["fg_floodplanet"] = raster_panel(glob.glob("data/floodplanet_Spain_labels/*.tif"),  # 1 dry, 2 water
    lambda s: (lambda a: (np.isin(a, [1, 2]), a == 2))(s.read(1)))
outer, inner = [], []
for e in json.load(open("data/osm_water.json"))["elements"]:
    if e.get("tags", {}).get("water") in ("fountain", "reflecting_pool"): continue
    ways = [(e["geometry"], "outer")] if e["type"] == "way" else [(m["geometry"], m.get("role")) for m in e.get("members", []) if m["type"] == "way" and "geometry" in m]
    for geom, role in ways:
        r = [(p["lon"], p["lat"]) for p in geom]
        if len(r) >= 4 and r[0] == r[-1]:
            (inner if role == "inner" else outer).append(transform_geom("EPSG:4326", CRS, {"type": "Polygon", "coordinates": [r]}))
pw = rasterize([(x, 1) for x in outer] + [(x, 0) for x in inner], out_shape=(H * F, W * F),
               transform=from_bounds(X0, Y0, X1, Y1, W * F, H * F), fill=0, dtype="uint8")
g["pw_osm"] = pw.reshape(H, F, W, F).mean(axis=(1, 3)).astype(np.float32)
# OSM maps the sea as natural=coastline, not as a water polygon: take it from the basemap (build_osm_basemap.py, run first)
sea = np.load("cache/basemap_osm.npz")["sea"].reshape(H, 2, W, 2).mean(axis=(1, 3)).astype(np.float32)
g["pw_osm"] = np.maximum(g["pw_osm"], sea)
import os; os.makedirs("cache", exist_ok=True)
np.savez_compressed("cache/grids.npz", **g)
for k in ("mmflood", "cems", "worldfloods", "sen1floods11", "floodplanet"):
    s = g[f"vg_{k}"] > 0.5
    print(f"{k:13s} labelled km2 {s.sum() * 0.0025:7.1f}  pi {g[f'fg_{k}'][s].sum() / s.sum():.4f}")
