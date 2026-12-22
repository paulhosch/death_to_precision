"""Our own Fig. 1 basemap from OpenStreetMap (ODbL, (c) OpenStreetMap contributors), so the figure can be released.
Layers (data/osm_base.json, data/osm_water.json, Overpass): sea from natural=coastline, inland water
(natural=water, waterway=riverbank, landuse=reservoir), built-up land use (residential, industrial, commercial,
retail), main roads (motorway, trunk, primary, secondary). Greys are tints of the seaborn muted grey #797979.
Output cache/basemap_osm.npz: rgb uint8 and sea bool, 1440 x 1440 (25 m), UTM 30N, x 676-712 km, y 4210-4246 km."""
import json
import numpy as np
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from shapely.geometry import LineString, Polygon, box, Point, mapping
from shapely.ops import linemerge, split, unary_union, transform
from rasterio.warp import transform as rtransform
X0, X1, Y0, Y1 = 676000.0, 712000.0, 4210000.0, 4246000.0; N = 1440
T = from_bounds(X0, Y0, X1, Y1, N, N)
GREY = np.array([0x79, 0x79, 0x79], float)
def tint(f): return np.round(255 - f * (255 - GREY)).astype(np.uint8)  # f = share of #797979 mixed into white
C_LAND, C_BUILT, C_WATER, C_ROAD = tint(0.10), tint(0.24), tint(0.42), np.array([255, 255, 255], np.uint8)
def utm(coords):
    xs, ys = rtransform("EPSG:4326", "EPSG:32630", [c[0] for c in coords], [c[1] for c in coords]); return list(zip(xs, ys))
def ring(g): return utm([(p["lon"], p["lat"]) for p in g])
el = json.load(open("data/osm_base.json"))["elements"]
coast, roads, built = [], {}, []
for e in el:
    t = e.get("tags", {})
    if e["type"] == "way":
        r = ring(e["geometry"])
        if t.get("natural") == "coastline": coast.append(LineString(r))
        elif "highway" in t: roads.setdefault(t["highway"], []).append(LineString(r))
        elif len(r) >= 4 and r[0] == r[-1]: built.append(Polygon(r))
    else:
        for m in e.get("members", []):
            if m["type"] == "way" and m.get("role") != "inner" and "geometry" in m:
                r = ring(m["geometry"])
                if len(r) >= 4 and r[0] == r[-1]: built.append(Polygon(r))
# sea: split a box larger than the window by the merged coastline; keep the pieces that hold a known sea point
big = box(X0 - 1500, Y0 - 1500, X1 + 1500, Y1 + 1500)  # inside the Overpass bbox, so the coastline crosses it
cl = linemerge(unary_union(coast)).intersection(big)
pieces = split(big, cl).geoms
sea_pt = Point(711500, 4212000)  # Mediterranean off Guardamar
sea = unary_union([p for p in pieces if p.contains(sea_pt)])
water = []
for e in json.load(open("data/osm_water.json"))["elements"]:
    if e.get("tags", {}).get("water") in ("fountain", "reflecting_pool"): continue
    geoms = [e["geometry"]] if e["type"] == "way" else [m["geometry"] for m in e.get("members", []) if m["type"] == "way" and m.get("role") != "inner" and "geometry" in m]
    for g in geoms:
        r = ring(g)
        if len(r) >= 4 and r[0] == r[-1]: water.append(Polygon(r).buffer(0))
WIDTH = {"motorway": 45, "trunk": 40, "primary": 30, "secondary": 22}  # metres, buffered half-width x 2
def burn(geoms): return rasterize([(mapping(g), 1) for g in geoms if not g.is_empty], out_shape=(N, N), transform=T, fill=0, dtype="uint8").astype(bool)
rgb = np.empty((N, N, 3), np.uint8); rgb[:] = C_LAND
rgb[burn([g.buffer(0) for g in built])] = C_BUILT
for k in ("secondary", "primary", "trunk", "motorway"):
    rgb[burn([l.buffer(WIDTH[k] / 2) for l in roads.get(k, [])])] = C_ROAD
rgb[burn(water)] = C_WATER
sea_px = burn([sea])
rgb[sea_px] = C_WATER
import os; os.makedirs("cache", exist_ok=True)
np.savez_compressed("cache/basemap_osm.npz", rgb=rgb, sea=sea_px, source="(c) OpenStreetMap contributors, ODbL; Overpass API 2026-12-21")
print("coast lines", len(coast), "sea km2 in window %.1f" % (sea.intersection(box(X0, Y0, X1, Y1)).area / 1e6),
      "| built", len(built), "| roads", {k: len(v) for k, v in roads.items()}, "| water", len(water))
