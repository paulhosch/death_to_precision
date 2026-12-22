#!/bin/bash
# OSM layers for the Fig. 1 basemap (coastline, main roads, built-up land use), Overpass API, with retries.
cd "$(dirname "$0")/.."
B='37.98,-1.03,38.38,-0.54'
Q="[out:json][timeout:180];(way[\"natural\"=\"coastline\"]($B);way[\"highway\"~\"^(motorway|trunk|primary|secondary)$\"]($B);way[\"landuse\"~\"^(residential|industrial|commercial|retail)$\"]($B);relation[\"landuse\"~\"^(residential|industrial|commercial|retail)$\"]($B););out geom;"
for i in 1 2 3 4 5 6; do
  for u in https://overpass-api.de/api/interpreter https://overpass.kumi.systems/api/interpreter https://maps.mail.ru/osm/tools/overpass/api/interpreter; do
    curl -s --max-time 200 -A "research-figure-script" --data-urlencode "data=$Q" "$u" -o data/osm_base.json.tmp
    if head -c 30 data/osm_base.json.tmp | grep -q '{'; then mv data/osm_base.json.tmp data/osm_base.json; echo "ok $u"; exit 0; fi
    echo "fail $u"; sleep $((i*10))
  done
done
exit 1
