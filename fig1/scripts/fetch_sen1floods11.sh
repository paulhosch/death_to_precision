#!/usr/bin/env bash
# Sen1Floods11 states no licence, so its 30 hand-labelled Spain chips are not shipped here.
# This fetches them from the dataset's public bucket (gs://sen1floods11) into data/.
set -euo pipefail
out=data/sen1floods11_LabelHand_Spain
mkdir -p "$out"
base=https://storage.googleapis.com/sen1floods11/v1.1/data/flood_events/HandLabeled/LabelHand
for f in $(cat scripts/sen1floods11_chips.txt); do
  curl -sfL -o "$out/$f" "$base/$f"
done
echo "fetched $(ls "$out" | wc -l) chips"
