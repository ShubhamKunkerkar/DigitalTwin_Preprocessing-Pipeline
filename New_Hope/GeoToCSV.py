"""
Convert every .geojson file in a folder into its own .csv file, with
cleaned-up, human-readable column names.

Design choices baked in (all editable below):
- Coordinates (lon/lat/alt) are dropped entirely - they get replaced
  downstream by spline-sampled positions, so they're dead weight here.
- 'bearing' is dropped by default: it's derived from the same laggy GPS
  stream already flagged as unreliable, and once positions come from the
  spline, direction of travel is better read off the spline tangent.
- 'marker-color' is dropped: map-visualization metadata, not acoustic data.
- 'accuracy' and 'location_utc' are dropped: both describe the GPS fix
  (its precision, and when it was taken) that lon/lat/alt came from. Once
  position comes from the spline instead, this metadata has no GPS
  position left to describe.
- 'speed' is kept: useful for weighting arc-length resampling by actual
  walking pace instead of assuming constant speed along the route.

USAGE:
    python geojson_to_csv.py --input_dir /path/to/geojsons --output_dir /path/to/csvs

    Or just edit INPUT_DIR / OUTPUT_DIR below and run with no arguments.
"""

import argparse
import csv
import glob
import json
import os

# ---------------- DEFAULTS (used if no CLI args given) ----------------
INPUT_DIR = "New_Datasets"
OUTPUT_DIR = "CSV_Files_New"    # set to None to save each csv next to its source geojson

# Property keys to leave out of the CSV entirely. Coordinates are always
# dropped separately (see convert_file) - add/remove keys here freely.
DROP_COLUMNS = {"bearing", "marker-color", "accuracy", "location_utc"}

# original geojson key -> readable CSV column name. Anything not listed
# here passes through with its original name unchanged.
_LEQ_BANDS = [100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250,
              1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000]

RENAME_MAP = {
    "leq_mean": "leq_mean_db",
    "leq_utc": "measurement_timestamp_utc_ms",
    "leq_id": "measurement_id",
    "speed": "speed_mps",
    **{f"leq_{band}": f"leq_{band}hz_db" for band in _LEQ_BANDS},
}
# ------------------------------------------------------------------


def convert_file(geojson_path, output_dir):
    with open(geojson_path) as f:
        data = json.load(f)

    features = data.get("features", [])
    if not features:
        print(f"  skipped (no features): {geojson_path}")
        return

    # union of all property keys across features, order-preserving,
    # minus anything in DROP_COLUMNS. Coordinates are never included.
    prop_keys, seen = [], set()
    for feat in features:
        for k in feat.get("properties", {}).keys():
            if k not in seen and k not in DROP_COLUMNS:
                seen.add(k)
                prop_keys.append(k)

    header = [RENAME_MAP.get(k, k) for k in prop_keys]

    base = os.path.splitext(os.path.basename(geojson_path))[0]
    out_dir = output_dir or os.path.dirname(geojson_path) or "."
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, base + ".csv")

    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for feat in features:
            props = feat.get("properties", {})
            row = [props.get(k, "") for k in prop_keys]
            writer.writerow(row)

    print(f"  {geojson_path}  ->  {out_path}  ({len(features)} rows, {len(header)} columns)")


def main():
    parser = argparse.ArgumentParser(description="Batch convert .geojson files to .csv")
    parser.add_argument("--input_dir", default=INPUT_DIR, help="Folder containing .geojson files")
    parser.add_argument("--output_dir", default=OUTPUT_DIR,
                         help="Folder to write .csv files into (default: same folder as each source file)")
    args = parser.parse_args()

    geojson_files = sorted(glob.glob(os.path.join(args.input_dir, "*.geojson")))
    if not geojson_files:
        print(f"No .geojson files found in {args.input_dir}")
        return

    print(f"Found {len(geojson_files)} geojson file(s) in {args.input_dir}")
    for path in geojson_files:
        convert_file(path, args.output_dir)


if __name__ == "__main__":
    main()