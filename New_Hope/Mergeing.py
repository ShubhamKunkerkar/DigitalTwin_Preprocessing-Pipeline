import pandas as pd
import glob

input_folder = "Output"
output_path = input_folder + "/Merged_All.csv"

files = sorted(glob.glob(input_folder + "/*_Mapped.csv"))

dfs = []
for f in files:
    name = f.split("/")[-1].replace("_Mapped.csv", "")
    parts = name.split("_")
    name = "_".join(parts[1:]) if parts[0].isdigit() else name

    df = pd.read_csv(f)
    df["source"] = name
    dfs.append(df)

merged = pd.concat(dfs, ignore_index=True, sort=False)
merged = merged.sort_values("measurement_timestamp_utc_ms").reset_index(drop=True)

merged.to_csv(output_path, index=False)
print(f"Merged {len(files)} files -> {output_path} ({len(merged)} rows, {len(merged.columns)} columns)")