import json
import os
import pandas as pd

DATASETS = ["B304", "B309", "B311", "B315", "B317", "HODcabin", "Washroom", "WATER COOLER"]

FREQ_COLS = [
    "properties.leq_100",  "properties.leq_125",  "properties.leq_160",
    "properties.leq_200",  "properties.leq_250",  "properties.leq_315",
    "properties.leq_400",  "properties.leq_500",  "properties.leq_630",
    "properties.leq_800",  "properties.leq_1000", "properties.leq_1250",
    "properties.leq_1600", "properties.leq_2000", "properties.leq_2500",
    "properties.leq_3150", "properties.leq_4000", "properties.leq_5000",
    "properties.leq_6300", "properties.leq_8000", "properties.leq_10000",
    "properties.leq_12500","properties.leq_16000",
]

DROP_COLS = [
    "type", "properties.marker-color", "geometry.type",
    "properties.location_utc", "properties.accuracy",
    "geometry.coordinates", "properties.leq_mean",
]


def preprocess(name, cart_locs):
    with open(f"Datasets/{name}/track.geojson") as f:
        data = json.load(f)

    df = pd.json_normalize(data["features"])
    df.drop(columns=DROP_COLS, inplace=True)

    band_cols = [f"band_{c.split('_')[-1]}" for c in FREQ_COLS]
    df.rename(columns=dict(zip(FREQ_COLS, band_cols)), inplace=True)

    df["X"] = cart_locs.loc[name, "pos_x"]
    df["Y"] = cart_locs.loc[name, "pos_y"]
    df["time"] = pd.to_datetime(df["properties.leq_utc"], unit="ms")
    df = df.sort_values("time").reset_index(drop=True)

    df["minute"] = df["time"].dt.floor("1min")
    df["segment"] = df.groupby("minute").ngroup() + 1

    agg = {
        "start_time":   ("time", "min"),
        "end_time":     ("time", "max"),
        "num_readings": ("time", "count"),
        "X":            ("X",    "mean"),
        "Y":            ("Y",    "mean"),
        **{col: (col, "mean") for col in band_cols},
    }
    df = df.groupby("segment").agg(**agg).reset_index()

    mid = df["start_time"] + (df["end_time"] - df["start_time"]) / 2
    df["t_seconds"] = (mid - mid.min()).dt.total_seconds()
    df.drop(columns=["start_time", "end_time", "minute"], inplace=True, errors="ignore")

    df_long = df.melt(
        id_vars=["segment", "num_readings", "X", "Y", "t_seconds"],
        value_vars=band_cols,
        var_name="band",
        value_name="spl",
    )
    df_long["band"] = df_long["band"].str.replace("band_", "").astype(int)
    df_long.sort_values(["segment", "band"]).reset_index(drop=True).to_csv(
        f"Preprocessed_Datasets/{name}_track.csv", index=False
    )
    print(f"Done: {name}")


if __name__ == "__main__":
    os.makedirs("Preprocessed_Datasets", exist_ok=True)
    locs = pd.read_csv("Datasets/locations_transforms.csv").set_index("name")
    for ds in DATASETS:
        preprocess(ds, locs)
