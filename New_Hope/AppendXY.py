import pandas as pd

FILE_PAIRS = [
    ("Paths/Anish_Path.csv", "CSV_Files_New/AnishRoute.csv",
     "Output/Anish_Path_Mapped.csv"),

    ("Paths/Rohan_Path.csv", "CSV_Files_New/RohanRoute.csv",
     "Output/Rohan_Path_Mapped.csv"),

    ("Paths/Sir_Path.csv", "CSV_Files_New/SirRoute.csv",
     "Output/Sir_Path_Mapped.csv"),
]

def map_xy(path_file, route_file, output_file):
    path_df = pd.read_csv(path_file)
    route_df = pd.read_csv(route_file)

    if len(path_df) != len(route_df):
        raise ValueError(
            f"Row count mismatch: {path_file} ({len(path_df)} rows) vs "
            f"{route_file} ({len(route_df)} rows)"
        )

    route_df["X"] = path_df["x"].values
    route_df["Y"] = path_df["y"].values
    route_df.to_csv(output_file, index=False)
    print(f"Saved: {output_file}")

for path_file, route_file, output_file in FILE_PAIRS:
    map_xy(path_file, route_file, output_file)