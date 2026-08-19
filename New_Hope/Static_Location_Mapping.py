import pandas as pd
from pathlib import Path

# --- ALREADY SET ---
static_path = "New_Datasets/static_locations_transforms.csv"

# --- USER CHOOSES THIS ---
source_folder = "CSV_Files_New"

FILE_MAP = {
    'B317.csv': 'B317',
    'HOD.csv': 'HOD_New',
    'Library.csv': 'Library',
}

static_df = pd.read_csv(static_path)
out_dir = Path('Output')
out_dir.mkdir(exist_ok=True)

src = Path(source_folder)

for file_name, loc_name in FILE_MAP.items():
    in_path = src / file_name
    if not in_path.exists():
        print(f"[SKIP] {in_path} not found")
        continue

    df = pd.read_csv(in_path)
    row = static_df[static_df['name'] == loc_name]

    if row.empty:
        print(f"[WARN] '{loc_name}' not found in static file")
        continue

    df['X'] = row.iloc[0]['pos_x']
    df['Y'] = row.iloc[0]['pos_y']

    out_path = out_dir / file_name.replace('.csv', '_Mapped.csv')
    df.to_csv(out_path, index=False)
    print(f"[SAVED] {out_path}")