from utils.indicators import add_technical_indicators
import os
import pandas as pd
import sys, os
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)


RAW_DIR = "data/raw"
OUT_DIR = "data/indicators"

os.makedirs(OUT_DIR, exist_ok=True)

files = [f for f in os.listdir(RAW_DIR) if f.endswith(".csv")]

for file in files:
    print(f"Processing {file}...")

    # Load raw clean data
    path = os.path.join(RAW_DIR, file)
    df = pd.read_csv(path, parse_dates=True, index_col=0)
    df.index.name = "Date"


    # Add indicators
    df = add_technical_indicators(df)

    # Drop rows with NaN (first ~20 rows)
    df = df.dropna()

    # Save processed data
    out_path = os.path.join(OUT_DIR, file)
    df.to_csv(out_path)

    print(f"Saved indicators → {out_path}")
