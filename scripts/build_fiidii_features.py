"""
IntelliStock v5 — FII/DII institutional flow feature builder.
Fetches daily FII and DII net flows from NSE and computes 6 market-level features.
Output: data/fii_dii/fii_dii_daily.parquet
"""
import sys, os as _os
sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/data_fetch.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

RAW_DIR  = Path("data/fii_dii/raw")
OUT_PATH = Path("data/fii_dii/fii_dii_daily.parquet")

FII_DII_FEATURE_COLS = [
    "fii_net_flow",
    "dii_net_flow",
    "fii_net_flow_z20",
    "dii_net_flow_z20",
    "fii_dii_divergence",
    "inst_flow_5d_sum",
]


# ── Fetchers ──────────────────────────────────────────────────────────────────

def fetch_recent_fiidii() -> pd.DataFrame:
    """Fetch recent FII/DII data via nseindiaapi."""
    try:
        from nseindiaapi import NSE
        nse = NSE()
        data = nse.fiiDiiTradeReact()
        records = []
        for row in data:
            records.append({
                "date":         pd.to_datetime(row.get("date", ""), errors="coerce"),
                "fii_net_flow": float(row.get("fiiNetFlow", 0) or 0),
                "dii_net_flow": float(row.get("diiNetFlow", 0) or 0),
            })
        df = pd.DataFrame(records).dropna(subset=["date"])
        df["date"] = df["date"].dt.normalize()
        return df.set_index("date").sort_index()
    except Exception as e:
        log.warning(f"nseindiaapi FII/DII fetch failed: {e}")
        return pd.DataFrame()


def fetch_historical_fiidii(start: str = "2014-01-01", end: str = "2022-12-31") -> pd.DataFrame:
    """
    Fetch historical FII/DII data from NSE archives CSV.
    Falls back gracefully on 403/404.
    """
    import requests
    records = []
    dates = pd.bdate_range(start, end)
    for dt in tqdm(dates, desc="FII/DII historical"):
        cache_path = RAW_DIR / f"fiidii_{dt.strftime('%Y%m%d')}.csv"
        if cache_path.exists():
            try:
                row = pd.read_csv(cache_path)
                if not row.empty:
                    records.append(row.iloc[0].to_dict())
                continue
            except Exception:
                pass

        url = (f"https://archives.nseindia.com/content/nsccl/"
               f"fao_participant_oi_{dt.strftime('%d%m%Y')}.csv")
        try:
            resp = requests.get(url, timeout=10,
                                headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code != 200:
                continue
            df_raw = pd.read_csv(pd.io.common.StringIO(resp.text))
            # Parse FII/DII rows — column names vary; try common variants
            fii_row = df_raw[df_raw.iloc[:, 0].astype(str).str.contains("FII", case=False, na=False)]
            dii_row = df_raw[df_raw.iloc[:, 0].astype(str).str.contains("DII", case=False, na=False)]
            fii_net = float(fii_row.iloc[0, -1]) if not fii_row.empty else 0.0
            dii_net = float(dii_row.iloc[0, -1]) if not dii_row.empty else 0.0
            row_dict = {"date": dt, "fii_net_flow": fii_net, "dii_net_flow": dii_net}
            pd.DataFrame([row_dict]).to_csv(cache_path, index=False)
            records.append(row_dict)
        except Exception as e:
            log.debug(f"FII/DII fetch failed for {dt.date()}: {e}")

    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df.set_index("date").sort_index()


# ── Feature engineering ───────────────────────────────────────────────────────

def compute_fiidii_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the 6 FII/DII features from raw net flows."""
    out = df[["fii_net_flow", "dii_net_flow"]].copy()

    def z20(s: pd.Series) -> pd.Series:
        mu  = s.rolling(20, min_periods=5).mean()
        std = s.rolling(20, min_periods=5).std().replace(0, 1)
        return (s - mu) / std

    out["fii_net_flow_z20"]   = z20(out["fii_net_flow"])
    out["dii_net_flow_z20"]   = z20(out["dii_net_flow"])
    out["fii_dii_divergence"] = out["fii_net_flow"] - out["dii_net_flow"]
    out["inst_flow_5d_sum"]   = (
        (out["fii_net_flow"] + out["dii_net_flow"]).rolling(5, min_periods=1).sum()
    )
    return out[FII_DII_FEATURE_COLS]


def build_fiidii(
    start: str = "2014-01-01",
    end: str   = "2024-12-31",
) -> None:
    """Main entry point: fetch, compute, and save FII/DII features."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    hist = fetch_historical_fiidii(start, end)
    recent = fetch_recent_fiidii()

    if hist.empty and recent.empty:
        log.warning("No FII/DII data fetched. Creating empty placeholder.")
        placeholder = pd.DataFrame(columns=FII_DII_FEATURE_COLS)
        placeholder.index.name = "date"
        placeholder.to_parquet(OUT_PATH)
        return

    frames = [f for f in [hist, recent] if not f.empty]
    combined = pd.concat(frames).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]

    features = compute_fiidii_features(combined)
    features.to_parquet(OUT_PATH)
    log.info(f"FII/DII features saved → {OUT_PATH} ({len(features)} rows)")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build FII/DII flow features")
    parser.add_argument("--start",  default="2014-01-01")
    parser.add_argument("--end",    default="2024-12-31")
    parser.add_argument("--cutoff", default="2024-10-01")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    # ── Sanity check ──────────────────────────────────────────────────────────
    print("\n=== Sanity check: FII/DII features ===")
    test_data = pd.DataFrame({
        "fii_net_flow": np.random.randn(30) * 1000,
        "dii_net_flow": np.random.randn(30) * 500,
    }, index=pd.bdate_range("2024-01-01", periods=30))
    feat = compute_fiidii_features(test_data)
    PASS = set(FII_DII_FEATURE_COLS).issubset(feat.columns)
    status = "PASS" if PASS else "FAIL"
    print(f"Feature columns: {list(feat.columns)}")
    print(f"Sanity check: {status}")
    log.info(f"build_fiidii_features.py sanity: {status}")

    build_fiidii(start=args.start, end=args.end)
