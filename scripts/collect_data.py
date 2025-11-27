import os
from datetime import datetime
import yfinance as yf
import pandas as pd

TICKERS = [
    # IT & Technology (10)
    "TCS.NS", "INFY.NS", "HCLTECH.NS", "WIPRO.NS", "TECHM.NS",
    "LTIM.NS", "MPHASIS.NS", "COFORGE.NS", "PERSISTENT.NS", "LTI.NS",

    # Banking & Finance (15)
    "HDFCBANK.NS", "ICICIBANK.NS", "KOTAKBANK.NS", "AXISBANK.NS", "SBIN.NS",
    "INDUSINDBK.NS", "YESBANK.NS", "IDFCFIRSTB.NS", "BANKBARODA.NS", "PNB.NS",
    "BAJFINANCE.NS", "BAJAJFINSV.NS", "HDFC.NS", "IDBI.NS", "FEDERALBNK.NS",

    # FMCG (10)
    "HINDUNILVR.NS", "ITC.NS", "NESTLEIND.NS", "DABUR.NS", "MARICO.NS",
    "BRITANNIA.NS", "COLPAL.NS", "GODREJCP.NS", "UBL.NS", "TATACONSUM.NS",

    # Energy & Power (10)
    "RELIANCE.NS", "ONGC.NS", "GAIL.NS", "NTPC.NS", "POWERGRID.NS",
    "BPCL.NS", "HPCL.NS", "TATAPOWER.NS", "IOC.NS", "ADANIGREEN.NS",

    # Automobiles (10)
    "TATAMOTORS.NS", "MARUTI.NS", "EICHERMOT.NS", "HEROMOTOCO.NS", "BAJAJ-AUTO.NS",
    "TVSMOTOR.NS", "ASHOKLEY.NS", "M&M.NS", "BHARATFORG.NS", "AMARAJABAT.NS",

    # Metals & Mining (10)
    "TATASTEEL.NS", "JSWSTEEL.NS", "HINDALCO.NS", "SAIL.NS", "NMDC.NS",
    "VEDL.NS", "COALINDIA.NS", "JINDALSTEL.NS", "NATIONALUM.NS", "ADANIENT.NS",

    # Pharma & Healthcare (10)
    "SUNPHARMA.NS", "CIPLA.NS", "DRREDDY.NS", "DIVISLAB.NS", "AUROPHARMA.NS",
    "BIOCON.NS", "LUPIN.NS", "GLENMARK.NS", "ABBOTINDIA.NS", "ZYDUSLIFE.NS",

    # Telecom & Media (5)
    "BHARTIARTL.NS", "IDEA.NS", "TATACOMM.NS", "NETWORK18.NS", "DISHTV.NS",

    # Construction, Infra & Cement (10)
    "ULTRACEMCO.NS", "GRASIM.NS", "SHREECEM.NS", "AMBUJACEM.NS", "ACC.NS",
    "ADANIPORTS.NS", "L&T.NS", "IRCTC.NS", "DMART.NS", "BEL.NS"
]


START_DATE = "2015-01-01"
END_DATE = datetime.today().strftime("%Y-%m-%d")

DATA_DIR = "data/raw"
os.makedirs(DATA_DIR, exist_ok=True)

for ticker in TICKERS:
    print(f"Downloading {ticker}...")

    df = yf.download(
        tickers=ticker,
        start=START_DATE,
        end=END_DATE,
        group_by="column",
        auto_adjust=False,
    )

    # -------- FIX MULTIINDEX COLUMNS --------
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Now df.columns = ["Close", "High", "Low", "Open", "Volume"]

    df = df.dropna()
    df.index.name = "Date"

    # Reorder columns so they are standard
    cols = ["Open", "High", "Low", "Close", "Volume"]
    df = df[cols]

    # -------- SAVE CLEAN CSV --------
    filepath = os.path.join(DATA_DIR, ticker.replace(".", "_") + ".csv")

    if os.path.exists(filepath):
        os.remove(filepath)

    df.to_csv(filepath)
    print(f"Saved CLEAN → {filepath}")
