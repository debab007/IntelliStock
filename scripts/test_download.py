import yfinance as yf

df = yf.download("HDFCBANK.NS", start="2015-01-01", end="2025-11-21")
print("Columns:", df.columns)
print("Shape:", df.shape)
print(df.head(10))
