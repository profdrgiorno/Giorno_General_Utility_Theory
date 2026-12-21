# Data

The paper uses daily closing prices of the S&P 500 index (Yahoo Finance ticker `^GSPC`), 3 January 1928 to 12 November 2026, and the sub-sample from 1990. The raw prices are not included here; download them yourself, for example with Python:

```python
import yfinance as yf
yf.download("^GSPC", start="1927-12-30", end="2026-11-13", auto_adjust=False).to_csv("GSPC_daily_1928.csv")
```

Save the file in this folder as `GSPC_daily_1928.csv`. `giorno_qr_estimates.py` reads this Yahoo layout directly (two extra header rows). It also reads any CSV with a date column and a price column: pass `--date-col` and `--price-col`.

A download made on another day can differ slightly in the last rows, so the last decimals of an estimate may differ from the paper's.
