from datetime import date, timedelta

import pandas as pd
import yfinance as yf


def fetch_gold_data(years: int = 5, ticker: str = "GC=F") -> pd.DataFrame:
    end = date.today()
    start = end - timedelta(days=365 * years + 2)

    df = yf.download(
        ticker,
        start=start.isoformat(),
        end=end.isoformat(),
        auto_adjust=False,
        progress=False,
    )

    if isinstance(df.columns, pd.MultiIndex):
        # Keep the first level (Open, High, Low, Close, Adj Close, Volume).
        df.columns = df.columns.get_level_values(0)

    ordered_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    existing_cols = [c for c in ordered_cols if c in df.columns]
    clean_df = df[existing_cols].copy()
    clean_df.index.name = "Date"
    return clean_df


if __name__ == "__main__":
    output_file = "gold_price_5y_yahoo.csv"
    gold_df = fetch_gold_data(years=5)
    gold_df.to_csv(output_file)

    print(f"saved={output_file}")
    print(f"rows={len(gold_df)}")
    if len(gold_df) > 0:
        print(f"start={gold_df.index.min().date()}")
        print(f"end={gold_df.index.max().date()}")
