import os
import pickle
import warnings
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore")

STOCK_UNIVERSE = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "ASIANPAINT.NS", "MARUTI.NS", "SUNPHARMA.NS",
    "TITAN.NS", "ULTRACEMCO.NS", "WIPRO.NS", "HCLTECH.NS", "BAJFINANCE.NS",
    "NESTLEIND.NS", "TECHM.NS", "POWERGRID.NS", "NTPC.NS", "ONGC.NS",
]

BENCHMARK = "^NSEI"
DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)


def _get_close(df: pd.DataFrame) -> pd.Series:
    """Extract Close price series, robust to yfinance MultiIndex columns."""
    if isinstance(df.columns, pd.MultiIndex):
        close = df["Close"]  # returns DataFrame with ticker as column
    else:
        close = df["Close"]
    result = close.squeeze()
    if isinstance(result, pd.DataFrame):
        result = result.iloc[:, 0]
    return result.rename("Close")


def compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Compute RSI for a price series."""
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def fetch_price_data(tickers: list, period: str = "3y") -> dict[str, pd.DataFrame]:
    """Returns {ticker: OHLCV DataFrame}, cached to disk for 24 hours."""
    cache_file = DATA_DIR / f"price_data_{period}.pkl"

    if cache_file.exists():
        age = datetime.now().timestamp() - cache_file.stat().st_mtime
        if age < 86400:
            with open(cache_file, "rb") as f:
                return pickle.load(f)

    price_data = {}
    for ticker in tickers:
        try:
            df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
            if df.empty or len(df) < 60:
                print(f"Warning: insufficient data for {ticker}, skipping")
                continue
            df = df.ffill().dropna()
            price_data[ticker] = df
        except Exception as e:
            print(f"Warning: failed to download {ticker}: {e}")

    with open(cache_file, "wb") as f:
        pickle.dump(price_data, f)

    return price_data


def compute_factors(price_data: dict) -> pd.DataFrame:
    """Returns DataFrame with tickers as index and 5 factor columns."""
    records = []
    for ticker, df in price_data.items():
        try:
            close = _get_close(df)
            if len(close) < 252:
                continue
            daily_ret = close.pct_change()

            records.append({
                "ticker": ticker,
                "momentum_12_1": (close.iloc[-21] / close.iloc[-252]) - 1,
                "momentum_1m": (close.iloc[-1] / close.iloc[-21]) - 1,
                "volatility_60d": daily_ret.iloc[-60:].std() * np.sqrt(252),
                "rsi_14": float(compute_rsi(close).iloc[-1]),
                "ma_ratio": close.iloc[-1] / close.rolling(200).mean().iloc[-1],
                "price": float(close.iloc[-1]),
            })
        except Exception as e:
            print(f"Warning: factor computation failed for {ticker}: {e}")

    if not records:
        return pd.DataFrame(columns=["momentum_12_1", "momentum_1m", "volatility_60d", "rsi_14", "ma_ratio", "price"])
    return pd.DataFrame(records).set_index("ticker").dropna()


def compute_factors_at_date(price_data: dict, date: pd.Timestamp) -> pd.DataFrame:
    """Point-in-time factor computation — only uses data up to date (no lookahead)."""
    records = []
    for ticker, df in price_data.items():
        try:
            hist = df[df.index <= date].copy()
            close = _get_close(hist)
            if len(close) < 252:
                continue
            daily_ret = close.pct_change()

            records.append({
                "ticker": ticker,
                "momentum_12_1": (close.iloc[-21] / close.iloc[-252]) - 1,
                "momentum_1m": (close.iloc[-1] / close.iloc[-21]) - 1,
                "volatility_60d": daily_ret.iloc[-60:].std() * np.sqrt(252),
                "rsi_14": float(compute_rsi(close).iloc[-1]),
                "ma_ratio": close.iloc[-1] / close.rolling(200).mean().iloc[-1],
            })
        except Exception:
            continue

    if not records:
        return pd.DataFrame(columns=["momentum_12_1", "momentum_1m", "volatility_60d", "rsi_14", "ma_ratio"])
    return pd.DataFrame(records).set_index("ticker").dropna()


def fetch_benchmark(period: str = "3y") -> pd.DataFrame:
    """Fetch Nifty 50 benchmark data, cached to disk."""
    cache_file = DATA_DIR / f"benchmark_{period}.pkl"

    if cache_file.exists():
        age = datetime.now().timestamp() - cache_file.stat().st_mtime
        if age < 86400:
            with open(cache_file, "rb") as f:
                return pickle.load(f)

    df = yf.download(BENCHMARK, period=period, auto_adjust=True, progress=False)
    df = df.ffill().dropna()

    with open(cache_file, "wb") as f:
        pickle.dump(df, f)

    return df
