import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from engine.data_pipeline import compute_factors_at_date, _get_close

FACTOR_COLUMNS = ["momentum_12_1", "momentum_1m", "volatility_60d", "rsi_14", "ma_ratio"]

DEFAULT_WEIGHTS = {
    "momentum_12_1": 0.30,
    "momentum_1m": 0.20,
    "volatility_60d": -0.20,
    "rsi_14": 0.15,
    "ma_ratio": 0.15,
}


def _score_factors(factor_df: pd.DataFrame, weights: dict) -> pd.Series:
    """Normalize factors within this period only — prevents lookahead via normalization."""
    if factor_df.empty:
        return pd.Series(dtype=float)
    available = [f for f in FACTOR_COLUMNS if f in factor_df.columns]
    scaler = StandardScaler()
    normalized = pd.DataFrame(
        scaler.fit_transform(factor_df[available]),
        index=factor_df.index,
        columns=available,
    )
    return sum(normalized[f] * weights.get(f, 0) for f in available)


def _monthly_rebal_dates(price_data: dict, start_date: str = None, end_date: str = None) -> pd.DatetimeIndex:
    """First trading day of each month in the dataset."""
    sample = next(iter(price_data.values()))
    all_dates = _get_close(sample).index
    if start_date:
        all_dates = all_dates[all_dates >= pd.Timestamp(start_date)]
    if end_date:
        all_dates = all_dates[all_dates <= pd.Timestamp(end_date)]
    monthly = all_dates.to_series().groupby([all_dates.year, all_dates.month]).first()
    return pd.DatetimeIndex(monthly.values)


def run_backtest(
    price_data: dict,
    top_n: int = 10,
    start_date: str = None,
    end_date: str = None,
    weights: dict = None,
) -> pd.DataFrame:
    """
    Walk-forward monthly backtest.
    LOOKAHEAD PREVENTION: factors at month M computed only from data up to M.
    Trades execute at start of month M+1.
    """
    if weights is None:
        weights = DEFAULT_WEIGHTS

    rebal_dates = _monthly_rebal_dates(price_data, start_date, end_date)
    if len(rebal_dates) < 3:
        return pd.DataFrame()

    results = []
    portfolio_value = 1.0

    for i, rebal_date in enumerate(rebal_dates[:-1]):
        next_date = rebal_dates[i + 1]

        # LOOKAHEAD PREVENTION: only data up to rebal_date
        factor_df = compute_factors_at_date(price_data, rebal_date)
        if factor_df.empty:
            continue

        scores = _score_factors(factor_df, weights)
        holdings = scores.nlargest(top_n).index.tolist()

        monthly_returns = []
        for ticker in holdings:
            try:
                close = _get_close(price_data[ticker])
                period = close[(close.index >= rebal_date) & (close.index <= next_date)]
                if len(period) >= 2:
                    monthly_returns.append((period.iloc[-1] / period.iloc[0]) - 1)
            except Exception:
                continue

        if not monthly_returns:
            continue

        port_return = float(np.mean(monthly_returns))
        portfolio_value *= 1 + port_return

        results.append({
            "date": next_date,
            "portfolio_return": port_return,
            "portfolio_value": portfolio_value,
        })

    return pd.DataFrame(results).set_index("date") if results else pd.DataFrame()
