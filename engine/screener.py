import pandas as pd
from sklearn.preprocessing import StandardScaler

FACTOR_COLUMNS = ["momentum_12_1", "momentum_1m", "volatility_60d", "rsi_14", "ma_ratio"]

DEFAULT_WEIGHTS = {
    "momentum_12_1": 0.30,
    "momentum_1m": 0.20,
    "volatility_60d": -0.20,  # lower volatility = better score
    "rsi_14": 0.15,
    "ma_ratio": 0.15,
}


def score_and_rank(factor_df: pd.DataFrame, weights: dict = None) -> pd.DataFrame:
    """Normalize factors, compute composite score, return sorted DataFrame."""
    if weights is None:
        weights = DEFAULT_WEIGHTS

    df = factor_df.copy()
    available = [f for f in FACTOR_COLUMNS if f in df.columns]

    scaler = StandardScaler()
    df[available] = scaler.fit_transform(df[available])

    df["composite_score"] = sum(df[f] * weights.get(f, 0) for f in available)
    df["rank"] = df["composite_score"].rank(ascending=False).astype(int)
    return df.sort_values("rank")


def get_top_n(ranked_df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Returns top N stocks by composite score."""
    return ranked_df.head(n)
