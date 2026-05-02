import pandas as pd
import numpy as np
import xgboost as xgb
import shap
from sklearn.preprocessing import StandardScaler
from engine.data_pipeline import compute_factors_at_date, _get_close

FACTOR_COLUMNS = ["momentum_12_1", "momentum_1m", "volatility_60d", "rsi_14", "ma_ratio"]


def _monthly_dates(price_data: dict) -> pd.DatetimeIndex:
    sample = next(iter(price_data.values()))
    all_dates = _get_close(sample).index[252:]  # skip first year
    monthly = all_dates.to_series().groupby([all_dates.year, all_dates.month]).first()
    return pd.DatetimeIndex(monthly.values)


def _period_return(price_data: dict, ticker: str, from_date, to_date) -> float | None:
    """Return for ticker between two dates."""
    try:
        close = _get_close(price_data[ticker])
        period = close[(close.index >= from_date) & (close.index <= to_date)]
        return float((period.iloc[-1] / period.iloc[0]) - 1) if len(period) >= 2 else None
    except Exception:
        return None


def build_training_data(price_data: dict, benchmark_data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Walk-forward dataset: for each month, compute factors (no lookahead),
    label = 1 if stock outperformed Nifty 50 next month, else 0.
    """
    bench_close = _get_close(benchmark_data)
    monthly_dates = _monthly_dates(price_data)

    X_rows, y_rows = [], []

    for i, date in enumerate(monthly_dates[:-1]):
        next_date = monthly_dates[i + 1]

        factor_df = compute_factors_at_date(price_data, date)
        if factor_df.empty:
            continue

        bench_period = bench_close[(bench_close.index >= date) & (bench_close.index <= next_date)]
        if len(bench_period) < 2:
            continue
        bench_return = float((bench_period.iloc[-1] / bench_period.iloc[0]) - 1)

        for ticker in factor_df.index:
            stock_return = _period_return(price_data, ticker, date, next_date)
            if stock_return is None:
                continue
            row = factor_df.loc[ticker][FACTOR_COLUMNS].to_dict()
            row.update({"date": date, "ticker": ticker})
            X_rows.append(row)
            y_rows.append(1 if stock_return > bench_return else 0)

    if not X_rows:
        return pd.DataFrame(), pd.Series(dtype=int)

    X = pd.DataFrame(X_rows).set_index(["date", "ticker"])[FACTOR_COLUMNS]
    y = pd.Series(y_rows, index=X.index, name="outperform")
    return X, y


def train_model(X: pd.DataFrame, y: pd.Series) -> xgb.XGBClassifier:
    """Train XGBoost to predict stock outperformance vs benchmark."""
    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        verbosity=0,
    )
    model.fit(X, y)
    return model


def predict_current(model: xgb.XGBClassifier, factor_df: pd.DataFrame) -> pd.DataFrame:
    """Score current stocks using trained model — returns sorted by ML rank."""
    available = [f for f in FACTOR_COLUMNS if f in factor_df.columns]
    proba = model.predict_proba(factor_df[available])[:, 1]
    result = factor_df.copy()
    result["ml_score"] = proba
    result["ml_rank"] = result["ml_score"].rank(ascending=False).astype(int)
    return result.sort_values("ml_rank")


def compute_shap_values(model: xgb.XGBClassifier, X: pd.DataFrame) -> tuple:
    """Return (explainer, shap_values) for feature importance visualization."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X[FACTOR_COLUMNS])
    return explainer, shap_values
