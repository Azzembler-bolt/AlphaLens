import pandas as pd
import numpy as np


def sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.065) -> float:
    """Annualized Sharpe ratio using 6.5% Indian RBI risk-free rate."""
    excess = returns - risk_free_rate / 252
    if excess.std() == 0:
        return 0.0
    return float(excess.mean() / excess.std() * np.sqrt(252))


def max_drawdown(returns: pd.Series) -> float:
    """Maximum peak-to-trough drawdown as a negative decimal."""
    cumulative = (1 + returns).cumprod()
    rolling_max = cumulative.cummax()
    drawdown = (cumulative - rolling_max) / rolling_max
    return float(drawdown.min())


def alpha_beta(portfolio_returns: pd.Series, benchmark_returns: pd.Series) -> tuple[float, float]:
    """Returns (alpha annualized, beta) via linear regression."""
    aligned = pd.concat([portfolio_returns, benchmark_returns], axis=1).dropna()
    if len(aligned) < 2:
        return 0.0, 1.0
    p, b = aligned.iloc[:, 0].values, aligned.iloc[:, 1].values
    beta = float(np.cov(p, b)[0, 1] / np.var(b)) if np.var(b) != 0 else 1.0
    alpha = float(p.mean() - beta * b.mean()) * 12  # annualize monthly
    return alpha, beta


def calmar_ratio(returns: pd.Series) -> float:
    """Annualized return divided by absolute max drawdown."""
    if len(returns) == 0:
        return 0.0
    ann_return = (1 + returns).prod() ** (12 / len(returns)) - 1
    md = max_drawdown(returns)
    return float(ann_return / abs(md)) if md != 0 else 0.0


def win_rate(portfolio_returns: pd.Series, benchmark_returns: pd.Series) -> float:
    """Fraction of periods portfolio beat benchmark."""
    aligned = pd.concat([portfolio_returns, benchmark_returns], axis=1).dropna()
    if aligned.empty:
        return 0.0
    return float((aligned.iloc[:, 0] > aligned.iloc[:, 1]).mean())


def cagr(returns: pd.Series) -> float:
    """Compound annual growth rate assuming monthly returns."""
    if len(returns) == 0:
        return 0.0
    n_years = len(returns) / 12
    total = (1 + returns).prod()
    return float(total ** (1 / n_years) - 1)
