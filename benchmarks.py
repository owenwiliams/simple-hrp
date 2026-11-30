import numpy as np
import pandas as pd
from scipy.optimize import minimize

from hrp.allocation import inverse_variance_weights


def ivp_weights(returns: pd.DataFrame) -> pd.Series:
    """Inverse-variance portfolio: ignores correlations entirely."""
    cov = returns.cov()
    return pd.Series(inverse_variance_weights(cov), index=cov.index)


def equal_weights(returns: pd.DataFrame) -> pd.Series:
    """1/N in every asset: no estimation at all."""
    n = returns.shape[1]
    return pd.Series(1.0 / n, index=returns.columns)


def min_variance_weights(returns: pd.DataFrame) -> pd.Series:
    """Long-only minimum-variance portfolio (Markowitz-style, the paper's CLA benchmark)."""
    cov = returns.cov().values
    n = cov.shape[0]
    result = minimize(
        lambda w: w @ cov @ w,                  # objective: portfolio variance
        x0=np.full(n, 1.0 / n),                 # start from equal weights
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,                # long-only
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],  # fully invested
    )
    if not result.success:
        raise RuntimeError(f"Optimisation failed: {result.message}")
    return pd.Series(result.x, index=returns.columns)


def portfolio_variance(weights: pd.Series, cov: pd.DataFrame) -> float:
    """w' Σ w"""
    return float(weights @ cov.loc[weights.index, weights.index].values @ weights)