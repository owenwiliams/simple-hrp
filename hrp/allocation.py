import numpy as np
import pandas as pd
from hrp.clustering import tree_cluster, quasi_diagonalisation

def inverse_variance_weights(cov: pd.DataFrame) -> np.ndarray:
    """ Weights proportional to 1 / variance, summing to 1. Ignoring correlations. """
    ivp = 1.0 / np.diag(cov)
    return ivp / ivp.sum()

def cluster_variance(cov: pd.DataFrame, items: list) -> float:
    """ Variance of a cluster, treated as an inverse-variance portfolio: w' sigma w. """
    sub_cov = cov.loc[items, items]
    w = inverse_variance_weights(sub_cov)
    return float(w @ sub_cov.values @ w)

def recursive_bisection(cov: pd.DataFrame, sort_ix: list) -> pd.Series:
    """ Split the ordered list in half repeatedly, sharing weight by inverse variance. """
    weights = pd.Series(1.0, index = sort_ix)
    clusters = [sort_ix]

    while clusters:
        # split every cluster with more than one item into a left and right half
        clusters = [
            c[start:end]
            for c in clusters
            for start, end in ((0, len(c) // 2), (len(c) // 2, len(c)))
            if len(c) > 1
        ]
        # this list is now [left, right, left, right, ...]
        for k in range(0, len(clusters), 2):
            left, right = clusters[k], clusters[k + 1]
            var_left = cluster_variance(cov, left)
            var_right = cluster_variance(cov, right)
            alpha = 1 - var_left / (var_left + var_right)
            weights[left] *= alpha              # lower variance means more weight
            weights[right] *= 1 - alpha

    return weights

def hrp_weights(returns: pd.DataFrame) -> pd.Series:
    """Full HRP pipeline: returns -> weights (indexed by asset label)."""
    cov, corr = returns.cov(), returns.corr()
    link = tree_cluster(corr)                                    # Stage 1
    sort_ix = corr.index[quasi_diagonalisation(link)].tolist()   # Stage 2
    weights = recursive_bisection(cov, sort_ix)                  # Stage 3
    return weights.sort_index()