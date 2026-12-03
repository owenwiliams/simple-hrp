"""Check of HRP on a four-asset example previously done by hand.

Correlations: rho(A,B) = 0.8, rho(C,D) = 0.4, all other pairs 0. Unit variances.
Results: A = B = 21.875%,  C = D = 28.125%
"""
import pandas as pd
import pytest

from hrp.allocation import cluster_variance, recursive_bisection
from hrp.clustering import tree_cluster, quasi_diagonalisation

ASSETS = ["A", "B", "C", "D"]
EXPECTED = {"A": 0.21875, "B": 0.21875, "C": 0.28125, "D": 0.28125}


@pytest.fixture
def cov():
    """Covariance matrix; with unit variances it equals the correlation matrix."""
    return pd.DataFrame(
        [[1.0, 0.8, 0.0, 0.0],
         [0.8, 1.0, 0.0, 0.0],
         [0.0, 0.0, 1.0, 0.4],
         [0.0, 0.0, 0.4, 1.0]],
        index=ASSETS, columns=ASSETS,
    )


def test_cluster_variances(cov):
    assert cluster_variance(cov, ["A", "B"]) == pytest.approx(0.9)
    assert cluster_variance(cov, ["C", "D"]) == pytest.approx(0.7)


def test_clustering_pairs_the_correlated_assets(cov):
    order = cov.index[quasi_diagonalisation(tree_cluster(cov))].tolist()
    halves = {frozenset(order[:2]), frozenset(order[2:])}
    assert halves == {frozenset({"A", "B"}), frozenset({"C", "D"})}


def test_hand_calculated_weights(cov):
    order = cov.index[quasi_diagonalisation(tree_cluster(cov))].tolist()
    weights = recursive_bisection(cov, order)
    for asset, expected in EXPECTED.items():
        assert weights[asset] == pytest.approx(expected), asset
    assert weights.sum() == pytest.approx(1.0)
