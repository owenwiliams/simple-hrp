import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
from scipy.spatial.distance import pdist

def correlation_dist(corr: pd.DataFrame) -> pd.DataFrame:
    """ Correlation-based distance, d_ij = sqrt( (1 - rho_ij) / 2), in [0, 1]. """
    return np.sqrt((1 - corr) / 2)

def tree_cluster(corr: pd.DataFrame, method: str = "single") -> np.ndarray:
    """ Hierarchical clustering - returns scipy's linkage matrix. """
    dist = correlation_dist(corr)
    # d-tile: Euclidean distance between columns of the distance matrix
    dist_of_dist = pdist(dist.values, metric = "euclidean")
    return sch.linkage(dist_of_dist, method = method)

def quasi_diagonalisation(link: np.ndarray) -> list[int]:
    """ Order items so similar ones sit next to each other. """
    link = link.astype(int)
    n = link[-1, 3]                                         # number of original items
    sort_ix = pd.Series([link[-1, 0], link[-1, 1]])         # start at the root
    while sort_ix.max() >= n:                               # while any clusters remain
        sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)   # make space
        clusters = sort_ix[sort_ix >= n]
        i = clusters.index
        j = clusters.values - n                             # row in link for each cluster
        sort_ix[i] = link[j, 0]                             # replace with first child
        second = pd.Series(link[j, 1], index = i + 1)       # second child goes right after
        sort_ix = pd.concat([sort_ix, second]).sort_index()
        sort_ix.index = range(sort_ix.shape[0])
    return sort_ix.tolist()