import numpy as np
import pandas as pd

def generate_data(
    n_obs: int = 10_000,        # num observations
    size0: int = 5,             # num independent assets
    size1: int = 5,             # num extra assets (noisy copy)
    sigma1: float = 0.25,       # s.d. of noise added to each copy
    seed: int | None = 12345,
) -> tuple[pd.DataFrame, list[int]]:
    """ Synthetic return data with planted correlation structure from Lopez de Prado (2016).

        Creates size0 independent series and size1 series that are each a noisy copy
        of a randomly chosen original.

        Returns
        x : DataFrame of shape (n_obs, size0 + size1), columns labelled 1..N
        cols : indices of the original series each extra series was copied from
    """

    rng = np.random.default_rng(seed)

    x = rng.normal(0, 1, size = (n_obs, size0))     # uncorrelated data

    cols = rng.integers(0, size0, size = size1).tolist()    # correlated copies of randomly chosen columns
    y = x[:, cols] + rng.normal(0, sigma1, size = (n_obs, size1))

    x = np.append(x, y, axis = 1)
    return pd.DataFrame(x, columns = range(1, x.shape[1] + 1)), cols