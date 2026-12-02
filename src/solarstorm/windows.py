import numpy as np


def window_ends(valid: np.ndarray, L: int) -> np.ndarray:
    """Indices i such that valid[i-L+1 : i+1] are all True."""
    bad = np.concatenate([[0], np.cumsum(~valid)])
    i = np.arange(L - 1, len(valid))
    ok = (bad[i + 1] - bad[i + 1 - L]) == 0
    return i[ok]


def gather(X: np.ndarray, ends: np.ndarray, L: int) -> np.ndarray:
    idx = ends[:, None] + np.arange(-L + 1, 1)[None, :]
    return X[idx]
