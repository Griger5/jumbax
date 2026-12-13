import numba
import numpy as np

@numba.njit(parallel=True, cache=True)
def cos_flat(x):
    return np.cos(x)