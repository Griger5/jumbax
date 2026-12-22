import numba
import numpy as np
from array_api.latest import Array

from jumbax.core.common import array_api_cast
from jumbax.core.common.dtypes import FLOATS
from jumbax.core.cosine import CosineBackend, CosineConfig
from jumbax.core.cosine.available_backends import add_cosine_backend

from .implementation import cos_flat

@add_cosine_backend("numba")
class NumbaCosineBackend(CosineBackend):
    name = "numba_cosine"
    supported_dtypes = FLOATS
    supports_n_threads = True

    def setup(self, options: CosineConfig):
        super().setup(options)
        self._prev_threads = numba.get_num_threads()

        if options.n_threads is not None:
            numba.set_num_threads(options.n_threads)

    def cosine(self, array: Array) -> Array:
        with array_api_cast((array,), np) as ((array,), restore):
            flat = np.ascontiguousarray(array).ravel()
            
            result = cos_flat(flat)

            return restore(result.reshape(array.shape))

    def teardown(self):
        numba.set_num_threads(self._prev_threads)