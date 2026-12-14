import numpy as np
from array_api.latest import Array

from jumbax.core.common import array_api_cast
from jumbax.core.common.dtypes import FLOATS
from jumbax.core.cosine import CosineBackend
from jumbax.core.cosine.available_backends import add_cosine_backend

from fortran_cosine_ext import cosine

@add_cosine_backend("fortran")
class FortranCosineBackend(CosineBackend):
    name = "fortran_cosine"
    supported_dtypes = FLOATS
    supports_n_threads = False

    def cosine(self, array: Array) -> Array:
        with array_api_cast((array,), np) as ((array,), restore):
            array = np.ascontiguousarray(array)
            out = np.empty_like(array)
            cosine(array, out)

            return restore(out)
