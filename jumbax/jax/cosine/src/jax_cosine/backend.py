from array_api.latest import Array
import jax.numpy as jnp

from jumbax.core.common import array_api_cast
from jumbax.core.common.dtypes import ALL_FLOATS, COMPLEX
from jumbax.core.cosine import CosineBackend
from jumbax.core.cosine.available_backends import add_cosine_backend

from .implementation import cosine

@add_cosine_backend("jax")
class JaxCosineBackend(CosineBackend):
    name = "jax_cosine"
    supported_dtypes = (*ALL_FLOATS, *COMPLEX)
    supports_n_threads = False

    def cosine(self, array: Array) -> Array:
        with array_api_cast((array,), jnp) as ((array,), restore):
            result = cosine(array, self.options.n_iters)
            
            return restore(result)