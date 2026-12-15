from contextlib import contextmanager
from typing import Optional

from array_api.latest import Array

from jumbax.api.cosine.context import CosineConfig, CosineContext
from jumbax.core.cosine.available_backends import _COSINE_CURRENT_BACKEND
from jumbax.core.common.dtypes import Dtype

@contextmanager
def setup_cosine(backend: str, *, dtype: Dtype, n_iters: int = 1, n_threads: Optional[int] =  None):
    with CosineContext(backend, config=CosineConfig(dtype, n_iters, n_threads)):
        yield

def calculate_cosine(array: Array) -> Array:
    backend = _COSINE_CURRENT_BACKEND.get()
    backend.require_array_dtype(array)
    return backend.cosine(array)