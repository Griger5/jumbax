from contextlib import contextmanager
from typing import Optional

from array_api.latest import Array

from jumbax.api.mpdata.context import MPDATAConfig, MPDATAContext
from jumbax.core.mpdata.available_backends import _MPDATA_CURRENT_BACKEND
from jumbax.core.mpdata.config import BoundaryCondition, BatchedFields
from jumbax.core.common.dtypes import Dtype

@contextmanager
def setup_mpdata(backend: str, *, dtype: Dtype, n_dims: int, n_iters: int, epsilon: float, halo: int, boundary_conditions: list[BoundaryCondition], mpi: bool = False, n_threads: Optional[int] =  None, batched: BatchedFields = BatchedFields.NONE):
    with MPDATAContext(backend, config=MPDATAConfig(dtype, n_dims, n_iters, epsilon, halo, boundary_conditions, mpi, n_threads, batched)):
        yield

def solve_mpdata(scalar_field: Array, vector_field: Array, steps: int) -> Array:
    backend = _MPDATA_CURRENT_BACKEND.get()
    backend.require_array_dtype(scalar_field, *vector_field)
    return backend.solve(scalar_field, vector_field, steps)