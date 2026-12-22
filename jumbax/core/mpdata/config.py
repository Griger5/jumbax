from dataclasses import dataclass
from enum import Enum
from typing import Optional

from jumbax.core.common.config import Config

class BoundaryCondition(Enum):
    PERIODIC = 1

class BatchedFields(Enum):
    NONE = 1
    SCALAR_ONLY = 2
    ALL = 3

@dataclass
class MPDATAConfig(Config):
    n_dims: int
    n_iters: int
    epsilon: float
    halo: int
    boundary_conditions: list[BoundaryCondition]

    mpi: bool
    n_threads: Optional[int]
    batched: BatchedFields