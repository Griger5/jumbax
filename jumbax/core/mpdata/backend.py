from abc import abstractmethod
from collections.abc import Sequence
from typing import ClassVar

from array_api.latest import Array

from jumbax.core.common.backend import Backend
from jumbax.core.mpdata.config import MPDATAConfig, BatchedFields

class MPDATABackend(Backend):
    supports_mpi: ClassVar[bool]
    supports_n_threads: ClassVar[bool]
    supports_batched: ClassVar[bool]

    def require_mpi(self):
        if not self.supports_mpi:
            raise ValueError(f"Backend {self.name!r} does not support MPI")

    def require_n_threads(self):
        if not self.supports_n_threads:
            raise ValueError(f"Backend {self.name!r} does not support setting the thread number")

    def require_batched(self):
        if not self.supports_batched:
            raise ValueError(f"Backend {self.name!r} does not support batching fields")

    def validate(self, config: MPDATAConfig):
        super().validate(config)
        if config.mpi:
            self.require_mpi()
        if config.n_threads is not None:
            self.require_n_threads()
        if config.batched != BatchedFields.NONE:
            self.require_batched()

    @abstractmethod
    def solve(self, scalar_field: Array | Sequence[Array], vector_field: Sequence[Array], steps: int) -> Array:
        ...