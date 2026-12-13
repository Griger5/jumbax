from abc import abstractmethod
from collections.abc import Sequence
from typing import ClassVar

from array_api.latest import Array

from jumbax.core.mpdata.config import MPDATAConfig

class MPDATABackend():
    name: ClassVar[str]
    supports_mpi: ClassVar[bool]
    supports_n_threads: ClassVar[bool]
    supports_batched: ClassVar[bool]

    def __init__(self):
        self.options = None

    def require_mpi(self):
        if not self.supports_mpi:
            raise ValueError(f"Backend {self.name!r} does not support MPI")

    def require_n_threads(self):
        if not self.supports_n_threads:
            raise ValueError(f"Backend {self.name!r} does not support setting the thread number")

    def require_batched(self):
        if not self.supports_batched:
            raise ValueError(f"Backend {self.name!r} does not support batching fields!")

    def setup(self, options: MPDATAConfig):
        self.options = options

    @abstractmethod
    def solve(self, scalar_field: Array | Sequence[Array], vector_field: Sequence[Array], steps: int) -> Array:
        ...

    def teardown(self):
        pass