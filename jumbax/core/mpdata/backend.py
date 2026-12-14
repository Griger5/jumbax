from abc import abstractmethod
from collections.abc import Sequence
from typing import ClassVar

from array_api.latest import Array

from jumbax.core.common.dtypes import Dtype
from jumbax.core.mpdata.config import MPDATAConfig

class MPDATABackend():
    name: ClassVar[str]
    supported_dtypes: ClassVar[tuple[Dtype, ...]]
    supports_mpi: ClassVar[bool]
    supports_n_threads: ClassVar[bool]
    supports_batched: ClassVar[bool]

    def __init__(self):
        self.options = None

    def check_dtype(self, dtype):
        dtype = Dtype.coerce(dtype)
        if not self.supported_dtypes:
            raise ValueError(f"Backend {self.name!r} declares no supported_dtypes. Declare them explicitly.")
        if dtype not in self.supported_dtypes:
            supported = ", ".join(d.value for d in self.supported_dtypes)
            raise ValueError(f"Backend {self.name!r} does not support dtype {dtype.value!r}; supported: {supported}")
        return dtype

    def require_array_dtype(self, *arrays):
        expected = Dtype.coerce(self.options.dtype)
        for array in arrays:
            actual = Dtype.coerce(array.dtype)
            if actual != expected:
                raise ValueError(f"Backend {self.name!r} is configured for dtype {expected.value!r} but received an array of dtype {actual.value!r}")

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