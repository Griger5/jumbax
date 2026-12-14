from abc import abstractmethod
from typing import ClassVar

from array_api.latest import Array

from jumbax.core.common.dtypes import Dtype
from jumbax.core.cosine.config import CosineConfig

class CosineBackend:
    name: ClassVar[str]
    supported_dtypes: ClassVar[tuple[Dtype, ...]]
    supports_n_threads: ClassVar[bool]

    def __init__(self):
        self.config = None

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

    def require_n_threads(self):
        if not self.supports_n_threads:
            raise ValueError(f"Backend {self.name!r} does not support setting the thread number")

    def setup(self, options: CosineConfig):
        self.options = options

    @abstractmethod
    def cosine(self, x: Array) -> Array:
        ...

    def teardown(self):
        pass